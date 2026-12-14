"""Runtime for the agent commands: context, database, config and the writer lock.

The asset helpers in `etl.defs` take a Dagster context and use only
`context.log` and, at the end of a few of them, `context.asset_key.path`.
`AgentContext` supplies both, so the helpers run with no Dagster run.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from sqlalchemy import text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import OperationalError

from etl.defs.resources import (
    ClassifierModel,
    DBResource,
    PipelineConfig,
    ReviewModel,
    TaggingModel,
    load_pipeline_config,
)

ETL_ROOT = Path(__file__).resolve().parents[3]
ENV_FILE_VARIABLE = "PANDECTS_ETL_ENV_FILE"
WRITER_LOCK_SUFFIX = "etl_agent_writer"
# MariaDB error codes worth one more try: lock wait timeout and deadlock.
RETRYABLE_MYSQL_ERRORS = frozenset({1205, 1213})

T = TypeVar("T")


@dataclass(frozen=True)
class _AssetKey:
    path: tuple[str, ...]


class AgentContext:
    """Stands in for `AssetExecutionContext` when a helper runs from a command."""

    def __init__(self, name: str, *, log: logging.Logger | None = None) -> None:
        self.log: logging.Logger = log if log is not None else build_logger()
        # Not in post_asset_refresh's end-of-job list, so no helper starts a
        # table-wide gating and summary refresh from a scoped command.
        self.asset_key: _AssetKey = _AssetKey(path=(f"agent_{name}",))
        self.run_id: str = f"agent-{name}-{os.getpid()}"


def build_logger(*, quiet: bool = False) -> logging.Logger:
    """Helper log lines go to stderr; stdout carries only PROGRESS and RESULT."""
    logger = logging.getLogger("etl.agent")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(logging.WARNING if quiet else logging.INFO)
    return logger


def load_env_file(path: Path | None = None) -> Path | None:
    """Load KEY=VALUE lines into the environment without replacing set keys.

    Order: the given path, then `PANDECTS_ETL_ENV_FILE`, then `etl/.env` beside
    this checkout. A git worktree has no `etl/.env`, so a command run from one
    names the main checkout's file. Returns the file that was read.
    """
    candidates = [path, _env_path_from_variable(), ETL_ROOT / ".env"]
    env_path = next((p for p in candidates if p is not None and p.exists()), None)
    if path is not None and env_path != path:
        raise FileNotFoundError(f"env file not found: {path}")
    if env_path is None:
        return None
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip().strip('"').strip("'")
    return env_path


def _env_path_from_variable() -> Path | None:
    raw = os.environ.get("PANDECTS_ETL_ENV_FILE", "").strip()
    return Path(raw) if raw else None


def db_resource_from_env() -> DBResource:
    """A `DBResource` from `MARIADB_*`. `dg.EnvVar` resolves only inside a Dagster run."""
    missing = [
        name
        for name in ("MARIADB_USER", "MARIADB_PASSWORD", "MARIADB_HOST", "MARIADB_PORT", "MARIADB_DATABASE")
        if not os.environ.get(name)
    ]
    if missing:
        raise RuntimeError(
            "Missing database settings: "
            + ", ".join(missing)
            + f". Pass --env-file or set {ENV_FILE_VARIABLE} to the etl/.env to use."
        )
    return DBResource(
        user=os.environ["MARIADB_USER"],
        password=os.environ["MARIADB_PASSWORD"],
        host=os.environ["MARIADB_HOST"],
        port=os.environ["MARIADB_PORT"],
        database=os.environ["MARIADB_DATABASE"],
    )


def agent_pipeline_config(**overrides: Any) -> PipelineConfig:
    """Config for a command: the YAML defaults, with the model-verify route off.

    A scoped command never waits on, or resumes, an OpenAI batch, and XML
    verification runs the hard rules only.
    """
    settings: dict[str, Any] = {
        "resume_openai_batches": False,
        "xml_enable_llm_verification": False,
        "refresh": False,
    }
    settings.update(overrides)
    return load_pipeline_config(**settings)


@dataclass
class Runtime:
    """What a step needs. Models load on first use, so a dry run loads none."""

    db: DBResource
    pipeline_config: PipelineConfig
    context: AgentContext
    classifier_model: ClassifierModel = field(default_factory=ClassifierModel)
    review_model: ReviewModel = field(default_factory=ReviewModel)
    tagging_model: TaggingModel = field(default_factory=TaggingModel)


def build_runtime(
    name: str,
    *,
    env_file: Path | None = None,
    quiet: bool = False,
    config_overrides: dict[str, Any] | None = None,
) -> Runtime:
    _ = load_env_file(env_file)
    return Runtime(
        db=db_resource_from_env(),
        pipeline_config=agent_pipeline_config(**(config_overrides or {})),
        context=AgentContext(name, log=build_logger(quiet=quiet)),
    )


class WriterBusyError(RuntimeError):
    """Another agent command holds the writer lock."""


class WriterLockLost(RuntimeError):
    """The connection that held the writer lock closed while the step was running."""


@dataclass
class WriterLock:
    """The held lock. `ensure_held` also keeps the lock connection alive."""

    conn: Connection
    name: str

    def ensure_held(self) -> None:
        try:
            held = self.conn.execute(
                text("SELECT IS_USED_LOCK(:name) = CONNECTION_ID()"), {"name": self.name}
            ).scalar()
        except Exception as exc:
            raise WriterLockLost(f"writer lock {self.name}: the lock connection failed ({exc})") from exc
        if held != 1:
            raise WriterLockLost(f"writer lock {self.name} is no longer held by this command")


@contextmanager
def writer_lock(db: DBResource, *, holder: str, wait_seconds: int = 0) -> Generator[WriterLock]:
    """Hold the one-writer lock for the length of a step.

    Two writing steps at once ended in `Lock wait timeout exceeded` in the
    December 2026 ingest: each batch is one long transaction. The lock is a
    MariaDB named lock on its own connection, so a crash releases it.

    The lock keeps agent commands apart from each other. A Dagster run never
    takes it, so do not run a Dagster job and an agent step at the same time.
    """
    lock_name = f"{db.database}.{WRITER_LOCK_SUFFIX}"
    engine = db.get_engine()
    with engine.connect() as conn:
        got = conn.execute(
            text("SELECT GET_LOCK(:name, :wait)"), {"name": lock_name, "wait": int(wait_seconds)}
        ).scalar()
        if got != 1:
            raise WriterBusyError(
                f"{holder}: another agent step is writing to {db.database} (lock {lock_name}). "
                + "Run steps one at a time, or pass --wait-lock SECONDS."
            )
        try:
            yield WriterLock(conn=conn, name=lock_name)
        finally:
            _release_lock(conn, lock_name)


def _release_lock(conn: Connection, lock_name: str) -> None:
    try:
        _ = conn.execute(text("SELECT RELEASE_LOCK(:name)"), {"name": lock_name})
    except Exception:  # noqa: BLE001 - the connection close releases the lock anyway
        pass


def mysql_error_code(exc: BaseException) -> int | None:
    orig = getattr(exc, "orig", None)
    args = getattr(orig, "args", None) or getattr(exc, "args", ())
    if args and isinstance(args[0], int):
        return args[0]
    return None


def is_retryable_lock_error(exc: BaseException) -> bool:
    """True for a lock wait timeout or deadlock, also when a helper wrapped it."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OperationalError) and mysql_error_code(current) in RETRYABLE_MYSQL_ERRORS:
            return True
        if any(f"({code}," in str(current) for code in RETRYABLE_MYSQL_ERRORS):
            return True
        nested = current.args[0] if current.args and isinstance(current.args[0], BaseException) else None
        current = current.__cause__ or current.__context__ or nested
    return False


def run_with_lock_retry(
    fn: Callable[[], T],
    *,
    log: logging.Logger,
    what: str,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run `fn`; retry on a lock wait timeout or deadlock, which roll the batch back."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts or not is_retryable_lock_error(exc):
                raise
            delay = 15.0 * attempt
            log.warning("%s: lock conflict (%s); retry %s of %s in %.0fs", what, exc, attempt, attempts - 1, delay)
            sleep(delay)
    raise AssertionError("unreachable")
