"""Shared parts of the review contracts.

A review contract covers one judgment step of the pipeline: a decision that a
billed model made before and that an agent can make instead. Each contract has
the same four parts, and they share one folder on disk (the review folder):

    manifest.json   what `prepare` selected, and the facts `validate` needs
    BRIEF.md        the instructions for whoever makes the judgments
    in/<uuid>.*     one input file per agreement: what the judge reads
    out/<uuid>.json one output file per agreement: what the judge writes
    PROVIDER.json   written by a billed provider; absent when an agent judged

- `prepare` reads the database and writes the manifest, the brief and `in/`.
- The judge writes `out/`. An agent does this by hand. A billed provider does
  it in `judge`, through `etl.utils.billed`, in the same format.
- `validate` checks `out/` against the manifest. It reads no database.
- `apply` writes the accepted judgments. Each changed row is first recorded in
  `agent_review_log` with its old and new values (the backup and the log).

Keep the review folder outside the repository and outside any git worktree.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection

from etl.agent.runtime import Runtime, run_with_lock_retry, writer_lock
from etl.utils.schema_guards import assert_tables_exist

REVIEW_LOG_TABLE = "agent_review_log"
REVIEW_LOG_MIGRATION = "etl/sql/migrations/20261214_agent_review.sql"
PROVIDER_AGENT = "agent"
MANIFEST_VERSION = 1

Printer = Callable[[str], None]


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, value: Any) -> None:
    """Write through a temp file, so a stopped command never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    _ = tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str) + "\n")
    _ = tmp.replace(path)


@dataclass(frozen=True)
class ReviewDir:
    root: Path

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def brief_path(self) -> Path:
        return self.root / "BRIEF.md"

    @property
    def provider_path(self) -> Path:
        return self.root / "PROVIDER.json"

    @property
    def in_dir(self) -> Path:
        return self.root / "in"

    @property
    def out_dir(self) -> Path:
        return self.root / "out"

    def input_path(self, agreement_uuid: str, suffix: str = ".md") -> Path:
        return self.in_dir / f"{agreement_uuid}{suffix}"

    def output_path(self, agreement_uuid: str) -> Path:
        return self.out_dir / f"{agreement_uuid}.json"

    def read_manifest(self, contract: str) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"{self.manifest_path}: no manifest. Run `review {contract} prepare` first.")
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get("contract") != contract:
            raise ValueError(
                f"{self.manifest_path} belongs to the {manifest.get('contract')!r} contract, not {contract!r}."
            )
        return manifest

    def providers(self) -> dict[str, str]:
        """uuid -> provider label for every output file a billed provider wrote."""
        if not self.provider_path.is_file():
            return {}
        return {str(u): str(p) for u, p in json.loads(self.provider_path.read_text()).get("by_uuid", {}).items()}

    def provider_of(self, agreement_uuid: str) -> str:
        """Who wrote one output file: `agent` unless a billed provider recorded it."""
        return self.providers().get(agreement_uuid, PROVIDER_AGENT)

    def record_provider(self, agreement_uuids: Sequence[str], provider: str) -> None:
        if not agreement_uuids:
            return
        by_uuid = {**self.providers(), **{u: provider for u in agreement_uuids}}
        write_json(self.provider_path, {"by_uuid": by_uuid, "written_at": now_utc()})

    def output_uuids(self) -> set[str]:
        return {path.stem for path in self.out_dir.glob("*.json")} if self.out_dir.is_dir() else set()

    def read_output(self, agreement_uuid: str) -> Any:
        """The parsed output file. Raises `OutputMissing` or `ValueError`."""
        path = self.output_path(agreement_uuid)
        if not path.is_file():
            raise OutputMissing(agreement_uuid)
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"not valid JSON ({exc})") from exc


class OutputMissing(Exception):
    """No output file for this agreement yet."""


class SkipApply(Exception):
    """An accepted judgment that `apply` will not write. The message says why."""


@dataclass
class Validation:
    """What `validate` found. Every agreement of the manifest is in exactly one group."""

    # uuid -> the judgment in the form `apply` takes
    accepted: dict[str, Any] = field(default_factory=dict)
    # uuid -> every problem with its output file
    rejected: dict[str, list[str]] = field(default_factory=dict)
    # no output file yet
    missing: list[str] = field(default_factory=list)
    # uuid -> things the validator changed or wants the reader to know
    notes: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.rejected and not self.missing

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "counts": {
                "accepted": len(self.accepted),
                "rejected": len(self.rejected),
                "missing": len(self.missing),
            },
            "accepted": sorted(self.accepted),
            "rejected": self.rejected,
            "missing": self.missing,
            "notes": self.notes,
        }


class ReviewLog:
    """Writes the old and new values of each changed row to `agent_review_log`.

    The old values are the backup: `before_json` holds every column the apply
    step changed, so a row can be put back by hand from its log row.
    """

    def __init__(
        self, conn: Connection, schema: str, *, contract: str, provider: str, run_tag: str, source_dir: str
    ) -> None:
        self.conn: Connection = conn
        self.table: str = f"{schema}.{REVIEW_LOG_TABLE}"
        self.contract: str = contract
        self.provider: str = provider
        self.run_tag: str = run_tag
        self.source_dir: str = source_dir[:512]
        self.rows_written: int = 0

    def record(
        self,
        *,
        agreement_uuid: str,
        target_table: str,
        target_key: str,
        action: str,
        before: dict[str, Any] | None,
        after: dict[str, Any] | None,
    ) -> None:
        _ = self.conn.execute(
            text(
                f"""
                INSERT INTO {self.table}
                    (contract, provider, run_tag, agreement_uuid, target_table, target_key,
                     action, before_json, after_json, source_dir, applied_at)
                VALUES
                    (:contract, :provider, :run_tag, :agreement_uuid, :target_table, :target_key,
                     :action, :before_json, :after_json, :source_dir, UTC_TIMESTAMP())
                """
            ),
            {
                "contract": self.contract,
                "provider": self.provider[:64],
                "run_tag": self.run_tag[:64],
                "agreement_uuid": agreement_uuid,
                "target_table": target_table,
                "target_key": target_key[:128],
                "action": action[:32],
                "before_json": None if before is None else json.dumps(before, ensure_ascii=False, default=str),
                "after_json": None if after is None else json.dumps(after, ensure_ascii=False, default=str),
                "source_dir": self.source_dir,
            },
        )
        self.rows_written += 1


class Contract(ABC):
    """One judgment step. See the module docstring for the folder it works in."""

    name: str
    summary: str
    # The status gate this contract clears (a key of `etl.agent.status.GATES`), if any.
    gate: str | None = None
    # Step commands to run on the applied agreements, in order.
    next_steps: tuple[str, ...] = ()
    # True when a billed provider can write `out/` for this contract.
    has_billed_provider: bool = False
    # True when `prepare --reopen` can take agreements an earlier review of this contract closed.
    supports_reopen: bool = False

    @abstractmethod
    def eligible(self, conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        """Split a scope: return uuid -> reason for every agreement the contract does NOT take.

        `None` asks for the contract's whole backlog. An agreement that is
        absent from the returned dict is taken.
        """

    @abstractmethod
    def backlog(self, conn: Connection, schema: str) -> list[str]:
        """Every agreement that waits for this judgment."""

    @abstractmethod
    def prepare(
        self, runtime: Runtime, conn: Connection, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        """Write `in/` and `BRIEF.md`; return the manifest body (must hold `items`: uuid -> facts)."""

    @abstractmethod
    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        """Check one parsed output file. Return (judgment for apply, notes); raise ValueError with the problems."""

    @abstractmethod
    def apply_one(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        log: ReviewLog,
    ) -> str:
        """Write one accepted judgment inside the open transaction; return a short outcome.

        Raise `SkipApply` when the database no longer matches what was reviewed.
        """

    def eligible_reopen(self, conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> dict[str, str]:
        """`eligible` for `prepare --reopen`: also take agreements an earlier review closed."""
        _ = (conn, schema, agreement_uuids)
        raise ValueError(f"the {self.name} contract has no --reopen")

    def validate_inputs(self, agreement_uuid: str, judgment: Any, rdir: ReviewDir, manifest: dict[str, Any]) -> list[str]:
        """Check one judgment that `validate_one` accepted against the folder's `in/` files. Reads no database.

        Return the problems; any problem rejects the output file. Most contracts need no such check.
        """
        _ = (agreement_uuid, judgment, rdir, manifest)
        return []

    def input_notes(self, agreement_uuid: str, judgment: Any) -> list[str]:
        """Notes for the validate result that `validate_inputs` found. Most contracts have none."""
        _ = (agreement_uuid, judgment)
        return []

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        """Dry-run check of one accepted judgment against the database. Writes nothing.

        Return what `apply_one` would do; raise `SkipApply` when it would refuse.
        """
        _ = (runtime, conn, agreement_uuid, judgment, manifest)
        return "would apply"

    def check_in_run(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        run_order: Sequence[str],
    ) -> str:
        """`check_one` for one agreement of a dry run that would apply `run_order`, in that order.

        A contract whose apply depends on an earlier agreement of the same run
        overrides this; the others need only `check_one`.
        """
        _ = run_order
        return self.check_one(runtime, conn, agreement_uuid, judgment, manifest)

    def apply_order(self, agreement_uuids: list[str], accepted: dict[str, Any]) -> list[str]:
        """The order `apply` takes the accepted judgments in. Sorted unless a contract needs another."""
        _ = accepted
        return agreement_uuids

    def billed_label(self, runtime: Runtime) -> str:
        """The provider label `judge` records, for example `billed:gpt-5.4-mini`. Builds no client."""
        _ = runtime
        raise NotImplementedError(
            f"The {self.name} contract has no billed provider: the pipeline never had a billed step for it."
        )

    def judge_billed(self, runtime: Runtime, rdir: ReviewDir, manifest: dict[str, Any], emit: Printer) -> str:
        """Write `out/` with a billed provider; return the provider label (the value of `billed_label`)."""
        _ = (runtime, rdir, manifest, emit)
        raise NotImplementedError(
            f"The {self.name} contract has no billed provider: the pipeline never had a billed step for it."
        )


def validate(contract: Contract, rdir: ReviewDir, manifest: dict[str, Any]) -> Validation:
    """Check every output file of the review folder. Reads no database."""
    result = Validation()
    for agreement_uuid in sorted(manifest["items"]):
        try:
            output = rdir.read_output(agreement_uuid)
            judgment, notes = contract.validate_one(agreement_uuid, output, manifest)
            if found := contract.validate_inputs(agreement_uuid, judgment, rdir, manifest):
                raise problems(found)
            notes = [*notes, *contract.input_notes(agreement_uuid, judgment)]
        except OutputMissing:
            result.missing.append(agreement_uuid)
        except (ValueError, TypeError, KeyError) as exc:
            result.rejected[agreement_uuid] = [line for line in str(exc).split("\n") if line] or [repr(exc)]
        else:
            result.accepted[agreement_uuid] = judgment
            if notes:
                result.notes[agreement_uuid] = notes
    return result


def problems(lines: list[str]) -> ValueError:
    """A validation error that carries several problems, one per line."""
    return ValueError("\n".join(lines))


def run_prepare(
    contract: Contract,
    runtime: Runtime,
    agreement_uuids: Sequence[str] | None,
    rdir: ReviewDir,
    *,
    dry_run: bool,
    reopen: bool = False,
    emit: Printer = print,
) -> dict[str, Any]:
    """Select the agreements and, unless it is a dry run, write the review folder.

    `reopen` (only with an explicit uuid list) also takes agreements that an earlier
    review of the contract closed; the manifest records it, so validate and apply accept them.
    """
    if reopen and (agreement_uuids is None or not contract.supports_reopen):
        raise ValueError(
            f"review {contract.name} prepare --reopen needs a uuid list and a contract that supports it"
        )
    schema = runtime.db.database
    with runtime.db.get_engine().connect() as conn:
        _ = conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
        scope = (
            contract.backlog(conn, schema)
            if agreement_uuids is None
            else sorted({u.lower() for u in agreement_uuids})
        )
        if not scope:
            skipped: dict[str, str] = {}
        elif reopen:
            skipped = contract.eligible_reopen(conn, schema, scope)
        else:
            skipped = contract.eligible(conn, schema, scope)
        taken = [u for u in scope if u not in skipped]
        result: dict[str, Any] = {
            "contract": contract.name,
            "command": "prepare",
            "dry_run": dry_run,
            "reopen": reopen,
            "dir": str(rdir.root),
            "counts": {"requested": len(scope), "prepared": 0 if dry_run else len(taken), "skipped": len(skipped)},
            "would_prepare": taken if dry_run else [],
            "skipped": skipped,
        }
        if dry_run:
            emit(f"PROGRESS review_{contract.name}_prepare 0/{len(taken)} dry_run=1 skipped={len(skipped)}")
            return result
        if not taken:
            # Nothing to review: write no folder, so a later run can use the same path.
            emit(f"PROGRESS review_{contract.name}_prepare 0/0 skipped={len(skipped)}")
            return result
        if rdir.manifest_path.exists():
            raise ValueError(f"{rdir.manifest_path} exists: use a new folder for each review run.")
        rdir.in_dir.mkdir(parents=True, exist_ok=True)
        rdir.out_dir.mkdir(parents=True, exist_ok=True)
        body = contract.prepare(runtime, conn, taken, rdir, emit)
    manifest: dict[str, Any] = {
        "contract": contract.name,
        "manifest_version": MANIFEST_VERSION,
        "schema": schema,
        "created_at": now_utc(),
        **({"reopen": True} if reopen else {}),
        **body,
    }
    write_json(rdir.manifest_path, manifest)
    result["prepared"] = sorted(manifest["items"])
    result["counts"]["prepared"] = len(manifest["items"])
    result["brief"] = str(rdir.brief_path)
    return result


def run_validate(contract: Contract, rdir: ReviewDir, *, emit: Printer = print) -> tuple[dict[str, Any], bool]:
    manifest = rdir.read_manifest(contract.name)
    validation = validate(contract, rdir, manifest)
    total = len(manifest["items"])
    emit(
        f"PROGRESS review_{contract.name}_validate {total}/{total} "
        + f"accepted={len(validation.accepted)} rejected={len(validation.rejected)} missing={len(validation.missing)}"
    )
    result = {"contract": contract.name, "command": "validate", "dir": str(rdir.root), **validation.to_json()}
    return result, validation.ok


def run_judge(contract: Contract, runtime: Runtime, rdir: ReviewDir, *, emit: Printer = print) -> dict[str, Any]:
    """Fill `out/` with the billed provider. Refused while billed providers are off."""
    from etl.utils import billed

    billed.require_billed_providers("model", f"review {contract.name} judge")
    manifest = rdir.read_manifest(contract.name)
    provider = contract.billed_label(runtime)
    before = rdir.output_uuids()
    try:
        _ = contract.judge_billed(runtime, rdir, manifest, emit)
    finally:
        # Recorded per file, also when the provider fails half-way: a file an agent wrote
        # earlier stays `agent`, and a file the billed provider wrote is never taken for one.
        written = sorted(rdir.output_uuids() - before)
        rdir.record_provider(written, provider)
    return {
        "contract": contract.name,
        "command": "judge",
        "dir": str(rdir.root),
        "provider": provider,
        "written": written,
        "kept": sorted(before & set(manifest["items"])),
    }


def run_apply(
    contract: Contract,
    runtime: Runtime,
    rdir: ReviewDir,
    *,
    dry_run: bool,
    run_tag: str,
    only: Sequence[str] | None = None,
    wait_lock_seconds: int = 0,
    emit: Printer = print,
) -> tuple[dict[str, Any], bool]:
    """Apply the accepted judgments, one agreement per transaction.

    Rejected and missing outputs are never applied; they are listed in the
    result. A dry run checks each accepted judgment against the database and
    writes nothing.
    """
    manifest = rdir.read_manifest(contract.name)
    validation = validate(contract, rdir, manifest)
    providers = rdir.providers()
    schema = runtime.db.database
    engine = runtime.db.get_engine()
    only_set = None if only is None else {u.lower() for u in only}
    wanted = contract.apply_order(
        sorted(u for u in validation.accepted if only_set is None or u in only_set), validation.accepted
    )
    applied: dict[str, str] = {}
    skipped: dict[str, str] = {}
    for agreement_uuid in sorted(only_set or ()):
        if agreement_uuid not in manifest["items"]:
            skipped[agreement_uuid] = "not in this review folder"
        elif agreement_uuid not in validation.accepted:
            skipped[agreement_uuid] = "its output file is missing or rejected: run validate"
    failed: dict[str, str] = {}
    total = len(wanted)
    name = f"review_{contract.name}_apply"

    if dry_run:
        with engine.connect() as conn:
            _ = conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
            for agreement_uuid in wanted:
                try:
                    applied[agreement_uuid] = contract.check_in_run(
                        runtime, conn, agreement_uuid, validation.accepted[agreement_uuid], manifest, wanted
                    )
                except SkipApply as exc:
                    skipped[agreement_uuid] = str(exc)
        emit(f"PROGRESS {name} 0/{total} dry_run=1 would_apply={len(applied)} skipped={len(skipped)}")
    elif wanted:
        with engine.connect() as conn:
            assert_tables_exist(conn, schema=schema, table_names=(REVIEW_LOG_TABLE,))
        applied_file = rdir.root / "applied_uuids.txt"
        earlier = set(applied_file.read_text().split()) if applied_file.is_file() else set()
        try:
            with writer_lock(runtime.db, holder=f"review {contract.name} apply", wait_seconds=wait_lock_seconds) as lock:
                emit(f"PROGRESS {name} 0/{total}")
                for index, agreement_uuid in enumerate(wanted, start=1):
                    lock.ensure_held()

                    def write(agreement_uuid: str = agreement_uuid) -> str:
                        with engine.begin() as conn:
                            log = ReviewLog(
                                conn, schema, contract=contract.name,
                                provider=providers.get(agreement_uuid, PROVIDER_AGENT),
                                run_tag=run_tag, source_dir=str(rdir.root),
                            )
                            return contract.apply_one(
                                runtime, conn, agreement_uuid, validation.accepted[agreement_uuid], manifest, log
                            )

                    try:
                        applied[agreement_uuid] = run_with_lock_retry(
                            write, log=runtime.context.log, what=f"review {contract.name} apply"
                        )
                    except SkipApply as exc:
                        skipped[agreement_uuid] = str(exc)
                    except Exception as exc:  # noqa: BLE001 - one agreement must not hide the rest
                        runtime.context.log.exception("review %s apply: %s failed", contract.name, agreement_uuid)
                        failed[agreement_uuid] = f"{type(exc).__name__}: {exc}"[:500]
                    if index % 25 == 0 or index == total:
                        emit(f"PROGRESS {name} {index}/{total} applied={len(applied)} failed={len(failed)}")
        finally:
            # Also after a lost lock or an interrupt, and across runs of one folder: the
            # file is the uuid list for the next steps, so it must hold everything applied.
            if applied or earlier:
                _ = applied_file.write_text("".join(f"{u}\n" for u in sorted(earlier | set(applied))))
    else:
        emit(f"PROGRESS {name} 0/0")

    result: dict[str, Any] = {
        "contract": contract.name,
        "command": "apply",
        "dry_run": dry_run,
        "dir": str(rdir.root),
        "providers": dict(Counter(providers.get(u, PROVIDER_AGENT) for u in applied)),
        "run_tag": run_tag,
        "counts": {
            "in_folder": len(manifest["items"]),
            "would_apply" if dry_run else "applied": len(applied),
            "skipped": len(skipped),
            "failed": len(failed),
            "rejected": len(validation.rejected),
            "missing": len(validation.missing),
        },
        "would_apply" if dry_run else "applied": applied,
        "skipped": skipped,
        "failed": failed,
        "rejected": validation.rejected,
        "missing": validation.missing,
        "next_steps": list(contract.next_steps),
    }
    if not dry_run and applied:
        result["applied_uuids_file"] = str(rdir.root / "applied_uuids.txt")
    return result, not failed
