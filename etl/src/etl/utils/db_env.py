"""Database settings from the environment and env files, plus SQL-name validators.

Every ETL tool and command that reads MARIADB_* from the environment builds its
connection here, so one place decides which settings are required.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from sqlalchemy.engine import Engine

from etl.utils.schema_guards import SCHEMA_RE as SCHEMA_RE
from etl.utils.schema_guards import validate_schema_name as validate_schema_name

if TYPE_CHECKING:
    from etl.defs.resources import DBResource

ETL_ENV_PATH: Final[Path] = Path(__file__).resolve().parents[3] / ".env"
DB_SETTINGS: Final[tuple[str, ...]] = (
    "MARIADB_USER",
    "MARIADB_PASSWORD",
    "MARIADB_HOST",
    "MARIADB_PORT",
    "MARIADB_DATABASE",
)


@dataclass(frozen=True)
class RuntimeDb:
    engine: Engine
    database: str

    def get_engine(self) -> Engine:
        return self.engine


def load_env_file(path: Path, *, required: bool = False) -> bool:
    """Load KEY=VALUE lines into the environment. A key that is already set keeps its value.

    Returns False when the file does not exist, or raises FileNotFoundError if required.
    """
    if not path.exists():
        if required:
            raise FileNotFoundError(f"env file not found: {path}")
        return False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        os.environ[key] = value.strip().strip('"').strip("'")
    return True


def db_resource_from_env(*, missing_hint: str = "") -> DBResource:
    """A DBResource from the five MARIADB_* settings, which must all be set and non-empty."""
    # Imported here so that importing this module does not load Dagster and the model code.
    from etl.defs.resources import DBResource

    missing = [name for name in DB_SETTINGS if not os.environ.get(name)]
    if missing:
        raise RuntimeError("Missing database settings: " + ", ".join(missing) + "." + missing_hint)
    return DBResource(
        user=os.environ["MARIADB_USER"],
        password=os.environ["MARIADB_PASSWORD"],
        host=os.environ["MARIADB_HOST"],
        port=os.environ["MARIADB_PORT"],
        database=os.environ["MARIADB_DATABASE"],
    )


def build_engine_from_env() -> RuntimeDb:
    """Load etl/.env, then build the engine from MARIADB_*."""
    _ = load_env_file(ETL_ENV_PATH)
    db = db_resource_from_env()
    return RuntimeDb(engine=db.get_engine(), database=db.database)
