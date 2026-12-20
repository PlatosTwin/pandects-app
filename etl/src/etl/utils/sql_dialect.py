"""SQL text that differs between MariaDB (production) and SQLite (unit tests)."""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

from typing import Any


def is_sqlite(bind: Any) -> bool:
    return str(getattr(getattr(bind, "dialect", None), "name", "") or "").lower() == "sqlite"


def qualified_table(schema: str, table_name: str, bind: Any | None = None) -> str:
    """`schema.table_name`, or the bare name when there is no schema or the bind is SQLite."""
    if not schema or (bind is not None and is_sqlite(bind)):
        return table_name
    return f"{schema}.{table_name}"
