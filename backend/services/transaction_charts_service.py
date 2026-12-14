"""Serve stored transaction structure charts.

Charts are written offline, one validated JSON file per agreement (see
``backend/transaction_charts/RUNBOOK.md``). The API never calls a model. It
reads a stored chart through a ``ChartStore``, validates it again, and serves it
only when it has no errors.

Two stores exist:

- ``DirectoryChartStore`` reads ``<dir>/<agreement_uuid>.json``. It is the store
  for local work and for tests.
- ``TableChartStore`` reads the ``transaction_charts`` table of the main
  database (``backend/transaction_charts/transaction_charts.sql``). A missing
  table means "no charts"; it never fails a request.

``TRANSACTION_CHARTS_SOURCE`` picks the store: ``dir`` (with
``TRANSACTION_CHARTS_DIR``), ``table``, or unset for none.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.services.transaction_chart_schema import validate_chart

logger = logging.getLogger(__name__)

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


class ChartStore(Protocol):
    """Where stored charts come from. Returns the raw, unvalidated chart."""

    def load(self, agreement_uuid: str) -> object | None: ...


class NullChartStore:
    def load(self, agreement_uuid: str) -> object | None:
        return None


@dataclass(frozen=True)
class DirectoryChartStore:
    directory: Path

    def load(self, agreement_uuid: str) -> object | None:
        path = self.directory / f"{agreement_uuid}.json"
        try:
            with path.open(encoding="utf-8") as handle:
                return cast(object, json.load(handle))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as exc:
            # ValueError covers both bad JSON and bytes that are not UTF-8.
            logger.warning("Transaction chart file %s is unreadable: %s", path, exc)
            return None


@dataclass(frozen=True)
class TableChartStore:
    db: Any
    table: str = "transaction_charts"

    def load(self, agreement_uuid: str) -> object | None:
        try:
            row = self.db.session.execute(
                text(f"SELECT chart_json FROM {self.table} WHERE agreement_uuid = :uuid"),
                {"uuid": agreement_uuid},
            ).first()
        except SQLAlchemyError as exc:
            # The serving database may not have the table yet.
            self.db.session.rollback()
            logger.warning("Transaction chart table read failed: %s", exc)
            return None
        if row is None or not isinstance(row[0], str):
            return None
        try:
            return cast(object, json.loads(row[0]))
        except json.JSONDecodeError as exc:
            logger.warning("Transaction chart row %s is not JSON: %s", agreement_uuid, exc)
            return None


def transaction_charts_enabled() -> bool:
    return os.environ.get("TRANSACTION_CHARTS_ENABLED", "").strip() == "1"


def chart_store_from_env(*, db: Any) -> ChartStore:
    source = os.environ.get("TRANSACTION_CHARTS_SOURCE", "").strip().lower()
    if source == "dir":
        directory = os.environ.get("TRANSACTION_CHARTS_DIR", "").strip()
        if directory:
            return DirectoryChartStore(Path(directory))
        logger.warning("TRANSACTION_CHARTS_SOURCE=dir needs TRANSACTION_CHARTS_DIR.")
    elif source == "table":
        return TableChartStore(db=db)
    return NullChartStore()


def is_agreement_uuid(value: str) -> bool:
    return bool(_UUID_RE.match(value))


def get_chart_response(store: ChartStore, *, agreement_uuid: str) -> dict[str, object]:
    """The API payload for one agreement: a valid chart, or ``not_available``."""
    raw = store.load(agreement_uuid)
    if raw is not None:
        result = validate_chart(raw, agreement_uuid=agreement_uuid)
        if result.ok:
            return {"agreement_uuid": agreement_uuid, "status": "ok", "chart": result.chart}
        logger.warning(
            "Stored transaction chart for %s fails validation: %s",
            agreement_uuid,
            "; ".join(result.errors[:5]),
        )
    return {"agreement_uuid": agreement_uuid, "status": "not_available", "chart": None}


__all__ = [
    "ChartStore",
    "DirectoryChartStore",
    "NullChartStore",
    "TableChartStore",
    "chart_store_from_env",
    "get_chart_response",
    "is_agreement_uuid",
    "transaction_charts_enabled",
]
