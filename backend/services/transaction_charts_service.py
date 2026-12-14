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


# Signed-out readers see this many steps; sign-in shows the rest.
PREVIEW_STEPS = 1


def _dict_list(value: object) -> list[dict[str, object]]:
    """The dict entries of a chart list; anything else is skipped."""
    if not isinstance(value, list):
        return []
    return [cast("dict[str, object]", entry) for entry in value if isinstance(entry, dict)]


def preview_chart(chart: dict[str, object]) -> tuple[dict[str, object], int]:
    """The part of a valid chart that a signed-out reader gets, and how many
    steps it leaves out.

    The preview keeps the structure type, the features and the first step: the
    entities and ownership as that step begins, and what moves in it. It leaves
    out the summary (it describes the whole deal), the later steps, the
    ownership that any step creates (so the structure after the closing cannot
    be drawn), the entity notes (they can tell what a later step does), the
    notes and the uncertainty. None of that leaves the server for a signed-out
    reader. A step id that the preview leaves out is not sent either."""
    steps = _dict_list(chart.get("steps"))
    shown = steps[:PREVIEW_STEPS]
    hidden = len(steps) - len(shown)
    shown_ids = {step.get("id") for step in shown}

    actions = [e for e in _dict_list(chart.get("actions")) if e.get("step") in shown_ids]
    consideration = [
        e for e in _dict_list(chart.get("consideration")) if e.get("step") in shown_ids
    ]
    # Only the ownership that exists as the first step begins. An edge that a
    # later step ends stays open, so no hidden step id is sent.
    ownership: list[dict[str, object]] = []
    for edge in _dict_list(chart.get("ownership")):
        if edge.get("from_step") is not None:
            continue
        until = edge.get("until_step")
        ownership.append({**edge, "until_step": until if until in shown_ids else None})
    used: set[object] = set()
    for edge in ownership:
        used.update((edge.get("parent"), edge.get("child")))
    for entry in [*actions, *consideration]:
        used.update((entry.get("from"), entry.get("to")))

    def shown_step(value: object) -> object:
        return value if value in shown_ids else None

    entities = [
        {
            **entity,
            "note": None,
            "formed_in": shown_step(entity.get("formed_in")),
            "ceases_in": shown_step(entity.get("ceases_in")),
        }
        for entity in _dict_list(chart.get("entities"))
        if entity.get("id") in used
    ]
    preview = {
        **chart,
        "summary": "",
        "entities": entities,
        "steps": shown,
        "ownership": ownership,
        "actions": actions,
        "consideration": consideration,
        "notes": [],
        "uncertainty": [],
    }
    return preview, hidden


__all__ = [
    "PREVIEW_STEPS",
    "preview_chart",
    "ChartStore",
    "DirectoryChartStore",
    "NullChartStore",
    "TableChartStore",
    "chart_store_from_env",
    "get_chart_response",
    "is_agreement_uuid",
    "transaction_charts_enabled",
]
