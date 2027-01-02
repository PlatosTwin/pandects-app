"""Helpers that more than one tool family uses."""

from __future__ import annotations

import json
import math
import time
from threading import Lock
from typing import (
    Any,
    cast,
)

from sqlalchemy import func

from backend.auth.mcp_runtime import McpPrincipal
from backend.services.filtering import (
    AGREEMENT_LIST_FILTER_FIELDS,
    AGREEMENT_PRICE_FILTER_FIELDS,
    INDUSTRY_FILTER_FIELDS,
)
from backend.mcp.tools.constants import _FILTER_OPTION_PARAMETERS
from backend.mcp.tools.shared import (
    _abort_invalid_argument,
    empty_range_notes,
    unrecognized_standard_ids_note,
)
from backend.core.deps import AgreementsDeps
from backend.services.agreements.filter_options import (
    COUNSEL_FILTER_FIELDS,
    MAX_CHECKED_FILTER_VALUES,
    unknown_filter_values,
)
from backend.services.reference_labels import (
    naics_label_by_code,
    split_sector_codes,
)
from backend.services.taxonomy_service import TAXONOMY_COVERAGE_NOTE
from backend.services.tax_clauses_service import (
    TaxClausesServiceDeps,
    tax_record_is_served,
)
from backend.core.ids import (
    SECTION_ID_RE,
    UUID_RE,
)


def _partition_known_ids(db: Any, models: tuple[Any, ...], ids: list[str]) -> tuple[list[str], list[str]]:
    """Split ids into (recognized, unrecognized) lists, in input order without repeats.

    An id is recognized only if it is a ``standard_id`` in one of the taxonomy
    ``models``. Taxonomy expansion echoes the raw input back, so membership is
    checked against the taxonomy tables to detect ids that match nothing.
    """
    unique_ids = {value for value in ids if value}
    if not unique_ids:
        return [], []
    known: set[str] = set()
    for model in models:
        rows = cast(
            list[tuple[object]],
            db.session.query(model.standard_id).filter(model.standard_id.in_(unique_ids)).all(),
        )
        known.update(value for (value,) in rows if isinstance(value, str))
    recognized: list[str] = []
    unrecognized: list[str] = []
    seen: set[str] = set()
    for sid in ids:
        if not sid or sid in seen:
            continue
        seen.add(sid)
        (recognized if sid in known else unrecognized).append(sid)
    return recognized, unrecognized


def _partition_known_standard_ids(
    agreements_deps: AgreementsDeps, standard_ids: list[str]
) -> tuple[list[str], list[str]]:
    """``_partition_known_ids`` over the L1/L2/L3 clause taxonomy."""
    return _partition_known_ids(
        agreements_deps.db,
        (agreements_deps.TaxonomyL1, agreements_deps.TaxonomyL2, agreements_deps.TaxonomyL3),
        standard_ids,
    )


def _partition_known_tax_standard_ids(
    deps: AgreementsDeps | TaxClausesServiceDeps, tax_standard_ids: list[str]
) -> tuple[list[str], list[str]]:
    """``_partition_known_ids`` over the L1/L2/L3 tax-clause taxonomy.

    The two taxonomies use different id prefixes (clause-family ``ma.*`` vs
    ``tax.*``), so an id from the wrong namespace matches nothing. This check
    reports such an id instead of dropping the filter without a word.
    """
    return _partition_known_ids(
        deps.db,
        (deps.TaxClauseTaxonomyL1, deps.TaxClauseTaxonomyL2, deps.TaxClauseTaxonomyL3),
        tax_standard_ids,
    )


def _standard_id_interpretation(deps: AgreementsDeps, standard_ids: list[str]) -> dict[str, object]:
    """The unrecognized ids and the limits of the labels, so an empty page is not read as an absence."""
    _, unrecognized = _partition_known_standard_ids(deps, standard_ids)
    if not unrecognized:
        return {"notes": [TAXONOMY_COVERAGE_NOTE]}
    return {
        "notes": [unrecognized_standard_ids_note(unrecognized), TAXONOMY_COVERAGE_NOTE],
        "unrecognized_standard_ids": unrecognized,
    }


def _split_sector_notes(field: str, codes: list[str]) -> list[str]:
    """Say that a code such as 33 is only a part of Manufacturing (31, 32, and 33)."""
    notes: dict[str, str] = {}
    for code in codes:
        sector_codes = split_sector_codes(code)
        missing = [other for other in sector_codes if other not in codes]
        if missing:
            notes[sector_codes[0]] = (
                f"{field} {code} is one part of the NAICS sector {naics_label_by_code()[code]}, which has the "
                f"codes {', '.join(sector_codes)}. Add {', '.join(missing)} for the whole sector."
            )
    return list(notes.values())


def _unknown_id_notes(deps: AgreementsDeps, parsed_args: dict[str, object]) -> list[str]:
    """Name an agreement or a section ID that no search can return."""
    notes: list[str] = []
    for field, record, source in (
        ("agreement_uuid", "agreement", "search_agreements or list_agreements"),
        ("section_uuid", "section", "search_sections or list_agreement_sections"),
    ):
        value = cast("str | None", parsed_args.get(field))
        if value and not tax_record_is_served(deps, **{field: value}):
            notes.append(
                f"Unknown {field}, so it matches nothing: {json.dumps(value, ensure_ascii=False)}. "
                f"No searchable {record} has this ID. Find it with {source}."
            )
    return notes


_NO_RECORDED_VALUE_NOTE = (
    "Agreements with no recorded value for a price or counsel filter do not match it, "
    "so do not divide a count with that filter by one without it."
)


def _filter_value_notes(deps: AgreementsDeps, parsed_args: dict[str, object]) -> list[str]:
    """Name each filter value that finds less than the caller may expect.

    That is a value or an ID that no record has, with the tool that lists valid ones,
    one code of an industry sector that has several, or a price or counsel filter,
    which cannot match an agreement without that value.
    """
    values_by_field = {
        field: list(dict.fromkeys(cast(list[str], parsed_args.get(field) or [])))
        for field in (*AGREEMENT_LIST_FILTER_FIELDS, *COUNSEL_FILTER_FIELDS)
    }
    unknown = unknown_filter_values(deps, values_by_field)

    notes = empty_range_notes(parsed_args)
    for field, missing in unknown.items():
        names = ", ".join(json.dumps(value, ensure_ascii=False) for value in missing)
        if field in COUNSEL_FILTER_FIELDS:
            source = "Find the exact firm name with get_counsel_catalog(query=...)."
        elif field in ("target", "acquirer"):
            source = "The filter needs the full name. Find it with search_agreements(query=...), which matches the start of any word in a name."
        else:
            option_field = next(key for key, parameter in _FILTER_OPTION_PARAMETERS.items() if parameter == field)
            source = f'See the valid values with list_filter_options(fields=["{option_field}"]).'
        notes.append(f"Unknown {field} value, so it matches nothing: {names}. {source}")
    notes.extend(
        f"Only the first {MAX_CHECKED_FILTER_VALUES} {field} values were checked."
        for field, values in values_by_field.items()
        if len(values) > MAX_CHECKED_FILTER_VALUES
    )
    notes.extend(_unknown_id_notes(deps, parsed_args))
    for field in INDUSTRY_FILTER_FIELDS:
        notes.extend(_split_sector_notes(field, values_by_field[field]))
    if any(parsed_args.get(field) for field in (*AGREEMENT_PRICE_FILTER_FIELDS, *COUNSEL_FILTER_FIELDS)):
        notes.append(_NO_RECORDED_VALUE_NOTE)
    return notes


def _section_count_column(deps: AgreementsDeps) -> Any:
    """The agreement's latest section count, as a labeled column for an agreements query."""
    sections = deps.Sections
    return (
        deps.db.session.query(func.count(sections.section_uuid))
        .filter(
            sections.agreement_uuid == deps.Agreements.agreement_uuid,
            sections.xml_version == deps.XML.version,
        )
        .correlate(deps.Agreements, deps.XML)
        .scalar_subquery()
    ).label("section_count")


_SEARCH_RATE_LIMIT_WINDOW_SECONDS = 60.0
_SEARCH_RATE_LIMIT_PER_MINUTE = 120
_TEXT_QUERY_RATE_LIMIT_PER_MINUTE = 30
_SEARCH_RATE_LIMIT_MAX_KEYS = 10000
_search_rate_limit_lock = Lock()
_search_rate_limit_state: dict[str, dict[str, float | int]] = {}


def _search_rate_limit_now() -> float:
    return time.monotonic()


def _prune_search_rate_limit_state(now: float) -> None:
    if len(_search_rate_limit_state) < _SEARCH_RATE_LIMIT_MAX_KEYS:
        return
    cutoff = now - _SEARCH_RATE_LIMIT_WINDOW_SECONDS
    expired = [key for key, state in _search_rate_limit_state.items() if float(state["ts"]) < cutoff]
    for key in expired:
        del _search_rate_limit_state[key]


def _check_search_rate_limit(principal: McpPrincipal, *, text_query: bool = False) -> None:
    # The counters live in this process's memory, so each gunicorn worker (and each
    # machine) keeps its own count: an account can reach the limit once per worker.
    buckets: list[tuple[str, int, str]] = []
    if text_query:
        buckets.append(("text_query", _TEXT_QUERY_RATE_LIMIT_PER_MINUTE, "search_sections calls with text_query"))
    buckets.append(("search", _SEARCH_RATE_LIMIT_PER_MINUTE, "search_* calls"))
    now = _search_rate_limit_now()
    window = _SEARCH_RATE_LIMIT_WINDOW_SECONDS
    with _search_rate_limit_lock:
        _prune_search_rate_limit_state(now)
        for bucket, per_minute, label in buckets:
            key = f"{bucket}:{principal.user_id}"
            state = _search_rate_limit_state.get(key)
            if state is None or (now - float(state["ts"])) >= window:
                _search_rate_limit_state[key] = {"ts": now, "count": 1}
                continue
            count = int(state["count"]) + 1
            state["count"] = count
            if count <= per_minute:
                continue
            retry_after = max(1, math.ceil(window - (now - float(state["ts"]))))
            _abort_invalid_argument(
                f"Search rate limit reached ({per_minute} {label} per minute per account). "
                f"Retry in {retry_after} seconds.",
                data={
                    "category": "rate_limited",
                    "limit": bucket,
                    "limit_per_minute": per_minute,
                    "window_seconds": int(window),
                    "retry_after_seconds": retry_after,
                    "retryable": True,
                },
            )


def _agreement_key(value: str) -> str:
    return value.lower() if UUID_RE.fullmatch(value) else value


def _batch_agreement_ids(values: list[str]) -> list[str]:
    # Match the database keys before deduplicating in first-request order.
    ids = list(dict.fromkeys(_agreement_key(value.strip()) for value in values if value.strip()))
    if not ids:
        _abort_invalid_argument("No valid agreement_uuids provided.")
    return ids


def _batch_section_ids(values: list[str]) -> list[str]:
    ids: dict[str, None] = {}
    for value in values:
        section_id = value.strip()
        if not section_id:
            continue
        if not SECTION_ID_RE.fullmatch(section_id):
            _abort_invalid_argument(f"Invalid section_uuid: {section_id}")
        ids[section_id.lower()] = None
    if not ids:
        _abort_invalid_argument("No valid section_uuids provided.")
    return list(ids)
