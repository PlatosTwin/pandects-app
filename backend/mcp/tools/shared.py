from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import NoReturn, cast
from urllib.parse import quote, urlencode

from werkzeug.exceptions import BadRequest

from backend.auth.email_runtime import configured_frontend_base_url
from backend.core.pagination import AUTHENTICATED_MAX_PAGE_SIZE, XML_MAX_PAGE_SIZE, clamp_page_size
from backend.mcp.tools.constants import _STRUCTURED_FILTER_ARRAY_FIELDS
from backend.services.filtering import is_filing_year_query
from backend.services.taxonomy_service import (
    TAXONOMY_COVERAGE_NOTE,
    TAXONOMY_PROXY_NOTE,
)


class AgentVisibleBadRequest(BadRequest):
    """A 400 whose description is written for the calling agent and is safe to return.

    A BadRequest raised deeper in the stack can carry internal detail, so the MCP error
    contract deliberately keeps those opaque. Handlers raise this type instead to opt a
    specific, self-correcting message ("Invalid section_uuid: <x>") into the JSON-RPC
    error, which is the difference between an agent fixing its call and blindly retrying.
    ``data``, when set, goes into the JSON-RPC error's ``data`` field.
    """

    def __init__(self, description: str, *, data: dict[str, object] | None = None) -> None:
        super().__init__(description=description)
        self.data = data


def _abort_invalid_argument(description: str, *, data: dict[str, object] | None = None) -> NoReturn:
    """Reject a tool call with a reason the calling agent is allowed to see."""
    raise AgentVisibleBadRequest(description, data=data)


def _normalized_page(page: int) -> int:
    return page if page >= 1 else 1


def _normalized_page_size(page_size: int, *, include_xml: bool = False) -> int:
    return clamp_page_size(
        page_size, max_page_size=XML_MAX_PAGE_SIZE if include_xml else AUTHENTICATED_MAX_PAGE_SIZE
    )


def _project_result_fields(
    row: dict[str, object], *, requested_fields: list[str]
) -> dict[str, object]:
    """Trim a result row to only the requested keys, always keeping agreement_uuid.

    Empty ``requested_fields`` means no projection was requested: the row passes
    through unchanged, preserving the pre-projection full-row default.
    """
    if not requested_fields:
        return row
    keep = set(requested_fields) | {"agreement_uuid"}
    return {key: value for key, value in row.items() if key in keep}


def _pandects_url(agreement_uuid: object, section_uuid: object = None) -> str | None:
    """Link to the web reader, opened at ``section_uuid`` when one is given.

    Builds the same URL as ``buildAgreementHref`` in
    frontend/client/lib/agreement-links.ts. Null when the row has no agreement id or
    the site's base URL is not configured, so a missing link never fails a tool call.
    """
    base = configured_frontend_base_url()
    if base is None or not isinstance(agreement_uuid, str) or not agreement_uuid:
        return None
    link = f"{base}/agreements/{quote(agreement_uuid, safe='')}"
    if isinstance(section_uuid, str) and section_uuid:
        link += "?" + urlencode({"focusSectionUuid": section_uuid})
    return link


def _attach_pandects_urls(items: list[dict[str, object]]) -> None:
    """Set ``pandects_url`` on each item, from its agreement_uuid and any section_uuid."""
    for item in items:
        item["pandects_url"] = _pandects_url(item.get("agreement_uuid"), item.get("section_uuid"))


def empty_range_notes(parsed_args: dict[str, object]) -> list[str]:
    """Say so when a range ends before it starts. filed_before is exclusive, and the dates are ISO dates."""
    year_min, year_max = parsed_args.get("year_min"), parsed_args.get("year_max")
    after, before = parsed_args.get("filed_after"), parsed_args.get("filed_before")
    notes: list[str] = []
    if isinstance(year_min, int) and isinstance(year_max, int) and year_min > year_max:
        notes.append(f"No year matches: year_min {year_min} is later than year_max {year_max}.")
    if isinstance(after, str) and isinstance(before, str) and after >= before:
        notes.append(f"No date matches: filed_after {after} is not earlier than filed_before {before}, which is exclusive.")
    return notes


def _json_compatible_value(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _json_compatible_structure(value: object) -> object:
    """Recursively coerce a tool result into JSON-native types.

    Handlers occasionally surface raw SQLAlchemy values (``date``/``Decimal``)
    that are JSON-serializable only at the HTTP encoding layer. Output-schema
    validation runs on the in-memory object, so normalize the whole structure
    here to keep validation and serialization in agreement regardless of which
    handler produced the payload.
    """
    if isinstance(value, dict):
        return {str(key): _json_compatible_structure(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible_structure(item) for item in value]
    return _json_compatible_value(value)


def _count_metadata_payload(
    *,
    mode: str,
    method: str,
    planning_reliability: str,
    exact_count_requested: bool,
) -> dict[str, object]:
    return {
        "mode": mode,
        "method": method,
        "planning_reliability": planning_reliability,
        "exact_count_requested": exact_count_requested,
    }


def _interpretation_payload(
    *,
    applied_filters: list[dict[str, str]],
    taxonomy_filters: list[dict[str, str]] | None = None,
    unrecognized_standard_ids: list[str] | None = None,
    heuristics_used: list[str] | None = None,
    notes: list[str] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "applied_filters": applied_filters,
        "taxonomy_filters": taxonomy_filters or [],
        "heuristics_used": heuristics_used or [],
        "notes": notes or [],
    }
    if unrecognized_standard_ids:
        payload["unrecognized_standard_ids"] = unrecognized_standard_ids
    return payload


# Ids of the taxonomy that release 2026.2 replaced: 16 hex digits for clause families,
# numbers after "tax." for tax clauses. Saved links and agent prompts still hold them.
_REPLACED_TAXONOMY_ID_RE = re.compile(r"^([0-9a-f]{16}|tax(\.\d+)+)$")


def replaced_taxonomy_id_note(unrecognized: list[str]) -> str:
    """A sentence to append when an unrecognized id has the replaced taxonomy's form."""
    if not any(_REPLACED_TAXONOMY_ID_RE.match(standard_id) for standard_id in unrecognized):
        return ""
    return (
        " Ids that are 16 hex characters or tax.<numbers> belong to an earlier taxonomy "
        "and no longer match anything."
    )


def unrecognized_standard_ids_note(unrecognized: list[str]) -> str:
    return (
        f"The filter still includes unrecognized standard_id values ({', '.join(unrecognized)}). "
        + "Use get_clause_taxonomy or suggest_clause_families to obtain valid taxonomy IDs."
        + replaced_taxonomy_id_note(unrecognized)
    )


def _agreement_filter_interpretation(
    parsed_args: Mapping[str, object],
    *,
    query: str,
    query_note: str | None = None,
    taxonomy_filters: list[dict[str, str]] | None = None,
    unrecognized_standard_ids: list[str] | None = None,
) -> dict[str, object]:
    applied_filters: list[dict[str, str]] = []
    for field_name in _STRUCTURED_FILTER_ARRAY_FIELDS:
        values = cast(list[object], parsed_args[field_name])
        if values:
            applied_filters.append(
                {
                    "field": field_name,
                    "representation": "first_class_agreement_field",
                    "match_kind": "exact_metadata_filter",
                }
            )
    for field_name in ("agreement_uuid", "section_uuid"):
        value = parsed_args.get(field_name)
        if isinstance(value, str) and value.strip():
            applied_filters.append(
                {
                    "field": field_name,
                    "representation": "first_class_agreement_field" if field_name == "agreement_uuid" else "first_class_section_field",
                    "match_kind": "exact_metadata_filter",
                }
            )
    for range_field in ("year_min", "year_max", "filed_after", "filed_before"):
        if parsed_args.get(range_field) is not None:
            applied_filters.append(
                {
                    "field": range_field,
                    "representation": "first_class_agreement_field",
                    "match_kind": "range_metadata_filter",
                }
            )
    heuristics_used: list[str] = []
    notes: list[str] = []
    if query:
        if is_filing_year_query(query):
            applied_filters.append(
                {
                    "field": "query",
                    "representation": "first_class_agreement_field",
                    "match_kind": "year_prefix_query",
                }
            )
            notes.append("The free-text query was interpreted as a 4-digit agreement year.")
        else:
            heuristics_used.append("prefix_name_match")
        if query_note is not None:
            notes.append(query_note)
    if taxonomy_filters:
        notes.append(TAXONOMY_PROXY_NOTE)
        notes.append(
            f"{TAXONOMY_COVERAGE_NOTE} To say how often a clause appears, divide total_count by "
            "labeled_agreement_count, the labeled agreements that match the other filters."
        )
    if unrecognized_standard_ids:
        notes.append(unrecognized_standard_ids_note(unrecognized_standard_ids))
    return _interpretation_payload(
        applied_filters=applied_filters,
        taxonomy_filters=taxonomy_filters,
        unrecognized_standard_ids=unrecognized_standard_ids,
        heuristics_used=heuristics_used,
        notes=notes,
    )
