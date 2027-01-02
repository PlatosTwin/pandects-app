from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from difflib import SequenceMatcher
from decimal import Decimal
from typing import Any, NoReturn, cast
from urllib.parse import quote, urlencode

from sqlalchemy import and_, func, or_, text
from werkzeug.exceptions import BadRequest

from backend.auth.email_runtime import configured_frontend_base_url
from backend.core.caching import current_dump_version_token, ttl_cached
from backend.core.pagination import AUTHENTICATED_MAX_PAGE_SIZE, XML_MAX_PAGE_SIZE, clamp_page_size
from backend.mcp.tools.constants import _STRUCTURED_FILTER_ARRAY_FIELDS
from backend.mcp.tools.taxonomy_aliases import NARROWER_ALIASES, TAXONOMY_ALIASES, UNLABELED_GROUP_IDS
from backend.services.filtering import (
    agreement_is_public_eligible_expr,
    is_filing_year_query,
)
from backend.services.agreements_service import (
    industry_pairings,
    ownership_trends,
    target_industries_by_year,
)
from backend.services.company_names import name_words
from backend.services.reference_data_service import served_counsel_id_list
from backend.services.reference_labels import naics_label_by_code, resolve_naics_label
from backend.services.sections_service import apply_section_visibility
from backend.services.snippets import extract_text_from_xml, focused_snippet
from backend.services.taxonomy_service import (
    TAXONOMY_COVERAGE_NOTE,
    TAXONOMY_PROXY_NOTE,
    build_taxonomy_tree,
    labeled_agreement_uuids,
)
from backend.routes.deps import AgreementsDeps, ReferenceDataDeps
from backend.models.main_db import agreement_latest_xml_join_condition
from backend.core.runtime_utils import STORABLE_TEXT_RE, to_int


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


_LIST_AGREEMENTS_CURSOR_VERSION = 3
# Arguments that change what a page shows, but not which agreements the pages hold.
_CURSOR_FREE_ARGUMENTS = frozenset({"cursor", "page_size", "fields", "include_xml", "include_dump", "sort_by", "sort_dir"})


def cursor_filters_digest(parsed_args: dict[str, object]) -> str:
    """A short digest of the filters, the same for any order of the values in a list."""
    filters = {
        name: sorted({str(item) for item in cast(list[object], value)}) if isinstance(value, list) else str(value)
        for name, value in parsed_args.items()
        if name not in _CURSOR_FREE_ARGUMENTS and value not in (None, "", [])
    }
    return hashlib.sha256(json.dumps(filters, sort_keys=True).encode()).hexdigest()[:16]


def _encode_list_agreements_cursor(
    *, sort_by: str, sort_dir: str, filters: str, last_sort_value: object, last_agreement_uuid: str
) -> str:
    """Encode a composite keyset cursor: (sort settings, filters, last sort value, last uuid).

    Versioned (``v``) and self-describing (embeds sort_by/sort_dir and the digest of the
    filters) so a cursor from a different request, or in an older format, is rejected
    explicitly by the decoder rather than silently misapplied or crashing with a 500.
    """
    payload = json.dumps(
        {
            "v": _LIST_AGREEMENTS_CURSOR_VERSION,
            "sort_by": sort_by,
            "sort_dir": sort_dir,
            "filters": filters,
            "last_sort_value": _json_compatible_value(last_sort_value),
            "last_agreement_uuid": last_agreement_uuid,
        },
        separators=(",", ":"),
    )
    token = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")
    return token.rstrip("=")


def _decode_list_agreements_cursor(
    cursor_raw: str | None, *, sort_by: str, sort_dir: str, filters: str
) -> tuple[object, str] | None:
    """Decode a list_agreements cursor, returning (last_sort_value, last_agreement_uuid).

    Returns None when no cursor was supplied (start from the beginning). Any malformed
    cursor, a cursor in an older format, or one whose embedded sort_by/sort_dir or filters
    disagree with the current request raises an agent-visible 400 rather than a 500 or a
    silently corrupted, non-monotonic page sequence.
    """
    if cursor_raw is None:
        return None
    cursor = cursor_raw.strip()
    if not cursor:
        return None
    padded = cursor + ("=" * (-len(cursor) % 4))
    try:
        decoded_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        decoded_obj = cast(object, json.loads(decoded_bytes.decode("utf-8")))
    except (binascii.Error, ValueError, UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        _abort_invalid_argument(
            "Invalid cursor: could not decode. Restart pagination by omitting cursor."
        )
    if not isinstance(decoded_obj, dict) or decoded_obj.get("v") != _LIST_AGREEMENTS_CURSOR_VERSION:
        _abort_invalid_argument(
            "Invalid or outdated cursor format. Restart pagination by omitting cursor."
        )
    decoded_dict = cast(dict[str, object], decoded_obj)
    cursor_sort_by = decoded_dict.get("sort_by")
    cursor_sort_dir = decoded_dict.get("sort_dir")
    last_agreement_uuid = decoded_dict.get("last_agreement_uuid")
    if (
        not isinstance(cursor_sort_by, str)
        or not isinstance(cursor_sort_dir, str)
        or not isinstance(last_agreement_uuid, str)
        or not last_agreement_uuid
        or STORABLE_TEXT_RE.match(last_agreement_uuid) is None
        or "last_sort_value" not in decoded_dict
    ):
        _abort_invalid_argument("Invalid cursor. Restart pagination by omitting cursor.")
    if cursor_sort_by != sort_by or cursor_sort_dir != sort_dir:
        _abort_invalid_argument(
            f"Cursor was issued for sort_by={cursor_sort_by!r}/sort_dir={cursor_sort_dir!r}, "
            f"but this request specified sort_by={sort_by!r}/sort_dir={sort_dir!r}. "
            "Restart pagination without a cursor when changing sort settings."
        )
    if decoded_dict.get("filters") != filters:
        _abort_invalid_argument(
            "Cursor was issued for other filters, so this page would skip agreements. "
            "Repeat the filters of the first page, or omit cursor to start again."
        )
    last_sort_value = decoded_dict.get("last_sort_value")
    if isinstance(last_sort_value, str) and STORABLE_TEXT_RE.match(last_sort_value) is None:
        _abort_invalid_argument("Invalid cursor. Restart pagination by omitting cursor.")
    return last_sort_value, last_agreement_uuid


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


def _keyset_pagination_filter(
    *,
    sort_column: Any,
    uuid_column: Any,
    sort_dir: str,
    last_sort_value: object,
    last_agreement_uuid: str,
) -> Any:
    """Build a NULLS-LAST keyset WHERE clause: rows strictly after the cursor position.

    NULLS LAST applies regardless of sort_dir (MariaDB has no NULLS LAST keyword), and
    ties -- including the all-null block -- break by agreement_uuid ascending, which
    keeps a full paginated scan gap- and duplicate-free.
    """
    if last_sort_value is None:
        # The cursor was left inside the null block: every remaining row is either a
        # later null (by uuid tiebreak) since non-null rows all sort before nulls.
        return and_(sort_column.is_(None), uuid_column > last_agreement_uuid)
    primary = sort_column < last_sort_value if sort_dir == "desc" else sort_column > last_sort_value
    return or_(
        and_(sort_column.isnot(None), primary),
        and_(sort_column.isnot(None), sort_column == last_sort_value, uuid_column > last_agreement_uuid),
        sort_column.is_(None),
    )


def _keyset_order_by(*, sort_column: Any, uuid_column: Any, sort_dir: str) -> list[Any]:
    """Order matching `_keyset_pagination_filter`: NULLS LAST, then uuid tiebreak."""
    nulls_last = sort_column.is_(None).asc()
    primary = sort_column.desc() if sort_dir == "desc" else sort_column.asc()
    return [nulls_last, primary, uuid_column.asc()]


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


@dataclass(frozen=True)
class _TaxonomyEntry:
    standard_id: str
    label: str
    path: tuple[str, ...]


_WHITESPACE_RE = re.compile(r"\s+")
_TAG_RE = re.compile(r"<[^>]+>")


def _normalized_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    lowered = value.lower().replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _taxonomy_entries(
    *,
    l1_model: object,
    l2_model: object,
    l3_model: object,
    deps: ReferenceDataDeps,
) -> list[_TaxonomyEntry]:
    db = deps.db
    l1_rows = cast(
        list[tuple[object, object]],
        db.session.query(
            cast(Any, l1_model).standard_id,
            cast(Any, l1_model).label,
        ).all(),
    )
    l2_rows = cast(
        list[tuple[object, object, object]],
        db.session.query(
            cast(Any, l2_model).standard_id,
            cast(Any, l2_model).label,
            cast(Any, l2_model).parent_id,
        ).all(),
    )
    l3_rows = cast(
        list[tuple[object, object, object]],
        db.session.query(
            cast(Any, l3_model).standard_id,
            cast(Any, l3_model).label,
            cast(Any, l3_model).parent_id,
        ).all(),
    )

    l1_by_id = {
        standard_id: label
        for standard_id, label in l1_rows
        if isinstance(standard_id, str) and isinstance(label, str)
    }
    l2_by_id = {
        standard_id: (label, parent_id)
        for standard_id, label, parent_id in l2_rows
        if isinstance(standard_id, str) and isinstance(label, str) and isinstance(parent_id, str)
    }

    entries: list[_TaxonomyEntry] = []
    for standard_id, label in sorted(l1_by_id.items(), key=lambda item: item[1]):
        entries.append(_TaxonomyEntry(standard_id=standard_id, label=label, path=(label,)))
    for standard_id, (label, parent_id) in sorted(l2_by_id.items(), key=lambda item: item[1][0]):
        parent_label = l1_by_id.get(parent_id)
        if parent_label is None:
            continue
        entries.append(_TaxonomyEntry(standard_id=standard_id, label=label, path=(parent_label, label)))
    for standard_id, label, parent_id in l3_rows:
        if not (isinstance(standard_id, str) and isinstance(label, str) and isinstance(parent_id, str)):
            continue
        parent_row = l2_by_id.get(parent_id)
        if parent_row is None:
            continue
        parent_label, grandparent_id = parent_row
        grandparent_label = l1_by_id.get(grandparent_id)
        if grandparent_label is None:
            continue
        entries.append(
            _TaxonomyEntry(
                standard_id=standard_id,
                label=label,
                path=(grandparent_label, parent_label, label),
            )
        )
    return sorted(entries, key=lambda entry: (len(entry.path), entry.path))


def _match_form(value: object) -> str:
    """Normalized text with plural endings dropped, for whole-word comparison."""
    return " ".join(
        token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token
        for token in _normalized_text(value).split(" ")
        if token
    )


def _contains_words(haystack: str, needle: str) -> bool:
    return f" {needle} " in f" {haystack} "


def _taxonomy_alias_terms(entry: _TaxonomyEntry) -> tuple[str, ...]:
    return (*TAXONOMY_ALIASES.get(entry.standard_id, ()), *NARROWER_ALIASES.get(entry.standard_id, ()))


def _label_parts(entry: _TaxonomyEntry) -> list[str]:
    """The subjects that a combined label joins, as in "Severability; Counterparts"."""
    parts = [part.strip() for part in re.split(r"[;/]", entry.label)]
    return parts if len(parts) > 1 else []


_BROADER_LABEL_NOTE = (
    "This label is broader than the concept: some clauses with it are about something else. "
    "A count of the label is not a count of the concept."
)


def _label_is_broader(entry: _TaxonomyEntry, concept: str) -> bool:
    """Whether the concept names only a part of what the node's label covers."""
    concept_form = _match_form(concept)

    def is_alias(aliases: dict[str, tuple[str, ...]]) -> bool:
        return any(_match_form(alias) == concept_form for alias in aliases.get(entry.standard_id, ()))

    if is_alias(NARROWER_ALIASES):
        return True
    return (
        concept_form != ""
        and not is_alias(TAXONOMY_ALIASES)
        and any(_contains_words(_match_form(part), concept_form) for part in _label_parts(entry))
    )


def _score_taxonomy_entry(entry: _TaxonomyEntry, concept: str) -> tuple[float, list[str]]:
    """Score one node for a concept, from 0 to 1, with the terms that matched.

    The node's own names (label and aliases) outrank its path: every node under
    "Termination" has that word in its path, but only some are about it.
    """
    concept_form = _match_form(concept)
    if concept_form == "":
        return 0.0, []
    concept_tokens = set(concept_form.split(" "))
    for part in _label_parts(entry):
        if _match_form(part) == concept_form:
            return 1.0, [part]

    own_terms = (entry.label, *_taxonomy_alias_terms(entry))
    search_terms = own_terms if len(entry.path) < 2 else (*own_terms, " > ".join(entry.path))
    scored_terms: list[tuple[float, str]] = []
    best_score = 0.0
    for index, term in enumerate(search_terms):
        term_form = _match_form(term)
        if term_form == "":
            continue
        ratio = SequenceMatcher(None, concept_form, term_form).ratio()
        overlap = concept_tokens & set(term_form.split(" "))
        contained = _contains_words(term_form, concept_form) or _contains_words(concept_form, term_form)
        if contained:
            floor = 0.95 if index < len(own_terms) else 0.8
            ratio = floor + (1 - floor) * ratio if index < len(own_terms) else max(ratio, floor)
        term_score = (ratio * 0.7) + (len(overlap) / len(concept_tokens) * 0.3)
        best_score = max(best_score, term_score)
        if contained or overlap:
            scored_terms.append((term_score, term))
    scored_terms.sort(key=lambda item: -item[0])
    return round(best_score, 4), [term for _, term in scored_terms[:4]]


# Words of a label that do not narrow its subject.
_LABEL_FILLER = frozenset({"a", "an", "and", "for", "in", "of", "on", "the", "to", "with", "definition", "matter"})


def _names_the_label(entry: _TaxonomyEntry, concept_form: str) -> bool:
    """Whether the concept is most of the label: "vote" names little of "Force-the-Vote"."""
    label_form = _match_form(entry.label)
    if label_form == concept_form:
        return True
    subject = [word for word in label_form.split(" ") if word not in _LABEL_FILLER]
    named = [word for word in subject if _contains_words(concept_form, word)]
    return _contains_words(label_form, concept_form) and len(named) * 2 > len(subject)


def _taxonomy_fit(score: float, *, matched_terms: list[str], entry: _TaxonomyEntry, concept: str) -> str:
    if _label_is_broader(entry, concept):
        return "proxy"
    concept_form = _match_form(concept)
    if concept_form and (
        _names_the_label(entry, concept_form)
        or any(_match_form(alias) == concept_form for alias in _taxonomy_alias_terms(entry))
    ):
        return "canonical"
    if matched_terms and score >= 0.75:
        return "proxy"
    return "broad_match"


def _taxonomy_confidence(score: float) -> str:
    if score >= 0.85:
        return "high"
    if score >= 0.6:
        return "medium"
    return "low"


def _taxonomy_scope_note(*, fit: str, label_is_broader: bool) -> str:
    if label_is_broader:
        return _BROADER_LABEL_NOTE
    if fit == "canonical":
        return "This taxonomy node is a close canonical match for the concept."
    if fit == "proxy":
        return "This taxonomy node is a reasonable proxy and may be broader or narrower than the requested concept."
    return "This taxonomy node is a broad semantic match and should be verified before treating it as canonical."


def _taxonomy_coverage(matches: list[dict[str, object]]) -> tuple[str, str]:
    """Summarize how well a concept is actually represented in the taxonomy.

    The per-match `fit`/`confidence` describe each node in isolation; an agent
    still has to notice that the *best* available node is only a broad match — or
    even a near-opposite — of what was asked. This rolls that judgment up into a
    single honest signal so a weak or unrepresented concept is not silently
    treated as covered.
    """
    if not matches:
        return (
            "none",
            "No taxonomy nodes matched this concept; it is almost certainly not "
            "represented as a distinct clause family. Rephrase the concept or treat "
            "it as unsupported rather than filtering on an unrelated node.",
        )
    if matches[0]["fit"] == "canonical":
        return (
            "canonical",
            "A close canonical taxonomy node exists for this concept; the top match is a direct fit.",
        )
    proxy = next((match for match in matches if match["fit"] == "proxy"), None)
    if proxy is not None:
        return (
            "proxy",
            f"No node covers exactly this concept. {proxy['scope_note']} Confirm the "
            "returned clause text matches your concept before relying on the filter.",
        )
    return (
        "weak",
        "No close taxonomy match. The returned nodes are broad, nearest-neighbor "
        "matches that may be adjacent to — or even the opposite of — the requested "
        "concept. Treat them as leads to verify in section text, not equivalents, and consider "
        "that this concept may not be a separate clause family in the taxonomy.",
    )


def _ranked_taxonomy_matches(
    *,
    deps: ReferenceDataDeps,
    concept: str,
    taxonomy: str,
    top_k: int,
) -> list[dict[str, object]]:
    if taxonomy == "tax_clauses":
        entries = _taxonomy_entries(
            l1_model=deps.TaxClauseTaxonomyL1,
            l2_model=deps.TaxClauseTaxonomyL2,
            l3_model=deps.TaxClauseTaxonomyL3,
            deps=deps,
        )
    else:
        entries = _taxonomy_entries(
            l1_model=deps.TaxonomyL1,
            l2_model=deps.TaxonomyL2,
            l3_model=deps.TaxonomyL3,
            deps=deps,
        )

    scored: list[tuple[float, str, _TaxonomyEntry, list[str]]] = []
    for entry in entries:
        if entry.standard_id in UNLABELED_GROUP_IDS:
            continue
        score, matched_terms = _score_taxonomy_entry(entry, concept)
        if score > 0:
            fit = _taxonomy_fit(score, matched_terms=matched_terms, entry=entry, concept=concept)
            scored.append((score, fit, entry, matched_terms))
    # A direct fit comes first, then a node with the concept in its label, even when an alias
    # of another node scores higher: "release" is in "press release", but it names the
    # release of claims.
    concept_form = _match_form(concept)
    scored.sort(
        key=lambda item: (
            item[1] != "canonical",
            not _contains_words(_match_form(item[2].label), concept_form)
            and not _label_is_broader(item[2], concept),
            -item[0],
            len(item[2].path),
            item[2].path,
        )
    )

    qualified_label_by_id = _qualified_labels_by_standard_id(entries)

    results: list[dict[str, object]] = []
    for score, fit, entry, matched_terms in scored[:top_k]:
        qualified_label = qualified_label_by_id.get(entry.standard_id, entry.label)
        results.append(
            {
                "standard_id": entry.standard_id,
                "label": entry.label,
                "qualified_label": qualified_label,
                "label_is_ambiguous": qualified_label != entry.label,
                "path": list(entry.path),
                "score": score,
                "matched_terms": matched_terms,
                "fit": fit,
                "scope_note": _taxonomy_scope_note(
                    fit=fit, label_is_broader=_label_is_broader(entry, concept)
                ),
                "confidence": _taxonomy_confidence(score),
                "reason": "Matched concept tokens and clause-family synonyms."
                if matched_terms
                else "Closest taxonomy path by label similarity.",
            }
        )
    return results


def _qualified_labels_by_standard_id(
    entries: list[_TaxonomyEntry],
) -> dict[str, str]:
    """Map standard_id -> a label that is unique across the taxonomy.

    Many leaf labels repeat verbatim under different parents (the reps taxonomy carries
    one copy under Buyer/Parent and another under Company/Seller), and the duplicates
    score identically, so a caller selecting by label alone has no way to break the tie.
    Colliding labels are qualified with the shallowest ancestor segment that actually
    differs between them; unique labels are returned unchanged.
    """
    entries_by_label: dict[str, list[_TaxonomyEntry]] = {}
    for entry in entries:
        entries_by_label.setdefault(entry.label, []).append(entry)

    qualified: dict[str, str] = {}
    for label, group in entries_by_label.items():
        if len(group) < 2:
            for entry in group:
                qualified[entry.standard_id] = label
            continue
        # The ancestor path excludes the node's own label, which is identical by definition.
        ancestries = [entry.path[:-1] if entry.path[-1:] == (label,) else entry.path for entry in group]
        depth = max((len(a) for a in ancestries), default=0)
        distinguishing_index: int | None = None
        for index in range(depth):
            segments = {a[index] if index < len(a) else None for a in ancestries}
            # A segment equal to the label itself qualifies nothing: one taxonomy branch
            # repeats the same label at L1, L2 and L3, so "X [X]" would be the result.
            if len(segments) > 1 and not segments <= {label, None}:
                distinguishing_index = index
                break
        candidates: dict[str, str] = {}
        for entry, ancestry in zip(group, ancestries):
            if distinguishing_index is not None and distinguishing_index < len(ancestry):
                candidates[entry.standard_id] = f"{label} [{ancestry[distinguishing_index]}]"
            else:
                # No ancestor separates them; the id is the only discriminator left.
                candidates[entry.standard_id] = f"{label} [{entry.standard_id}]"
        # The chosen segment can still repeat across the group (equal-length ancestries
        # that differ only deeper). Uniqueness is the whole point of this label, so any
        # value still shared falls back to the id, which is unique by construction.
        counts: dict[str, int] = {}
        for value in candidates.values():
            counts[value] = counts.get(value, 0) + 1
        for standard_id, value in candidates.items():
            qualified[standard_id] = (
                value if counts[value] == 1 else f"{label} [{standard_id}]"
            )
    return qualified


def _extract_text_from_xml(xml: object) -> str:
    return extract_text_from_xml(xml)


def _focused_snippet(text_content: str, *, focus_terms: list[str], max_chars: int) -> tuple[str, list[str]]:
    return focused_snippet(text_content, focus_terms=focus_terms, max_chars=max_chars)


_AMOUNT_SCALE = r"(?i:billion|million|trillion|thousand|bn|mn|tn|mm|bln|mln|trn|[bmtk])\b"
# XML wraps and list separators both become spaces. Before appending a
# nonzero three-digit group, look past its thousands, cents, and scale.
# If the number introduces a noun phrase, treat it as a new quantity by
# default. Enumerating every possible share class or asset is unreliable.
_HYPHEN = r"[-‐‑‒–]"
_SCALE_SUFFIX = rf"(?:\s*{_AMOUNT_SCALE}|{_HYPHEN}(?i:thousand|million|billion|trillion)\b)"
_DOLLAR_UNIT = r"(?:U\.?S\.?\s+)?dollars?"
_DOLLAR_SUFFIX = rf"\s+(?i:(?:billion|million|trillion|thousand)\s+{_DOLLAR_UNIT})\b"
# Payment terms can follow the amount directly or after an adverb.
# Keep option modifiers such as "at the money" out of both cases.
_PAYMENT_CLAUSE = rf"""
    (?: (?:in|at|within)(?!\s+the\s+money\b)
        | (?:after|before)(?!\s+tax\b) | during | following | upon | on | by
        | to | into | (?:prior|pursuant|subsequent|subject|equal)\s+to
        | (?:net|inclusive|exclusive|free|in\s+respect|in\s+lieu)\s+of
        | (?:together|along)\s+with | without | including | excluding
        | of\s+(?:the\s+)?(?:total\s+|aggregate\s+)?(?:consideration|price|amount|payment|proceeds|cash|debt|indebtedness)
        | worth\s+of | (?:multiplied|divided|reduced|increased)\s+by
        | adjusted\s+(?:for|by|pursuant\s+to|in\s+accordance\s+with)
        | (?:set\s+forth|specified|described)\s+in
        | held\s+by | outstanding\s+(?:as\s+of|at|under|on)
        | except\s+as | regardless\s+of
        | (?:no|not)\s+later\s+than
    ) \b (?!{_HYPHEN})
"""
# A qualifier can end a payment or introduce another limit. "Immediately
# exercisable" and "individually numbered" describe a separate quantity.
_PAYMENT_QUALIFIER = rf"""
    (?:(?:either|both)\s+)?
    (?:individually|immediately|promptly|initially|concurrently|simultaneously|subsequently
       |annually|semiannually|quarterly|monthly|weekly|daily|yearly|hourly)
    (?=\s*(?: $ | [.,;:]
        | {_PAYMENT_CLAUSE} | (?:payable|due) \b (?!{_HYPHEN})
        | (?:and|or) \s+ (?:[A-Z]{{0,3}}\$|\d|in\s+the\s+aggregate\b)
    ))
"""
_AFTER_AMOUNT = rf"""
    (?:
        # "solely in cash" continues the amount, "fully vested shares" does not.
        (?:[a-z]{{2,24}}ly\s+)? {_PAYMENT_CLAUSE}
        | as | for | from | with | under | plus | less | minus
        | and | or | but | if | when | unless | which | that | per(?!\s+cent\b)
        # "each" can end a price, but "100 each of Class A and B" is a quantity.
        | each(?!\s+of\b)
        | otherwise\s+(?:due|payable) | aggregate\s+amount
        | is | are | was | were | has | have | shall | will | may | must | would | can
        | value | paid(?!\s+up\b) | payable | received | due | deposited
        | (?:representing|constituting|equall?ing)
          (?=\s+(?:approximately\s+)?\d+(?:\.\d+)?\s*(?:%|percent\b))
        | {_PAYMENT_QUALIFIER}
        # Keep a wrapped amount before "reverse break-up fee", but don't
        # read across a preposition in a separate quantity like "shares as payment".
        | (?:(?!(?:of|as|for|and|or|in|to|by|on|with|from)\b)[^\W\d_]++(?:{_HYPHEN}[^\W\d_]++)*+\s+){{0,3}}
          (?:fees?|price|deposit|premium|deductible|threshold|balance|cap|fine|penalty|budget|limit|
             consideration|reimbursement|bonus|allowance|installment|loan|payment|principal\s+amount)
        | {_DOLLAR_UNIT} | USD | CAD | AUD
    )
"""
# "Cash" can end an amount or describe a counted noun. "500,000 cash at closing"
# continues the amount, "100 cash awards" is a separate quantity.
_MONEY_CONTINUATION = rf"""
    (?i:
        {_AFTER_AMOUNT}
        | cash (?= \s*(?:$|[^\w\s]) | \s+{_AFTER_AMOUNT}\b(?!{_HYPHEN}) )
    )\b(?!{_HYPHEN}[^\W\d_])
"""
_POSSIBLE_QUANTITY = r"[1-9]\d{2}(?:,\d{3}|[,\s]+0\d{2})*+(?:\.\d+)?+"
_OTHER_QUANTITY = rf"""
    {_POSSIBLE_QUANTITY} {_SCALE_SUFFIX}?+
    # A quoted class or a hyphenated modifier starts a separate quantity.
    (?:\s*% | {_HYPHEN}[^\W\d_]
        # A per-unit price follows the number of securities.
        | \s+\$\s*[\d.]+\s+(?i:par\s+value|shares?|units?|notes?|warrants?)\b
        | \s+(?:\([^()]{{1,160}}\)\s+)?(?!{_MONEY_CONTINUATION})["'“‘]?[^\W\d_])
"""
_COUPON_SUFFIX = rf"{_SCALE_SUFFIX}?+\s+\d+(?:\.\d+)?\s*(?:%|(?i:percent)\b)"
_MONEY_GROUP = rf"""
    (?: ,\d{{3}}
        # Require a complete thousands group before splitting off a second
        # dollar amount or security count. Keep "$1, 250,000,000 6% notes" intact.
        | (?! (?<=[,\s]\d{{3}}) \s*,\s+ {_POSSIBLE_QUANTITY} (?:{_DOLLAR_SUFFIX}|{_COUPON_SUFFIX}) )
          (?:\s*,\s+|\s+,?) (?!{_OTHER_QUANTITY}) \d{{3}} (?!\d)
    )
"""
# A four-digit year cannot start a grouped number. Possessive repeats
# prevent a bad suffix from turning "$1 500xyz" into "$1".
_MONEY_NUMBER = rf"(?:(?:\d{{4,}}+|\d{{1,3}}+(?:{_MONEY_GROUP})*+)(?:\.\d+)?|\.\d+)"
# In "$20–30 million" the scale belongs to both numbers. A second dollar sign after
# the dash often marks a subtraction, so those stay two amounts.
_RANGE_END = rf"(?:[-‐‑‒–—]\s*{_MONEY_NUMBER}(?={_SCALE_SUFFIX}))?"
_MONEY_RE = re.compile(
    rf"""
    # Keep "pay us $5" and "A $5 payment" distinct from US$5 and A$5.
    (?: \b (?: [ARS] | (?: U\.S\. | USD? | C | CAD? | (?:CDN|Cdn)\.?
                           | AUD? | NZD? | HKD? | SGD? | NT | MXN? ) \s* ) )?
    \$ \s* {_MONEY_NUMBER} {_RANGE_END}
    {_SCALE_SUFFIX}?
    (?!\w|[.,]\d)
    |
    # Consume a calendar day before looking for a bare amount. In
    # "March 30, 150 million dollars" the number starts after the comma.
    (?P<calendar_day>
        \b (?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|
              aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)
        \.? \s+ (?:0?[1-9]|[12]\d|3[01]) \s* , \s+
    )
    |
    # Do not retry long runs of grouped digits from every internal space.
    (?<![\w.,]) (?! (?<=\d\s) \d{{3}} (?!\d) ) {_MONEY_NUMBER} {_RANGE_END}
    {_DOLLAR_SUFFIX}
    """,
    re.VERBOSE,
)


_MONETARY_VALUE_LIMIT = 20


def _extract_monetary_values_with_truncation(text: str) -> tuple[list[str], bool]:
    """Extract distinct monetary values, reporting whether the cap dropped any.

    The cap bounds the payload, but a caller reading the list as "the amounts in this
    clause" cannot see that it stopped early -- the same partial-result-reads-as-complete
    failure the unresolved-id and section-truncation signals exist to prevent. The flag
    is what makes the list safe to read as a complete set when it is one.
    """
    seen: set[str] = set()
    out: list[str] = []
    truncated = False
    for m in _MONEY_RE.finditer(text):
        if m.lastgroup == "calendar_day":
            continue
        val = m.group(0).strip()
        norm = val.lower()
        if norm in seen:
            continue
        if len(out) >= _MONETARY_VALUE_LIMIT:
            truncated = True
            break
        seen.add(norm)
        out.append(val)
    return out, truncated


def _build_taxonomy_tree(*, l1_model: object, l2_model: object, l3_model: object, deps: ReferenceDataDeps) -> dict[str, object]:
    """The same tree as GET /v1/taxonomy (one builder: ``taxonomy_service``)."""
    return build_taxonomy_tree(
        deps.db.session, l1_model=l1_model, l2_model=l2_model, l3_model=l3_model
    )


def _naics_payload(deps: ReferenceDataDeps) -> dict[str, object]:
    db = deps.db
    sector_rows = cast(
        list[tuple[object, object, object, object]],
        db.session.query(
            deps.NaicsSector.sector_code,
            deps.NaicsSector.sector_desc,
            deps.NaicsSector.sector_group,
            deps.NaicsSector.super_sector,
        ).all(),
    )
    sub_sector_rows = cast(
        list[tuple[object, object, object]],
        db.session.query(
            deps.NaicsSubSector.sub_sector_code,
            deps.NaicsSubSector.sub_sector_desc,
            deps.NaicsSubSector.sector_code,
        ).all(),
    )

    sector_by_code: dict[int, dict[str, object]] = {}
    for sector_code, sector_desc, sector_group, super_sector in sector_rows:
        if not isinstance(sector_code, int):
            continue
        sector_by_code[sector_code] = {
            "sector_code": str(sector_code),
            "sector_desc": str(sector_desc or ""),
            "sector_group": str(sector_group or ""),
            "super_sector": str(super_sector or ""),
            "sub_sectors": [],
        }

    for sub_sector_code, sub_sector_desc, sector_code in sub_sector_rows:
        if not isinstance(sector_code, int) or not isinstance(sub_sector_code, int):
            continue
        parent = sector_by_code.get(sector_code)
        if parent is None:
            continue
        cast(list[dict[str, str]], parent["sub_sectors"]).append(
            {
                "sub_sector_code": str(sub_sector_code),
                "sub_sector_desc": str(sub_sector_desc or ""),
            }
        )

    sectors: list[dict[str, object]] = []
    for code in sorted(sector_by_code.keys()):
        sector = sector_by_code[code]
        sector["sub_sectors"] = sorted(
            cast(list[dict[str, str]], sector["sub_sectors"]),
            key=lambda row: int(row["sub_sector_code"]),
        )
        sectors.append(sector)
    return {"sectors": sectors}


def _decorate_industry_labels(
    payload: dict[str, object],
    *,
    label_by_code: dict[str, str],
    fields: tuple[str, ...] = ("target_industry", "acquirer_industry"),
) -> None:
    """Add a ``<field>_label`` sibling for every present field, null when undecodable.

    Labels resolve like REST (``resolve_naics_label``): a code with no catalog entry
    of its own (a 4-digit industry group, an unlisted subsector such as "459") rolls
    up to its 2-digit sector.

    A field whose base key is present but the code is null or has no catalog entry
    still gets the ``_label`` key, null rather than omitted: a real export hit 9/326
    rows missing the key entirely, which breaks strict schema validation downstream
    that expects the field to always be present. A field whose base key is absent
    entirely (e.g. search_sections' `metadata` block when the caller only requested
    `target_industry`, not `acquirer_industry`) is left alone -- adding a label for a
    field the caller never asked for would leak an unrequested key into a projected
    result.
    """
    for field_name in fields:
        if field_name not in payload:
            continue
        payload[f"{field_name}_label"] = resolve_naics_label(
            payload.get(field_name), label_by_code
        )


def _counsel_names_by_agreement(
    *,
    db: Any,
    agreement_counsel: Any,
    counsel: Any,
    agreement_uuids: list[str],
) -> dict[str, dict[str, list[str]]]:
    """Batch-fetch canonical counsel names for a page of agreements, one query total.

    Returns ``{agreement_uuid: {"target": [names in position order], "acquirer": [...]}}``.
    An agreement with no recorded counsel on a side has an empty list for that side,
    so a row matched by ``any_counsel`` still shows which side the firm is on.
    """
    result: dict[str, dict[str, list[str]]] = {}
    if not agreement_uuids:
        return result
    rows = cast(
        list[tuple[object, object, object, object]],
        db.session.query(
            agreement_counsel.agreement_uuid,
            agreement_counsel.side,
            agreement_counsel.position,
            counsel.canonical_name,
        )
        .join(counsel, counsel.counsel_id == agreement_counsel.counsel_id)
        .filter(agreement_counsel.agreement_uuid.in_(agreement_uuids))
        .order_by(agreement_counsel.agreement_uuid, agreement_counsel.side, agreement_counsel.position)
        .all(),
    )
    for uuid, side, _position, canonical_name in rows:
        if not isinstance(uuid, str) or not isinstance(side, str) or not isinstance(canonical_name, str):
            continue
        by_side = result.setdefault(uuid, {"target": [], "acquirer": []})
        if side in by_side:
            by_side[side].append(canonical_name)
    return result


def _attach_counsel(items: list[dict[str, object]], *, deps: AgreementsDeps) -> None:
    """Set ``target_counsel`` and ``acquirer_counsel`` on each item, by its agreement_uuid."""
    agreement_uuids = [uuid for item in items if isinstance(uuid := item.get("agreement_uuid"), str)]
    counsel_by_agreement = _counsel_names_by_agreement(
        db=deps.db,
        agreement_counsel=deps.AgreementCounsel,
        counsel=deps.Counsel,
        agreement_uuids=agreement_uuids,
    )
    for item in items:
        sides = counsel_by_agreement.get(cast(str, item.get("agreement_uuid")), {"target": [], "acquirer": []})
        item["target_counsel"] = list(sides.get("target", []))
        item["acquirer_counsel"] = list(sides.get("acquirer", []))


# Law firms end their name in one of these, and the catalog leaves most of them out.
_FIRM_ENDING_RE = re.compile(r"(?: (?:llp|llc|lllp|lp|pllc|plc|pc|pa|ltd|inc|chartered))+$")


def _firm_match_form(name: str) -> str:
    """The words of a law firm name without an ending such as LLP."""
    return _FIRM_ENDING_RE.sub("", " ".join(name_words(name)))


def _firm_name_matches(name: str, query: str) -> bool:
    wanted = _firm_match_form(query)
    if not wanted:
        # A query of only symbols has no words. Match it as typed.
        return query.strip().casefold() in name.casefold()
    form = _firm_match_form(name)
    if any(len(word) == 1 for word in wanted.split()):
        # "S&C" is "s c", which also occurs across "Davis Cooper".
        return f" {wanted}" in f" {form}"
    return wanted in form


# A query that finds more names than this is too short to name one company.
_BROAD_NAME_QUERY = 100
_MAX_QUOTED_QUERY_CHARS = 100


def _quoted_query(query: str) -> str:
    if len(query) > _MAX_QUOTED_QUERY_CHARS:
        query = f"{query[:_MAX_QUOTED_QUERY_CHARS]}…"
    return json.dumps(query, ensure_ascii=False)


def company_query_note(query: str, *, name_count: int, total_count: int) -> str:
    """How the query matched, or why an empty answer does not prove that there is no such deal."""
    quoted = _quoted_query(query)
    if total_count:
        note = (
            f"query found {name_count} target or acquirer name(s) in which a word starts with {quoted}. Case, "
            "accents, and punctuation do not matter. Check that each row names the company you mean."
        )
        return note + (" Use a longer query to find one company." if name_count > _BROAD_NAME_QUERY else "")
    if name_count:
        return (
            f"query {quoted} finds {name_count} company name(s), but no agreement with them passes the other "
            "filters. Search again with query alone."
        )
    return (
        f"No target or acquirer name has a word that starts with {quoted}. This does not prove that there is no "
        "such deal: the filing can name a subsidiary, a parent, or an earlier name. Search for one distinctive "
        "word of the name, such as Kroger, or for one of those other names."
    )


def _counsel_payload(
    deps: ReferenceDataDeps,
    *,
    query: str | None = None,
    limit: int | None = None,
) -> dict[str, object]:
    q = deps.db.session.query(
        deps.Counsel.counsel_id,
        deps.Counsel.canonical_name,
    ).filter(deps.Counsel.counsel_id.in_(served_counsel_id_list(deps)))
    q = q.order_by(deps.Counsel.canonical_name.asc(), deps.Counsel.counsel_id.asc())
    query = (query or "").strip()
    rows = cast(list[tuple[object, object]], q.all())
    payload_rows: list[dict[str, object]] = []
    for counsel_id, canonical_name in rows:
        if limit is not None and len(payload_rows) >= limit:
            break
        if (
            isinstance(counsel_id, int)
            and isinstance(canonical_name, str)
            and (not query or _firm_name_matches(canonical_name, query))
        ):
            payload_rows.append(
                {
                    "counsel_id": counsel_id,
                    "canonical_name": canonical_name,
                }
            )
    payload: dict[str, object] = {"counsel": payload_rows}
    is_legal_form = _FIRM_ENDING_RE.fullmatch(f" {' '.join(name_words(query))}")
    if is_legal_form or (query and not payload_rows):
        reason = f"No law firm matches {_quoted_query(query)}."
        if is_legal_form:
            reason = f"{_quoted_query(query)} is a legal form, not the name of a law firm."
            if payload_rows:
                reason += " The firms listed only have these letters in their names."
        payload["interpretation"] = {
            "notes": [f"{reason} Search for one distinctive word of the name, such as Latham."]
        }
    return payload


def _section_count_scope(
    deps: AgreementsDeps, _query: Any, excluded: tuple[str, ...], /
) -> tuple[object, str, tuple[str, ...]]:
    # The visibility probe can change before the next release. Its result is part of the key.
    return deps.db.engine, current_dump_version_token(), excluded


@ttl_cached(60, key=_section_count_scope, max_keys=8, require_dump=True)
def _visible_section_count(_deps: AgreementsDeps, query: Any, _excluded: tuple[str, ...], /) -> int:
    return to_int(cast(object, query.scalar()))


def _agreements_summary_payload(deps: AgreementsDeps) -> dict[str, object]:
    # agreements and sections are scoped to what the tools can actually return; pages is
    # not, and cannot be, at runtime. The raw `pages` table holds full page content and is
    # an ETL-only table -- it is absent from the serving schema, which is the whole reason
    # summary_data precomputes count_pages. There is no per-agreement page count in any
    # served table, so pages cannot be filtered to the retrievable set here; it is the
    # ingestion-wide total from the rollup (the same figure the website shows). Do not read
    # pages/agreements as a per-retrievable-document average: the two are different scopes.
    # (An earlier version computed pages from the raw table and 500ed in production, where
    # that table does not exist. The tests and local dev DB both have it, so the suite did
    # not catch it -- the lesson is that the serving schema is narrower than either.)
    agreements = deps.Agreements
    retrievable = (
        deps.db.session.query(func.count(func.distinct(agreements.agreement_uuid)))
        .join(deps.XML, agreement_latest_xml_join_condition())
        .filter(agreement_is_public_eligible_expr(agreements))
        .scalar()
    )
    section_count, excluded = apply_section_visibility(
        deps.db.session.query(func.count(deps.LatestSectionsSearch.section_uuid)), deps
    )
    sections = _visible_section_count(deps, section_count, excluded)
    # pages from the rollup: ingestion-wide, not retrievable-scoped (see above).
    pages = deps.db.session.execute(
        text(
            f"""
            SELECT COALESCE(SUM(count_pages), 0) AS pages
            FROM {deps._schema_prefix()}summary_data
            """
        )
    ).scalar()
    return {
        "agreements": to_int(cast(object, retrievable)),
        "agreements_with_clause_labels": len(labeled_agreement_uuids("clauses")),
        "agreements_with_tax_clause_labels": len(labeled_agreement_uuids("tax_clauses")),
        "sections": sections,
        "pages": to_int(cast(object, pages)),
    }


def _year_in_range(value: object, *, year_min: int | None, year_max: int | None) -> bool:
    if not isinstance(value, int):
        return True
    if year_min is not None and value < year_min:
        return False
    if year_max is not None and value > year_max:
        return False
    return True


_YEAR_SCOPED_TREND_PATHS: dict[str, tuple[str, ...]] = {
    "ownership": ("ownership.mix_by_year", "ownership.deal_size_by_year"),
    "target_industries": ("industries.target_industries_by_year",),
}

_YEAR_UNSCOPED_TREND_PATHS: dict[str, tuple[str, ...]] = {
    "ownership": ("ownership.buyer_type_matrix",),
    "pairings": ("industries.pairings",),
}


def _agreement_trends_payload(
    deps: AgreementsDeps,
    *,
    reference_data_deps: ReferenceDataDeps,
    sections: list[str],
    omitted_sections: tuple[str, ...] = (),
    year_min: int | None = None,
    year_max: int | None = None,
) -> dict[str, object]:
    requested = set(sections)
    result: dict[str, object] = {"sections_returned": sorted(requested)}

    def _keep_year(row: dict[str, Any]) -> bool:
        return _year_in_range(row.get("year"), year_min=year_min, year_max=year_max)

    # The trend arrays are built by the same service code as REST /v1/agreement-trends;
    # this tool only selects sections and applies the optional year window.
    if "ownership" in requested:
        ownership = ownership_trends(deps)
        result["ownership"] = {
            "mix_by_year": [row for row in ownership["mix_by_year"] if _keep_year(row)],
            "deal_size_by_year": [row for row in ownership["deal_size_by_year"] if _keep_year(row)],
            "buyer_type_matrix": ownership["buyer_type_matrix"],
        }

    # A default answer leaves the large sections out and gives the number of their rows.
    needed = requested | set(omitted_sections)
    label_by_code = naics_label_by_code() if needed & {"target_industries", "pairings"} else {}
    section_rows: dict[str, list[dict[str, object]]] = {}
    if "target_industries" in needed:
        section_rows["target_industries"] = [
            row
            for row in target_industries_by_year(deps, label_by_code=label_by_code)
            if _keep_year(row)
        ]
    if "pairings" in needed:
        section_rows["pairings"] = industry_pairings(deps, label_by_code=label_by_code)
    industries = {
        key: section_rows[section]
        for section, key in (("target_industries", "target_industries_by_year"), ("pairings", "pairings"))
        if section in requested
    }
    if industries:
        result["industries"] = industries

    naics = _naics_payload(reference_data_deps) if "naics_catalog" in needed else None
    if naics is not None and "naics_catalog" in requested:
        result["catalogs"] = {"naics": naics}

    if omitted_sections:
        if naics is not None:
            section_rows["naics_catalog"] = [
                entry
                for sector in cast(list[dict[str, Any]], naics["sectors"])
                for entry in (sector, *sector["sub_sectors"])
            ]
        result["omitted_sections"] = {name: len(section_rows[name]) for name in omitted_sections}

    if year_min is not None or year_max is not None:
        applied_to: list[str] = []
        not_applied_to: list[str] = []
        for section in sorted(requested):
            applied_to.extend(_YEAR_SCOPED_TREND_PATHS.get(section, ()))
            not_applied_to.extend(_YEAR_UNSCOPED_TREND_PATHS.get(section, ()))
        result["year_filter"] = {
            "year_min": year_min,
            "year_max": year_max,
            "applied_to": applied_to,
            "not_applied_to": not_applied_to,
            "note": " ".join((
                *empty_range_notes({"year_min": year_min, "year_max": year_max}),
                "Paths under not_applied_to come from summary tables that are pre-aggregated "
                "across the entire corpus and carry no year dimension, so they ignore the year "
                "window and cover all years regardless of year_min/year_max.",
            )),
        }

    return result

