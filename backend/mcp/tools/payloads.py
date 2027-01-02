"""Industry labels, counsel, corpus summary and trends payloads."""

from __future__ import annotations

import json
import re
from typing import Any, cast

from sqlalchemy import func, text

from backend.core.caching import current_dump_version_token, ttl_cached
from backend.mcp.tools.shared import empty_range_notes
from backend.services.filtering import agreement_is_public_eligible_expr
from backend.services.agreements.trends import (
    industry_pairings,
    ownership_trends,
    target_industries_by_year,
)
from backend.services.company_names import name_words
from backend.services.reference_data_service import naics_payload_cached, served_counsel_id_list
from backend.services.reference_labels import naics_label_by_code, resolve_naics_label
from backend.services.sections_service import apply_section_visibility
from backend.services.taxonomy_service import labeled_agreement_uuids
from backend.core.deps import AgreementsDeps, ReferenceDataDeps
from backend.models.main_db import agreement_latest_xml_join_condition
from backend.core.runtime_utils import to_int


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
    # The serving schema has no `pages` table (local and test databases do), so pages comes
    # from the summary_data rollup. It covers everything ingested, so do not divide it by
    # agreements, which counts only what the tools can return.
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

    naics = naics_payload_cached(reference_data_deps) if "naics_catalog" in needed else None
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
