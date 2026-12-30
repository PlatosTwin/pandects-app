"""What the web page of one agreement shows before the reader loads, and the lists of those pages.

The frontend's nginx puts this into the HTML of ``/agreements/{uuid}``, the pages
that list agreements by filing year, and the sitemaps. Everything here is open to
signed-out callers of the other ``/v1`` routes: deal details, counsel, article and
section headings, and the text before the first article, which
``redact_agreement_xml`` leaves in place.
"""

from __future__ import annotations

from collections.abc import Hashable
from datetime import date, datetime
from io import BytesIO
from typing import Any, cast

import defusedxml.ElementTree as DET
from sqlalchemy import and_, asc, desc, func, literal, or_, select

from backend.core.caching import ttl_cached
from backend.core.deps import AgreementsDeps
from backend.core.runtime_utils import row_mapping_as_dict
from backend.models.main_db import database_cache_scope
from backend.services.agreements.listing import served_agreements_query
from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
    to_float_or_none,
)
from backend.services.reference_labels import with_industry_labels

# An agreement with fewer sections has little to show on its own page.
MIN_INDEXABLE_SECTIONS = 10
OPENING_MAX_CHARS = 2000
RELATED_LIMIT = 8
AGREEMENT_PAGES_TTL_SECONDS = 3600


def _release_key(_deps: AgreementsDeps, /) -> Hashable:
    return database_cache_scope()


def _year_key(_deps: AgreementsDeps, year: int, /) -> Hashable:
    return database_cache_scope(), year


def _indexable_expr(deps: AgreementsDeps) -> Any:
    """Both parties are known and the agreement has enough sections.

    The subquery stops at the tenth section, so a list of a whole year reads
    ten index entries per agreement."""
    agreements = deps.Agreements
    sections = deps.LatestSectionsSearch
    tenth_section = (
        select(literal(1))
        .select_from(sections)
        .where(sections.agreement_uuid == agreements.agreement_uuid)
        .offset(MIN_INDEXABLE_SECTIONS - 1)
        .limit(1)
        .correlate(agreements)
        .scalar_subquery()
    )
    return and_(
        func.coalesce(agreements.target, "") != "",
        func.coalesce(agreements.acquirer, "") != "",
        tenth_section.is_not(None),
    )


def _modified_columns(deps: AgreementsDeps) -> list[Any]:
    """When the deal details and the text last changed, where the schema has the dates."""
    columns: list[Any] = []
    for model, name in ((deps.Agreements, "updated_date"), (deps.XML, "created_date")):
        column = model.__table__.c.get(name)
        if column is not None:
            columns.append(column.label(f"modified_{name}"))
    return columns


def _iso_day(value: object) -> str | None:
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    return value[:10] if isinstance(value, str) and value else None


def _modified_date(row: dict[str, object]) -> str | None:
    days = [_iso_day(row.get(f"modified_{name}")) for name in ("updated_date", "created_date")]
    return max((day for day in days if day), default=None)


def opening_and_outline(xml_content: str) -> tuple[list[str], list[dict[str, object]]]:
    """The body's paragraphs before its first article, and its headings.

    The paragraphs name the parties and usually hold the recitals. Together they
    are cut at ``OPENING_MAX_CHARS``. The headings come from the document, because
    the rows of the sections table also hold each section's text and embedding,
    and are slow to read."""
    paragraphs: list[str] = []
    outline: list[dict[str, object]] = []
    room = OPENING_MAX_CHARS
    in_body = opening = False
    depth = 0
    for event, element in DET.iterparse(BytesIO(xml_content.encode("utf-8")), events=("start", "end")):
        if not in_body:
            in_body = opening = event == "start" and element.tag == "body"
            continue
        if event == "start":
            depth += 1
            if element.tag not in ("article", "section"):
                continue
            opening = False
            title = element.get("title")
            if element.tag == "article":
                outline.append({"title": title, "sections": []})
                continue
            if not outline:
                outline.append({"title": None, "sections": []})
            sections = cast(list[dict[str, object]], outline[-1]["sections"])
            sections.append({"section_uuid": element.get("uuid"), "title": title})
            continue
        if depth == 0:
            break
        depth -= 1
        if depth:
            continue
        if opening and element.tag == "text":
            paragraph = " ".join("".join(element.itertext()).split())
            if len(paragraph) > room:
                cut = paragraph[:room].rsplit(" ", 1)[0]
                paragraph = f"{cut}…" if cut else ""
                opening = False
            if paragraph:
                paragraphs.append(paragraph)
                room -= len(paragraph)
        element.clear()  # keep only the headings in memory
    return paragraphs, outline


def _counsel(deps: AgreementsDeps, agreement_uuid: str) -> dict[str, list[str]]:
    links = deps.AgreementCounsel
    counsel = deps.Counsel
    rows = (
        deps.db.session.query(links.side.label("side"), counsel.canonical_name.label("name"))
        .join(counsel, counsel.counsel_id == links.counsel_id)
        .filter(links.agreement_uuid == agreement_uuid)
        .order_by(asc(links.side), asc(links.position))
        .all()
    )
    names: dict[str, list[str]] = {"target": [], "acquirer": []}
    for row in rows:
        side = names[row.side]
        if row.name not in side:
            side.append(row.name)
    return names


def _list_columns(deps: AgreementsDeps) -> list[Any]:
    agreements = deps.Agreements
    return [
        getattr(agreements, name).label(name)
        for name in (
            "agreement_uuid",
            "target",
            "acquirer",
            "filing_date",
            "announce_date",
            "deal_type",
            "transaction_price_total",
        )
    ]


def _list_item(row: object) -> dict[str, object]:
    values = row_mapping_as_dict(row)
    return {
        "agreement_uuid": values["agreement_uuid"],
        "target": values["target"],
        "acquirer": values["acquirer"],
        "filing_date": _iso_day(values["filing_date"]),
        "announce_date": _iso_day(values["announce_date"]),
        "deal_type": values["deal_type"],
        "transaction_price_total": to_float_or_none(values["transaction_price_total"]),
    }


def _days_between(first: object, second: object) -> int:
    return abs((date.fromisoformat(str(first)[:10]) - date.fromisoformat(str(second)[:10])).days)


def _related(deps: AgreementsDeps, metadata: dict[str, object]) -> list[dict[str, object]]:
    """Other deals of either party, newest first, then the target's industry, nearest filing date first."""
    agreements = deps.Agreements
    uuid = metadata["agreement_uuid"]
    found: dict[object, dict[str, object]] = {}

    def add(rows: list[object]) -> None:
        for row in rows:
            item = _list_item(row)
            if len(found) < RELATED_LIMIT:
                _ = found.setdefault(item["agreement_uuid"], item)

    parties = [name for name in (metadata["target"], metadata["acquirer"]) if name]
    base = served_agreements_query(deps, *_list_columns(deps)).filter(
        agreements.agreement_uuid != uuid
    )
    if parties:
        add(
            base.filter(or_(agreements.target.in_(parties), agreements.acquirer.in_(parties)))
            .order_by(desc(agreements.filing_date), asc(agreements.agreement_uuid))
            .limit(RELATED_LIMIT)
            .all()
        )
    industry, filed = metadata["target_industry"], metadata["filing_date"]
    if industry and filed and len(found) < RELATED_LIMIT:
        peers = base.filter(agreements.target_industry == industry)
        # Both columns run the same way, so the index on the industry gives the
        # order and MariaDB stops at the limit.
        rows: list[object] = [
            *peers.filter(agreements.filing_date <= filed)
            .order_by(desc(agreements.filing_date), desc(agreements.agreement_uuid))
            .limit(RELATED_LIMIT)
            .all(),
            *peers.filter(agreements.filing_date > filed)
            .order_by(asc(agreements.filing_date), asc(agreements.agreement_uuid))
            .limit(RELATED_LIMIT)
            .all(),
        ]
        add(sorted(rows, key=lambda row: _days_between(row_mapping_as_dict(row)["filing_date"], filed)))
    return list(found.values())


def agreement_page(deps: AgreementsDeps, agreement_uuid: str) -> dict[str, object] | None:
    """The page payload of one served agreement, or None."""
    row = (
        served_agreements_query(
            deps,
            *agreement_metadata_columns(deps),
            *_modified_columns(deps),
            _indexable_expr(deps).label("indexable"),
            deps.XML.xml.label("xml"),
        )
        .filter(deps.Agreements.agreement_uuid == agreement_uuid)
        .first()
    )
    if row is None:
        return None
    values = row_mapping_as_dict(cast(object, row))
    metadata = row_to_agreement_metadata(values)
    opening, outline = opening_and_outline(str(values["xml"] or ""))
    price_fields = [name for name in metadata if name.startswith("transaction_price_")]
    return {
        **with_industry_labels(metadata),
        **{name: to_float_or_none(metadata[name]) for name in price_fields},
        **{name: _iso_day(metadata[name]) for name in ("filing_date", "announce_date", "close_date")},
        "indexable": bool(values["indexable"]),
        "modified_date": _modified_date(values),
        "counsel": _counsel(deps, agreement_uuid),
        "opening": opening,
        "outline": outline,
        "related": _related(deps, metadata),
    }


@ttl_cached(AGREEMENT_PAGES_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def agreement_page_years(deps: AgreementsDeps) -> list[dict[str, object]]:
    """Filing years with their number of served agreements, newest first."""
    filing_date = deps.Agreements.filing_date
    year = func.substr(filing_date, 1, 4)
    rows = (
        served_agreements_query(deps, year.label("year"), func.count().label("agreements"))
        .filter(filing_date.is_not(None))
        .group_by(year)
        .all()
    )
    years: list[dict[str, object]] = [{"year": int(row.year), "count": int(row.agreements)} for row in rows]
    return sorted(years, key=lambda entry: cast(int, entry["year"]), reverse=True)


@ttl_cached(AGREEMENT_PAGES_TTL_SECONDS, key=_year_key, max_keys=4, require_dump=True)
def agreement_pages_of_year(deps: AgreementsDeps, year: int, /) -> list[dict[str, object]]:
    """Every served agreement filed in a year, newest first."""
    agreements = deps.Agreements
    rows = (
        served_agreements_query(
            deps,
            *_list_columns(deps),
            *_modified_columns(deps),
            _indexable_expr(deps).label("indexable"),
        )
        .filter(agreements.filing_date >= f"{year}-01-01", agreements.filing_date <= f"{year}-12-31")
        .order_by(desc(agreements.filing_date), asc(agreements.agreement_uuid))
        .all()
    )
    return [
        {
            **_list_item(row),
            "indexable": bool(row_mapping_as_dict(row)["indexable"]),
            "modified_date": _modified_date(row_mapping_as_dict(row)),
        }
        for row in rows
    ]


__all__ = [
    "AGREEMENT_PAGES_TTL_SECONDS",
    "MIN_INDEXABLE_SECTIONS",
    "OPENING_MAX_CHARS",
    "agreement_page",
    "agreement_page_years",
    "agreement_pages_of_year",
    "opening_and_outline",
]
