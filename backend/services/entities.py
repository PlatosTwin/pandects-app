"""Entity intel: one profile per law firm or company across all of its served deals.

Nothing here is stored. The index is built from the served agreements and their
counsel rows, and the route caches it per data release.

Identity is deliberately conservative, because a wrong merge is worse than a
missed one:

- A law firm is one ``counsel`` row. The ETL already folds its renames, variants
  and offices, and never folds across a merger.
- A company is one printed name, ignoring capitals, punctuation, a leading "The"
  and how the legal form is abbreviated. The legal form itself counts, so
  "AT&T Inc." and "AT&T Corp." stay apart.
- A company name that covers two companies gets no page: one that SEC filers
  registered under two or more registrant numbers, or one in
  ``AMBIGUOUS_COMPANY_KEYS``.

A target or acquirer field can list several parties, separated by ";". A company
earns a page from the deals that name it alone on a side, so that the parallel
funds of one buyer do not each get one. Its page then counts the listed deals
too. "Pfizer Inc. /Feed Additive Products/" is a business that Pfizer sold, and
it counts for Pfizer.

A deal is one target, acquirer and announcement date, however many filings it has.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from statistics import median
from typing import Any, Literal

from backend.core.deps import AgreementsDeps
from backend.core.runtime_utils import row_mapping_as_dict
from backend.services.agreements.listing import served_agreements_query

EntityKind = Literal["company", "firm"]
Side = Literal["target", "acquirer"]
SIDES: tuple[Side, Side] = ("target", "acquirer")

# An entity gets a page with this many deals, or with fewer when one of them is large.
MIN_DEALS = 5
MIN_DEALS_WITH_LARGE = 3
LARGE_DEAL_VALUE = 5_000_000_000.0

TOP_LIMIT = 8

# Names that two companies printed one after the other, or at the same time, found
# by reading each group's deals (2026-12-29). Registrant numbers do not catch
# them, because the party is often not the filer. These names get no page.
AMBIGUOUS_COMPANY_KEYS = frozenset(
    {
        "aetna inc",  # sold to ING in 2000; the spun-off health company took the name
        "energy transfer partners lp",  # Sunoco Logistics took the name in 2017
        "fidelity national financial inc",  # its title subsidiary took the name in 2006
        "first bancorp",  # North Carolina and Puerto Rico banks
        "gannett co inc",  # the old parent became TEGNA; the 2015 spin-off took the name
        "independent bank corp",  # Massachusetts and Michigan banks
        "nuance communications inc",  # ScanSoft took the name in 2005
        "sterling bancorp",  # Provident New York took the name in 2013
        "williams partners lp",  # Access Midstream took the name in 2015
    }
)

_LEGAL_FORM_WORDS = {
    "incorporated": "inc",
    "corporation": "corp",
    "company": "co",
    "limited": "ltd",
}
_SPACED_FORMS = (("l l c", "llc"), ("l p", "lp"), ("n v", "nv"), ("s a", "sa"), ("p l c", "plc"))


def _ascii_fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def company_key(name: str) -> str:
    """The grouping key of a printed company name. Empty when nothing is left."""
    text = _ascii_fold(name).replace("&", " and ")
    text = re.sub(r"['’]", "", text)
    text = re.sub(r"[\W_]+", " ", text).strip()
    text = re.sub(r"^the ", "", text)
    for spaced, joined in _SPACED_FORMS:
        if text.endswith(f" {spaced}"):
            text = f"{text[: -len(spaced)]}{joined}"
    return " ".join(_LEGAL_FORM_WORDS.get(word, word) for word in text.split())


# The business a company sold, printed after the target's name between slashes.
# "/Old/" marks a predecessor company and stays part of the name.
_SOLD_BUSINESS_RE = re.compile(r"\s+/(?![Oo]ld/)[^\s/].*/\s*$")


def company_parties(printed: str, side: Side) -> list[tuple[str, str]]:
    """Each party of a target or acquirer field, as (company name, printed part).

    As an acquirer, "Acme /Management/" or "Acme /Private Group/" is a buyer
    group, which is not Acme, so the slashes stay part of its name.
    """
    parties: list[tuple[str, str]] = []
    for part in printed.split(";"):
        part = part.strip()
        name = _SOLD_BUSINESS_RE.sub("", part).strip() if side == "target" else part
        if name:
            parties.append((name, part))
    return parties


def _slug(value: str) -> str:
    return re.sub(r"[\W_]+", "-", _ascii_fold(value)).strip("-")


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _cik(value: object) -> str:
    raw = str(value).strip() if value is not None else ""
    return str(int(raw)) if raw.isdigit() else ""


def _price(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(Decimal(str(value)))
    except (InvalidOperation, ValueError):
        return None


def _date(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text[:10] or None


def _year(filing_date: str | None) -> int | None:
    return int(filing_date[:4]) if filing_date and filing_date[:4].isdigit() else None


@dataclass
class Deal:
    agreement_uuid: str
    target: str
    acquirer: str
    filing_date: str | None
    announce_date: str | None
    value: float | None
    deal_type: str | None
    deal_status: str | None
    counsel: dict[Side, list[int]] = field(default_factory=lambda: {"target": [], "acquirer": []})

    @property
    def year(self) -> int | None:
        return _year(self.filing_date)

    def party(self, side: Side) -> str:
        return self.target if side == "target" else self.acquirer


@dataclass
class Entity:
    kind: EntityKind
    key: str
    slug: str
    name: str
    printed_names: list[str]
    # Every spelling the site may show, which is also what gets a link.
    link_names: list[str]
    # The side or sides this entity had in each of its deals.
    roles: dict[str, set[Side]]


@dataclass
class EntityIndex:
    deals: dict[str, Deal]
    companies: dict[str, Entity]
    firms: dict[str, Entity]
    # Printed name -> slug, for the links the site draws.
    company_names: dict[str, str]
    firm_names: dict[str, str]
    # Keys behind the links inside a profile.
    company_slug_by_key: dict[str, str]
    firm_by_id: dict[int, tuple[str, str | None]]


def _has_page(deal_values: Iterable[float | None]) -> bool:
    values = list(deal_values)
    if len(values) >= MIN_DEALS:
        return True
    return len(values) >= MIN_DEALS_WITH_LARGE and any(
        value is not None and value >= LARGE_DEAL_VALUE for value in values
    )


def _display_name(printed: Counter[str]) -> str:
    return min(printed, key=lambda name: (-printed[name], len(name), name))


def build_entity_index(
    agreement_rows: Iterable[Mapping[str, object]],
    counsel_rows: Iterable[Mapping[str, object]],
) -> EntityIndex:
    deals: dict[str, Deal] = {}
    deal_of_agreement: dict[str, str] = {}
    deal_by_identity: dict[tuple[str, str, str], str] = {}
    company_printed: dict[str, Counter[str]] = {}
    company_parts: dict[str, set[str]] = {}
    # The deals that name the company alone on a side, which earn it a page.
    company_alone: dict[str, set[str]] = {}
    company_roles: dict[str, dict[str, set[Side]]] = {}
    company_ciks: dict[str, set[str]] = {}

    # Ordered so that the agreement kept for a repeated deal never changes.
    for row in sorted(agreement_rows, key=lambda item: str(item["agreement_uuid"])):
        uuid = str(row["agreement_uuid"])
        target = _text(row.get("target"))
        acquirer = _text(row.get("acquirer"))
        announce_date = _date(row.get("announce_date"))
        value = _price(row.get("transaction_price_total"))
        target_key = company_key(target)
        acquirer_key = company_key(acquirer)

        identity = (
            (target_key, acquirer_key, announce_date)
            if target_key and acquirer_key and announce_date
            else None
        )
        deal_id = deal_by_identity.get(identity) if identity else None
        if deal_id is None:
            deal_id = uuid
            deals[deal_id] = Deal(
                agreement_uuid=uuid,
                target=target,
                acquirer=acquirer,
                filing_date=_date(row.get("filing_date")),
                announce_date=announce_date,
                value=value,
                deal_type=_text(row.get("deal_type")) or None,
                deal_status=_text(row.get("deal_status")) or None,
            )
            if identity:
                deal_by_identity[identity] = deal_id
        elif value is not None:
            deals[deal_id].value = max(value, deals[deal_id].value or value)
        deal_of_agreement[uuid] = deal_id

        filer_key = company_key(_text(row.get("filing_company_name")))
        cik = _cik(row.get("filing_company_cik"))
        fields: tuple[tuple[Side, str], ...] = (("target", target), ("acquirer", acquirer))
        for side, printed in fields:
            parties = company_parties(printed, side)
            for name, part in parties:
                key = company_key(name)
                if not key:
                    continue
                company_printed.setdefault(key, Counter())[name] += 1
                company_parts.setdefault(key, set()).add(part)
                company_roles.setdefault(key, {}).setdefault(deal_id, set()).add(side)
                if len(parties) == 1:
                    company_alone.setdefault(key, set()).add(deal_id)
                if cik and filer_key == key:
                    company_ciks.setdefault(key, set()).add(cik)

    firm_names: dict[int, tuple[str, str]] = {}
    firm_printed: dict[int, set[str]] = {}
    firm_roles: dict[int, dict[str, set[Side]]] = {}
    for row in counsel_rows:
        deal_id = deal_of_agreement.get(str(row["agreement_uuid"]))
        side = str(row["side"])
        if deal_id is None or side not in SIDES:
            continue
        counsel_id = int(str(row["counsel_id"]))
        name = _text(row.get("canonical_name"))
        if not name:
            continue
        firm_names[counsel_id] = (name, _text(row.get("canonical_name_normalized")) or name)
        printed = firm_printed.setdefault(counsel_id, set())
        printed.update(value for value in (name, _text(row.get("raw_name"))) if value)
        firm_roles.setdefault(counsel_id, {}).setdefault(deal_id, set()).add(side)
        listed = deals[deal_id].counsel[side]
        if counsel_id not in listed:
            listed.append(counsel_id)

    companies: dict[str, Entity] = {}
    company_slug_by_key: dict[str, str] = {}
    for key in sorted(company_roles):
        roles = company_roles[key]
        if key in AMBIGUOUS_COMPANY_KEYS or len(company_ciks.get(key, ())) > 1:
            continue
        if not _has_page(deals[deal_id].value for deal_id in company_alone.get(key, ())):
            continue
        slug = _unused_slug(_slug(key), companies)
        if not slug:
            continue
        printed = company_printed[key]
        companies[slug] = Entity(
            kind="company",
            key=key,
            slug=slug,
            name=_display_name(printed),
            printed_names=sorted(printed),
            link_names=sorted(set(printed) | company_parts[key]),
            roles=roles,
        )
        company_slug_by_key[key] = slug

    firms: dict[str, Entity] = {}
    firm_by_id: dict[int, tuple[str, str | None]] = {
        counsel_id: (name, None) for counsel_id, (name, _) in firm_names.items()
    }
    for counsel_id in sorted(firm_roles):
        roles = firm_roles[counsel_id]
        if not _has_page(deals[deal_id].value for deal_id in roles):
            continue
        name, normalized = firm_names[counsel_id]
        slug = _unused_slug(_slug(normalized), firms)
        if not slug:
            continue
        firms[slug] = Entity(
            kind="firm",
            key=str(counsel_id),
            slug=slug,
            name=name,
            printed_names=sorted(firm_printed[counsel_id]),
            link_names=sorted(firm_printed[counsel_id]),
            roles=roles,
        )
        firm_by_id[counsel_id] = (name, slug)

    return EntityIndex(
        deals=deals,
        companies=companies,
        firms=firms,
        company_names=_name_links(companies.values()),
        firm_names=_name_links(firms.values()),
        company_slug_by_key=company_slug_by_key,
        firm_by_id=firm_by_id,
    )


def _unused_slug(base: str, taken: Mapping[str, object]) -> str:
    if not base or base not in taken:
        return base
    number = 2
    while f"{base}-{number}" in taken:
        number += 1
    return f"{base}-{number}"


def _name_links(entities: Iterable[Entity]) -> dict[str, str]:
    """Printed name -> slug, leaving out a name that two entities share."""
    slugs: dict[str, set[str]] = {}
    for entity in entities:
        for name in entity.link_names:
            slugs.setdefault(name, set()).add(entity.slug)
    return {name: next(iter(found)) for name, found in sorted(slugs.items()) if len(found) == 1}


def load_entity_index(deps: AgreementsDeps) -> EntityIndex:
    agreements = deps.Agreements
    columns = [
        getattr(agreements, name).label(name)
        for name in (
            "agreement_uuid",
            "target",
            "acquirer",
            "filing_company_name",
            "filing_company_cik",
            "filing_date",
            "announce_date",
            "transaction_price_total",
            "deal_type",
            "deal_status",
        )
    ]
    agreement_rows = [
        row_mapping_as_dict(row) for row in served_agreements_query(deps, *columns).all()
    ]
    links = deps.AgreementCounsel
    counsel = deps.Counsel
    counsel_rows = [
        row_mapping_as_dict(row)
        for row in deps.db.session.query(
            links.agreement_uuid.label("agreement_uuid"),
            links.side.label("side"),
            links.raw_name.label("raw_name"),
            links.counsel_id.label("counsel_id"),
            counsel.canonical_name.label("canonical_name"),
            counsel.canonical_name_normalized.label("canonical_name_normalized"),
        )
        .join(counsel, counsel.counsel_id == links.counsel_id)
        .order_by(links.agreement_uuid, links.side, links.position)
        .all()
    ]
    return build_entity_index(agreement_rows, counsel_rows)


def entity_names_payload(index: EntityIndex | None) -> dict[str, object]:
    return {
        "min_deals": MIN_DEALS,
        "min_deals_with_large": MIN_DEALS_WITH_LARGE,
        "large_deal_value": LARGE_DEAL_VALUE,
        "companies": index.company_names if index else {},
        "firms": index.firm_names if index else {},
    }


class _Tally:
    """Counts deals per named thing and remembers the latest year of each."""

    def __init__(self) -> None:
        self.deals: dict[str, set[str]] = {}
        self.names: dict[str, Counter[str]] = {}
        self.latest: dict[str, int] = {}

    def add(self, key: str, name: str, deal: Deal) -> None:
        self.deals.setdefault(key, set()).add(deal.agreement_uuid)
        self.names.setdefault(key, Counter())[name] += 1
        self.latest[key] = max(self.latest.get(key, 0), deal.year or 0)

    def top(self, slug_of: Callable[[str], str | None]) -> list[dict[str, object]]:
        ranked = sorted(
            self.deals,
            key=lambda key: (-len(self.deals[key]), -self.latest[key], _display_name(self.names[key])),
        )
        return [
            {
                "name": _display_name(self.names[key]),
                "slug": slug_of(key),
                "deal_count": len(self.deals[key]),
            }
            for key in ranked[:TOP_LIMIT]
        ]

    def __len__(self) -> int:
        return len(self.deals)


def entity_profile_payload(
    index: EntityIndex, *, kind: EntityKind, slug: str
) -> dict[str, Any] | None:
    entity = (index.firms if kind == "firm" else index.companies).get(slug)
    if entity is None:
        return None

    deals = sorted(
        (index.deals[deal_id] for deal_id in entity.roles),
        key=lambda deal: (deal.filing_date or "", deal.agreement_uuid),
        reverse=True,
    )
    values = [deal.value for deal in deals if deal.value is not None]
    years: dict[int, dict[str, int | float]] = {}
    parties = _Tally()
    own_counsel = _Tally()
    other_counsel = _Tally()

    def firm_slug(key: str) -> str | None:
        return index.firm_by_id[int(key)][1]

    for deal in deals:
        roles = entity.roles[deal.agreement_uuid]
        if deal.year is not None:
            bucket = years.setdefault(
                deal.year,
                {"target": 0, "acquirer": 0, "deals": 0, "reported_count": 0, "reported_value": 0.0},
            )
            bucket["deals"] += 1
            for side in roles:
                bucket[side] += 1
            if deal.value is not None:
                bucket["reported_count"] += 1
                bucket["reported_value"] += deal.value
        for side in roles:
            opposite: Side = "acquirer" if side == "target" else "target"
            # A firm's parties are its clients; a company's are the other side.
            listed: Side = side if kind == "firm" else opposite
            for name, _part in company_parties(deal.party(listed), listed):
                key = company_key(name)
                if key and not (kind == "company" and key == entity.key):
                    parties.add(key, name, deal)
            if kind == "company":
                for counsel_id in deal.counsel[side]:
                    own_counsel.add(str(counsel_id), index.firm_by_id[counsel_id][0], deal)
            for counsel_id in deal.counsel[opposite]:
                if kind == "company" or str(counsel_id) != entity.key:
                    other_counsel.add(str(counsel_id), index.firm_by_id[counsel_id][0], deal)

    year_range = range(min(years), max(years) + 1) if years else range(0)
    empty_year = {"target": 0, "acquirer": 0, "deals": 0, "reported_count": 0, "reported_value": 0.0}
    largest = max((deal for deal in deals if deal.value is not None), key=lambda d: d.value or 0, default=None)

    return {
        "kind": kind,
        "slug": entity.slug,
        "name": entity.name,
        "printed_names": entity.printed_names,
        "deal_count": len(deals),
        "target_count": sum("target" in entity.roles[d.agreement_uuid] for d in deals),
        "acquirer_count": sum("acquirer" in entity.roles[d.agreement_uuid] for d in deals),
        "value": {
            "reported_count": len(values),
            "total": sum(values) if values else None,
            "median": median(values) if values else None,
            "largest": largest.value if largest else None,
            "largest_agreement_uuid": largest.agreement_uuid if largest else None,
        },
        "years": [{"year": year, **years.get(year, empty_year)} for year in year_range],
        "parties": parties.top(index.company_slug_by_key.get),
        "party_count": len(parties),
        "counsel": own_counsel.top(firm_slug),
        "counsel_count": len(own_counsel),
        "opposing_counsel": other_counsel.top(firm_slug),
        "opposing_counsel_count": len(other_counsel),
        "deals": [_deal_row(index, entity, deal) for deal in deals],
    }


def _deal_row(index: EntityIndex, entity: Entity, deal: Deal) -> dict[str, Any]:
    return {
        "agreement_uuid": deal.agreement_uuid,
        "year": deal.year,
        "filing_date": deal.filing_date,
        "target": deal.target,
        "acquirer": deal.acquirer,
        "value": deal.value,
        "deal_type": deal.deal_type,
        "deal_status": deal.deal_status,
        "roles": [side for side in SIDES if side in entity.roles[deal.agreement_uuid]],
        "target_counsel": [index.firm_by_id[i][0] for i in deal.counsel["target"]],
        "acquirer_counsel": [index.firm_by_id[i][0] for i in deal.counsel["acquirer"]],
    }
