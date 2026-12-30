"""Standard company entities: which company each agreement's parties are.

A wrong merge is worse than a missed one. Identity comes from, in order:

1. The SEC registrant number (CIK) of the filing, when the filer's name is
   this party's name. A filing is filed by the target, the acquirer or a
   parent of either, so the side is never assumed.
2. The printed name, when other filings confirm exactly one CIK for it.
3. The printed name alone.

The printed name is not proof when two companies used it, or may have. Such a
name joins nothing: each party that carries it without a CIK of its own gets
its own row, so no consumer can merge them by mistake. The signs are:

- two CIKs, or the reviewed list below;
- it was sold as a whole company, and a later deal with a different company
  carries it again;
- one CIK for it would put both sides of a deal under one company;
- it reads as a bank's name and the party is a target. Small banks in different
  states share names, and buyers that file under their own CIK do not need this.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

Side = Literal["target", "acquirer"]
SIDES: tuple[Side, Side] = ("target", "acquirer")
Method = Literal["filer", "filer_variant", "filer_former", "name_of_filer", "name", "shared_name"]

# The identity_key column is this wide. A longer name is a list of parties that
# was not split, so it is left out and reported.
MAX_KEY_LENGTH = 590

# Names that two companies printed one after the other, or at the same time, found
# by reading each group's deals (2026-12-29). A data refresh can bring a new one
# that registrant numbers do not catch: add it here.
SHARED_NAME_KEYS = frozenset(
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
        "hostess brands inc",  # the old company sold its assets in 2013 and wound down
    }
)

# Read deal by deal and found to be one company (2026-12-29), so neither "carried
# again after a sale" nor a bank-like name on a target makes the name unsafe.
CONTINUING_NAME_KEYS = frozenset(
    {
        "alexion pharmaceuticals inc",
        "alltel corp",
        "aramark corp",
        "banzai international inc",
        "buckeye partners lp",
        "calpine corp",
        "centerstate bank corp",
        "chart industries inc",
        "dell inc",
        "desktop metal inc",
        "first data corp",
        "first niagara financial group inc",
        "ihs markit ltd",
        "independent bank group inc",
        "mercantile bankshares corp",
        "pacific premier bancorp inc",
        "peoples united financial inc",
        "piedmont natural gas co inc",
        "proofpoint inc",
        "ralcorp holdings inc",
        "select medical corp",
        "smithfield foods inc",
        "southern union co",
        "sprint corp",
        "staples inc",
        "susquehanna bancshares inc",
        "t mobile usa inc",
        "targa resources partners lp",
        "valspar corp",
        "west corp",
    }
)

_BANK_NAME_RE = re.compile(r"\b(?:banc|bancorp|bancorporation|bancshares|bank|bankshares|financial|savings)\b")
_LEGAL_FORM_WORDS = {
    "incorporated": "inc",
    "corporation": "corp",
    "company": "co",
    "limited": "ltd",
}
_SPACED_FORMS = (("l l c", "llc"), ("l p", "lp"), ("n v", "nv"), ("s a", "sa"), ("p l c", "plc"))
# The business a company sold, printed after the target's name between slashes.
# "/Old/" marks a predecessor company and stays part of the name.
_SOLD_BUSINESS_RE = re.compile(r"\s+/(?![Oo]ld/)[^\s/].*/\s*$")
# The tag SEC appends to a registrant's name: a state ("/DE/", "/MA") or "/NEW/".
_STATE_TAG_RE = re.compile(r"\s*[/\\](?:[A-Za-z]{2,3})[/\\]?\s*$")
_SINGLE_LETTERS_RE = re.compile(r"\b(?:[a-z0-9] )+[a-z0-9]\b")


def name_key(name: str) -> str:
    """The grouping key of a printed company name. Empty when nothing is left.

    Capitals, punctuation, accents, a leading "The" and the spelling of the
    legal form do not count. The legal form itself does, so "AT&T Inc." and
    "AT&T Corp." stay apart.
    """
    decomposed = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()
    text = text.replace("&", " and ")
    text = re.sub(r"['’]", "", text)
    text = re.sub(r"[\W_]+", " ", text).strip()
    text = re.sub(r"^the ", "", text)
    for spaced, joined in _SPACED_FORMS:
        if text.endswith(f" {spaced}"):
            text = f"{text[: -len(spaced)]}{joined}"
    return " ".join(_LEGAL_FORM_WORDS.get(word, word) for word in text.split())


def _variant_key(name: str) -> str:
    """A looser key, used only to compare one filing's filer with its own parties."""
    key = name_key(_STATE_TAG_RE.sub("", name.strip()))
    return _SINGLE_LETTERS_RE.sub(lambda match: match.group(0).replace(" ", ""), key)


def split_parties(value: object, side: Side) -> list[tuple[str, str]]:
    """Each party of a target or acquirer field, as (company name, printed part).

    ";" separates parties. As a target, "Acme /Widget Business/" is a business
    that Acme sold, and its company is Acme. As an acquirer, "Acme /Management/"
    or "Acme /Private Group/" is a buyer group, which is not Acme.
    """
    if not isinstance(value, str):
        return []
    parties: list[tuple[str, str]] = []
    for part in value.split(";"):
        part = part.strip()
        name = _SOLD_BUSINESS_RE.sub("", part).strip() if side == "target" else part
        if name:
            parties.append((name, part))
    return parties


@dataclass(frozen=True)
class Company:
    identity_key: str
    name: str
    cik: int | None
    is_shared_name: bool


@dataclass(frozen=True)
class PartyLink:
    agreement_uuid: str
    side: Side
    position: int
    raw_name: str
    identity_key: str
    method: Method
    filer_cik: int | None
    filer_name: str | None


@dataclass(frozen=True)
class CompanyEntities:
    companies: dict[str, Company]
    links: list[PartyLink]
    # Party names with no usable key, as (agreement_uuid, side, name).
    skipped: list[tuple[str, Side, str]]


@dataclass(frozen=True)
class _Party:
    agreement_uuid: str
    side: Side
    position: int
    name: str
    raw_name: str
    key: str
    filed: str
    cik: int | None
    method: Method | None
    filer_name: str | None
    # The target itself: one party, and not a business that it sold.
    whole_target: bool
    # Sold as a whole company in this deal, unless the deal did not close.
    sold: bool
    counterparties: frozenset[str]


def _cik(value: object) -> int | None:
    raw = str(value).strip() if value is not None else ""
    return int(raw) if raw.isdigit() and int(raw) > 0 else None


def _confirmed_filer(
    parties: list[tuple[Side, int, str]], filer_name: str
) -> dict[tuple[Side, int], Method]:
    """The parties of one filing whose name is the filer's name, all on one side."""
    exact = name_key(filer_name)
    variant = _variant_key(filer_name)
    if not variant:
        return {}
    found: dict[tuple[Side, int], Method] = {}
    for side, position, name in parties:
        if exact and name_key(name) == exact:
            found[(side, position)] = "filer"
        elif _variant_key(name) == variant:
            found[(side, position)] = "filer_variant"
    # A name printed on both sides does not say which of them filed.
    return found if len({side for side, _ in found}) == 1 else {}


def sec_names_by_cik(lines: Iterable[str], ciks: Collection[int]) -> dict[int, set[str]]:
    """Every name SEC lists for each of `ciks`, as comparison keys.

    `lines` is SEC's cik-lookup-data.txt ("NAME:0000123456:"), which keeps the
    former names of a registrant. Other numbers are skipped.
    """
    names: defaultdict[int, set[str]] = defaultdict(set)
    for line in lines:
        fields = line.rstrip("\n").rsplit(":", 2)
        if len(fields) != 3 or not fields[1].isdigit() or int(fields[1]) not in ciks:
            continue
        key = _variant_key(fields[0])
        if key:
            names[int(fields[1])].add(key)
    return dict(names)


def filing_ciks(rows: Iterable[Mapping[str, object]]) -> set[int]:
    return {cik for row in rows if (cik := _cik(row.get("filing_company_cik")))}


def _former_name_parties(
    parties: list[tuple[Side, int, str]], known_names: Collection[str]
) -> dict[tuple[Side, int], Method]:
    """The parties of one filing whose name the filer once had, all on one side."""
    found: dict[tuple[Side, int], Method] = {
        (side, position): "filer_former"
        for side, position, name in parties
        if _variant_key(name) in known_names
    }
    return found if len({side for side, _ in found}) == 1 else {}


def _parties(
    rows: Iterable[Mapping[str, object]], sec_names: Mapping[int, Collection[str]]
) -> tuple[list[_Party], list[tuple[str, Side, str]]]:
    parties: list[_Party] = []
    skipped: list[tuple[str, Side, str]] = []
    for row in rows:
        uuid = str(row["agreement_uuid"])
        named: list[tuple[Side, int, str, str]] = [
            (side, position, name, part)
            for side in SIDES
            for position, (name, part) in enumerate(split_parties(row.get(side), side))
        ]
        filer_name = str(row.get("filing_company_name") or "").strip()
        cik = _cik(row.get("filing_company_cik"))
        confirmed: dict[tuple[Side, int], Method] = {}
        if cik:
            names_of: list[tuple[Side, int, str]] = [(side, position, name) for side, position, name, _ in named]
            confirmed = _confirmed_filer(names_of, filer_name) or _former_name_parties(
                names_of, sec_names.get(cik, ())
            )
        closed = str(row.get("deal_status") or "complete") == "complete"
        sale = closed and row.get("deal_type") != "asset_acquisition"
        targets = sum(side == "target" for side, _, _, _ in named)
        for side, position, name, part in named:
            key = name_key(name)
            if not key or len(key) > MAX_KEY_LENGTH:
                skipped.append((uuid, side, name))
                continue
            method = confirmed.get((side, position))
            parties.append(
                _Party(
                    agreement_uuid=uuid,
                    side=side,
                    position=position,
                    name=name[:1024],
                    raw_name=part[:1024],
                    key=key,
                    filed=str(row.get("filing_date") or "")[:10],
                    cik=cik if method else None,
                    method=method,
                    filer_name=filer_name[:1024] if method else None,
                    whole_target=side == "target" and targets == 1 and part == name,
                    sold=sale and side == "target" and targets == 1 and part == name,
                    counterparties=frozenset(name_key(other) for s, _, other, _ in named if s != side),
                )
            )
    return parties, skipped


def _days_between(first: str, later: str) -> int:
    try:
        return (date.fromisoformat(later) - date.fromisoformat(first)).days
    except ValueError:
        return 0


def _names_reused_after_a_sale(parties: list[_Party]) -> set[str]:
    """Names sold as a whole company that a different deal carries over a year later."""
    by_key: defaultdict[str, list[_Party]] = defaultdict(list)
    for party in parties:
        by_key[party.key].append(party)
    return {
        key
        for key, group in by_key.items()
        for sale in group
        if sale.sold
        and any(
            _days_between(sale.filed, later.filed) > 365 and not later.counterparties & sale.counterparties
            for later in group
        )
    }


def _names_on_both_sides(parties: list[_Party], ciks_of_name: Mapping[str, set[int]]) -> set[str]:
    """Names whose one CIK would put both sides of a deal under one company.

    That happens when a buyer later took its target's name under its own CIK
    (a SPAC merger, or ConnectOne). The name then belongs to two companies.
    """
    by_agreement: defaultdict[str, list[_Party]] = defaultdict(list)
    for party in parties:
        by_agreement[party.agreement_uuid].append(party)
    names: set[str] = set()
    for group in by_agreement.values():
        matched: list[tuple[_Party, int]] = []
        for party in group:
            found = ciks_of_name.get(party.key, set())
            cik = party.cik or (next(iter(found)) if len(found) == 1 else None)
            if cik:
                matched.append((party, cik))
        for side in SIDES:
            others = {cik for party, cik in matched if party.side != side}
            names.update(party.key for party, cik in matched if party.side == side and not party.cik and cik in others)
    return names


def build_company_entities(
    rows: Iterable[Mapping[str, object]], sec_names: Mapping[int, Collection[str]] | None = None
) -> CompanyEntities:
    """Rows carry agreement_uuid, target, acquirer, filing_date and the filer's name and CIK.

    `sec_names` (see `sec_names_by_cik`) also links a party that the filer of its
    deal was once called.
    """
    parties, skipped = _parties(sorted(rows, key=lambda row: str(row["agreement_uuid"])), sec_names or {})

    ciks_of_name: defaultdict[str, set[int]] = defaultdict(set)
    for party in parties:
        if party.cik:
            ciks_of_name[party.key].add(party.cik)

    unsafe = (
        SHARED_NAME_KEYS
        | {key for key, ciks in ciks_of_name.items() if len(ciks) > 1}
        | (_names_reused_after_a_sale(parties) - CONTINUING_NAME_KEYS)
        | _names_on_both_sides(parties, ciks_of_name)
    )

    links: list[PartyLink] = []
    # identity_key -> (filed date, company name) of every party linked to it.
    printed: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    cik_of: dict[str, int | None] = {}
    shared: set[str] = set()
    for party in parties:
        cik = party.cik
        method = party.method
        if method is None:
            found = ciks_of_name.get(party.key, set())
            lone_bank = (
                party.whole_target
                and _BANK_NAME_RE.search(party.key)
                and party.key not in CONTINUING_NAME_KEYS
            )
            if party.key in unsafe or lone_bank:
                method = "shared_name"
            elif found:
                method = "name_of_filer"
                cik = next(iter(found))
            else:
                method = "name"
        if cik:
            identity = f"cik:{cik}"
        elif method == "shared_name":
            identity = f"party:{party.agreement_uuid}:{party.side}:{party.position}"
            shared.add(identity)
        else:
            identity = f"name:{party.key}"
        cik_of[identity] = cik
        printed[identity].append((party.filed, party.name))
        links.append(
            PartyLink(
                agreement_uuid=party.agreement_uuid,
                side=party.side,
                position=party.position,
                raw_name=party.raw_name,
                identity_key=identity,
                method=method,
                filer_cik=cik,
                filer_name=party.filer_name,
            )
        )

    companies = {
        identity: Company(
            identity_key=identity,
            # The name printed on the latest filing, so a rename shows the current name.
            name=max(names)[1],
            cik=cik_of[identity],
            is_shared_name=identity in shared,
        )
        for identity, names in printed.items()
    }
    return CompanyEntities(companies=companies, links=links, skipped=skipped)
