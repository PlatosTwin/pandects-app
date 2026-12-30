"""Standard company entities: which company each agreement's parties are.

A wrong merge is worse than a missed one. Identity comes from, in order:

1. The SEC registrant number (CIK) of the filing, when the filer's name is
   this party's name. A filing is filed by the target, the acquirer or a
   parent of either, so the side is never assumed.
2. The printed name, when other filings confirm exactly one CIK for it.
3. The printed name alone.

A name that two companies use (two CIKs, or the reviewed list below) never
joins them. Parties that carry it without a CIK of their own go to one row
flagged as a shared name, which is not one company.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

Side = Literal["target", "acquirer"]
SIDES: tuple[Side, Side] = ("target", "acquirer")
Method = Literal["filer", "filer_variant", "name_of_filer", "name", "shared_name"]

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
    }
)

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


def _parties(rows: Iterable[Mapping[str, object]]) -> tuple[list[_Party], list[tuple[str, Side, str]]]:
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
        confirmed = (
            _confirmed_filer([(side, position, name) for side, position, name, _ in named], filer_name)
            if cik
            else {}
        )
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
                )
            )
    return parties, skipped


def _names_to_leave_unmatched(parties: list[_Party], ciks_of_name: Mapping[str, set[int]]) -> set[str]:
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


def build_company_entities(rows: Iterable[Mapping[str, object]]) -> CompanyEntities:
    """Rows carry agreement_uuid, target, acquirer, filing_date and the filer's name and CIK."""
    parties, skipped = _parties(sorted(rows, key=lambda row: str(row["agreement_uuid"])))

    ciks_of_name: defaultdict[str, set[int]] = defaultdict(set)
    for party in parties:
        if party.cik:
            ciks_of_name[party.key].add(party.cik)

    name_only = _names_to_leave_unmatched(parties, ciks_of_name)

    links: list[PartyLink] = []
    # identity_key -> (filed date, company name) of every party linked to it.
    printed: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    cik_of: dict[str, int | None] = {}
    shared: set[str] = set()
    for party in parties:
        cik = party.cik
        method = party.method
        if method is None:
            found = set[int]() if party.key in name_only else ciks_of_name.get(party.key, set())
            if party.key in SHARED_NAME_KEYS or len(found) > 1:
                method = "shared_name"
            elif found:
                method = "name_of_filer"
                cik = next(iter(found))
            else:
                method = "name"
        if cik:
            identity = f"cik:{cik}"
        elif method == "shared_name":
            identity = f"shared:{party.key}"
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
