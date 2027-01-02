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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Literal

from etl.domain.going_public import (
    EARLIER_NAMES,
    NOT_SHELLS,
    OTHER_SHELLS,
    OWN_NUMBER_DEALS,
    REVERSE_MERGERS,
    SAME_BUSINESS_CIKS,
    SPAC_NAME_RE,
)
from etl.domain.same_company import SAME_COMPANY, SAME_RECORDS

Side = Literal["target", "acquirer"]
SIDES: tuple[Side, Side] = ("target", "acquirer")
Method = Literal["filer", "filer_variant", "filer_former", "successor", "name_of_filer", "name", "shared_name", "joined"]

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
        "actavis inc",  # Watson bought Actavis and took its name
        "dynegy inc",  # an Illinois company, then a Delaware one
        "fidelity bank",  # a Louisiana bank and a North Carolina bank
        "phone com inc",  # a 2000 software company and a later telephone company
        "six flags entertainment corp",  # the company formed with Cedar Fair took the name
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
_STATE_TAG_RE = re.compile(r"\s*[/\\]\s*(?:[A-Za-z]{2,3})\s*[/\\]?\s*$")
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
    # Listed joins that match no row, to be read again.
    unmatched_joins: list[str]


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
    # An acquirer "Acme /Management/" or "/Private Group/": the buyers of one deal.
    buyer_group: bool
    # The CIK of a filer whose name is close to this party's, without being it.
    near_filer_cik: int | None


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


# A name the filer of a deal once had, or later took, for the same company. Read one
# by one from SEC's name list (2026-12-29). The list itself cannot be trusted for
# this: it has no dates, so it also matches a subsidiary with its parent's name.
_REVIEWED_FORMER_NAMES: tuple[tuple[str, int], ...] = (
    ("500.com Ltd.", 1517496),
    ("A.M. Castle & Co.", 18172),
    ("ACE Convergence Acquisition Corp.", 1813658),
    ("AGBA Acquisition Ltd.", 1769624),
    ("Arthur J. Gallagher & Co.", 354190),
    ("Aspen-1 Acquisition Inc.", 1918080),
    ("Axonics Modulation Technologies, Inc.", 1603756),
    ("Bob Evans Farms, Inc.", 33769),
    ("Bunge Ltd.", 1144519),
    ("CA, Inc.", 356028),
    ("Colorado Interstate Gas Co. LLC", 200155),
    ("Comverse, Inc.", 1549872),
    ("Cross Country, Inc.", 1141103),
    ("CryoLife, Inc.", 784199),
    ("The E.W. Scripps Co.", 832428),
    ("Eli Lilly & Co.", 59478),
    ("Energy XXI (Bermuda) Ltd.", 1343719),
    ("Exodus Communications, Inc.", 1013740),
    ("FL2021-001, Inc.", 1847367),
    ("Flame Acquisition Corp.", 1831481),
    ("GigCapital5, Inc.", 1844505),
    ("Helix Acquisition Corp. II", 1869105),
    ("Herman Miller, Inc.", 66382),
    ("Hess Midstream Operations LP", 1619739),
    ("Hometown International, Inc.", 1632081),
    ("IE PubCo Inc.", 1866175),
    ("Icanic Brands Company Inc.", 1711141),
    ("Inter-Tel (Delaware), Inc.", 350066),
    ("JDEV Acquisition Corp.", 2108121),
    ("The J. M. Smucker Co.", 91419),
    ("Onconova Therapeutics, Inc.", 1130598),
    ("Parasol Investments Corp.", 1817760),
    ("Parc Investments, Inc.", 1828805),
    ("Petrocorp Inc.", 1393044),
    ("Pinnacor, Inc.", 1106917),
    ("R.R. Donnelley & Sons Co.", 29669),
    ("Retrophin, Inc.", 1438533),
    ("SCA Acquisition Holdings, LLC", 1743907),
    ("SMART Modular Technologies (WWH), Inc.", 1326973),
    ("Savvy Business Support, Inc.", 1492617),
    ("Skyworks Solutions, Inc.", 4127),
    ("Sterling Chemicals, Inc.", 1014669),
    ("Venetian-1 Acquisition Corp.", 1900520),
    ("Viavi Solutions, Inc.", 912093),
    ("Watson Pharmaceuticals, Inc.", 884629),
    ("Westlake Chemical Corp.", 1262823),
    ("Woodward, Inc.", 108312),
)
FORMER_NAMES = frozenset((_variant_key(name), cik) for name, cik in _REVIEWED_FORMER_NAMES)


# (agreement uuid, name key) read as another company than the one its name or the
# filer's number points at: a subsidiary that had the name its parent has or takes.
_OWN_ROW_PARTIES = frozenset(
    {
        ("5509503d-84d2-533b-aaa1-b96073eebc98", "blade urban air mobility inc"),
        ("91820ee1-1650-5781-98b3-36d6796bf79d", "singing machine co inc"),
        ("9f21f483-938e-55c6-8f80-de1465e5f037", "acxiom corp"),
        ("26280762-ddea-52c6-af45-84d5c2a6ee18", "dominion energy inc"),
        ("28b5dff7-b7a3-5edf-95c6-57453f9e1c0a", "kustom entertainment inc"),
        ("a23bdbc9-052f-511a-a8a0-12ace4157432", "gresham worldwide inc"),
        ("a3f48f73-8aae-5153-b576-1593d9342c67", "majesco entertainment co"),
        ("f55f40c6-a99b-56cb-b121-e7653e10ec23", "ault alliance inc"),
    }
)


def _former_name_parties(parties: list[tuple[Side, int, str]], cik: int) -> dict[tuple[Side, int], Method]:
    """The parties of one filing under a reviewed former name of its filer, on one side."""
    found: dict[tuple[Side, int], Method] = {
        (side, position): "filer_former"
        for side, position, name in parties
        if (_variant_key(name), cik) in FORMER_NAMES
    }
    return found if len({side for side, _ in found}) == 1 else {}


_OTHER_SHELL_KEYS = frozenset(_variant_key(name) for name in OTHER_SHELLS)


_NOT_SHELL_KEYS = frozenset(_variant_key(name) for name in NOT_SHELLS)


def _is_shell_name(name: str) -> bool:
    if _variant_key(name) in _NOT_SHELL_KEYS:
        return False
    return bool(SPAC_NAME_RE.search(name)) or _variant_key(name) in _OTHER_SHELL_KEYS


def _filing_parties(row: Mapping[str, object]) -> list[tuple[Side, int, str, str]]:
    """(side, position, name, part) of every party of one agreement."""
    return [
        (side, position, name, part)
        for side in SIDES
        for position, (name, part) in enumerate(split_parties(row.get(side), side))
    ]


def _confirmations(
    named: list[tuple[Side, int, str, str]], filer_name: str, cik: int | None
) -> dict[tuple[Side, int], Method]:
    if not cik:
        return {}
    names_of: list[tuple[Side, int, str]] = [(side, position, name) for side, position, name, _ in named]
    return _confirmed_filer(names_of, filer_name) or _former_name_parties(names_of, cik)


def _closed(row: Mapping[str, object]) -> bool:
    return str(row.get("deal_status") or "complete") == "complete"


def _going_public(
    rows: list[Mapping[str, object]],
) -> tuple[set[tuple[str, int]], dict[str, tuple[Side, str]]]:
    """The old companies, as (name key, filer number), and each deal's business.

    After these deals the filer number stands for the business, so no party with
    an old company's name takes it (see `etl.domain.going_public`).
    """
    old: set[tuple[str, int]] = {(name_key(name), cik) for name, cik in EARLIER_NAMES}
    found: list[tuple[str, int, Side, str]] = []
    # The numbers a name files under, each with the deals that show it.
    filed_as: defaultdict[str, defaultdict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in rows:
        cik = _cik(row.get("filing_company_cik"))
        named = _filing_parties(row)
        confirmed = _confirmations(named, str(row.get("filing_company_name") or "").strip(), cik)
        for side, position, name, _ in named:
            if cik and (side, position) in confirmed:
                filed_as[name_key(name)][SAME_BUSINESS_CIKS.get(cik, cik)].add(str(row["agreement_uuid"]))
    for row in rows:
        uuid = str(row["agreement_uuid"])
        cik = _cik(row.get("filing_company_cik"))
        if not cik or not _closed(row):
            continue
        named = _filing_parties(row)
        old_side: Side | None = REVERSE_MERGERS.get(uuid)
        if old_side is None:
            confirmed = _confirmations(named, str(row.get("filing_company_name") or "").strip(), cik)
            if any(side == "acquirer" and (side, position) in confirmed and _is_shell_name(name)
                   for side, position, name, _ in named):
                old_side = "acquirer"
        if old_side is None:
            continue
        old.update((name_key(name), cik) for side, _, name, _ in named if side == old_side)
        others = [name_key(name) for side, _, name, part in named if side != old_side and part == name]
        # A seller of assets, or of one business, does not become the public company.
        if len(others) != 1 or uuid in OWN_NUMBER_DEALS or row.get("deal_type") == "asset_acquisition":
            continue
        # A new holding company files under its own number. Where the business
        # files under another number elsewhere, this one does not stand for it.
        numbers = filed_as.get(others[0], {})
        own = SAME_BUSINESS_CIKS.get(cik, cik)
        if any(number != own and deals - {uuid} for number, deals in numbers.items()):
            continue
        found.append((uuid, cik, "target" if old_side == "acquirer" else "acquirer", others[0]))
    # A shell that bought two businesses does not say which of them its number is.
    names_of_cik: defaultdict[int, set[str]] = defaultdict(set)
    for _, cik, _, key in found:
        if (key, cik) not in old:
            names_of_cik[cik].add(key)
    return old, {uuid: (side, key) for uuid, cik, side, key in found if len(names_of_cik[cik]) == 1}


def _parties(rows: list[Mapping[str, object]]) -> tuple[list[_Party], list[tuple[str, Side, str]]]:
    old_companies, businesses = _going_public(rows)
    parties: list[_Party] = []
    skipped: list[tuple[str, Side, str]] = []
    for row in rows:
        uuid = str(row["agreement_uuid"])
        named = _filing_parties(row)
        filer_name = str(row.get("filing_company_name") or "").strip()
        cik = _cik(row.get("filing_company_cik"))
        confirmed = _confirmations(named, filer_name, cik)
        closed = _closed(row)
        sale = closed and row.get("deal_type") != "asset_acquisition"
        targets = sum(side == "target" for side, _, _, _ in named)
        filer_key = _variant_key(filer_name)
        for side, position, name, part in named:
            key = name_key(name)
            if not key or len(key) > MAX_KEY_LENGTH:
                skipped.append((uuid, side, name))
                continue
            method = confirmed.get((side, position))
            party_cik = cik if method else None
            party_filer = filer_name[:1024] if method else None
            became_public = businesses.get(uuid) == (side, key)
            if cik and (key, cik) in old_companies:
                method, party_cik, party_filer = "name", None, None
            elif became_public:
                method, party_cik, party_filer = "successor", cik, filer_name[:1024]
            parties.append(
                _Party(
                    agreement_uuid=uuid,
                    side=side,
                    position=position,
                    name=name[:1024],
                    raw_name=part[:1024],
                    key=key,
                    filed=str(row.get("filing_date") or "")[:10],
                    cik=party_cik,
                    method=method,
                    filer_name=party_filer,
                    whole_target=side == "target" and targets == 1 and part == name,
                    # Going public is not a sale of the business.
                    sold=sale and not became_public and side == "target" and targets == 1 and part == name,
                    counterparties=frozenset(name_key(other) for s, _, other, _ in named if s != side),
                    buyer_group=side == "acquirer" and bool(_SOLD_BUSINESS_RE.search(name)),
                    near_filer_cik=(
                        cik
                        if filer_key and (filer_key.startswith(key) or key.startswith(filer_key))
                        else None
                    ),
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
        # One name on both sides of a deal is two companies, numbered or not.
        names.update(
            {party.key for party in group if party.side == "target"}
            & {party.key for party in group if party.side == "acquirer"}
        )
        matched: list[tuple[_Party, int]] = []
        for party in group:
            found = ciks_of_name.get(party.key, set())
            own = SAME_BUSINESS_CIKS.get(party.cik, party.cik) if party.cik else None
            cik = own or (next(iter(found)) if len(found) == 1 else None)
            if cik:
                matched.append((party, cik))
        for side in SIDES:
            others = {cik for party, cik in matched if party.side != side}
            names.update(party.key for party, cik in matched if party.side == side and not party.cik and cik in others)
    return names


_JOINED = list(SAME_COMPANY)
_JOINED_RECORDS = {(uuid, identity): kept for uuid, identity, kept in SAME_RECORDS}


def _join_groups(latest: Mapping[str, str]) -> dict[str, str]:
    """Each listed identity's kept identity. `latest` has the last filing date of
    every identity that has a record.

    A group is exactly its listed pairs. A name that later files under its own
    number is not followed there: that could unite two groups, or a stranger that
    took the name. The load reports it, and someone reads it.
    """
    parent: dict[str, str] = {}

    def root(identity: str) -> str:
        while parent.setdefault(identity, identity) != identity:
            identity = parent[identity]
        return identity

    for first, second in _JOINED:
        parent[root(first)] = root(second)
    members: defaultdict[str, list[str]] = defaultdict(list)
    for identity in list(parent):
        members[root(identity)].append(identity)

    kept: dict[str, str] = {}
    for group in members.values():
        present = [identity for identity in group if identity in latest]
        if not present:
            continue
        # An SEC number first, then a name, then a lone record; the latest filer of those.
        best = max(present, key=lambda i: (i.startswith("cik:"), i.startswith("name:"), latest[i], i))
        kept.update(dict.fromkeys(group, best))
    return kept


def build_company_entities(rows: Iterable[Mapping[str, object]]) -> CompanyEntities:
    """Rows carry agreement_uuid, target, acquirer, filing_date, deal_type, deal_status
    and the filer's name and CIK."""
    parties, skipped = _parties(sorted(rows, key=lambda row: str(row["agreement_uuid"])))

    ciks_of_name: defaultdict[str, set[int]] = defaultdict(set)
    for party in parties:
        if party.cik:
            ciks_of_name[party.key].add(SAME_BUSINESS_CIKS.get(party.cik, party.cik))

    unsafe = (
        SHARED_NAME_KEYS
        | {key for key, ciks in ciks_of_name.items() if len(ciks) > 1}
        | (_names_reused_after_a_sale(parties) - CONTINUING_NAME_KEYS)
        | _names_on_both_sides(parties, ciks_of_name)
    )

    # (party, identity, method, number) as the rules alone have them.
    read: list[tuple[_Party, str, Method, int | None]] = []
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
            near = party.near_filer_cik
            other_filer = near is not None and bool(found) and SAME_BUSINESS_CIKS.get(near, near) not in found
            read_as_other = (party.agreement_uuid, party.key) in _OWN_ROW_PARTIES
            if party.key in unsafe or lone_bank or party.buyer_group or other_filer or read_as_other:
                method = "shared_name"
            elif found:
                method = "name_of_filer"
                cik = next(iter(found))
            else:
                method = "name"
        kept = SAME_BUSINESS_CIKS.get(cik, cik) if cik else None
        if kept:
            identity = f"cik:{kept}"
        elif method == "shared_name":
            identity = f"party:{party.agreement_uuid}:{party.side}:{party.position}"
        else:
            identity = f"name:{party.key}"
        read.append((party, identity, method, cik))

    latest: dict[str, str] = {}
    for party, identity, _, _ in read:
        latest[identity] = max(latest.get(identity, ""), party.filed)
    joins = _join_groups(latest)
    have = {(party.agreement_uuid, identity) for party, identity, _, _ in read}
    # Listed entries that match no row: the deals changed since they were read.
    unmatched = sorted({identity for pair in _JOINED for identity in pair if identity not in latest})
    unmatched += sorted(
        f"{uuid} {identity}"
        for (uuid, identity), kept in _JOINED_RECORDS.items()
        if (uuid, identity) not in have or joins.get(kept, kept) not in latest
    )

    links: list[PartyLink] = []
    # identity_key -> (filed date, company name) of every party linked to it.
    printed: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    shared: set[str] = set()
    for party, identity, method, cik in read:
        record = _JOINED_RECORDS.get((party.agreement_uuid, identity), identity)
        joined = joins.get(record, record)
        if joined != identity:
            # The number and filer name stay: they are what the filing shows.
            identity, method = joined, "joined"
        elif method == "shared_name":
            shared.add(identity)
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
            cik=int(identity[4:]) if identity.startswith("cik:") else None,
            is_shared_name=identity in shared,
        )
        for identity, names in printed.items()
    }
    return CompanyEntities(companies=companies, links=links, skipped=skipped, unmatched_joins=unmatched)
