"""Deals in which a private business became a public company.

After a SPAC merger or a reverse merger, the business usually files under the SEC
number of the company it merged into. That number then stands for the business.
The old company (the shell, or a public company that did not carry on) stays
apart under its own name, so the deal does not show the business on both sides,
and the shell's earlier or abandoned deals do not count for the business.

A SPAC is read from its name. A reverse merger is not: two operating companies
can merge either way round, so each one here was read before it was listed.
"""

from __future__ import annotations

import re
from typing import Literal

# A SPAC that filed the deal is normally named for what it is.
SPAC_NAME_RE = re.compile(r"\bacquisitions?\b|\bmerger corp(oration)?\b|\bSPAC\b", re.IGNORECASE)

# Shells whose names do not say so (read 2026-12-29). Found by their merger
# agreements, which name the Trust Account that holds a blank-check company's cash.
OTHER_SHELLS: tuple[str, ...] = (
    "7GC & Co. Holdings Inc.",
    "890 5th Avenue Partners, Inc.",
    "Ad.Venture Partners, Inc.",
    "Ajax I",
    "Aldel Financial Inc.",
    "ArcLight Clean Transition Corp.",
    "Atlas Crest Investment Corp.",
    "Bridgetown Holdings Ltd.",
    "Bull Horn Holdings Corp.",
    "CC Neuberger Principal Holdings I",
    "CENAQ Energy Corp.",
    "CF Corp.",
    "CIIG Capital Partners II, Inc.",
    "CM Life Sciences II, Inc.",
    "CM Life Sciences III Inc.",
    "CM Life Sciences, Inc.",
    "Cantor Equity Partners II, Inc.",
    "Cantor Equity Partners III, Inc.",
    "Cantor Equity Partners, Inc.",
    "Capitol Investment Corp. IV",
    "Capitol Investment Corp. V",
    "Cartesian Growth Corp.",
    "Cartesian Growth Corporation III",
    "Catcha Investment Corp",
    "China Growth Equity Investment Ltd.",
    "Churchill Capital Corp IV",
    "Churchill Capital Corp. II",
    "Churchill Capital Corp. III",
    "Collective Growth Corp.",
    "Collier Creek Holdings",
    "Columbus Circle Capital Corp I",
    "Constellation Alpha Capital Corp.",
    "D8 Holdings Corp.",
    "DT Asia Investments Ltd.",
    "DiamondHead Holdings Corp.",
    "DiamondPeak Holdings Corp.",
    "Dragoneer Growth Opportunities Corp.",
    "Dragoneer Growth Opportunities Corp. II",
    "ECP Environmental Growth Opportunities Corp.",
    "Empower Ltd.",
    "Energem Corp.",
    "Executive Network Partnering Corp.",
    "Experience Investment Corp.",
    "FS Development Corp.",
    "FS Development Corp. II",
    "Forum Merger III Corp.",
    "Genesis Unicorn Capital Corp.",
    "GigCapital, Inc.",
    "GigCapital2, Inc.",
    "GigCapital3, Inc.",
    "GigCapital4, Inc.",
    "GigCapital5, Inc.",
    "GigCapital7 Corp.",
    "Global Defense & National Security Systems, Inc.",
    "Globalink Investment Inc.",
    "GoGreen Investments Corp.",
    "Gores Guggenheim, Inc.",
    "Gores Holdings II, Inc.",
    "Gores Holdings III, Inc.",
    "Gores Holdings IV, Inc.",
    "Gores Holdings VI, Inc.",
    "Gores Metropoulos II, Inc.",
    "Gores Metropoulos, Inc.",
    "Graf Industrial Corp.",
    "HPX Corp.",
    "Healthcare Capital Corp.",
    "Hennessy Capital Investment Corp. VI",
    "Holicity Inc.",
    "Hometown International, Inc.",
    "Hudson Executive Investment Corp.",
    "Jack Creek Investment Corp.",
    "Jaguar Global Growth Corporation I",
    "Landcadia Holdings II, Inc.",
    "Landcadia Holdings, Inc.",
    "Learn CW Investment Corp.",
    "Leo Holdings Corp.",
    "Leo Holdings III Corp",
    "Motive Capital Corp",
    "Nabors Energy Transition Corp.",
    "NavSight Holdings, Inc.",
    "NewHold Investment Corp III",
    "NewHold Investment Corp.",
    "Novus Capital Corp.",
    "Novus Capital Corporation II",
    "Nubia Brand International Corp.",
    "ONE",
    "One Madison Corp.",
    "Parasol Investments Corp.",
    "Parc Investments, Inc.",
    "Perception Capital Corp. II",
    "Perception Capital Corp. IV",
    "Perceptive Capital Solutions Corp",
    "Petrocorp Inc.",
    "Pono Capital Corp.",
    "Pono Capital Three, Inc.",
    "Pono Capital Two, Inc.",
    "PropTech Investment Corporation II",
    "Prospector Capital Corp.",
    "Queen's Gambit Growth Capital",
    "Reinvent Technology Partners",
    "Reinvent Technology Partners Y",
    "Reinvent Technology Partners Z",
    "SC Health Corp.",
    "SK Growth Opportunities Corp.",
    "Savvy Business Support, Inc.",
    "Social Capital Hedosophia Holdings Corp.",
    "Social Capital Hedosophia Holdings Corp. II",
    "Social Capital Hedosophia Holdings Corp. III",
    "Star Peak Corp II",
    "Switchback II Corp.",
    "TPG Pace Energy Holdings Corp.",
    "TPG Pace Holdings Corp.",
    "TPG Pace Solutions Corp.",
    "TPG Pace Tech Opportunities Corp.",
    "TWC Tech Holdings II Corp.",
    "TWO",
    "Thoma Bravo Advantage",
    "Thunder Bridge Capital Partners IV, Inc.",
    "TradeUp Global Corp.",
    "Tuscan Holdings Corp.",
    "Twelve Seas Investment Co.",
    "Vickers Vantage Corp. I",
    "Vine Hill Capital Investment Corp.",
    "WL Ross Holding Corp.",
    "dMY Squared Technology Group, Inc.",
    "dMY Technology Group, Inc. III",
    "dMY Technology Group, Inc. IV",
)

# Named like a SPAC and not one: a private buyer that owned its business all along.
NOT_SHELLS: tuple[str, ...] = (
    "Encore Acquisition Co.",
    "SCA Acquisition Holdings, LLC",
)

# Deals in which the public company kept or took another number than the one the
# deal was filed under, and no other filing shows which.
OWN_NUMBER_DEALS: frozenset[str] = frozenset(
    {
        "c3957a8d-c35a-5186-9b19-3e1e7bd9ac2d",  # NioCorp, which GX II merged into
    }
)

# agreement uuid -> the side of the old public company. The other side is the
# business that carried on as the public company.
REVERSE_MERGERS: dict[str, Literal["target", "acquirer"]] = {
    "25b35403-2daa-5c2b-abd5-f3adc6b13ecc": "acquirer",  # SafeStitch: TransEnterix
    "2ca75182-8ece-509f-8dd6-54b2ed72feb3": "acquirer",  # Gemini: Disc Medicine
    "536d592f-fe4c-50f3-9ebc-9ba1cdaf4fb6": "acquirer",  # TGC: Dawson Geophysical
    "60f76341-1b45-5c36-a07f-615b810c89d3": "target",  # Foundation Coal: Alpha
    "652d52cc-12c7-5bfd-9b2d-8ade02b9833a": "acquirer",  # Transcept: Paratek
    "6cb2af2b-5089-5a3c-80ca-ce189366848c": "acquirer",  # Sesen Bio: Carisma
    "7568d82e-ad85-5a5a-85b4-9f8049b4c18c": "acquirer",  # Midstates: Amplify
    "7920eaf6-7622-5e07-aa09-66cc67c5e3e3": "acquirer",  # Ra Medical: Catheter Precision
    "7e387a74-7f11-5b61-aebb-656a1db705cc": "target",  # Belco: Westport Resources
    "7fa5316b-a930-549a-9422-694137e7120a": "acquirer",  # Tellium: Zhone
    "823c555b-8beb-53ce-9376-71b4b5e9bf50": "acquirer",  # Yumanity: Kineta
    "155911b1-dfb0-5e21-b53c-c2ea3bd0f152": "acquirer",  # Net Element: Mullen
    "ab09f9d4-62e9-56fd-8e34-3e66e546cfd1": "acquirer",  # Obalon: ReShape
    "c3b7178c-2e5f-5820-8307-312d4ea3bffc": "acquirer",  # IKONICS: TeraWulf
}

# A company that took a new SEC number and is the same business: number -> the one kept.
SAME_BUSINESS_CIKS: dict[int, int] = {
    351231: 799165,  # Dawson Geophysical, which TGC Industries merged into
    1310243: 1301063,  # Alpha Natural Resources, before and after Foundation Coal
    1883685: 1772757,  # DraftKings, under the 2022 holding company
}
