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
SPAC_NAME_RE = re.compile(r"\bacquisitions?\b|\bmerger corp\b", re.IGNORECASE)

# Shells whose names do not say so (read 2026-12-29).
OTHER_SHELLS: tuple[str, ...] = (
    "890 5th Avenue Partners, Inc.",
    "Ad.Venture Partners, Inc.",
    "ArcLight Clean Transition Corp.",
    "Atlas Crest Investment Corp.",
    "CM Life Sciences II, Inc.",
    "CM Life Sciences III Inc.",
    "Capitol Investment Corp. V",
    "D8 Holdings Corp.",
    "ECP Environmental Growth Opportunities Corp.",
    "FS Development Corp.",
    "GigCapital5, Inc.",
    "GigCapital7 Corp.",
    "Global Defense & National Security Systems, Inc.",
    "Gores Holdings VI, Inc.",
    "Gores Metropoulos, Inc.",
    "Gores Metropoulos II, Inc.",
    "Graf Industrial Corp.",
    "Holicity Inc.",
    "Hometown International, Inc.",
    "Landcadia Holdings II, Inc.",
    "Leo Holdings III Corp",
    "NavSight Holdings, Inc.",
    "Parasol Investments Corp.",
    "Parc Investments, Inc.",
    "Petrocorp Inc.",
    "Pono Capital Corp.",
    "Pono Capital Two, Inc.",
    "Reinvent Technology Partners Y",
    "Savvy Business Support, Inc.",
    "Social Capital Hedosophia Holdings Corp. III",
    "Star Peak Corp II",
    "TPG Pace Holdings Corp.",
    "Vickers Vantage Corp. I",
    "dMY Technology Group, Inc. III",
)

# Named like a SPAC and not one: a private buyer that owned its business all along.
NOT_SHELLS: tuple[str, ...] = ("SCA Acquisition Holdings, LLC",)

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
    "bf60dea1-308a-5783-bf9b-5d995d6553a5": "acquirer",  # Better Choice: SRX Health
    "c3b7178c-2e5f-5820-8307-312d4ea3bffc": "acquirer",  # IKONICS: TeraWulf
}

# A company that took a new SEC number and is the same business: number -> the one kept.
SAME_BUSINESS_CIKS: dict[int, int] = {
    1310243: 1301063,  # Alpha Natural Resources, before and after Foundation Coal
    1883685: 1772757,  # DraftKings, under the 2022 holding company
}
