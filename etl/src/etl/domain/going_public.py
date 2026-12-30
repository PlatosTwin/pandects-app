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
    "Pivotal Investment Corp. II",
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
        "bd93a822-95b1-5223-af06-c24ebd31f937",  # Pan Asia, dormant before the shell passed on
        "5c93d2e1-5f6e-5837-a600-cff7df46c927",  # Flavors Holdings, the seller of Merisant
        # Reverse mergers in doubt: the old company stays apart, and no one takes its number.
        "f61a6e8c-cee7-5e59-a068-6ab718353ee8",  # Houston American Energy Corp.: Abundia Global Impact Group, L
        "5a2927d6-96e9-5ad3-bbdf-8769ae8f836f",  # Envirotech Vehicles, Inc.: Azio AI Corp.
        "12b194aa-6fc5-547a-a34e-942ab506acca",  # Spectrum Global Solutions, Inc.: HWN, Inc.
        "44f66e38-4fd7-52eb-897c-74c110a51edd",  # Brag House Holdings, Inc.: House of Doge Inc.
        "22854ac1-0910-57b0-98d7-b6546a8c7d25",  # RYVYL, Inc.: RTB Digital, Inc.
        "7c63a18d-aa32-57d2-999a-3d39a303f6c7",  # Cipherloc Corp.: SideChannel, Inc.
        "41707fbb-e3ed-50d1-b74c-ca7baf6b14ff",  # Epicure Investments, Inc.: V-GPO, Inc.
    }
)

# An old company's earlier name, with the number that stands for another business now.
EARLIER_NAMES: tuple[tuple[str, int], ...] = (
    ("Menlo Therapeutics Inc.", 1566044),  # VYNE, later Yarrow
    ("United States Basketball League, Inc.", 764630),  # Shorepower, later Aeternum
    ("Coeptis Therapeutics, Inc.", 1759186),  # later Z Squared
    ("Linn Energy, LLC", 1326428),  # later Roan Resources
    ("National Parking Systems, Inc.", 1178377),  # a valet business, before Pollex
    ("New Motion, Inc.", 1022899),  # later Atrinsic, before Protagenic
    ("Slinger Bag Inc.", 1674440),  # the business left before AiRWA
    ("Pensare Acquisition Corp.", 1704760),  # a SPAC, later American Virtual Cloud
    ("Boulder Specialty Brands, Inc.", 1331301),  # a SPAC, later Boulder Brands
    ("Surna, Inc.", 1482541),  # the games company before the Safari merger
    ("Information Analysis Inc.", 803578),  # later WaveDancer, then Firefly
    ("WaveDancer, Inc.", 803578),  # later Firefly
    ("Hertz Global Holdings, Inc.", 1364479),  # its number stayed with Herc
    ("Have Gun Will Travel Entertainment, Inc.", 1598924),  # later Image Chain
    ("USA Networks, Inc.", 891103),  # old IAC, whose number stayed with Match
    ("USA Interactive", 891103),  # old IAC
    ("IAC/InterActiveCorp", 891103),  # old IAC
    ("Washington Mutual, Inc.", 933136),  # its number stayed with WMIH, later Mr. Cooper
    ("WMIH Corp.", 933136),  # the shell that Nationstar took over
    ("PXRE Group Ltd.", 1091748),  # Argonaut's business carried on, as Argo
)

# agreement uuid -> the side of the old public company. The other side is the
# business that carried on as the public company.
REVERSE_MERGERS: dict[str, Literal["target", "acquirer"]] = {
    "87a00a9a-4969-5dbf-a15a-050f49bf0599": "acquirer",  # Trustfeed: Polomar
    "28837ca5-e11e-5233-b28a-35a64ed2e2b8": "acquirer",  # Magellan Petroleum: Tellurian
    "9a671165-29cb-5a23-ae4d-f759ad628ce6": "acquirer",  # Catalyst Biosciences: Gyre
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
    "bcd11097-77df-579f-900f-980dc1fa08ee": "acquirer",  # Silverback Therapeutics, Inc.: ARS Pharmaceutical
    "9178eea6-1f4f-5e7b-83be-f6372cb870af": "acquirer",  # Aerpio Pharmaceuticals, Inc.: Aadi Bioscience, In
    "be072462-8411-5c9e-ba26-3305d514ed11": "acquirer",  # Idera Pharmaceuticals, Inc.: Aceragen, Inc.
    "c14f9a88-3622-5e9f-a4b1-4117d35507f8": "acquirer",  # Unite Acquisition 1 Corp.: Adaptin Bio, Inc.
    "f998ebc1-2d69-5857-8163-8bdfb89c6062": "acquirer",  # resTORbio, Inc.: Adicet Bio, Inc.
    "f2cebf09-1a72-5cfb-8fa5-c87fbd05c048": "acquirer",  # Shorepower Technologies, Inc.: Aeternum Health LL
    "578c174c-f59d-5845-b363-16ad3776eeea": "acquirer",  # Alton Ventures, Inc.: Arkanova Energy, Inc.
    "eb7f4cad-6c10-5b12-8b01-9357c74d1767": "acquirer",  # Advaxis, Inc.: Ayala Pharmaceuticals, Inc.
    "e3f93ca7-135f-5b99-8de5-737add141b14": "acquirer",  # T&G Apothecary, Inc.: Biologix Hair, Inc.
    "0d211cca-e8f5-5ebb-a3c9-24d6c37010c3": "acquirer",  # Axelerex Corp.: Biosecurity Technology LLC
    "83e22035-68e0-5f39-aea5-506239ada008": "acquirer",  # Unite Acquisition 2 Corp.: Blue Laser Fusion Inc.
    "f86f134f-25e0-5c3b-9c74-8265f074a782": "acquirer",  # Cruzani, Inc.: Bowmo, Inc.
    "4cd07004-d5b8-5d79-abf5-f0341c3186fa": "acquirer",  # Graybug Vision, Inc.: CalciMedica, Inc.
    "9f7848e8-d6ad-5e38-86eb-e95d17c16f97": "acquirer",  # Selecta Biosciences, Inc.: Cartesian Therapeutics
    "ad91092b-740f-5ef8-a6a7-a89995fc2939": "acquirer",  # Bio-American Capital Corp.: Cheetah Oil & Gas Ltd
    "87ea6b82-4c95-53ef-8111-83983b0d9069": "acquirer",  # Movano Inc.: Corvex, Inc.
    "28aa407f-4328-51cf-8c94-3a35cae56118": "acquirer",  # GlycoMimetics, Inc.: Crescent Biopharma, Inc.
    "6bcef372-3004-5d9a-9c23-2ca3a0e6ab7d": "acquirer",  # OpenLocker Holdings, Inc.: Crisp Momentum Inc.
    "766e4fbd-92e4-5bf9-8d77-6017ac13b212": "acquirer",  # Galecto, Inc.: Damora Therapeutics, Inc.
    "d0083f69-e38b-54b6-aa16-ddcdc68c04a3": "acquirer",  # Salarius Pharmaceuticals, Inc.: Decoy Therapeutic
    "40b0a310-515f-540c-b8bf-56ef7cc5d8b9": "acquirer",  # Surfside Acquisition Inc.: Deep Fission, Inc.
    "e80dfacf-d228-584e-ade3-b8334d073b7b": "acquirer",  # Magenta Therapeutics, Inc.: Dianthus Therapeutics
    "79c0095f-07d5-5f37-b338-a5dcc09e3bfa": "acquirer",  # Royal Style Design, Inc.: Diversified Global Hold
    "a51b9024-ecc8-5b83-8e29-4c55d74144f2": "acquirer",  # Novint Technologies, Inc.: Dror Ortho-Design Ltd.
    "5444ca9f-5ab1-5272-b0ec-18b47903f3f3": "acquirer",  # OCIS Corp.: Ecology Coatings, Inc.
    "dcdf80e2-cfa9-59c4-ab7d-80065092bda1": "acquirer",  # Angion Biomedica Corp.: Elicio Therapeutics, Inc.
    "16d12c14-03d7-596f-8c4a-7b8612432d91": "acquirer",  # Imara Inc.: Enliven Therapeutics, Inc.
    "d8d94e6f-8a04-52a8-9798-7be8ea5083cf": "acquirer",  # HWGC Holdings Ltd.: Fintech Scion Ltd.
    "194ec9d1-147c-55ae-96fc-63f3e5e0e917": "acquirer",  # Urban-Gro, Inc.: Flash Sports & Media, Inc.
    "5d3ba610-de90-5a70-b6bc-6cbcdf9e7492": "acquirer",  # Vallon Pharmaceuticals, Inc.: GRI Bio, Inc.
    "da60a77f-7d9c-5dd4-b900-dfd05e5d44c1": "acquirer",  # Sunrise Global, Inc.: Greenkraft, Inc.
    "f6448355-db5e-5d0b-8ba5-28882e78b182": "acquirer",  # Akerna Corp.: Gryphon Digital Mining, Inc.
    "7658303f-7994-5914-a5ec-e7a8f583b207": "acquirer",  # Silver Butte Co.: Gulfmark Energy Group, Inc.
    "8fd8dc9c-f911-58d8-b707-30524634e67c": "acquirer",  # Gourmet Herb Growers, Inc.: Hong Kong Winalite Gr
    "7127373b-fd24-5827-917e-c3bec8001026": "acquirer",  # Scott’s Liquid Gold-Inc.: Horizon Kinetics LLC
    "668b1da2-bcb6-51d6-a988-ed9537b975af": "acquirer",  # HAPC, Inc.: InfuSystem, Inc.
    "f3f5eb56-27f0-5a0e-a37b-2225d4d828ab": "acquirer",  # JDEV Acquisition Corp.: Ionetix Corp.
    "c7899f5f-f51e-54f7-a8b4-ece13129bd86": "acquirer",  # Aerovate Therapeutics, Inc.: Jade Biosciences, In
    "63e24a18-c887-598f-9115-988591c4b1c2": "acquirer",  # AlloVir, Inc.: Kalaris Therapeutics, Inc.
    "4fefa6a4-4474-5a7c-883d-df1f5161a446": "acquirer",  # Frequency Therapeutics, Inc.: Korro Bio, Inc.
    "1a3387c3-ff89-50cf-831a-70e5e34029f9": "acquirer",  # Cyclerion Therapeutics, Inc.: Korsana Biosciences
    "d11c65b6-cc1b-563e-aab9-fa2e6b8d99a3": "acquirer",  # Graphite Bio, Inc.: Lenz Therapeutics, Inc.
    "c63d7281-671b-57bf-92b2-b6d63c232b99": "acquirer",  # Cala Energy Corp.: Lingerie Fighting Championship
    "d4a180d4-312b-5665-91de-2bfa2f5f3b79": "acquirer",  # NZ Corp.: Lipid Sciences, Inc.
    "de60f374-7cd3-5f2b-9624-f55ae60f5c01": "acquirer",  # Los Altos Ventures Corp.: Matternet, Inc.
    "d5f22826-d66e-5c1c-8725-c9ec31488f8d": "acquirer",  # Akers Biosciences, Inc.: MyMD Pharmaceuticals, In
    "a675048d-4796-5c22-8f9b-5952927e0d27": "acquirer",  # Boston Therapeutics, Inc.: Nanomix, Inc.
    "126e8dfc-17fe-583d-a563-dd86017e8bf8": "acquirer",  # Neoleukin Therapeutics, Inc.: Neurogene Inc.
    "826086f7-7a61-5073-a518-04946c30d7b2": "acquirer",  # Sigma Additive Solutions, Inc.: NextTrip Holdings
    "9fd25092-29f7-5a51-ae54-4bda2d939df1": "acquirer",  # Vascular Biogenics Ltd.: Notable Labs, Inc.
    "b2a8c999-d865-57ec-9490-3aec636bd608": "acquirer",  # Bio-Solutions International, Inc.: Omnimed Intern
    "326ddcb6-ce6b-5b08-a5a0-137990aa00c3": "acquirer",  # ARCA biopharma, Inc.: Oruka Therapeutics, Inc.
    "20a4a789-2c35-58f6-97ec-354004aa8325": "acquirer",  # Unite Acquisition 3 Corp.: Palomino Laboratories
    "a539c8fc-e08e-5920-b7da-70539492ee81": "acquirer",  # Pieris Pharmaceuticals, Inc.: Palvella Therapeuti
    "7bb720b1-6a5a-534c-9088-1fba9d2445f5": "acquirer",  # Communications Systems, Inc.: Pineapple Energy LL
    "65173741-ef1f-5d96-a341-b2ee0df416dd": "acquirer",  # Creek Road Miners, Inc.: Prairie Operating Co., L
    "3c167e15-b60a-5efe-b6c7-327b38e2405c": "acquirer",  # Altair International Corp.: Premier Air Charter,
    "9bba0e67-d66b-580b-a03d-93ce4531b71c": "acquirer",  # Extreme Home Staging, Inc.: Q Lotus, Inc.
    "7d64778b-b270-5e60-b4d3-0df38eda3451": "acquirer",  # Homology Medicines, Inc.: Q32 Bio Inc.
    "168e966b-e481-52a5-a341-b9ce4a66b8b9": "acquirer",  # Blackboxstocks, Inc.: Realloys Inc.
    "460986e9-e6a5-519e-9865-74e51f6963e2": "acquirer",  # Passage Bio, Inc.: Remix Therapeutics, Inc.
    "3fddbce0-6ad8-5463-8fcf-891936f1722f": "acquirer",  # Nestbuilder.com Corp.: Renewable Innovations, Inc
    "079dbf3f-66c5-52a4-934e-1a8470824477": "acquirer",  # Tengasco, Inc.: Riley Exploration – Permian, LLC
    "731508de-22dd-5574-ae5e-210e8f8f5b18": "acquirer",  # dMY Technology Group, Inc.: Rush Street Interacti
    "9857394c-a366-55c4-ba51-b62042c50dd0": "acquirer",  # TRxADE Health INC.: Scienture, Inc.
    "daadae06-5f99-5ebb-a3f4-639d1c41b42a": "acquirer",  # AgeX Therapeutics, Inc.: Serina Therapeutics, Inc
    "0bf2ab27-d6fd-5408-886d-db7e9290dece": "acquirer",  # Patricia Acquisition Corp.: Serve Robotics Inc.
    "e4f0a0cb-fdd0-5f51-94a2-555b75c33191": "acquirer",  # Chanticleer Holdings, Inc.: Sonnet BioTherapeutic
    "c14d3840-57b5-534e-82dd-5c0af8c13427": "acquirer",  # Aeglea BioTherapeutics, Inc.: Spyre Therapeutics,
    "b438da43-dc7f-5a50-a570-3c62ac0bc44b": "acquirer",  # AVROBIO, Inc.: Tectonic Therapeutic, Inc.
    "2e8b75d5-da75-52c5-881e-e9d95ba53a3b": "acquirer",  # Millendo Therapeutics, Inc.: Tempest Therapeutics
    "dcc30ba5-26f9-5990-be9a-7bf3de40eb42": "acquirer",  # BioPharmX Corp.: Timber Pharmaceuticals, LLC
    "3b9757e1-3f9c-5fe5-83c9-5924af79dce4": "acquirer",  # Talaris Therapeutics, Inc.: Tourmaline Bio, Inc.
    "4aaf6158-b135-564a-bc38-782c3c47e567": "acquirer",  # Kintara Therapeutics, Inc.: TuHURA Biosciences, I
    "5120c524-cf14-5942-a2f5-3c1af388a576": "acquirer",  # Cara Therapeutics, Inc.: Tvardi Therapeutics, Inc
    "c7de4128-0989-5c0a-a3e4-b9aa175988e1": "acquirer",  # Dataram Corp.: U.S. Gold Corp. /Nevada/
    "9fe66db2-b4aa-5332-82a0-ca63f6ba99d6": "acquirer",  # NextGen Acquisition Corp.: Xos, Inc.
    "c1865c0e-9d2a-57d8-936d-871d1c5e0305": "acquirer",  # VYNE Therapeutics Inc.: Yarrow Bioscience, Inc.
    "f61a6e8c-cee7-5e59-a068-6ab718353ee8": "acquirer",  # Houston American Energy Corp.: Abundia Global Imp
    "5a2927d6-96e9-5ad3-bbdf-8769ae8f836f": "acquirer",  # Envirotech Vehicles, Inc.: Azio AI Corp. (in doub
    "12b194aa-6fc5-547a-a34e-942ab506acca": "acquirer",  # Spectrum Global Solutions, Inc.: HWN, Inc. (in do
    "44f66e38-4fd7-52eb-897c-74c110a51edd": "acquirer",  # Brag House Holdings, Inc.: House of Doge Inc. (in
    "22854ac1-0910-57b0-98d7-b6546a8c7d25": "acquirer",  # RYVYL, Inc.: RTB Digital, Inc. (in doubt)
    "7c63a18d-aa32-57d2-999a-3d39a303f6c7": "acquirer",  # Cipherloc Corp.: SideChannel, Inc. (in doubt)
    "41707fbb-e3ed-50d1-b74c-ca7baf6b14ff": "acquirer",  # Epicure Investments, Inc.: V-GPO, Inc. (in doubt)
}

# A company that took a new SEC number and is the same business: number -> the one kept.
SAME_BUSINESS_CIKS: dict[int, int] = {
    351231: 799165,  # Dawson Geophysical, which TGC Industries merged into
    1310243: 1301063,  # Alpha Natural Resources, before and after Foundation Coal
    1883685: 1772757,  # DraftKings, under the 2022 holding company
}
