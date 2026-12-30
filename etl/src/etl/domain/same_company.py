"""Companies that the rules store twice, joined after a reading of their deals.

The rules in `company_entities` keep two rows apart whenever they could be two
companies. Each entry here says that they are one: the same legal business under
another spelling, name or SEC number. A parent and its subsidiary stay apart.
Identities are written as the loader stores them ("cik:N", "name:...", or
"party:..." for one record left on its own). Each entry was read before listing.
"""

from __future__ import annotations

# identity -> the company it is part of.
SAME_COMPANY: tuple[tuple[str, str], ...] = (
    # Minnesota Mining & Manufacturing Co. -> 3M Co.
    ("name:minnesota mining and manufacturing co", "cik:66740"),
    # Abbott Medical Optics Inc. -> Advanced Medical Optics, Inc.
    ("name:abbott medical optics inc", "cik:1168335"),
    ("cik:1013761", "cik:1122304"),  # Aetna Inc. -> Aetna Inc.
    ("party:71f73887-9723-5946-9d97-17d8da3553a5:target:0", "cik:1122304"),  # Aetna Inc. -> Aetna Inc.
    ("party:839c4fc3-717f-599a-b837-cac427d47592:target:0", "cik:1122304"),  # Aetna Inc. -> Aetna Inc.
    ("party:e9378f9f-431a-5356-9188-d61519d04b80:target:0", "cik:1122304"),  # Aetna Inc. -> Aetna Inc.
    ("cik:202890", "cik:1518587"),  # Aleris International, Inc. -> Aleris Corp.
    # Aleris International, Inc. -> Aleris International, Inc.
    ("party:7b26fb14-84ba-567b-8f9a-24ce3e36d5e9:acquirer:0", "cik:202890"),
    ("name:actavis ltd", "cik:1578845"),  # Actavis Ltd. -> Allergan Plc
    ("name:altra holdings inc", "cik:1374535"),  # Altra Holdings, Inc. -> Altra Industrial Motion Corp.
    ("cik:722077", "cik:1411579"),  # AMC Entertainment, Inc. -> AMC Entertainment Holdings, Inc.
    ("cik:318819", "cik:1410636"),  # American Water Works Co., Inc. -> American Water Works Company, Inc.
    ("cik:50104", "name:andeavor"),  # Tesoro Corp. -> Andeavor
    ("name:aon corp", "cik:315293"),  # Aon Corp. -> Aon plc
    ("name:apax u s vii lp", "name:apax us vii lp"),  # Apax U.S. VII, L.P. -> Apax US VII, L.P.
    # Apollo Overseas Partners (Lux) IX, L.P. -> Apollo Overseas Partners (Lux) IX, SC
    ("name:apollo overseas partners lux ix lp", "name:apollo overseas partners lux ix scsp"),
    ("cik:1144528", "cik:7032"),  # ARAMARK Corp. -> ARAMARK Corp.
    ("party:965a3863-b10f-5574-8b90-9d458272433b:acquirer:0", "cik:7032"),  # ARAMARK Corp. -> ARAMARK Corp.
    ("name:iliad holdings inc", "cik:1389050"),  # Iliad Holdings, Inc. -> Archrock, Inc.
    ("cik:1141107", "cik:1645494"),  # ARRIS Group, Inc. -> ARRIS International plc
    ("cik:1305014", "cik:1674862"),  # Ashland Inc. -> Ashland Inc.
    ("cik:1005201", "cik:1808665"),  # Assertio Therapeutics, Inc. -> Assertio Holdings, Inc.
    ("name:iberdrola usa inc", "cik:1634997"),  # Iberdrola USA, Inc. -> Avangrid, Inc.
    ("cik:1049172", "cik:1278027"),  # B&G Foods, Inc. /Old/ -> B&G Foods, Inc.
    ("party:e7d62ffa-ccb1-572b-883e-438537172635:acquirer:0", "cik:913142"),  # Belden Inc. -> Belden, Inc.
    ("party:b88a8fa0-426d-5734-a84b-11baa65bc272:acquirer:0", "cik:875045"),  # Biogen Inc. -> Biogen Inc.
    ("cik:1095600", "name:blue coat inc"),  # Blue Coat Systems, Inc. -> Blue Coat, Inc.
    ("name:broadcom ltd", "cik:1730168"),  # Broadcom Ltd. -> Broadcom Inc.
    # C. R. Bard, Inc. (New Jersey) -> C. R. Bard, Inc.
    ("name:c r bard inc new jersey", "name:c r bard inc"),
    ("name:eclair holdings co", "cik:1590895"),  # Eclair Holdings Co. -> Caesars Entertainment, Inc.
    # Caesars Entertainment, Inc. -> Caesars Entertainment, Inc.
    ("party:e8b52a8d-ead5-5a6e-91f9-690c7e56521d:target:0", "cik:1070794"),
    ("cik:1363851", "name:catamaran corp"),  # SXC Health Solutions Corp. -> Catamaran Corp.
    ("cik:20388", "cik:1171825"),  # CIT Group, Inc. -> CIT Group Inc.
    # CIT Group Inc. -> CIT Group Inc.
    ("party:3a31353f-3399-5442-a952-75f99f693423:target:0", "cik:1171825"),
    # CIT Group, Inc. -> CIT Group Inc.
    ("party:e14a5ca5-a4bf-5a8a-b45c-a3a12a7f7640:acquirer:0", "cik:1171825"),
    # CNL Hospitality Properties, Inc. -> CNL Hotels & Resorts, Inc.
    ("name:cnl hospitality properties inc", "cik:1017022"),
    ("name:conagra inc", "cik:23217"),  # ConAgra, Inc. -> Conagra Brands, Inc.
    ("cik:1080034", "name:conversant inc"),  # ValueClick, Inc. -> Conversant, Inc.
    ("cik:944868", "name:directv"),  # The DIRECTV Group, Inc. -> DIRECTV
    ("cik:30371", "cik:1326160"),  # Duke Energy Corp. /Old/ -> Duke Energy Corp.
    # Duke Energy Corp. -> Duke Energy Corp.
    ("party:3036a336-6160-5e23-9272-a6efd2409c88:acquirer:0", "cik:1326160"),
    # Duke Energy Corp. -> Duke Energy Corp.
    ("party:b3a129ec-9c7e-55e7-af41-9ff67b4fd4ec:acquirer:0", "cik:1326160"),
    ("party:48b2329f-46ce-5b09-849e-b4ee5d46d140:target:0", "cik:1379895"),  # Dynegy, Inc. -> Dynegy Inc.
    ("party:59b7e409-dc9e-584f-94c5-c4206191b09b:acquirer:0", "cik:1379895"),  # Dynegy Inc. -> Dynegy Inc.
    ("party:d5ad273e-c5c1-5e94-b10a-6a539acf66cd:target:0", "cik:1379895"),  # Dynegy Inc. -> Dynegy Inc.
    ("party:e55936d4-ea1c-5fa9-a9b3-d58ac7b43273:target:0", "cik:1379895"),  # Dynegy Inc. -> Dynegy Inc.
    ("cik:31277", "cik:1551182"),  # Eaton Corp. -> Eaton Corp. Plc
    # Ellie Mae Intermediate Holdings I, Inc. -> Ellie Mae, Inc.
    ("name:ellie mae intermediate holdings i inc", "cik:1122388"),
    ("cik:1023291", "name:energy future holdings corp"),  # TXU Corp. -> Energy Future Holdings Corp.
    # Energy Transfer Partners LP /Old/ -> Energy Transfer Partners, LP
    ("name:energy transfer partners lp old", "cik:1012569"),
    # Energy Transfer Partners, LP -> Energy Transfer Partners, LP
    ("party:4af13c83-be74-5409-a6dd-4ea3e773696d:acquirer:0", "cik:1012569"),
    # Energy Transfer Partners, LP -> Energy Transfer Partners, LP
    ("party:819ea59f-a698-5976-a388-ce0721a2f2b3:acquirer:0", "cik:1012569"),
    # Energy Transfer Partners, LP -> Energy Transfer Partners, LP
    ("party:b3f03e89-f076-523a-9a43-ef8578a606ce:acquirer:0", "cik:1012569"),
    # Energy Transfer Partners, LP -> Energy Transfer Partners, LP
    ("party:d70d2259-13e8-55cc-932d-9922757143e4:target:0", "cik:1012569"),
    # Energy Transfer Partners LP -> Energy Transfer Partners, LP
    ("party:e1f6fc6d-a124-5d04-9e45-d975c32452b0:target:0", "cik:1012569"),
    # Energy Transfer Partners, LP -> Energy Transfer Partners, LP
    ("party:eb3cf6f6-a8b3-50e4-94a1-3beb95286c41:acquirer:0", "cik:1012569"),
    ("name:new public rangers llc", "cik:1592000"),  # New Public Rangers, L.L.C. -> EnLink Midstream, LLC
    ("cik:885721", "name:express scripts holding co"),  # Express Scripts, Inc. -> Express Scripts Holding Co.
    ("cik:809398", "cik:1331875"),  # Fidelity National Financial, Inc. -> Fidelity National Financial, Inc.
    # Fidelity National Financial, Inc. -> Fidelity National Financial, Inc.
    ("party:2a3be39c-1ec7-5f8b-a69c-2f16122a80cb:acquirer:0", "cik:1331875"),
    # Fidelity National Financial, Inc. -> Fidelity National Financial, Inc.
    ("party:522ebbdc-a69c-5471-be13-4ad2a8160dee:target:0", "cik:1331875"),
    # Fidelity National Financial, Inc. -> Fidelity National Financial, Inc.
    ("party:71652358-b990-5818-b2bb-38f7c8657b42:acquirer:0", "cik:1331875"),
    # Fidelity National Financial, Inc. -> Fidelity National Financial, Inc.
    ("party:f1455624-f245-573d-9511-d452e018fae1:acquirer:0", "cik:1331875"),
    ("party:e0999da5-c1b0-5a0e-9489-50ba6d9b9551:acquirer:0", "cik:811589"),  # First Bancorp -> First Bancorp
    ("party:f0fb0b1a-77be-5588-8ccf-0eb85d276ac5:acquirer:0", "cik:811589"),  # First Bancorp -> First Bancorp
    # First Merchants Corp. (Indiana) -> First Merchants Corp.
    ("name:first merchants corp indiana", "cik:712534"),
    # Frontier Communications Corp. -> Frontier Communications Parent, Inc.
    ("cik:20520", "name:frontier communications parent inc"),
    # Gardner Denver, Inc. -> Gardner Denver Holdings, Inc.
    ("cik:916459", "name:gardner denver holdings inc"),
    ("cik:1126294", "name:genon energy inc"),  # RRI Energy, Inc. -> GenOn Energy, Inc.
    ("cik:41077", "name:georgia pacific llc"),  # Georgia-Pacific Corp. -> Georgia-Pacific LLC
    ("cik:1288776", "name:google llc"),  # Google Inc. -> Google LLC
    # GS Capital Partners V, L.P. -> GS Capital Partners V Fund, L.P.
    ("name:gs capital partners v lp", "name:gs capital partners v fund lp"),
    # GS Capital Partners VI, L.P. -> GS Capital Partners VI Fund, L.P.
    ("name:gs capital partners vi lp", "name:gs capital partners vi fund lp"),
    # GS Capital Partners VI Offshore, L.P. -> GS Capital Partners VI Offshore Fund, L
    ("name:gs capital partners vi offshore lp", "name:gs capital partners vi offshore fund lp"),
    ("name:amerada hess corp", "cik:4447"),  # Amerada Hess Corp. -> Hess Corp.
    ("cik:47217", "name:hp inc"),  # Hewlett-Packard Co. -> HP INC.
    ("name:markit ltd", "cik:1598014"),  # Markit Ltd. -> IHS Markit Ltd.
    ("cik:1058083", "cik:1595262"),  # IMS Health Inc. -> IMS Health Holdings, Inc.
    # Independent Bank Corp. -> Independent Bank Corp.
    ("party:fb0b6f89-f33b-51b9-afcc-82f55e5c55ee:acquirer:0", "cik:776901"),
    ("cik:1080099", "cik:1868778"),  # Informatica Corp. -> Informatica Inc.
    ("cik:1160497", "cik:1466258"),  # Ingersoll-Rand Co. Ltd. -> Ingersoll-Rand Plc
    ("cik:916863", "name:integrys energy group inc"),  # WPS Resources Corp. -> Integrys Energy Group, Inc.
    ("cik:1174746", "cik:1571949"),  # IntercontinentalExchange, Inc. -> Intercontinental Exchange, Inc.
    # Jazz Pharmaceuticals Plc -> Jazz Pharmaceuticals Public Limited Company
    ("cik:1232524", "name:jazz pharmaceuticals public ltd co"),
    # Jazz Pharmaceuticals, Inc. -> Jazz Pharmaceuticals Public Limited Company
    ("name:jazz pharmaceuticals inc", "name:jazz pharmaceuticals public ltd co"),
    # Tyco International Ltd. -> Johnson Controls International plc
    ("name:tyco international ltd", "cik:833444"),
    ("cik:19617", "name:jpmorgan chase and co"),  # J.P. Morgan Chase & Co. -> JPMorgan Chase & Co.
    ("cik:54502", "cik:1506307"),  # Kinder Morgan, Inc. -> Kinder Morgan, Inc.
    # L-3 Communications Holdings, Inc. -> L3 Technologies, Inc.
    ("name:l 3 communications holdings inc", "cik:1039101"),
    ("cik:202058", "name:l3harris technologies inc"),  # Harris Corp. -> L3Harris Technologies, Inc.
    ("cik:1316631", "cik:1570585"),  # Liberty Global, Inc. -> Liberty Global Plc
    ("cik:1073431", "name:life technologies corp"),  # Invitrogen Corp. -> Life Technologies Corp.
    ("cik:1074772", "cik:1301611"),  # LifePoint Hospitals, Inc. -> LifePoint Health, Inc.
    ("name:lakers holding corp", "cik:1301611"),  # Lakers Holding Corp. -> LifePoint Health, Inc.
    ("name:autotote corp", "cik:750004"),  # Autotote Corp. -> Light & Wonder, Inc.
    ("name:lsi logic corp", "cik:703360"),  # LSI Logic Corp. -> LSI Corp.
    # Magellan Health, Inc. -> Magellan Health, Inc.
    ("party:2daafa64-db6d-57c5-834d-a84cb1d9c6bf:target:0", "cik:19411"),
    # Magellan Health, Inc. -> Magellan Health, Inc.
    ("party:748e69f2-6d67-5d38-8de0-00ecb61a066b:target:0", "cik:19411"),
    # Magellan Health, Inc. -> Magellan Health, Inc.
    ("party:a7f13923-54a5-5647-b1c8-3f6a67832e7b:target:0", "cik:19411"),
    ("cik:1058057", "cik:1835632"),  # Marvell Technology Group Ltd. -> Marvell Technology, Inc.
    # MacDonald, Dettwiler & Associates Ltd. -> Maxar Technologies Inc.
    ("name:macdonald dettwiler and associates ltd", "cik:1121142"),
    ("name:mb midcity inc", "cik:1139812"),  # MB-MidCity Inc. -> MB Financial, Inc.
    # MB Financial, Inc. -> MB Financial, Inc.
    ("party:886c0a49-11d7-52c1-b282-007115859b2d:target:0", "cik:1139812"),
    ("cik:64978", "cik:310158"),  # Merck & Co., Inc. -> Merck & Co., Inc.
    # Merck & Co., Inc. -> Merck & Co., Inc.
    ("party:2a3c60a6-9a88-5b39-a66d-f0f77b7dc8ae:acquirer:0", "cik:310158"),
    # Merck & Co., Inc. -> Merck & Co., Inc.
    ("party:303e2cad-d869-5b0d-b459-c81b72ff5b68:acquirer:0", "cik:310158"),
    # Merck & Co., Inc. -> Merck & Co., Inc.
    ("party:4b9dc5be-e207-5a8c-8b98-0147aa0305ba:acquirer:0", "cik:310158"),
    # Merck & Co., Inc. -> Merck & Co., Inc.
    ("party:bc8402b1-5fdc-51d6-b231-0943102ca0b0:acquirer:0", "cik:310158"),
    # Merck & Co., Inc. -> Merck & Co., Inc.
    ("party:fd2efe6d-3c27-5008-bb7c-bbf9633784e3:acquirer:0", "cik:310158"),
    ("name:merck kgaa darmstadt germany", "name:merck kgaa"),  # Merck KGaA, Darmstadt, Germany -> Merck KGaA
    # Merck Sharp & Dohme Corp. -> Merck Sharp & Dohme LLC
    ("name:merck sharp and dohme corp", "name:merck sharp and dohme llc"),
    ("name:mgm mirage", "cik:789570"),  # MGM Mirage -> MGM Resorts International
    # Hexion Specialty Chemicals, Inc. -> Momentive Specialty Chemicals Inc.
    ("name:hexion specialty chemicals inc", "cik:13239"),
    # National Grid Group plc -> National Grid plc
    ("name:national grid group plc", "name:national grid plc"),
    ("name:nielsen holdings nv", "cik:1492633"),  # Nielsen Holdings NV -> Nielsen Holdings plc
    ("name:scansoft inc", "cik:1002517"),  # ScanSoft, Inc. -> Nuance Communications, Inc.
    ("name:nyse euronext inc", "cik:1368007"),  # NYSE Euronext, Inc. -> NYSE Euronext
    ("name:ozark holding inc", "cik:1341439"),  # Ozark Holding Inc. -> Oracle Corp.
    ("cik:866121", "name:orbital atk inc"),  # Alliant Techsystems Inc. -> Orbital ATK, Inc.
    # Reynolds Group Holdings Ltd. -> Pactiv Evergreen Inc.
    ("name:reynolds group holdings ltd", "cik:1527508"),
    # Performance Food Group Co. -> Performance Food Group Co.
    ("party:ae7c0df9-3daf-58a2-9fe0-bcec6e351f20:acquirer:0", "cik:1618673"),
    ("cik:820096", "cik:1585364"),  # Perrigo Co. -> Perrigo Company plc
    # Primo Water Corp. -> Primo Water Corp.
    ("party:43db27d0-3bf4-5561-be61-1e2b3759fe37:target:0", "cik:1365101"),
    ("cik:1144945", "name:pvr partners lp"),  # Penn Virginia Resource Partners, LP -> PVR Partners, LP
    ("cik:1472595", "cik:1910851"),  # R1 RCM, Inc. -> R1 RCM Inc.
    ("cik:82811", "name:regal rexnord corp"),  # Regal Beloit Corp. -> Regal Rexnord Corp.
    ("cik:36032", "cik:1281761"),  # Regions Financial Corp. -> Regions Financial Corp.
    ("cik:1556593", "name:rithm capital corp"),  # New Residential Investment Corp. -> Rithm Capital Corp.
    ("cik:1819994", "name:rocket lab corp"),  # Rocket Lab USA, Inc. -> Rocket Lab Corp.
    ("cik:1108524", "name:salesforce inc"),  # salesforce.com, inc. -> Salesforce, Inc.
    ("name:sanofi aventis sa", "name:sanofi"),  # Sanofi-Aventis SA -> Sanofi
    ("name:sanofi sa", "name:sanofi"),  # Sanofi S.A. -> Sanofi
    # Schneider Electric SA -> Schneider Electric SE
    ("name:schneider electric sa", "name:schneider electric se"),
    ("name:semgroup lp", "cik:1489136"),  # SemGroup LP -> SemGroup Corp.
    ("cik:908937", "name:sirius xm holdings inc"),  # Sirius Satellite Radio Inc. -> Sirius XM Holdings Inc.
    # Solera Holdings, Inc. -> Solera Global Holding Corp.
    ("cik:1324245", "name:solera global holding corp"),
    # Spectrum Brands, Inc. -> Spectrum Brands, Inc.
    ("party:e0b5aaca-b55d-5a8e-a75b-09623cd57cda:target:0", "cik:1028985"),
    # Sprint Corp. -> Sprint Nextel Corp.
    ("party:1eb36188-a9e6-58fa-8f54-943b2bd15017:acquirer:0", "cik:101830"),
    # Sprint Corp. -> Sprint Nextel Corp.
    ("party:232b7a5f-e2bf-5c7e-9ec8-8ddf51efc0af:target:0", "cik:101830"),
    # Sprint Corp. -> Sprint Nextel Corp.
    ("party:3a8f97f2-9c96-5002-a9ca-3d95e50ff670:target:0", "cik:101830"),
    # Sprint Corp. -> Sprint Nextel Corp.
    ("party:a120ed96-2a29-5ad6-b54b-95eeb52a1626:acquirer:0", "cik:101830"),
    ("cik:1011661", "cik:1402436"),  # SS&C Technologies, Inc. -> SS&C Technologies Holdings, Inc.
    # Stanley Black & Decker, Inc. /Hardware & Home Improvement Bus -> Stanley Black &
    ("name:stanley black and decker inc hardware and home improvement bus", "cik:93556"),
    # Star Equity Holdings, Inc. -> Star Equity Holdings, Inc.
    ("party:85bf1bbc-4ac9-5218-a3f8-b26c5076f146:target:0", "cik:707388"),
    # Sterling Bancorp -> Sterling Bancorp
    ("party:3f0e5ddc-5e2d-540a-aef4-b70182583594:target:0", "cik:1070154"),
    ("cik:789388", "name:sungard"),  # SunGard Data Systems Inc. -> SunGard
    ("cik:1097609", "name:t mobile usa inc"),  # VoiceStream Wireless Corp. -> T-Mobile USA, Inc.
    ("cik:1116132", "name:tapestry inc"),  # Coach, Inc. -> Tapestry, Inc.
    ("cik:1027401", "cik:1173431"),  # Ameritrade Holding Corp. -> TD Ameritrade Holding Corp.
    # Team Health Holdings, L.L.C. -> Team Health Holdings, Inc.
    ("name:team health holdings llc", "cik:1082754"),
    ("party:a4aef3cb-43f9-58e8-889b-7667d42bc0ef:acquirer:0", "cik:39899"),  # Gannett Co., Inc. -> TEGNA Inc.
    ("name:blackstone group", "name:blackstone group lp"),  # The Blackstone Group -> The Blackstone Group LP
    # The Lubrizol Corp. -> The Lubrizol Corp.
    ("party:9fb319fb-68fc-5497-bae6-3399cb11e15a:acquirer:0", "cik:60751"),
    # The Lubrizol Corp. -> The Lubrizol Corp.
    ("party:e49c66a7-f3fc-5f0b-a2d5-8eb5ad3d74ac:target:0", "cik:60751"),
    ("name:williams cos", "name:williams cos inc"),  # Williams Cos -> The Williams Cos., Inc.
    ("name:thermo electron corp", "cik:97745"),  # Thermo Electron Corp. -> Thermo Fisher Scientific Inc.
    ("name:jupiter saturn holding co", "cik:1470215"),  # Jupiter Saturn Holding Co. -> Towers Watson & Co.
    ("cik:1083269", "cik:1451505"),  # Transocean Inc. -> Transocean Ltd.
    ("name:transocean sedco forex inc", "cik:1451505"),  # Transocean Sedco Forex Inc. -> Transocean Ltd.
    ("cik:726513", "name:tribune media co"),  # Tribune Co. -> Tribune Media Co.
    ("name:pnm resources inc", "cik:1108426"),  # PNM Resources, Inc. -> TXNM Energy, Inc.
    ("cik:314808", "name:valaris ltd"),  # Ensco Plc -> Valaris Ltd.
    ("name:allscripts holding inc", "cik:1124804"),  # Allscripts Holding, Inc. -> Veradigm Inc.
    # Allscripts-Misys Healthcare Solutions, Inc. -> Veradigm Inc.
    ("name:allscripts misys healthcare solutions inc", "cik:1124804"),
    ("cik:1507385", "name:vereit inc"),  # American Realty Capital Properties, Inc. -> VEREIT, Inc.
    ("name:jds uniphase corp", "cik:912093"),  # JDS Uniphase Corp. -> Viavi Solutions Inc.
    ("cik:1035884", "cik:1517228"),  # CommScope, Inc. -> Vistance Networks, Inc.
    ("name:vivendi universal sa", "name:vivendi sa"),  # Vivendi Universal SA -> Vivendi SA
    ("name:w p carey reit inc", "cik:1025378"),  # W. P. Carey REIT, Inc. -> W. P. Carey Inc.
    # Discovery Communications, Inc. -> Warner Bros. Discovery, Inc.
    ("cik:1437107", "name:warner bros discovery inc"),
    ("name:danam health inc", "cik:2030763"),  # Danam Health, Inc. -> Wellgistics Health, Inc.
    ("name:whiskey holdco inc", "cik:1732845"),  # Whiskey Holdco, Inc. -> WestRock Co.
    # Williams Partners LP -> Williams Partners LP
    ("party:190d85a3-725b-5201-a5ab-5d600cb940e2:target:0", "cik:1324518"),
    # Williams Partners LP -> Williams Partners LP
    ("party:420ed31a-9123-564f-8ce6-abfe6b4814aa:target:0", "cik:1324518"),
    # Williams Partners LP -> Williams Partners LP
    ("party:a522fad4-a21c-5448-8dda-58830a347858:target:0", "cik:1324518"),
    # Williams Partners LP -> Williams Partners LP
    ("party:bc6de05c-3975-5ef8-89ec-538e89a41bbb:acquirer:0", "cik:1324518"),
    # Willis Towers Watson Public Limited Company -> Willis Towers Watson Plc
    ("name:willis towers watson public ltd co", "cik:1140536"),
    ("name:windstream corp", "name:windstream holdings inc"),  # Windstream Corp. -> Windstream Holdings, Inc.
    ("cik:1492658", "name:wright medical group nv"),  # Tornier N.V. -> Wright Medical Group NV
    ("name:zimmer holdings inc", "cik:1136869"),  # Zimmer Holdings, Inc. -> Zimmer Biomet Holdings, Inc.
)

# (agreement uuid, identity) -> the company that record is part of, where only
# some records of an identity belong there.
SAME_RECORDS: tuple[tuple[str, str, str], ...] = (
    # STERIS Corp. -> STERIS plc
    (
        "0423c55a-deb4-5fb4-b17e-db41cc062bcd",
        "cik:815065",
        "cik:1757898",
    ),
    # Spectrum Brands, Inc. -> Spectrum Brands Holdings, Inc.
    (
        "14af9e93-d085-5c61-9c94-7fa8413d006e",
        "cik:1028985",
        "cik:1487730",
    ),
    # Medtronic, Inc. -> Medtronic Plc
    (
        "31ab9fae-a385-5265-8432-9ddbbb038c31",
        "name:medtronic inc",
        "name:medtronic plc",
    ),
    # Select Medical Corp. -> Select Medical Holdings Corp.
    (
        "36c2177b-274a-58a5-82d7-d1ba1003be0f",
        "cik:1035688",
        "cik:1320414",
    ),
    # STERIS Corp. -> STERIS plc
    (
        "38521db6-8445-5dc1-b222-7fbc661f4837",
        "cik:815065",
        "cik:1757898",
    ),
    # STERIS Corp. -> STERIS plc
    (
        "3eb35d62-2e20-5d9e-98e8-91a0f0f82186",
        "cik:815065",
        "cik:1757898",
    ),
    # STERIS Corp. -> STERIS plc
    (
        "3f9c8d9f-6d5a-5be4-aaee-b0787757d199",
        "cik:815065",
        "cik:1757898",
    ),
    # Medtronic, Inc. -> Medtronic Plc
    (
        "44f52c09-064f-5d37-83ae-9b3b581fd322",
        "name:medtronic inc",
        "name:medtronic plc",
    ),
    # Spectrum Brands, Inc. -> Spectrum Brands Holdings, Inc.
    (
        "5fcb9769-74e5-5e76-842a-0d4e004fc494",
        "cik:1028985",
        "cik:1487730",
    ),
    # Medtronic, Inc. -> Medtronic Plc
    (
        "908bbc6a-f3ae-5538-8119-8eb88a69e719",
        "name:medtronic inc",
        "name:medtronic plc",
    ),
    # Spectrum Brands, Inc. -> Spectrum Brands Holdings, Inc.
    (
        "99f335a1-dc1f-5a8c-835e-207b83cab570",
        "cik:1028985",
        "cik:1487730",
    ),
    # Select Medical Corp. -> Select Medical Holdings Corp.
    (
        "b002d903-30ae-50f6-90df-7868d96d9dd1",
        "cik:1035688",
        "cik:1320414",
    ),
    # Medtronic, Inc. -> Medtronic Plc
    (
        "b5dbb147-da00-5de8-9d5c-14a1a445ebcb",
        "name:medtronic inc",
        "name:medtronic plc",
    ),
    # Select Medical Corp. -> Select Medical Holdings Corp.
    (
        "ceac893c-845b-5db4-90b8-62d4b62d06a7",
        "cik:1035688",
        "cik:1320414",
    ),
    # Spectrum Brands, Inc. -> Spectrum Brands Holdings, Inc.
    (
        "e0fe7bff-c16b-5b46-8331-8a6a234cfd92",
        "cik:1028985",
        "cik:1487730",
    ),
    # Medtronic, Inc. -> Medtronic Plc
    (
        "e15be8a5-30fb-51d4-b278-c4eeaa9c0ae7",
        "name:medtronic inc",
        "name:medtronic plc",
    ),
)
