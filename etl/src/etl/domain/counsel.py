from __future__ import annotations

import re


_MULTI_COUNSEL_SPLIT_RE = re.compile(r"\s*;\s*|\s*\n+\s*|\s+/\s+")
_AND_SUFFIX_CONNECTOR_RE = re.compile(
    r"(?i)\b(?:llp|l\.l\.p\.|pc|p\.c\.|professional corporation|pllc|plc|llc|ltd|lp|l\.p\.|n\.v\.|a\.p\.c\.|corp\.|corporation)\b\s+and\s+"
)
# Joined-firm splitting ("RC Law LLP, Loeb & Loeb LLP"): see _is_firm_boundary.
_JOINED_FIRM_CONNECTOR_RE = re.compile(r",\s+|\s+and\s+|\s+&\s+", re.I)
_JOINED_FIRM_SUFFIX_END_RE = re.compile(
    r"(?i)(?:,\s*|\s+)(?:llp|l\.l\.p\.?|pc|p\.c\.?|pllc|p\.l\.l\.c\.?|llc|l\.l\.c\.?|pa|p\.a\.?|plc|ltd\.?)$"
)
_FIRM_TYPE_TAIL_RE = re.compile(r"(?i)\b(?:solicitors|law offices|law firm|advocates)$")
_NON_FIRM_TOKENS = {
    "a", "the", "at", "of", "law", "attorneys", "associates", "affiliates", "partners", "co",
    "company", "professional", "association", "corporation", "limited", "llp", "llc", "pllc",
    "lllp", "llo", "pll", "pllp", "lc", "pa", "pc", "plc", "ltd", "inc", "corp", "nv", "apc", "sc",
}
_TRAILING_GEO_PAREN_RE = re.compile(r"\s*\((?:us|u\.s\.|usa|ny|delaware|uk)\)\s*$", re.I)
_TRAILING_SUFFIX_RE = re.compile(
    "".join(
        (
            r"(?i)(?:",
            r"(?:,|\s)+",
            r"(?:",
            r"llp|l\.l\.p\.|limited liability partnership|",
            r"pc|p\.c\.|professional corporation|",
            r"pllc|plc|llc|ltd|",
            r"lp|l\.p\.|",
            r"corp\.?|corporation|",
            r"inc\.?|",
            r"n\.v\.|",
            r"a\.p\.c\.|",
            r"s\.c\.",
            r")",
            r")+\.?\s*$",
        )
    )
)
_CANONICAL_PUNCT_RE = re.compile(r"[^a-z0-9 ]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CANONICAL_STOPWORDS = {
    "llp",
    "pc",
    "professional",
    "corporation",
    "pllc",
    "plc",
    "llc",
    "lp",
    "corp",
    "inc",
    "ltd",
    "nv",
    "apc",
    "sc",
}
_EXACT_DISPLAY_OVERRIDES = {
    "Advokatfirma DLA Piper Norway DA": "DLA Piper",
    "Becker & Poliakoff, P.A.": "Becker & Poliakoff",
    "Manatt, Phelps & Philips": "Manatt, Phelps & Phillips",
    "MCCARTHY TÉTRAULT": "McCarthy Tetrault",
    "Neuberger, Quinn, Gielen, Rubin & Gibber, P.A.": "Neuberger Quinn Gielen Rubin & Gibber",
    "Nishimura & Asahi (Gaikokuho Kyodo Jigyo)": "Nishimura & Asahi",
    "Nutter, McLennen & Fish": "Nutter McClennen & Fish",
    "Richards, Layton & Finger, P.A.": "Richards, Layton & Finger",
    "Rimôn": "Rimon",
    "Robinson Bradshaw & Hinson, PA": "Robinson Bradshaw & Hinson",
    "Robinson, Bradshaw & Hinson, P.A.": "Robinson Bradshaw & Hinson",
    "Scudder Law Firm P.C., L.L.O.": "Scudder Law Firm",
    "Sherman & Howard L.L.C.": "Sherman & Howard",
    "Sills Cummis Radin Tischman Epstein & Gross, P.A.": "Sills Cummis Radin Tischman Epstein & Gross",
    "Stibbe CVBA": "Stibbe",
    "Stikeman Elliot": "Stikeman Elliott",
    "Thacher Profitt & Wood": "Thacher Proffitt & Wood",
    "Venture Law Group A": "Venture Law Group",
    "Watchell, Lipton, Rosen & Katz": "Wachtell, Lipton, Rosen & Katz",
    "Walder Wyss AG": "Walder Wyss",
    "Williams Mullen, A": "Williams Mullen",
    "Womble Caryle Sandridge & Rice": "Womble Carlyle Sandridge & Rice",
    "JunHe Law Offices": "Jun He Law Offices",
    "Keating, Muething & Klekamp, P.L.L.": "Keating Muething & Klekamp PLL",
    "LeClairRyan, A": "LeClairRyan",
    "Ledgewood Law Firm": "Ledgewood",
    "LEWIS, RICE & FINGERSH, L.C.": "Lewis, Rice & Fingersh",
    "Lindquist & Vennum PLLP": "Lindquist & Vennum",
    "Herzog, Fox & Neeman": "Herzog, Fox & Ne'eman",
    "Hill, Ward & Henderson, P.A.": "Hill Ward Henderson",
    "Hinkle Elkouri Law Firm L.L.C.": "Hinkle Elkouri Law Firm",
    "Hogan Lovells US": "Hogan Lovells",
    "Eaton & VanWinkle": "Eaton & Van Winkle",
    "Fox Rothschild": "Fox Rothchild",
    "Freshfields Bruckhaus Deringer US": "Freshfields Bruckhaus Deringer",
    "Fried, Frank, Harris, Shiver & Jacobson": "Fried, Frank, Harris, Shriver & Jacobson",
    "Fulbright & Jaworski L.L.P": "Fulbright & Jaworski",
    "Goodwin Proctor": "Goodwin Procter",
    "Greenberg Traurig, P.A.": "Greenberg Traurig",
    "Greenberg Traurig P.A.": "Greenberg Traurig",
    "Greenberg, Traurig, PA": "Greenberg Traurig",
    "Gunderson Dettmer Stough Villeneuve Franklin & Hachigian": "Gunderson Dettmer Stough Villenueve Franklin & Hachigian",
    "Akerman Senterfitt, P.A.": "Akerman Senterfitt",
    "Allen & Overy SCS": "Allen & Overy",
    "Baker, Donelson, Bearman, Caldwell & Berkowitz, a": "Baker, Donelson, Bearman, Caldwell & Berkowitz",
    "Blake, Cassels & Graydon": "Blakes, Cassels & Graydon",
    "Bryan Cave HRO": "Bryan Cave",
    "Buchalter, a": "Buchalter",
    "Clifford Chance Prague": "Clifford Chance",
    "McCann FitzGerald Solicitors": "McCann FitzGerald",
    "Studio Legale Associato in association with Clifford Chance": "Clifford Chance",
    "Clifford Chance US": "Clifford Chance",
    "Cooley HK": "Cooley",
    "Crowe & Dunlevy, A": "Crowe & Dunlevy",
    "Dentons Canada": "Dentons",
    "Dentons US": "Dentons",
    "JonesDay": "Jones Day",
    "Kirkland & Ellis International": "Kirkland & Ellis",
    "Latham & Watkins (London)": "Latham & Watkins",
    "Skadden, Arps, Slate, Meager & Flom": "Skadden, Arps, Slate, Meagher & Flom",
    "Skadden, Arps, Slate, Meager & Flom (Illinois)": "Skadden, Arps, Slate, Meagher & Flom",
    "Skadden, Arps, Slate, Meagher & Flom (Illinois)": "Skadden, Arps, Slate, Meagher & Flom",
    "Skadden, Arps, Slate, Meagher & Flom LLP & Affiliates": "Skadden, Arps, Slate, Meagher & Flom",
    "Wilmer Culter Pickering Hale & Dorr": "Wilmer Cutler Pickering Hale & Dorr",
    "Sidley Austin Brown & Wood": "Sidley Austin",
    "Simpson Thacher & Barlett": "Simpson Thacher & Bartlett",
    "Simpson Thacher & Bartlettt": "Simpson Thacher & Bartlett",
    "Simpson Thatcher & Bartlett": "Simpson Thacher & Bartlett",
    "Pillsbury Winthrop Shaw Pitman": "Pillsbury Winthrop Shaw Pittman",
    "Parr Brown Gee & Loveless, P.C": "Parr Brown Gee & Loveless",
    "Norton Rose Canada": "Norton Rose",
    "Norton Rose Fulbright (Asia)": "Norton Rose Fulbright",
    "Norton Rose Fulbright Canada": "Norton Rose Fulbright",
    "Norton Rose Fulbright US": "Norton Rose Fulbright",
    "Neuberger Quinn Gielen Rubin Gibber P.A.": "Neuberger Quinn Gielen Rubin & Gibber",
    "Neuberger, Quinn, Gielen, Rubin & Gibber, PA": "Neuberger Quinn Gielen Rubin & Gibber",
    "Morrison & Forrester": "Morrison & Foerster",
    "Mintz, Levin, Cohn, Ferris, Glosky & Popeo": "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo",
    "Mintz, Levin, Cohn, Ferris, Glovsky & Pope": "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo",
    "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo, P.C": "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo",
    "Mintz, Levin, Cohn, Ferris, Glovsky, & Popeo": "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo",
    "Milbank (Hong Kong)": "Milbank",
    "Meitar Liquornik Geva Leshem Tal, Law Offices": "Meitar Liquornik Geva Leshem Tal",
    "McGuire Woods": "McGuireWoods",
    "McGrath North Mullin & Kratz, PC LLO": "McGrath, North, Mullin & Kratz",
    "McCarthy Tétrault": "McCarthy Tetrault",
    "Luse Gorman Pomerenck & Schick": "Luse Gorman Pomerenk & Schick",
    "Lindquist & Vennum P.L.L.P.": "Lindquist & Vennum",
    "Lindquist & Vennum, PLLP": "Lindquist & Vennum",
    "Lindquist + Vennum": "Lindquist & Vennum",
    "Lewis, Rice & Fingersh, L.C.": "Lewis, Rice & Fingersh",
    "Lewis, Rice & Fingersh, LC": "Lewis, Rice & Fingersh",
    "Leonard, Street & Deinard P.A.": "Leonard, Street & Deinard",
    "Leonard, Street & Deinard PA": "Leonard, Street & Deinard",
    "Leonard, Street & Deinard Professional Association": "Leonard, Street & Deinard",
    "LeClair Ryan, A": "LeClairRyan",
    "Kohrman Jackson & Krantz P.L.L.": "Kohrman Jackson & Krantz",
    "Kohrman Jackson & Krantz, PLL": "Kohrman Jackson & Krantz",
    "DLA Piper (Canada)": "DLA Piper",
    "DLA Piper Rudnick Gray Cary": "DLA Piper",
    "DLA Piper Rudnick Gray Cary US": "DLA Piper",
    "DLA Piper Singapore Pte.": "DLA Piper",
    "DLA Piper UK": "DLA Piper",
    "DLA Piper US": "DLA Piper",
    "Davis Polk & Wardell": "Davis Polk & Wardwell",
    "Davis Polk & Wardwell London": "Davis Polk & Wardwell",
}
_EXACT_MULTI_FIRM_SPLITS = {
    "Ropes & Gray LLP, Hogan Lovells US": ["Ropes & Gray", "Hogan Lovells"],
    "Erdinast, Ben Nathan, Toledano & Co. with Hamburger Evron": [
        "Erdinast, Ben Nathan, Toledano & Co.",
        "Hamburger Evron",
    ],
    "Smith Mackinnon, PA & Smith Gambrell & Russell, LLLP": [
        "Smith Mackinnon, PA",
        "Smith Gambrell & Russell",
    ],
    "Smith, Anderson, Blount, Dorsett, Mitchell & Jernigan L.L.P. & Troutman Sanders": [
        "Smith, Anderson, Blount, Dorsett, Mitchell & Jernigan",
        "Troutman Sanders",
    ],
    "Vinson & Elkins L.L.P. & Clifford Chance": [
        "Vinson & Elkins",
        "Clifford Chance",
    ],
    "Wachtell, Lipton, Rosen & Katz & Creel, Garcia-Cuellar y Muggenburg": [
        "Wachtell, Lipton, Rosen & Katz",
        "Creel, Garcia-Cuellar y Muggenburg",
    ],
    "Wachtell, Lipton, Rosen & Katz & Troutman Pepper Hamilton Sanders": [
        "Wachtell, Lipton, Rosen & Katz",
        "Troutman Pepper Hamilton Sanders",
    ],
    "Hinkle Elkouri Law Firm L.L.C. & Thompson & Knight": [
        "Hinkle Elkouri Law Firm",
        "Thompson & Knight",
    ],
    "Eversheds Sutherland (US) LLP, Simpson Thacher & Bartlett": [
        "Eversheds Sutherland",
        "Simpson Thacher & Bartlett",
    ],
    "Faegre Drinker Biddle & Reath LLP, Goodmans LLP, Kirkland & Ellis": [
        "Faegre Drinker Biddle & Reath",
        "Goodmans",
        "Kirkland & Ellis",
    ],
    "Akerman Senterfitt & Berger Singerman, P.A.": [
        "Akerman Senterfitt",
        "Berger Singerman",
    ],
    "Arthur Cox & Simpson Thacher & Bartlett": [
        "Arthur Cox",
        "Simpson Thacher & Bartlett",
    ],
    "Baker, Donelson, Bearman, Caldwell & Berkowitz, P.C. & Akin Gump Strauss Hauer & Feld": [
        "Baker, Donelson, Bearman, Caldwell & Berkowitz",
        "Akin Gump Strauss Hauer & Feld",
    ],
    "Jones Day & Caraza y Morayta": ["Jones Day", "Caraza y Morayta"],
    "Kirkland & Ellis LLP, Wyrick Robbins Yates & Ponton": [
        "Kirkland & Ellis",
        "Wyrick Robbins Yates & Ponton",
    ],
    "Latham & Watkins LLP, Stikeman Elliott": ["Latham & Watkins", "Stikeman Elliott"],
    "Slaughter & May, Skadden, Arps, Slate, Meagher & Flom": [
        "Slaughter & May",
        "Skadden, Arps, Slate, Meagher & Flom",
    ],
    "Sidley & Austin, Orrick, Herrington & Sutcliffe": [
        "Sidley Austin",
        "Orrick, Herrington & Sutcliffe",
    ],
    "Meitar | Law Offices & Goodwin Procter": ["Meitar | Law Offices", "Goodwin Procter"],
    "Meitar | Law Offices & Greenberg Traurig": ["Meitar | Law Offices", "Greenberg Traurig"],
    "DLA Piper LLP (US) & Hogan Lovells US": ["DLA Piper", "Hogan Lovells"],
    "Davis Polk & Wardwell & Andrews Kurth": ["Davis Polk & Wardwell", "Andrews Kurth"],
    "Davis Polk & Wardwell & Munger, Tolles & Olson": [
        "Davis Polk & Wardwell",
        "Munger, Tolles & Olson",
    ],
    "Davis Polk & Wardwell & Osler, Hoskin & Harcourt": [
        "Davis Polk & Wardwell",
        "Osler, Hoskin & Harcourt",
    ],
}
_PREFERRED_DISPLAY_BY_NORMALIZED = {
    "advokatfirma dla piper norway da": "DLA Piper",
    "akerman senterfitt": "Akerman Senterfitt",
    "becker poliakoff": "Becker & Poliakoff",
    "manatt phelps philips": "Manatt, Phelps & Phillips",
    "mccarthy t trault": "McCarthy Tetrault",
    "neuberger quinn gielen rubin gibber pa": "Neuberger Quinn Gielen Rubin & Gibber",
    "nishimura asahi gaikokuho kyodo jigyo": "Nishimura & Asahi",
    "nutter mclennen fish": "Nutter McClennen & Fish",
    "richards layton finger": "Richards, Layton & Finger",
    "richards layton finger p a": "Richards, Layton & Finger",
    "richards layton finger pa": "Richards, Layton & Finger",
    "rim n": "Rimon",
    "robinson bradshaw hinson p a": "Robinson Bradshaw & Hinson",
    "robinson bradshaw hinson pa": "Robinson Bradshaw & Hinson",
    "scudder law firm p c l l o": "Scudder Law Firm",
    "sherman howard l l c": "Sherman & Howard",
    "sills cummis radin tischman epstein gross pa": "Sills Cummis Radin Tischman Epstein & Gross",
    "stibbe cvba": "Stibbe",
    "thacher profitt wood": "Thacher Proffitt & Wood",
    "venture law group a": "Venture Law Group",
    "watchell lipton rosen katz": "Wachtell, Lipton, Rosen & Katz",
    "walder wyss ag": "Walder Wyss",
    "wikborg rein advokatfirma as": "Wikborg Rein",
    "wikborg rein co": "Wikborg Rein",
    "williams mullen a": "Williams Mullen",
    "womble caryle sandridge rice": "Womble Carlyle Sandridge & Rice",
    "johnston allison hord p a": "Johnston Allison & Hord",
    "johnston allison hord pa": "Johnston Allison & Hord",
    "junhe law offices": "Jun He Law Offices",
    "keating muething klekamp": "Keating Muething & Klekamp PLL",
    "ledgewood law firm": "Ledgewood",
    "lewis rice fingersh l c": "Lewis, Rice & Fingersh",
    "lindquist vennum pllp": "Lindquist & Vennum",
    "herzog fox neeman": "Herzog, Fox & Ne'eman",
    "hill ward henderson": "Hill Ward Henderson",
    "hinkle elkouri law firm": "Hinkle Elkouri Law Firm",
    "hogan lovells us": "Hogan Lovells",
    "eaton vanwinkle": "Eaton & Van Winkle",
    "fox rothschild": "Fox Rothchild",
    "freshfields bruckhaus deringer us": "Freshfields Bruckhaus Deringer",
    "fried frank harris shiver jacobson": "Fried, Frank, Harris, Shriver & Jacobson",
    "fulbright jaworski l l p": "Fulbright & Jaworski",
    "goodwin proctor": "Goodwin Procter",
    "greenberg traurig p a": "Greenberg Traurig",
    "greenberg traurig pa": "Greenberg Traurig",
    "gunderson dettmer stough villeneuve franklin hachigian": "Gunderson Dettmer Stough Villenueve Franklin & Hachigian",
    "allen overy scs": "Allen & Overy",
    "baker donelson bearman caldwell berkowitz a": "Baker, Donelson, Bearman, Caldwell & Berkowitz",
    "blake cassels graydon": "Blakes, Cassels & Graydon",
    "bryan cave hro": "Bryan Cave",
    "buchalter a": "Buchalter",
    "clifford chance prague": "Clifford Chance",
    "clifford chance us": "Clifford Chance",
    "cooley hk": "Cooley",
    "crowe dunlevy a": "Crowe & Dunlevy",
    "dentons canada": "Dentons",
    "dentons us": "Dentons",
    "jonesday": "Jones Day",
    "kirkland ellis international": "Kirkland & Ellis",
    "latham watkins london": "Latham & Watkins",
    "skadden arps slate meager flom": "Skadden, Arps, Slate, Meagher & Flom",
    "skadden arps slate meager flom illinois": "Skadden, Arps, Slate, Meagher & Flom",
    "skadden arps slate meagher flom illinois": "Skadden, Arps, Slate, Meagher & Flom",
    "skadden arps slate meagher flom affiliates": "Skadden, Arps, Slate, Meagher & Flom",
    "wilmer culter pickering hale dorr": "Wilmer Cutler Pickering Hale & Dorr",
    "sidley austin brown wood": "Sidley Austin",
    "simpson thacher barlett": "Simpson Thacher & Bartlett",
    "simpson thacher bartlettt": "Simpson Thacher & Bartlett",
    "simpson thatcher bartlett": "Simpson Thacher & Bartlett",
    "pillsbury winthrop shaw pitman": "Pillsbury Winthrop Shaw Pittman",
    "parr brown gee loveless": "Parr Brown Gee & Loveless",
    "norton rose canada": "Norton Rose",
    "norton rose fulbright asia": "Norton Rose Fulbright",
    "norton rose fulbright canada": "Norton Rose Fulbright",
    "norton rose fulbright us": "Norton Rose Fulbright",
    "neuberger quinn gielen rubin gibber": "Neuberger Quinn Gielen Rubin & Gibber",
    "morrison forrester": "Morrison & Foerster",
    "mintz levin cohn ferris glosky popeo": "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo",
    "mintz levin cohn ferris glovsky pope": "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo",
    "mintz levin cohn ferris glovsky popeo": "Mintz, Levin, Cohn, Ferris, Glovsky & Popeo",
    "milbank hong kong": "Milbank",
    "meitar liquornik geva leshem tal law offices": "Meitar Liquornik Geva Leshem Tal",
    "mcguire woods": "McGuireWoods",
    "mcgrath north mullin kratz pc llo": "McGrath, North, Mullin & Kratz",
    "mccarthy tetrault": "McCarthy Tetrault",
    "luse gorman pomerenck schick": "Luse Gorman Pomerenk & Schick",
    "lindquist vennum": "Lindquist & Vennum",
    "lewis rice fingersh": "Lewis, Rice & Fingersh",
    "leonard street deinard": "Leonard, Street & Deinard",
    "leclair ryan a": "LeClairRyan",
    "leclairryan": "LeClairRyan",
    "kohrman jackson krantz": "Kohrman Jackson & Krantz",
    "dla piper canada": "DLA Piper",
    "dla piper rudnick gray cary": "DLA Piper",
    "dla piper rudnick gray cary us": "DLA Piper",
    "dla piper singapore pte": "DLA Piper",
    "dla piper uk": "DLA Piper",
    "dla piper us": "DLA Piper",
    "davis polk wardell": "Davis Polk & Wardwell",
    "davis polk wardwell london": "Davis Polk & Wardwell",
}
_MULTI_FIRM_SPLITS_BY_NORMALIZED = {
    "ropes gray hogan lovells us": ["Ropes & Gray", "Hogan Lovells"],
    "smith mackinnon smith gambrell russell lllp": [
        "Smith Mackinnon, PA",
        "Smith Gambrell & Russell",
    ],
    "smith anderson blount dorsett mitchell jernigan troutman sanders": [
        "Smith, Anderson, Blount, Dorsett, Mitchell & Jernigan",
        "Troutman Sanders",
    ],
    "vinson elkins clifford chance": ["Vinson & Elkins", "Clifford Chance"],
    "wachtell lipton rosen katz creel garcia cuellar y muggenburg": [
        "Wachtell, Lipton, Rosen & Katz",
        "Creel, Garcia-Cuellar y Muggenburg",
    ],
    "wachtell lipton rosen katz troutman pepper hamilton sanders": [
        "Wachtell, Lipton, Rosen & Katz",
        "Troutman Pepper Hamilton Sanders",
    ],
    "hinkle elkouri law firm thompson knight": [
        "Hinkle Elkouri Law Firm",
        "Thompson & Knight",
    ],
    "eversheds sutherland us simpson thacher bartlett": [
        "Eversheds Sutherland",
        "Simpson Thacher & Bartlett",
    ],
    "faegre drinker biddle reath goodmans kirkland ellis": [
        "Faegre Drinker Biddle & Reath",
        "Goodmans",
        "Kirkland & Ellis",
    ],
    "akerman senterfitt berger singerman": [
        "Akerman Senterfitt",
        "Berger Singerman",
    ],
    "arthur cox simpson thacher bartlett": [
        "Arthur Cox",
        "Simpson Thacher & Bartlett",
    ],
    "baker donelson bearman caldwell berkowitz akin gump strauss hauer feld": [
        "Baker, Donelson, Bearman, Caldwell & Berkowitz",
        "Akin Gump Strauss Hauer & Feld",
    ],
    "jones day caraza y morayta": ["Jones Day", "Caraza y Morayta"],
    "kirkland ellis wyrick robbins yates ponton": [
        "Kirkland & Ellis",
        "Wyrick Robbins Yates & Ponton",
    ],
    "latham watkins stikeman elliott": ["Latham & Watkins", "Stikeman Elliott"],
    "slaughter may skadden arps slate meagher flom": [
        "Slaughter & May",
        "Skadden, Arps, Slate, Meagher & Flom",
    ],
    "sidley austin orrick herrington sutcliffe": [
        "Sidley Austin",
        "Orrick, Herrington & Sutcliffe",
    ],
    "meitar law offices goodwin procter": ["Meitar | Law Offices", "Goodwin Procter"],
    "meitar law offices greenberg traurig": ["Meitar | Law Offices", "Greenberg Traurig"],
    "dla piper hogan lovells": ["DLA Piper", "Hogan Lovells"],
    "davis polk wardwell andrews kurth": ["Davis Polk & Wardwell", "Andrews Kurth"],
    "davis polk wardwell munger tolles olson": [
        "Davis Polk & Wardwell",
        "Munger, Tolles & Olson",
    ],
    "davis polk wardwell osler hoskin harcourt": [
        "Davis Polk & Wardwell",
        "Osler, Hoskin & Harcourt",
    ],
}


def _normalized_counsel_key(value: str) -> str:
    normalized = value.lower()
    normalized = normalized.replace("&", " and ")
    normalized = _CANONICAL_PUNCT_RE.sub(" ", normalized)
    normalized = normalized.replace(" and ", " ")
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    tokens = [
        token for token in normalized.split(" ") if token and token not in _CANONICAL_STOPWORDS
    ]
    return " ".join(tokens)


def _clean_display_candidate(raw_name: str) -> str:
    cleaned = raw_name.strip().strip(";,")
    if not cleaned:
        return ""
    while True:
        next_cleaned = _TRAILING_GEO_PAREN_RE.sub("", cleaned).strip()
        next_cleaned = _TRAILING_SUFFIX_RE.sub("", next_cleaned).strip().strip(",;")
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    cleaned = re.sub(r"\s+and\s+", " & ", cleaned, flags=re.I)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _split_after_legal_suffix_connector(value: str) -> list[str]:
    parts: list[str] = []
    start = 0
    for match in _AND_SUFFIX_CONNECTOR_RE.finditer(value):
        split_at = value[: match.end()].lower().rfind(" and ")
        if split_at <= start:
            continue
        parts.append(value[start:split_at])
        start = match.end()
    parts.append(value[start:])
    return parts


def _looks_like_firm(value: str) -> bool:
    if not value or not value[0].isupper():
        return False
    tokens = _normalized_counsel_key(_clean_display_candidate(value) or value).split(" ")
    return any(len(token) > 1 and token not in _NON_FIRM_TOKENS for token in tokens)


def _ends_with_legal_suffix(value: str) -> bool:
    return bool(_JOINED_FIRM_SUFFIX_END_RE.search(value))


def _is_firm_boundary(left: str, connector: str, right: str) -> bool:
    """True when `left` is a complete firm name and `right` starts another firm.

    Only splits on evidence that the left side is finished: a legal suffix, a firm-type
    word ("Solicitors", "Law Offices"), or a complete "X & Y" name followed by another
    suffixed "X & Y" name. A comma inside one firm's name ("Weil, Gotshal & Manges")
    has none of these, so it never splits.
    """
    if not _looks_like_firm(right):
        return False
    right_has_firm_shape = " & " in right or " and " in right.lower() or _ends_with_legal_suffix(right)
    if _ends_with_legal_suffix(left):
        return right_has_firm_shape
    if connector != "&" and " & " in left and " & " in right and _ends_with_legal_suffix(right):
        return True
    return connector != "," and bool(_FIRM_TYPE_TAIL_RE.search(left)) and right_has_firm_shape


def _split_joined_firms(value: str) -> list[str]:
    for match in _JOINED_FIRM_CONNECTOR_RE.finditer(value):
        left, right = value[: match.start()].strip(), value[match.end() :].strip()
        connector = match.group(0).strip().lower()
        if _is_firm_boundary(left, connector, right):
            return [left, *_split_joined_firms(right)]
    return [value]


def split_counsel_names(value: object | None) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, str):
        raise TypeError("Counsel value must be a string or null.")
    cleaned = value.strip()
    if not cleaned:
        return []

    segments: list[str] = []
    for chunk in _MULTI_COUNSEL_SPLIT_RE.split(cleaned):
        chunk = chunk.strip().strip(";,")
        if not chunk:
            continue
        for subchunk in _split_after_legal_suffix_connector(chunk):
            normalized = subchunk.strip().strip(";,")
            if normalized:
                cleaned = _clean_display_candidate(normalized)
                if not cleaned:
                    continue
                exact_split = _EXACT_MULTI_FIRM_SPLITS.get(cleaned)
                if exact_split is not None:
                    segments.extend(exact_split)
                    continue
                normalized_key = _normalized_counsel_key(cleaned)
                split_names = _MULTI_FIRM_SPLITS_BY_NORMALIZED.get(normalized_key)
                if split_names is None:
                    segments.extend(_split_joined_firms(normalized))
                    continue
                segments.extend(split_names)
    return segments


def canonicalize_counsel_name(value: object | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("Counsel value must be a string or null.")
    display_candidate = _clean_display_candidate(value)
    if not display_candidate:
        return None
    exact_override = _EXACT_DISPLAY_OVERRIDES.get(display_candidate)
    if exact_override is not None:
        return _normalized_counsel_key(exact_override)
    normalized_key = _normalized_counsel_key(display_candidate)
    if not normalized_key:
        return None
    preferred_display = _PREFERRED_DISPLAY_BY_NORMALIZED.get(normalized_key)
    if preferred_display is not None:
        return _normalized_counsel_key(preferred_display)
    return normalized_key


def format_counsel_display_name(value: object | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("Counsel value must be a string or null.")
    display_candidate = _clean_display_candidate(value)
    if not display_candidate:
        return None
    exact_override = _EXACT_DISPLAY_OVERRIDES.get(display_candidate)
    if exact_override is not None:
        return exact_override
    normalized_key = _normalized_counsel_key(display_candidate)
    return _PREFERRED_DISPLAY_BY_NORMALIZED.get(normalized_key, display_candidate)
