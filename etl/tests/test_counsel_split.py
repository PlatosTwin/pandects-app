import unittest

from etl.domain.counsel import canonicalize_counsel_name, format_counsel_display_name, split_counsel_names


def _split(value: str) -> list[str | None]:
    return [format_counsel_display_name(name) for name in split_counsel_names(value)]


JOINED_CASES: list[tuple[str, list[str]]] = [
    ("RC Law LLP, Loeb & Loeb LLP", ["RC Law", "Loeb & Loeb"]),
    ("Liskow & Lewis, Thompson & Knight LLP", ["Liskow & Lewis", "Thompson & Knight"]),
    (
        "Morris, Nichols, Arsht & Tunnell and Baker & Hostetler LLP",
        ["Morris, Nichols, Arsht & Tunnell", "Baker & Hostetler"],
    ),
    ("Levett Rockwood P.C. and Edwards Wildman Palmer LLP", ["Levett Rockwood", "Edwards Wildman Palmer"]),
    (
        "McCann FitzGerald Solicitors and Skadden, Arps, Slate, Meagher & Flom LLP",
        ["McCann FitzGerald", "Skadden, Arps, Slate, Meagher & Flom"],
    ),
    ("Meitar Law Offices and McDermott Will & Emery LLP", ["Meitar Law Offices", "McDermott Will & Emery"]),
    (
        "Erdinast, Ben Nathan, Toledano & Co. with Hamburger Evron",
        ["Erdinast, Ben Nathan, Toledano & Co.", "Hamburger Evron"],
    ),
    ("Studio Legale Associato in association with Clifford Chance", ["Clifford Chance"]),
    ("Smith Mackinnon, PA & Smith Gambrell & Russell LLP", ["Smith Mackinnon, PA", "Smith Gambrell & Russell"]),
]

SINGLE_FIRM_NAMES: list[str] = [
    "Weil, Gotshal & Manges LLP",
    "Skadden, Arps, Slate, Meagher & Flom LLP",
    "Wachtell, Lipton, Rosen & Katz",
    "Paul, Weiss, Rifkind, Wharton & Garrison LLP",
    "Jones, Walker, Waechter, Poitevent, Carrère & Denègre, L.L.P.",
    "Mitchell, Williams, Selig, Gates & Woodyard, P.L.L.C.",
    "Koley Jessen P.C., L.L.O.",
    "Hogan & Hartson L.L.P., Washington, D.C.",
    "Fenwick & West LLP, Mountain View",
    "Ward and Smith, P.A.",
    "Haynes and Boone, LLP",
    "Skadden, Arps, Slate, Meagher & Flom LLP & Affiliates",
]


# Each printed form names one firm, so it must give the same stored name and key.
ONE_FIRM_FORMS: dict[str, list[str]] = {
    "Johnston Allison & Hord": ["Johnston, Allison & Hord, P.A.", "Johnston, Allison & Hord, PA"],
    "Richards, Layton & Finger": [
        "Richards, Layton & Finger, P.A.",
        "Richards Layton & Finger, P.A.",
        "Richards, Layton & Finger, PA",
    ],
    "Robinson Bradshaw & Hinson": [
        "Robinson, Bradshaw & Hinson, P.A.",
        "Robinson Bradshaw & Hinson, P.A.",
        "Robinson Bradshaw & Hinson, PA",
    ],
    "Wikborg Rein": ["Wikborg, Rein & Co.", "Wikborg Rein Advokatfirma AS"],
}


class CounselSplitTests(unittest.TestCase):
    def test_forms_of_one_firm_share_a_name_and_key(self) -> None:
        for name, forms in ONE_FIRM_FORMS.items():
            for form in forms:
                with self.subTest(form=form):
                    self.assertEqual(_split(form), [name])
                    self.assertEqual(canonicalize_counsel_name(form), canonicalize_counsel_name(name))

    def test_joined_firms_are_split(self) -> None:
        for value, expected in JOINED_CASES:
            with self.subTest(value=value):
                self.assertEqual(_split(value), expected)

    def test_single_firm_names_are_not_split(self) -> None:
        for value in SINGLE_FIRM_NAMES:
            with self.subTest(value=value):
                self.assertEqual(len(split_counsel_names(value)), 1)


if __name__ == "__main__":
    unittest.main()
