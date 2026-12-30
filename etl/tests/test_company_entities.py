from __future__ import annotations

import unittest
from typing import Any

from sqlalchemy import create_engine, text

from etl.agent.companies import apply_changes, plan_changes
from etl.domain.company_entities import build_company_entities, name_key, split_parties


def _row(uuid: str, target: str, acquirer: str, filer: str = "", cik: str = "", filed: str = "2020-01-01") -> dict[str, Any]:
    return {
        "agreement_uuid": uuid,
        "target": target,
        "acquirer": acquirer,
        "filing_date": filed,
        "filing_company_name": filer,
        "filing_company_cik": cik,
    }


def _links(rows: list[dict[str, Any]]) -> dict[tuple[str, str, int], tuple[str, str]]:
    built = build_company_entities(rows)
    return {(l.agreement_uuid, l.side, l.position): (l.identity_key, l.method) for l in built.links}


class NameTests(unittest.TestCase):
    def test_legal_form_counts_but_its_spelling_does_not(self):
        self.assertEqual(name_key("The Acme Company"), name_key("ACME CO."))
        self.assertNotEqual(name_key("Acme Inc."), name_key("Acme Corp."))

    def test_listed_parties_and_a_sold_business(self):
        self.assertEqual(
            split_parties("Acme /Widget Business/; Anvil d/b/a Hammer", "target"),
            [("Acme", "Acme /Widget Business/"), ("Anvil d/b/a Hammer", "Anvil d/b/a Hammer")],
        )
        self.assertEqual(split_parties("Acme /Management/", "acquirer"), [("Acme /Management/",) * 2])
        self.assertEqual(split_parties("Acme /Old/", "target"), [("Acme /Old/",) * 2])


class IdentityTests(unittest.TestCase):
    def test_the_filer_number_goes_to_the_party_it_names(self):
        links = _links([_row("a", "Small Inc.", "Big Inc.", "BIG INC", "0000000005")])
        self.assertEqual(links[("a", "acquirer", 0)], ("cik:5", "filer"))
        self.assertEqual(links[("a", "target", 0)], ("name:small inc", "name"))

    def test_a_parent_that_filed_gives_no_party_its_number(self):
        links = _links([_row("a", "Small Inc.", "Big Merger Sub", "Big Holdings Corp.", "5")])
        self.assertEqual({method for _, method in links.values()}, {"name"})

    def test_a_state_tag_and_spaced_initials_still_match(self):
        links = _links([_row("a", "F.N.B. Corp.", "Big Inc.", "FNB CORP/FL/", "7")])
        self.assertEqual(links[("a", "target", 0)], ("cik:7", "filer_variant"))

    def test_a_name_on_both_sides_takes_no_number(self):
        links = _links([_row("a", "First Bank", "First Bank", "First Bank", "7")])
        self.assertEqual({method for _, method in links.values()}, {"name"})

    def test_one_number_for_a_name_reaches_its_other_deals(self):
        links = _links([
            _row("a", "T1", "Big Inc.", "Big Inc.", "5"),
            _row("b", "T2", "Big, Inc."),
        ])
        self.assertEqual(links[("b", "acquirer", 0)], ("cik:5", "name_of_filer"))

    def test_two_numbers_for_a_name_never_join(self):
        built = build_company_entities([
            _row("a", "T1", "Twin Inc.", "Twin Inc.", "5"),
            _row("b", "T2", "Twin Inc.", "Twin Inc.", "6"),
            _row("c", "T3", "Twin Inc."),
        ])
        by_uuid = {l.agreement_uuid: l for l in built.links if l.side == "acquirer"}
        self.assertEqual(by_uuid["c"].identity_key, "shared:twin inc")
        self.assertIsNone(by_uuid["c"].filer_cik)
        self.assertTrue(built.companies["shared:twin inc"].is_shared_name)
        self.assertEqual({by_uuid["a"].identity_key, by_uuid["b"].identity_key}, {"cik:5", "cik:6"})

    def test_a_buyer_that_took_the_targets_name_does_not_absorb_it(self):
        links = _links([
            _row("a", "New Name Inc.", "Shell Corp.", "Shell Corp.", "5"),
            _row("b", "T2", "New Name Inc.", "New Name Inc.", "5"),
        ])
        self.assertEqual(links[("a", "acquirer", 0)], ("cik:5", "filer"))
        self.assertEqual(links[("a", "target", 0)], ("name:new name inc", "name"))
        self.assertEqual(links[("b", "acquirer", 0)], ("cik:5", "filer"))

    def test_a_reviewed_shared_name_stays_apart(self):
        links = _links([_row("a", "T1", "First Bancorp")])
        self.assertEqual(links[("a", "acquirer", 0)], ("shared:first bancorp", "shared_name"))

    def test_a_rename_under_one_number_is_one_company_with_the_latest_name(self):
        built = build_company_entities([
            _row("a", "T1", "Old Name Inc.", "Old Name Inc.", "5", "2010-01-01"),
            _row("b", "T2", "New Name Inc.", "New Name Inc.", "5", "2020-01-01"),
        ])
        self.assertEqual(built.companies["cik:5"].name, "New Name Inc.")


class LoadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite://")
        with self.engine.begin() as conn:
            _ = conn.execute(text(
                "CREATE TABLE company (company_id INTEGER PRIMARY KEY, identity_key TEXT UNIQUE, "
                "name TEXT, cik INTEGER, is_shared_name INTEGER)"
            ))
            _ = conn.execute(text(
                "CREATE TABLE agreement_company (agreement_uuid TEXT, side TEXT, position INTEGER, "
                "raw_name TEXT, company_id INTEGER, method TEXT, filer_cik INTEGER, filer_name TEXT, "
                "PRIMARY KEY (agreement_uuid, side, position))"
            ))

    def _load(self, rows: list[dict[str, Any]]) -> dict[str, int]:
        with self.engine.begin() as conn:
            changes = plan_changes(conn, "main", build_company_entities(rows))
            apply_changes(conn, "main", changes)
        return changes.counts()

    def _ids(self) -> dict[str, int]:
        with self.engine.connect() as conn:
            return {str(k): int(i) for i, k in conn.execute(text("SELECT company_id, identity_key FROM company"))}

    def test_a_second_load_changes_nothing_and_ids_stay(self):
        rows = [_row("a", "Small Inc.", "Big Inc.", "Big Inc.", "5")]
        self.assertEqual(self._load(rows)["links_added"], 2)
        ids = self._ids()
        self.assertEqual(set(self._load(rows).values()), {0})
        counts = self._load([_row("a", "Other Inc.", "Big Inc.", "Big Inc.", "5")])
        self.assertEqual(
            (counts["companies_added"], counts["companies_removed"], counts["links_added"], counts["links_removed"]),
            (1, 1, 1, 1),
        )
        self.assertEqual(self._ids()["cik:5"], ids["cik:5"])
        self.assertNotIn("name:small inc", self._ids())

    def test_a_deleted_agreement_loses_its_links(self):
        _ = self._load([_row("a", "T1", "Big Inc."), _row("b", "T2", "Big Inc.")])
        counts = self._load([_row("a", "T1", "Big Inc.")])
        self.assertEqual((counts["links_removed"], counts["companies_removed"]), (2, 1))


if __name__ == "__main__":
    _ = unittest.main()
