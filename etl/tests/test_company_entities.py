from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine, text

from etl.agent.companies import apply_changes, plan_changes, run_load
from etl.domain import company_entities
from etl.domain.company_entities import (
    build_company_entities,
    name_key,
    split_parties,
)


def _row(
    uuid: str,
    target: str,
    acquirer: str,
    filer: str = "",
    cik: str = "",
    filed: str = "2020-01-01",
    status: str = "complete",
) -> dict[str, Any]:
    return {
        "deal_status": status,
        "deal_type": "merger",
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

    def test_a_reviewed_former_name_of_the_filer_is_the_filer(self):
        rows = [_row("a", "Small LLC", "Woodward, Inc.", "WOODWARD GOVERNOR CO", "108312")]
        self.assertEqual(_links(rows)[("a", "acquirer", 0)], ("cik:108312", "filer_former"))
        rows[0]["filing_company_cik"] = "5"
        self.assertEqual(_links(rows)[("a", "acquirer", 0)], ("name:woodward inc", "name"))

    def test_a_party_read_as_a_subsidiary_takes_its_own_row(self):
        uuid = "26280762-ddea-52c6-af45-84d5c2a6ee18"
        links = _links([
            _row(uuid, "Dominion Energy, Inc.", "Buyer Co.", "Dominion Resources", "5"),
            _row("b", "T2", "Dominion Energy, Inc.", "Dominion Energy, Inc.", "5"),
        ])
        self.assertEqual(links[(uuid, "target", 0)], (f"party:{uuid}:target:0", "shared_name"))

    def test_a_spac_merger_is_one_company_and_the_shell_stays_apart(self):
        # DraftKings went public through Diamond Eagle, which filed under the number
        # that DraftKings files under now.
        spac, later = "28e1d5b7", "2467b3e6"
        rows = [
            # The state tag is written with a space in the filing's record.
            _row(spac, "DraftKings Inc.", "Diamond Eagle Acquisition Corp.", r"Diamond Eagle Acquisition Corp. \ DE", "1772757",
                 "2019-12-23"),
            _row(later, "Golden Nugget Online Gaming, Inc.", "DraftKings Inc.", "DraftKings Inc.", "1772757", "2021-08-09"),
            _row("z-abandoned", "Other Target LLC", "Diamond Eagle Acquisition Corp.", "Diamond Eagle Acquisition Corp.",
                 "1772757", "2019-06-01", "cancelled"),
            _row("z-holdco", "JackPocket Inc.", "DraftKings Inc.", "DraftKings Inc.", "1883685", "2024-02-15"),
        ]
        links = _links(rows)
        self.assertEqual(links[(spac, "target", 0)], ("cik:1772757", "successor"))
        self.assertEqual(links[(spac, "acquirer", 0)], ("name:diamond eagle acquisition corp", "name"))
        self.assertEqual(links[("z-abandoned", "acquirer", 0)], ("name:diamond eagle acquisition corp", "name"))
        self.assertEqual(links[(later, "acquirer", 0)], ("cik:1772757", "filer"))
        self.assertEqual(links[("z-holdco", "acquirer", 0)], ("cik:1772757", "filer"))

    def test_a_spac_whose_name_does_not_say_so(self):
        rows = [_row("a", "BuzzFeed, Inc.", "890 5th Avenue Partners, Inc.", "890 5th Avenue Partners, Inc.", "1828972")]
        links = _links(rows)
        self.assertEqual(links[("a", "target", 0)], ("cik:1828972", "successor"))
        self.assertEqual(links[("a", "acquirer", 0)], ("name:890 5th avenue partners inc", "name"))

    def test_a_reverse_merger_keeps_the_old_public_company_apart(self):
        # Yumanity filed; Kineta carried on as the public company under its number.
        merger = "823c555b-8beb-53ce-9376-71b4b5e9bf50"
        rows = [
            _row(merger, "Kineta, Inc.", "Yumanity Therapeutics, Inc.", "YUMANITY THERAPEUTICS, INC.", "1445283"),
            _row("z-old", "Proteostasis Inc.", "Yumanity Therapeutics, Inc.", "Yumanity Therapeutics, Inc.", "1445283",
                 "2020-08-24"),
            _row("z-later", "Kineta, Inc.", "TuHURA Biosciences, Inc.", "KINETA, INC./DE", "1445283", "2024-12-11"),
        ]
        links = _links(rows)
        self.assertEqual(links[(merger, "target", 0)], ("cik:1445283", "successor"))
        self.assertEqual(links[(merger, "acquirer", 0)], ("name:yumanity therapeutics inc", "name"))
        self.assertEqual(links[("z-old", "acquirer", 0)], ("name:yumanity therapeutics inc", "name"))
        self.assertEqual(links[("z-later", "target", 0)], ("cik:1445283", "filer_variant"))

    def test_a_shell_that_bought_two_businesses_joins_neither(self):
        rows = [
            _row("a", "Kingfisher Midstream, LLC", "Silver Run Acquisition Corp. II", "Silver Run Acquisition Corp II", "7"),
            _row("b", "Alta Mesa Holdings, LP", "Silver Run Acquisition Corp. II", "Silver Run Acquisition Corp II", "7"),
        ]
        links = _links(rows)
        self.assertEqual(links[("a", "target", 0)], ("name:kingfisher midstream llc", "name"))
        self.assertEqual(links[("b", "target", 0)], ("name:alta mesa holdings lp", "name"))
        self.assertEqual(links[("a", "acquirer", 0)][1], "name")

    def test_a_new_holding_company_keeps_its_own_number(self):
        # Screaming Eagle filed; Lions Gate files under its own number.
        rows = [
            _row("a", "Lions Gate Entertainment Corp.", "Screaming Eagle Acquisition Corp.",
                 "Screaming Eagle Acquisition Corp.", "1893325"),
            _row("b", "Starz", "Lions Gate Entertainment Corp.", "Lions Gate Entertainment Corp.", "929351", "2016-06-30"),
        ]
        links = _links(rows)
        self.assertEqual(links[("a", "target", 0)], ("cik:929351", "name_of_filer"))
        self.assertEqual(links[("a", "acquirer", 0)], ("name:screaming eagle acquisition corp", "name"))

    def test_an_operating_company_with_acquisition_in_its_name_is_no_shell(self):
        rows = [_row("a", "Cortez Oil & Gas, Inc.", "Encore Acquisition Co.", "ENCORE ACQUISITION CO", "1125057")]
        links = _links(rows)
        self.assertEqual(links[("a", "acquirer", 0)], ("cik:1125057", "filer"))
        self.assertEqual(links[("a", "target", 0)][1], "name")

    def test_a_reverse_merger_in_doubt_joins_neither(self):
        rows = [
            _row("7c63a18d-aa32-57d2-999a-3d39a303f6c7", "SideChannel, Inc.", "Cipherloc Corp.", "Cipherloc Corp", "1022505"),
            _row("z-old", "Old Unit LLC", "Cipherloc Corp.", "Cipherloc Corp", "1022505", "2015-01-01"),
        ]
        links = _links(rows)
        self.assertEqual(links[("7c63a18d-aa32-57d2-999a-3d39a303f6c7", "target", 0)], ("name:sidechannel inc", "name"))
        self.assertEqual(links[("7c63a18d-aa32-57d2-999a-3d39a303f6c7", "acquirer", 0)], ("name:cipherloc corp", "name"))
        self.assertEqual(links[("z-old", "acquirer", 0)], ("name:cipherloc corp", "name"))

    def test_a_seller_of_assets_takes_no_number(self):
        row = _row("a", "EnerVest Fund XIV-A, L.P.", "TPG Pace Energy Holdings Corp.",
                   "TPG Pace Energy Holdings Corp.", "1698990")
        links = _links([{**row, "deal_type": "asset_acquisition"}])
        self.assertEqual(links[("a", "target", 0)][1], "name")

    def test_an_old_company_under_an_earlier_name_stays_apart(self):
        rows = [_row("a", "Old Unit LLC", "Menlo Therapeutics Inc.", "Menlo Therapeutics Inc.", "1566044")]
        self.assertEqual(_links(rows)[("a", "acquirer", 0)], ("name:menlo therapeutics inc", "name"))

    def test_two_operating_companies_that_merged_stay_apart(self):
        rows = [
            _row("a", "TCF Financial Corp.", "Chemical Financial Corp.", "Chemical Financial Corp.", "19612"),
            _row("b", "Small Bank Holding Co.", "TCF Financial Corp.", "TCF Financial Corp.", "19612", "2021-01-01"),
        ]
        links = _links(rows)
        self.assertNotEqual(links[("a", "target", 0)][0], links[("a", "acquirer", 0)][0])

    def test_a_pending_spac_merger_joins_nothing(self):
        rows = [_row("a", "Target Co.", "Blue Acquisition Corp.", "Blue Acquisition Corp.", "9", "2026-01-01", "pending")]
        self.assertEqual(_links(rows)[("a", "acquirer", 0)], ("cik:9", "filer"))

    def test_a_listed_join_keeps_the_number_and_the_latest_name(self):
        rows = [
            _row("a", "Small Co. A", "Acme Corp.", "Acme Corp.", "7", "2015-01-01"),
            _row("b", "Small Co. B", "Acme, Darmstadt", filed="2025-01-01"),
        ]
        # The order of a listed pair does not matter.
        with patch.object(company_entities, "_JOINED", [("cik:7", "name:acme darmstadt")]):
            built = build_company_entities(rows)
        links = {(link.agreement_uuid, link.side): (link.identity_key, link.method) for link in built.links}
        self.assertEqual(links[("b", "acquirer")], ("cik:7", "joined"))
        self.assertEqual((built.companies["cik:7"].cik, built.companies["cik:7"].name), (7, "Acme, Darmstadt"))

    def test_a_join_holds_after_a_listed_name_files_under_its_own_number(self):
        rows = [
            _row("a", "Small Co. A", "Acme Inc.", "Acme Inc.", "7", "2012-01-01"),
            _row("b", "Small Co. B", "Acme LLC", "Acme LLC", "9", "2025-01-01"),
        ]
        with patch.object(company_entities, "_JOINED", [("cik:7", "name:acme llc")]):
            built = build_company_entities(rows)
        links = {(link.agreement_uuid, link.side): link for link in built.links}
        self.assertEqual(links[("a", "acquirer")].identity_key, "cik:9")
        # The link still says which number its own filing showed.
        self.assertEqual((links[("a", "acquirer")].filer_cik, links[("a", "acquirer")].method), (7, "joined"))

    def test_a_listed_record_join_leaves_the_other_records(self):
        rows = [_row("a", "Small Co. A", "Acme Ltd."), _row("b", "Small Co. B", "Acme Ltd.")]
        with patch.dict(company_entities._JOINED_RECORDS, {("b", "name:acme ltd"): "name:acme holdings"}):
            links = _links(rows)
        self.assertEqual(links[("a", "acquirer", 0)], ("name:acme ltd", "name"))
        self.assertEqual(links[("b", "acquirer", 0)], ("name:acme holdings", "joined"))

    def test_a_buyer_group_never_joins_another_deal(self):
        links = _links([
            _row("a", "T1", "Acme Inc. /Private Group/"),
            _row("b", "T2", "Acme Inc. /Private Group/"),
        ])
        self.assertEqual({method for _, method in links.values()}, {"name", "shared_name"})
        self.assertEqual(links[("a", "acquirer", 0)][0], "party:a:acquirer:0")

    def test_a_filer_with_a_close_name_and_another_number_blocks_the_number(self):
        links = _links([
            _row("a", "T1", "Swift Co.", "Swift Co.", "5"),
            _row("b", "T2", "Swift Co.", "SWIFT CO INC", "6"),
        ])
        self.assertEqual(links[("b", "acquirer", 0)], ("party:b:acquirer:0", "shared_name"))

    def test_a_name_on_both_sides_is_two_companies(self):
        links = _links([_row("a", "Acme Inc.", "Acme Inc.", "Acme Inc.", "7")])
        self.assertEqual({method for _, method in links.values()}, {"shared_name"})
        self.assertNotEqual(links[("a", "target", 0)][0], links[("a", "acquirer", 0)][0])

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
        self.assertEqual(by_uuid["c"].identity_key, "party:c:acquirer:0")
        self.assertIsNone(by_uuid["c"].filer_cik)
        self.assertTrue(built.companies["party:c:acquirer:0"].is_shared_name)
        self.assertEqual({by_uuid["a"].identity_key, by_uuid["b"].identity_key}, {"cik:5", "cik:6"})

    def test_a_buyer_that_took_the_targets_name_does_not_absorb_it(self):
        links = _links([
            _row("a", "New Name Inc.", "Shell Corp.", "Shell Corp.", "5"),
            _row("b", "T2", "New Name Inc.", "New Name Inc.", "5"),
        ])
        self.assertEqual(links[("a", "acquirer", 0)], ("cik:5", "filer"))
        self.assertEqual(links[("a", "target", 0)], ("party:a:target:0", "shared_name"))
        self.assertEqual(links[("b", "acquirer", 0)], ("cik:5", "filer"))

    def test_a_reviewed_shared_name_stays_apart(self):
        links = _links([_row("a", "T1", "Gannett Co., Inc."), _row("b", "T2", "Gannett Co., Inc.")])
        self.assertEqual(links[("a", "acquirer", 0)], ("party:a:acquirer:0", "shared_name"))
        self.assertEqual(links[("b", "acquirer", 0)], ("party:b:acquirer:0", "shared_name"))

    def test_a_name_reused_after_a_sale_joins_nothing(self):
        rows = [
            _row("a", "Acme Inc.", "Buyer One", filed="2003-01-01"),
            _row("b", "T2", "Acme Inc.", "Acme Inc.", "9", "2015-01-01"),
        ]
        self.assertEqual(_links(rows)[("a", "target", 0)], ("party:a:target:0", "shared_name"))
        self.assertEqual(_links(rows)[("b", "acquirer", 0)], ("cik:9", "filer"))
        rows[0]["deal_status"] = "cancelled"
        self.assertEqual(_links(rows)[("a", "target", 0)], ("cik:9", "name_of_filer"))

    def test_a_sold_business_or_a_listed_seller_is_not_a_sale_of_the_company(self):
        links = _links([
            _row("a", "Acme Financial Inc. /Card Business/", "Buyer", filed="2003-01-01"),
            _row("b", "Acme Financial Inc.; Anvil LLC", "Buyer Two", filed="2004-01-01"),
            _row("c", "T3", "Acme Financial Inc.", "Acme Financial Inc.", "9", "2015-01-01"),
        ])
        self.assertEqual(links[("a", "target", 0)], ("cik:9", "name_of_filer"))
        self.assertEqual(links[("b", "target", 0)], ("cik:9", "name_of_filer"))

    def test_the_same_deal_filed_again_is_not_reuse(self):
        links = _links([
            _row("a", "Acme Inc.", "Buyer One", filed="2003-01-01"),
            _row("b", "Acme Inc.", "Buyer One", filed="2004-06-01"),
        ])
        self.assertEqual({links[("a", "target", 0)][0], links[("b", "target", 0)][0]}, {"name:acme inc"})

    def test_a_reviewed_bank_keeps_its_own_sale(self):
        links = _links([
            _row("a", "T1", "CenterState Bank Corp.", "CenterState Bank Corp.", "5", "2018-01-01"),
            _row("b", "CenterState Bank Corp.", "South State Corp."),
        ])
        self.assertEqual(links[("b", "target", 0)], ("cik:5", "name_of_filer"))

    def test_a_bank_name_on_a_target_takes_no_other_filing_number(self):
        links = _links([
            _row("a", "T1", "First Bancshares Inc.", "First Bancshares Inc.", "5"),
            _row("b", "First Bancshares Inc.", "Park Corp."),
            _row("c", "T3", "First Bancshares Inc."),
        ])
        self.assertEqual(links[("b", "target", 0)], ("party:b:target:0", "shared_name"))
        self.assertEqual(links[("c", "acquirer", 0)], ("cik:5", "name_of_filer"))

    def test_a_rename_under_one_number_is_one_company_with_the_latest_name(self):
        built = build_company_entities([
            _row("a", "T1", "Old Name Inc.", "Old Name Inc.", "5", "2010-01-01"),
            _row("b", "T2", "New Name Inc.", "New Name Inc.", "5", "2020-01-01"),
        ])
        self.assertEqual(built.companies["cik:5"].name, "New Name Inc.")


class RunLoadTests(unittest.TestCase):
    def _run(self, missing: list[str], dry_run: bool) -> dict[str, Any]:
        runtime = MagicMock()
        runtime.db.database = "pdx"
        with (
            patch("etl.agent.companies.missing_tables", return_value=missing),
            patch("etl.agent.companies.read_entities", return_value=build_company_entities([])),
            patch("etl.agent.companies.writer_lock") as lock,
        ):
            try:
                return run_load(runtime, dry_run=dry_run, emit=lambda _: None)
            finally:
                self.assertFalse(lock.called)

    def test_a_dry_run_reports_missing_tables_and_takes_no_lock(self):
        result = self._run(["company"], dry_run=True)
        self.assertEqual(result["missing_tables"], ["company"])
        self.assertNotIn("changes", result)

    def test_apply_stops_on_missing_tables(self):
        with self.assertRaisesRegex(RuntimeError, "20261229_company_entities.sql"):
            _ = self._run(["company"], dry_run=False)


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
