from __future__ import annotations

import unittest

from sqlalchemy import text

from backend.core.caching import clear_all_ttl_caches
from backend.services import entities
from backend.tests.support.assertions import assert_error
from backend.tests.support.main_dataset import MainRoutesTestCase


def _agreement(uuid: str, target: str, acquirer: str, **values: object) -> dict[str, object]:
    return {
        "agreement_uuid": uuid,
        "target": target,
        "acquirer": acquirer,
        "filing_date": "2020-05-01",
        "announce_date": None,
        "transaction_price_total": None,
        "filing_company_name": None,
        "filing_company_cik": None,
        **values,
    }


def _counsel(uuid: str, side: str, counsel_id: int, name: str, raw: str | None = None) -> dict[str, object]:
    return {
        "agreement_uuid": uuid,
        "side": side,
        "counsel_id": counsel_id,
        "canonical_name": name,
        "canonical_name_normalized": name.lower().replace("&", "").replace("  ", " "),
        "raw_name": raw or name,
    }


class CompanyKeyTests(unittest.TestCase):
    def test_spelling_variants_group_together(self):
        for first, second in (
            ("Eli Lilly & Co.", "Eli Lilly and Company"),
            ("The Walt Disney Company", "Walt Disney Co"),
            ("Pfizer, Inc.", "PFIZER INCORPORATED"),
            ("Acme L.L.C.", "Acme LLC"),
            ("AerCap Holdings N.V.", "AerCap Holdings NV"),
            ("Nestlé S.A.", "Nestle SA"),
        ):
            with self.subTest(first=first):
                self.assertEqual(entities.company_key(first), entities.company_key(second))

    def test_legal_form_keeps_companies_apart(self):
        for first, second in (
            ("AT&T Inc.", "AT&T Corp."),
            ("Allergan, Inc.", "Allergan plc"),
            ("Sunoco, Inc.", "Sunoco LP"),
            ("Acme", "Acme Holdings"),
        ):
            with self.subTest(first=first):
                self.assertNotEqual(entities.company_key(first), entities.company_key(second))


class EntityIndexTests(unittest.TestCase):
    def test_threshold_counts_deals_and_large_deals(self):
        small = [_agreement(f"s{i}", f"T{i}", "Five Inc.") for i in range(5)]
        three_large = [
            _agreement("l1", "U1", "Large Inc.", transaction_price_total=5_000_000_000),
            _agreement("l2", "U2", "Large Inc."),
            _agreement("l3", "U3", "Large Inc."),
        ]
        three_small = [_agreement(f"n{i}", f"V{i}", "Small Inc.", transaction_price_total=10) for i in range(3)]
        index = entities.build_entity_index(small + three_large + three_small, [])
        self.assertEqual(sorted(index.companies), ["five-inc", "large-inc"])

    def test_one_deal_filed_twice_counts_once(self):
        rows = [
            _agreement(f"a{i}", f"T{i}", "Buyer Inc.", announce_date=f"2020-01-0{i + 1}") for i in range(5)
        ]
        rows.append(_agreement("z", "T0", "Buyer Inc", announce_date="2020-01-01", transaction_price_total=7))
        index = entities.build_entity_index(rows, [_counsel("z", "target", 1, "Firm")])
        profile = entities.entity_profile_payload(index, kind="company", slug="buyer-inc")
        assert profile is not None
        self.assertEqual(profile["deal_count"], 5)
        self.assertEqual(profile["value"]["reported_count"], 1)
        # The second filing's counsel belongs to the one deal.
        self.assertEqual(index.deals["a0"].counsel["target"], [1])

    def test_names_that_cover_two_companies_get_no_page(self):
        two_registrants = [
            _agreement(
                f"c{i}",
                f"T{i}",
                "Twin Inc.",
                filing_company_name="Twin Inc.",
                filing_company_cik="100" if i < 3 else "0000000200",
            )
            for i in range(6)
        ]
        listed = [_agreement(f"d{i}", f"U{i}", "First Bancorp") for i in range(6)]
        several = [_agreement(f"e{i}", f"W{i}", "Fund A, L.P.; Fund B, L.P.") for i in range(6)]
        index = entities.build_entity_index(two_registrants + listed + several, [])
        self.assertEqual(index.companies, {})

    def test_one_registrant_written_two_ways_keeps_its_page(self):
        rows = [
            _agreement(
                f"c{i}",
                f"T{i}",
                "One Inc.",
                filing_company_name="ONE INC",
                filing_company_cik="100" if i else "0000000100",
            )
            for i in range(5)
        ]
        self.assertEqual(list(entities.build_entity_index(rows, []).companies), ["one-inc"])

    def test_missing_values_stay_apart_from_zero(self):
        rows = [_agreement(f"a{i}", f"T{i}", "Buyer Inc.", filing_date=f"{2018 + i * 2}-01-01") for i in range(5)]
        index = entities.build_entity_index(rows, [])
        profile = entities.entity_profile_payload(index, kind="company", slug="buyer-inc")
        assert profile is not None
        self.assertEqual(
            profile["value"],
            {"reported_count": 0, "total": None, "median": None, "largest": None, "largest_agreement_uuid": None},
        )
        # Years without a deal are present with a count of zero.
        self.assertEqual([row["deals"] for row in profile["years"]], [1, 0, 1, 0, 1, 0, 1, 0, 1])

    def test_firm_profile_lists_clients_and_the_firms_across(self):
        rows = [_agreement(f"a{i}", f"Target {i}", "Buyer Inc.") for i in range(5)]
        counsel = []
        for i in range(5):
            counsel.append(_counsel(f"a{i}", "acquirer", 1, "Alpha & Beta", raw="Alpha & Beta LLP"))
            counsel.append(_counsel(f"a{i}", "target", 2, "Gamma"))
        index = entities.build_entity_index(rows, counsel)
        self.assertEqual(index.firm_names["Alpha & Beta LLP"], index.firm_names["Alpha & Beta"])
        firm = entities.entity_profile_payload(index, kind="firm", slug="alpha-beta")
        assert firm is not None
        self.assertEqual((firm["target_count"], firm["acquirer_count"]), (0, 5))
        self.assertEqual(firm["parties"], [{"name": "Buyer Inc.", "slug": "buyer-inc", "deal_count": 5}])
        self.assertEqual(firm["opposing_counsel"], [{"name": "Gamma", "slug": "gamma", "deal_count": 5}])
        self.assertEqual(firm["counsel"], [])

        company = entities.entity_profile_payload(index, kind="company", slug="buyer-inc")
        assert company is not None
        self.assertEqual([row["name"] for row in company["counsel"]], ["Alpha & Beta"])
        self.assertEqual([row["name"] for row in company["opposing_counsel"]], ["Gamma"])
        self.assertEqual(company["party_count"], 5)


class EntityRouteTests(MainRoutesTestCase):
    def _seed_buyer(self) -> None:
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                for i in range(5):
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url, status) "
                            "VALUES (:uuid, '2020-01-01', :target, 'Serial Buyer Inc.', 1, 'http://example.com', 'verified')"
                        ),
                        {"uuid": f"e{i}", "target": f"Target {i}"},
                    )
                    conn.execute(
                        text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                            "VALUES (:uuid, '<document/>', 1, 'verified', 1)"
                        ),
                        {"uuid": f"e{i}"},
                    )
            clear_all_ttl_caches()

    def test_names_and_profile_cover_served_agreements_only(self):
        self._seed_buyer()
        client = self.app.test_client()
        names = client.get("/v1/entity-names")
        self.assertEqual(names.status_code, 200)
        self.assertEqual(names.get_json()["companies"], {"Serial Buyer Inc.": "serial-buyer-inc"})

        profile = client.get("/v1/entities/company/serial-buyer-inc").get_json()
        self.assertEqual(profile["deal_count"], 5)
        self.assertEqual(profile["deals"][0]["roles"], ["acquirer"])

    def test_unknown_profiles_are_not_found(self):
        client = self.app.test_client()
        for url in ("/v1/entities/company/nobody", "/v1/entities/person/nobody"):
            assert_error(self, client.get(url), 404, "not_found")
