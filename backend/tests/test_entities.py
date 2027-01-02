from __future__ import annotations

import unittest
from unittest.mock import patch

from flask import g
from sqlalchemy import MetaData, text

from backend.core.caching import clear_all_ttl_caches
from backend.routes import agreements as entity_routes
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


def _company_rows(agreement_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Company rows as `companies load` writes them for names that are safe to join."""
    ids: dict[str, tuple[int, str]] = {}
    rows: list[dict[str, object]] = []
    for row in agreement_rows:
        for side in entities.SIDES:
            parts = [part.strip() for part in str(row[side]).split(";") if part.strip()]
            for position, part in enumerate(parts):
                name = entities.party_name(part, side)
                company_id, shown = ids.setdefault(entities.company_key(name), (len(ids) + 1, name))
                rows.append(
                    {
                        "agreement_uuid": row["agreement_uuid"],
                        "side": side,
                        "position": position,
                        "raw_name": part,
                        "company_id": company_id,
                        "name": shown,
                    }
                )
    return rows


def _build(
    agreement_rows: list[dict[str, object]],
    counsel_rows: list[dict[str, object]],
) -> entities.EntityIndex:
    return entities.build_entity_index(agreement_rows, counsel_rows, _company_rows(agreement_rows))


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
        index = _build(small + three_large + three_small, [])
        self.assertEqual(sorted(index.companies), ["five-inc", "large-inc"])

    def test_one_deal_filed_twice_counts_once(self):
        rows = [
            _agreement(f"a{i}", f"T{i}", "Buyer Inc.", announce_date=f"2020-01-0{i + 1}") for i in range(5)
        ]
        rows.append(_agreement("z", "T0", "Buyer Inc", announce_date="2020-01-01", transaction_price_total=7))
        index = _build(rows, [_counsel("z", "target", 1, "Firm")])
        profile = entities.entity_profile_payload(index, kind="company", slug="buyer-inc")
        assert profile is not None
        self.assertEqual(profile["deal_count"], 5)
        self.assertEqual(profile["value"]["reported_count"], 1)
        # The second filing's counsel belongs to the one deal.
        self.assertEqual(index.deals["a0"].counsel["target"], [1])

    def test_companies_with_one_name_stay_apart_and_get_no_link(self):
        rows = [_agreement(f"c{i}", f"T{i}", "Twin Inc.") for i in range(10)]
        companies = [
            {
                "agreement_uuid": f"c{i}",
                "side": "acquirer",
                "position": 0,
                "raw_name": "Twin Inc.",
                "company_id": 1 if i < 5 else 2,
                "name": "Twin Inc.",
            }
            for i in range(10)
        ]
        index = entities.build_entity_index(rows, [], companies)
        self.assertEqual(sorted(index.companies), ["twin-inc", "twin-inc-2"])
        self.assertEqual(index.company_names, {})

    def test_a_party_held_apart_does_not_link_to_the_company_with_its_name(self):
        rows = [_agreement(f"c{i}", f"T{i}", "Twin Inc.") for i in range(5)]
        rows.append(_agreement("other", "Twin Inc.", "Buyer LLC"))
        companies = [
            {**row, "company_id": 99} if row["agreement_uuid"] == "other" and row["side"] == "target" else row
            for row in _company_rows(rows)
        ]
        index = entities.build_entity_index(rows, [], companies)
        self.assertEqual(index.company_names, {"Twin Inc.": "twin-inc"})
        self.assertEqual(index.company_exceptions, {"other": ["Twin Inc."]})
        self.assertEqual(index.companies["twin-inc"].roles.keys(), {f"c{i}" for i in range(5)})

    def test_a_renamed_company_is_one_page_under_both_names(self):
        rows = [_agreement(f"c{i}", f"T{i}", "Old Name Inc." if i < 2 else "New Name Inc.") for i in range(5)]
        companies = [{**row, "company_id": 1, "name": "New Name Inc."} for row in _company_rows(rows) if row["side"] == "acquirer"]
        index = entities.build_entity_index(rows, [], companies)
        self.assertEqual(list(index.companies), ["new-name-inc"])
        self.assertEqual(set(index.company_names), {"Old Name Inc.", "New Name Inc."})

    def test_missing_values_stay_apart_from_zero(self):
        rows = [_agreement(f"a{i}", f"T{i}", "Buyer Inc.", filing_date=f"{2018 + i * 2}-01-01") for i in range(5)]
        index = _build(rows, [])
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
        index = _build(rows, counsel)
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


class PartyTests(unittest.TestCase):
    def test_every_listed_party_and_a_sold_business_count(self):
        rows = [
            _agreement("a1", "Widget Co. /Feed Additive Products/", "Buyer Inc."),
            _agreement("a2", "Acme Corp.", "Buyer Inc.; Merger Sub LLC"),
            _agreement("a3", "Other Ltd.", "Widget Co.; Buyer Inc."),
            _agreement("a4", "Fourth Inc.", "Buyer Inc."),
            _agreement("a5", "Widget Co.", "Buyer Inc."),
            _agreement("a6", "Sixth Inc.", "Buyer Inc."),
            _agreement("a7", "Seventh Inc.", "Buyer Inc."),
        ]
        index = _build(rows, [])
        buyer = entities.entity_profile_payload(index, kind="company", slug="buyer-inc")
        assert buyer is not None
        self.assertEqual(buyer["deal_count"], 7)
        self.assertEqual(buyer["printed_names"], ["Buyer Inc."])
        self.assertIn("Widget Co.", [row["name"] for row in buyer["parties"]])
        self.assertNotIn("Widget Co. /Feed Additive Products/", [row["name"] for row in buyer["parties"]])
        self.assertEqual(
            entities.party_name("Widget Co. /Feed Additive Products/", "target"), "Widget Co."
        )
        self.assertEqual(entities.party_name("Acme /Management/", "acquirer"), "Acme /Management/")

    def test_a_buyer_group_is_not_the_company_it_names(self):
        rows = [_agreement(f"g{i}", f"T{i}", "Acme Inc.") for i in range(5)]
        rows.append(_agreement("g9", "Acme Inc.", "Acme Inc. /Management/"))
        index = _build(rows, [])
        acme = entities.entity_profile_payload(index, kind="company", slug="acme-inc")
        assert acme is not None
        self.assertEqual((acme["target_count"], acme["acquirer_count"]), (1, 5))
        self.assertNotIn("Acme Inc. /Management/", index.company_names)

    def test_listed_parties_alone_do_not_earn_a_page(self):
        rows = [_agreement(f"f{i}", f"T{i}", "Fund A, L.P.; Fund B, L.P.") for i in range(6)]
        self.assertEqual(_build(rows, []).companies, {})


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
                    conn.execute(
                        text(
                            "INSERT INTO agreement_company (agreement_uuid, side, position, raw_name, company_id) "
                            "VALUES (:uuid, 'acquirer', 0, 'Serial Buyer Inc.', 1)"
                        ),
                        {"uuid": f"e{i}"},
                    )
                conn.execute(text("INSERT INTO company (company_id, name) VALUES (1, 'Serial Buyer Inc.')"))
            clear_all_ttl_caches()

    def _seed_hidden(self) -> None:
        """Deals the site does not serve: gated, invalid, and without verified XML."""
        rows = [
            ("h-gated", 0, "verified", 1, "verified"),
            ("h-invalid", 1, "invalid", 0, "verified"),
            ("h-unvalidated", 1, "verified", 0, None),
        ]
        with self.app.app_context():
            with self.app_module.db.engine.begin() as conn:
                for uuid, verified, status, gated, xml_status in rows:
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, verified, url, status, gated) "
                            "VALUES (:uuid, '2021-01-01', :uuid, 'Serial Buyer Inc.', :verified, 'http://example.com', :status, :gated)"
                        ),
                        {"uuid": uuid, "verified": verified, "status": status, "gated": gated},
                    )
                    conn.execute(
                        text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                            "VALUES (:uuid, '<document/>', 1, :status, 1)"
                        ),
                        {"uuid": uuid, "status": xml_status},
                    )
            clear_all_ttl_caches()

    def test_names_and_profile_cover_served_agreements_only(self):
        self._seed_buyer()
        self._seed_hidden()
        client = self.app.test_client()
        names = client.get("/v1/entity-names")
        self.assertEqual(names.status_code, 200)
        self.assertEqual(names.get_json()["companies"], {"Serial Buyer Inc.": "serial-buyer-inc"})
        self.assertEqual(names.get_json()["company_exceptions"], {})

        profile = client.get("/v1/entities/company/serial-buyer-inc").get_json()
        self.assertEqual(profile["deal_count"], 5)
        self.assertEqual(profile["deals"][0]["roles"], ["acquirer"])

    def test_one_build_per_release_and_none_without_one(self):
        self._seed_buyer()
        self.app.config["TTL_CACHE_IN_TESTS"] = True
        self.addCleanup(self.app.config.pop, "TTL_CACHE_IN_TESTS")
        self.addCleanup(clear_all_ttl_caches)
        deps = self.app_module._build_route_deps()[1]
        real = entities.load_entity_index
        with patch.object(entities, "load_entity_index", side_effect=real) as load:
            # A restore in progress: no verified release, so nothing is built.
            with self.app.test_request_context():
                self.assertIsNone(entity_routes.entity_index_cached(deps))
            self.assertEqual(load.call_count, 0)
            for _ in range(2):
                with self.app.test_request_context():
                    g.dump_version = {"hash": "release-a"}
                    self.assertIsNotNone(entity_routes.entity_index_cached(deps))
            self.assertEqual(load.call_count, 1)

    def test_a_failed_build_is_not_repeated_at_once(self):
        deps = self.app_module._build_route_deps()[1]
        self.addCleanup(entity_routes._entity_build_state.clear)
        with patch.object(entities, "load_entity_index", side_effect=RuntimeError("database gone")) as load:
            with self.app.test_request_context():
                with self.assertRaises(RuntimeError):
                    entity_routes.entity_index_cached(deps)
                self.assertIsNone(entity_routes.entity_index_cached(deps))
            self.assertEqual(load.call_count, 1)

    def test_without_an_index_names_are_empty_and_profiles_say_try_again(self):
        client = self.app.test_client()
        with patch.object(entity_routes, "entity_index_cached", return_value=None):
            names = client.get("/v1/entity-names")
            self.assertEqual(names.status_code, 200)
            self.assertEqual(names.get_json()["companies"], {})
            self.assertEqual(names.headers["Cache-Control"], "no-store")
            self.assertEqual(client.get("/v1/entities/company/nobody").status_code, 503)

    def test_without_company_tables_firms_still_work(self):
        self._seed_buyer()
        # A table name that does not exist stands for a schema without the tables.
        deps = self.app_module._build_route_deps()[1]
        absent = entities.agreement_company_table.to_metadata(MetaData(), name="agreement_company_absent")
        with self.app.app_context(), patch.object(entities, "agreement_company_table", absent):
            with self.assertLogs(entities.logger, "WARNING"):
                index = entities.load_entity_index(deps)
        self.assertEqual(index.companies, {})

    def test_unknown_profiles_are_not_found(self):
        client = self.app.test_client()
        for url in ("/v1/entities/company/nobody", "/v1/entities/person/nobody"):
            assert_error(self, client.get(url), 404, "not_found")
