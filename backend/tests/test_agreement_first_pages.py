"""Pages of section and tax clause search that start from the agreements.

The page must hold the same rows in the same order as one query over all matches.
"""

import itertools
import unittest
from typing import Any
from unittest.mock import patch

from sqlalchemy import event, insert, text
from sqlalchemy.dialects import mysql
from sqlalchemy.orm import Query

from backend.core.caching import clear_all_ttl_caches
from backend.schemas.sections import SectionsArgsSchema
from backend.services import release_counts, search_counts, sections_service
from backend.services.search_counts import search_count_store
from backend.services.sections_service import _agreement_first_page, _section_id_query, sections_per_agreement
from backend.services.tax_clauses_service import tax_clauses_per_agreement
from backend.services.taxonomy_service import tax_clause_taxonomy_clause_counts, taxonomy_section_counts
from backend.tests.support.app_case import reset_runtime_state
from backend.tests.support.main_dataset import MainRoutesTestCase

# (date, target, acquirer, deal type, sections). Dates and names repeat across the page edges.
_DEALS: dict[str, tuple[str | None, str | None, str | None, str, int]] = {
    "b01": ("2021-05-01", "Same", "Zed", "merger", 3),
    "b02": ("2021-05-01", "Same", None, "merger", 2),
    "b03": ("2021-05-01", "Other", "Zed", "asset_purchase", 4),
    "b04": ("2021-05-02", None, "Alpha", "merger", 1),
    "b05": (None, "Same", "Alpha", "merger", 3),
    "b06": (None, None, None, "asset_purchase", 2),
    "b07": ("2019-01-01", "same", "alpha", "merger", 2),
    "gated": ("2021-05-01", "Same", "Zed", "merger", 3),
    "invalid": ("2021-05-01", "Same", "Zed", "merger", 3),
    "no_xml": ("2021-05-01", "Same", "Zed", "merger", 3),
    "no_sections": ("2021-05-01", "Same", "Zed", "merger", 0),
    "stale_label": ("2021-05-01", "Same", "Zed", "merger", 1),
}
_HIDDEN = {"gated", "invalid", "no_xml"}


class AgreementFirstPageTests(MainRoutesTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(release_counts.clear_release_counts)
        models = self.app_module
        with self.app.app_context(), models.db.engine.begin() as conn:
            for number, (uuid, (date, target, acquirer, deal_type, sections)) in enumerate(_DEALS.items()):
                deal = {
                    "agreement_uuid": uuid, "filing_date": date, "target": target, "acquirer": acquirer,
                    "deal_type": deal_type, "verified": 0, "url": "http://example.com/x",
                }
                conn.execute(insert(models.Agreements.__table__), {**deal, "gated": int(uuid == "gated")})
                if uuid != "no_xml":
                    status = "invalid" if uuid == "invalid" else "verified"
                    conn.execute(insert(models.XML.__table__), {
                        "agreement_uuid": uuid, "xml": "<document/>", "version": 1, "status": status, "latest": 1,
                    })
                conn.execute(insert(models.AgreementCounsel.__table__), {
                    "agreement_uuid": uuid, "side": ("target", "acquirer")[number % 2], "position": 1,
                    "raw_name": "Goodwin Procter LLP", "counsel_id": 2,
                })
                for index in range(sections):
                    # The IDs of different agreements alternate, so a tie shows.
                    section = f"{index}-{number:02d}"
                    conn.execute(insert(models.Sections.__table__), {
                        "agreement_uuid": uuid, "section_uuid": section, "xml_version": 1, "xml_content": "<section/>",
                    })
                    if uuid == "stale_label":
                        section = "not-indexed"
                    else:
                        conn.execute(insert(models.LatestSectionsSearch.__table__), {
                            **deal, "section_uuid": section, "verified": 0,
                        })
                    for label in ("s1", "multi") if index % 2 else ("multi",):
                        conn.execute(insert(models.LatestSectionsSearchStandardId.__table__), {
                            "standard_id": label, "section_uuid": section, "agreement_uuid": uuid,
                        })
                    conn.execute(insert(models.Clauses.__table__), [
                        {
                            "clause_uuid": f"{uuid}-{index}-{order}", "agreement_uuid": uuid,
                            # An old version, whose clauses no search may show.
                            "xml_version": 1 if uuid != "b04" else 0,
                            "section_uuid": f"{index}-{number:02d}", "module": "tax", "clause_order": order,
                            "start_char": 0, "end_char": 1, "clause_text": "x", "source_method": "m",
                            # b07 has clauses in representations only.
                            "context_type": "rep_warranty" if order == 2 or uuid == "b07" else "operative",
                        }
                        for order in (2, 1)
                    ])
                    conn.execute(insert(models.TaxClauseAssignment.__table__), {
                        "clause_uuid": f"{uuid}-{index}-1", "standard_id": "tax_transfer", "is_gold_label": 1,
                    })
            conn.execute(text(
                "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                "VALUES ('s1', '0-00', 'b06')"  # The section belongs to b01.
            ))
            # A section can have both labels of the branch, and a clause only one.
            for statement in (
                "INSERT INTO taxonomy_l1 (standard_id, label) VALUES ('branch', 'Branch')",
                "INSERT INTO taxonomy_l2 (standard_id, label, parent_id) VALUES "
                "('s1', 'One', 'branch'), ('multi', 'Two', 'branch')",
                "INSERT INTO tax_clause_taxonomy_l1 (standard_id, label) VALUES ('tax_branch', 'Tax branch')",
                "INSERT INTO tax_clause_taxonomy_l2 (standard_id, label, parent_id) VALUES "
                "('tax_transfer', 'Transfer', 'tax_branch')",
            ):
                conn.execute(text(statement))
        clear_all_ttl_caches()

    def test_section_pages_match_the_query_over_all_sections(self) -> None:
        filters: tuple[dict[str, object], ...] = (
            {"standard_id": ["s1"]},
            {"standard_id": ["s1", "multi"]},
            {"standard_id": ["s1", "multi"], "year": [2021]},
            {"standard_id": ["multi"], "deal_type": ["merger"]},
            {"standard_id": ["s1", "multi"], "filed_before": "2021-05-01", "target_counsel": ["Goodwin Procter"]},
            {"deal_type": ["merger"]},
            {"target": ["Same"]},
            {"target_counsel": ["Goodwin Procter"]},
            {"acquirer_counsel": ["Goodwin Procter"]},
            {"standard_id": ["missing"]},
            {"year": [2021]},
            {},
        )
        with self.app.test_request_context():
            deps = self.app_module._build_sections_service_deps()
            self.assertEqual(
                set(_section_id_query(deps, parsed_args=SectionsArgsSchema().load({})).ineligible_uuids), _HIDDEN
            )
            for selected, sort_by, direction in itertools.product(
                filters, ("year", "target", "acquirer"), ("asc", "desc")
            ):
                args = SectionsArgsSchema().load({**selected, "sort_by": sort_by, "sort_direction": direction})
                queries = _section_id_query(deps, parsed_args=args)
                every = [row[0] for row in queries.page_query.all()]
                for limit, offset in itertools.product((1, 4, 100), (0, 1, 3, 5, 7, 50)):
                    with self.subTest(filters=selected, sort=(sort_by, direction), limit=limit, offset=offset):
                        page = _agreement_first_page(
                            deps,
                            parsed_args=args,
                            standard_ids=queries.standard_ids,
                            ineligible_uuids=queries.ineligible_uuids,
                            offset=offset,
                            limit=limit,
                        )
                        self.assertEqual([row[0] for row in page], every[offset : offset + limit])

    def test_only_searches_that_need_a_sort_start_from_the_agreements(self) -> None:
        cases: tuple[tuple[dict[str, object], bool], ...] = (
            ({}, False),
            ({"year": [2021]}, False),
            ({"filed_after": "2020-01-01"}, False),
            ({"sort_by": "target"}, True),
            ({"year": [2021], "sort_by": "acquirer"}, True),
            ({"standard_id": ["s1"]}, True),
            ({"deal_type": ["merger"]}, True),
            ({"target_counsel": ["Goodwin Procter"]}, True),
            ({"agreement_uuid": "b01", "standard_id": ["s1"]}, False),
            ({"section_uuid": "0-00", "sort_by": "target"}, False),
        )
        with self.app.test_request_context():
            deps = self.app_module._build_sections_service_deps()
            for filters, expected in cases:
                with self.subTest(filters=filters):
                    queries = _section_id_query(deps, parsed_args=SectionsArgsSchema().load(filters))
                    self.assertEqual(queries.agreement_first, expected)

    def test_a_rare_clause_type_is_sorted_directly_once_its_count_is_known(self) -> None:
        args = SectionsArgsSchema().load({"standard_id": ["s1"]})
        with self.app.test_request_context():
            deps = self.app_module._build_sections_service_deps()
            for counts, expected in ((None, True), ({"s1": 300}, False), ({"s1": 301}, True), ({}, False)):
                with self.subTest(counts=counts), patch.object(
                    sections_service, "known_taxonomy_section_counts", return_value=counts
                ):
                    self.assertEqual(_section_id_query(deps, parsed_args=args).agreement_first, expected)

    def test_mariadb_finds_the_agreements_with_one_lookup_each_and_shares_one_time_limit(self) -> None:
        seen: list[tuple[str, float]] = []
        rows: list[list[tuple[str, str]]] = [[("b01", "Same"), ("b02", "Same")], [("b03", "Same")], []]

        def record(query: Any) -> list[tuple[str, str]]:
            sql = " ".join(str(query.statement.compile(dialect=mysql.dialect())).split())
            seen.append((sql, query.get_execution_options()["max_statement_time"]))
            return rows[len(seen) - 1]

        args = SectionsArgsSchema().load({"standard_id": ["s1"], "deal_type": ["merger"], "sort_by": "target"})
        clock = iter((100.0, 100.0, 112.0, 125.0))
        with (
            self.app.app_context(),
            patch.object(Query, "all", autospec=True, side_effect=record),
            patch.object(sections_service.time, "monotonic", side_effect=lambda: next(clock)),
        ):
            deps = self.app_module._build_sections_service_deps()
            _ = _agreement_first_page(
                deps, parsed_args=args, standard_ids=["s1"], ineligible_uuids=("gated",), offset=0, limit=2
            )
        first, ties, page = (sql for sql, _ in seen)
        for sql in (first, ties):
            self.assertRegex(sql, r"FROM (\w+\.)?agreements WHERE ")
            self.assertRegex(sql, r"LIMIT %s\) IS NOT NULL")
            self.assertNotIn("EXISTS", sql)
            self.assertIn("agreements.deal_type", sql)
            self.assertIn("agreement_uuid NOT IN", sql)
        self.assertRegex(ties, r"agreements\.target = %s")
        self.assertRegex(page, r"agreement_uuid IN \(")
        # MariaDB takes 0 as no limit.
        self.assertEqual([seconds for _, seconds in seen], [20.0, 8.0, 0.1])

    def _tax_pages(self, query: str, page_size: int) -> tuple[list[str], dict[str, Any]]:
        found: list[str] = []
        for page in itertools.count(1):
            reset_runtime_state()  # The test sends more requests than the rate limit allows.
            body = self.client.get(f"/v1/tax-clauses?{query}&page={page}&page_size={page_size}").get_json()
            found += [row["clause_uuid"] for row in body["results"]]
            self.assertEqual(body["has_next"], bool(body["results"]) and len(found) < body["total_count"])
            if not body["has_next"]:
                return found, body
        raise AssertionError

    def test_a_tax_clause_page_far_back_sorts_all_matches(self) -> None:
        path = "sort_by=target&include_rep_warranty=true"
        expected, _ = self._tax_pages(path, 3)
        with patch("backend.services.tax_clauses_service._AGREEMENT_FIRST_MAX_ROWS", 10):
            self.assertEqual(self._tax_pages(path, 3)[0], expected)

    def test_tax_clause_pages_hold_every_clause_once_and_in_order(self) -> None:
        for (taxonomy, contexts), sort_by, direction in itertools.product(
            (("", ""), ("&tax_standard_id=tax_transfer", ""), ("", "&include_rep_warranty=true")),
            ("year", "target", "acquirer"),
            ("asc", "desc"),
        ):
            order = direction.upper()
            column = "filing_date" if sort_by == "year" else sort_by
            conditions = "" if contexts else " AND c.context_type != 'rep_warranty'"
            if taxonomy:
                conditions += (
                    " AND c.clause_uuid IN (SELECT clause_uuid FROM tax_clause_assignments"
                    " WHERE standard_id = 'tax_transfer')"
                )
            with self.app.app_context():
                expected = [row[0] for row in self.app_module.db.session.execute(text(
                    "SELECT c.clause_uuid FROM clauses c JOIN agreements a ON a.agreement_uuid = c.agreement_uuid "
                    "JOIN xml x ON x.agreement_uuid = a.agreement_uuid AND x.version = c.xml_version "
                    "AND x.latest = 1 AND x.status = 'verified' WHERE c.module = 'tax' "
                    f"AND COALESCE(a.gated, 0) = 0{conditions} ORDER BY a.{column} {order}, "
                    f"c.agreement_uuid {order}, c.section_uuid, c.clause_order"
                ))]
            self.assertEqual(any(uuid.startswith("b07") for uuid in expected), bool(contexts))
            for page_size in (1, 4, 100):
                with self.subTest(filters=taxonomy + contexts, sort=(sort_by, direction), page_size=page_size):
                    query = f"sort_by={sort_by}&sort_direction={direction}{taxonomy}{contexts}"
                    found, _ = self._tax_pages(query, page_size)
                    self.assertEqual(found, expected)

    def _serve_release(self) -> None:
        self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version", return_value={
            "hash": "a" * 64, "dump_ts": "release-a",
        }))

    def _build_release_counts(self) -> None:
        with self.app.test_request_context("/v1/sections"):
            self.app.preprocess_request()
            _ = sections_per_agreement()
            _ = tax_clauses_per_agreement(self.app_module._build_tax_clauses_service_deps())
            _ = taxonomy_section_counts()
            _ = tax_clause_taxonomy_clause_counts()

    def test_totals_from_the_counts_of_the_release_match_the_counted_ones(self) -> None:
        self._serve_release()
        paths = [
            f"/v1/sections?count_mode=exact&page_size=1{filters}"
            for filters in (
                "&deal_type=merger", "&year=2021", "&target=Same", "&target_counsel=Goodwin Procter",
                "&acquirer_counsel=Goodwin Procter&year_min=2020", "&sort_by=target", "&standard_id=s1",
                "&standard_id=branch",
            )
        ] + [
            f"/v1/tax-clauses?count_mode=exact&page_size=1{filters}"
            for filters in (
                "", "&include_rep_warranty=true", "&deal_type=merger", "&target_counsel=Goodwin Procter",
                "&tax_standard_id=tax_transfer&include_rep_warranty=true",
                "&tax_standard_id=tax_branch&include_rep_warranty=true",
            )
        ]
        keys = ("total_count", "total_agreement_count", "total_count_is_approximate", "count_metadata")
        counted = [{key: body.get(key) for key in keys} for body in (self.client.get(path).get_json() for path in paths)]
        self._build_release_counts()
        count_query = search_counts.exact_query_count

        def count_agreements_only(query: Any, to_int: Any) -> int:
            self.assertIn("agreement_uuid", str(getattr(query, "_column", "")), "counted again")
            return count_query(query, to_int)

        with patch.object(search_counts, "exact_query_count", side_effect=count_agreements_only):
            for path, expected in zip(paths, counted, strict=True):
                with self.subTest(path=path):
                    search_count_store.clear()
                    body = self.client.get(path).get_json()
                    self.assertEqual({key: body.get(key) for key in keys}, expected)
            # Without the counts, this total is only an estimate from the table statistics.
            body = self.client.get("/v1/sections?page_size=1").get_json()
        self.assertEqual((body["total_count"], body["total_count_is_approximate"]), (18, False))

    def test_counts_of_an_older_release_do_not_answer_for_a_larger_page(self) -> None:
        for path, service, counts in (
            ("sections?deal_type=merger", "sections_service", {"b01": 1}),
            ("tax-clauses?include_rep_warranty=true", "tax_clauses_service", {"b01": (1, 0)}),
        ):
            with self.subTest(path=path):
                path = f"/v1/{path}&count_mode=exact&page_size=2"
                keys = ("total_count", "total_agreement_count")
                expected = self.client.get(path).get_json()
                with patch(f"backend.services.{service}.known_release_counts", return_value=counts) as known:
                    body = self.client.get(path).get_json()
                known.assert_called()
                self.assertEqual([body[key] for key in keys], [expected[key] for key in keys])

    def test_totals_follow_an_agreement_that_is_hidden_during_a_release(self) -> None:
        self._serve_release()
        paths = (
            "/v1/sections?",
            "/v1/sections?standard_id=multi",
            "/v1/sections?standard_id=branch",
            "/v1/sections?standard_id=multi&deal_type=merger",
            "/v1/tax-clauses?include_rep_warranty=true",
            "/v1/tax-clauses?tax_standard_id=tax_transfer",
            "/v1/tax-clauses?tax_standard_id=tax_transfer&include_rep_warranty=true",
            "/v1/tax-clauses?tax_standard_id=tax_branch&include_rep_warranty=true",
            "/v1/search/agreements?deal_type=merger",
            "/v1/search/agreements?standard_id=indexed",
        )
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            # A deal search refuses to answer with labels that the index does not know.
            conn.execute(text(
                "INSERT INTO latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid) "
                "SELECT 'indexed', section_uuid, agreement_uuid FROM latest_sections_search"
            ))
        self._build_release_counts()

        def totals() -> list[tuple[int, int]]:
            """Each total with the number of rows on all pages."""
            found = []
            for path in paths:
                # The test sends more requests than the rate limit allows. The stored counts must stay.
                self.app_module._rate_limit_state.clear()
                first = self.client.get(f"{path}&page_size=1").get_json()
                self.assertEqual(first["count_metadata"]["method"], "query_count", path)
                rows = 0
                for page in itertools.count(1):
                    body = self.client.get(f"{path}&page_size=10&page={page}").get_json()
                    rows += len(body["results"])
                    if not body["has_next"]:
                        break
                found.append((first["total_count"], rows))
            return found

        before = totals()
        for total, rows in before:
            self.assertEqual(total, rows)
        for statement in (
            "UPDATE agreements SET gated = 1 WHERE agreement_uuid = 'b01'",
            "UPDATE xml SET status = 'invalid' WHERE agreement_uuid = 'b02'",
        ):
            with self.subTest(statement=statement):
                with self.app.app_context(), self.app_module.db.engine.begin() as conn:
                    conn.execute(text(statement))
                after = totals()
                for path, (total, rows), (old, _) in zip(paths, after, before, strict=True):
                    with self.subTest(path=path):
                        self.assertEqual(total, rows)
                        self.assertLess(total, old)
                before = after

    def test_deal_search_by_clause_counts_the_labels_once(self) -> None:
        statements: list[str] = []
        with self.app.app_context():
            engine = self.app_module.db.engine
            with engine.begin() as conn:
                # A deal search refuses to answer with labels that the index does not know.
                conn.execute(text(
                    "DELETE FROM latest_sections_search_standard_ids WHERE section_uuid NOT IN "
                    "(SELECT section_uuid FROM latest_sections_search l WHERE "
                    "l.agreement_uuid = latest_sections_search_standard_ids.agreement_uuid)"
                ))

        def record(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
            statements.append(" ".join(statement.split()))

        event.listen(engine, "before_cursor_execute", record)
        self.addCleanup(event.remove, engine, "before_cursor_execute", record)
        for filters in (
            "standard_id=s1", "standard_id=s1&standard_id=multi", "standard_id=multi&deal_type=merger",
            "standard_id=s1&standard_id=multi&deal_type=merger",
        ):
            with self.subTest(filters=filters):
                statements.clear()
                body = self.client.get(f"/v1/search/agreements?{filters}&page_size=25").get_json()
                found = {row["agreement_uuid"] for row in body["results"]}
                self.assertFalse(found & _HIDDEN)
                body = self.client.get(f"/v1/search/agreements?{filters}&page_size=1").get_json()
                self.assertEqual((body["total_count"], body["total_count_is_approximate"]), (len(found), False))
                count, = [sql for sql in statements if "count(*) AS count_1" in sql]
                # With several labels and a deal filter, one lookup in each agreement is cheaper.
                self.assertEqual("IS NOT NULL" in count, filters.count("=") == 3)


if __name__ == "__main__":
    unittest.main()
