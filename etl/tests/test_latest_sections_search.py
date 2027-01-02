# pyright: reportAny=false, reportPrivateUsage=false, reportExplicitAny=false
import io
import json
import logging
import unittest
from collections.abc import Generator
from contextlib import contextmanager, redirect_stdout
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from agent_fakes import AgentFakeDB
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from etl.agent import cli
from etl.agent.runtime import AgentContext, Runtime, WriterLockLost
from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.latest_sections_search import (
    AGREEMENT_COLUMNS,
    _differs_expression,
    delete_wrong_agreement_rows,
    find_search_row_drift,
    refresh_latest_sections_search,
)


class LatestSectionsSearchRefreshTests(unittest.TestCase):
    engine: Engine | None = None
    conn: Connection | None = None

    def setUp(self) -> None:
        self.engine = create_engine("sqlite+pysqlite:///:memory:")
        self.conn = self.engine.connect()
        for ddl in (
            "CREATE TABLE naics_sectors (sector_code INTEGER PRIMARY KEY)",
            "CREATE TABLE naics_sub_sectors (sub_sector_code INTEGER PRIMARY KEY)",
            "INSERT INTO naics_sectors VALUES (32), (51)",
            "INSERT INTO naics_sub_sectors VALUES (325), (516)",
        ):
            _ = self.conn.execute(text(ddl))
        _ = self.conn.execute(
            text(
                """
            CREATE TABLE agreements (
                agreement_uuid TEXT PRIMARY KEY,
                filing_date TEXT,
                prob_filing REAL,
                filing_company_name TEXT,
                filing_company_cik TEXT,
                form_type TEXT,
                exhibit_type TEXT,
                target TEXT,
                acquirer TEXT,
                transaction_price_total REAL,
                transaction_price_stock REAL,
                transaction_price_cash REAL,
                transaction_price_assets REAL,
                transaction_price_rollover REAL,
                transaction_price_buyer_owned REAL,
                transaction_consideration TEXT,
                target_type TEXT,
                acquirer_type TEXT,
                target_counsel TEXT,
                acquirer_counsel TEXT,
                target_industry TEXT,
                acquirer_industry TEXT,
                announce_date TEXT,
                close_date TEXT,
                deal_status TEXT,
                attitude TEXT,
                deal_type TEXT,
                purpose TEXT,
                target_pe INTEGER,
                acquirer_pe INTEGER,
                verified INTEGER,
                url TEXT
            )
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            CREATE TABLE xml (
                agreement_uuid TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT,
                latest INTEGER NOT NULL
            )
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            CREATE TABLE sections (
                section_uuid TEXT PRIMARY KEY,
                agreement_uuid TEXT NOT NULL,
                article_title TEXT,
                section_title TEXT,
                section_standard_id TEXT,
                section_standard_id_gold_label TEXT,
                xml_version INTEGER
            )
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            CREATE TABLE latest_sections_search (
                section_uuid TEXT PRIMARY KEY,
                agreement_uuid TEXT NOT NULL,
                filing_date TEXT,
                prob_filing REAL,
                filing_company_name TEXT,
                filing_company_cik TEXT,
                form_type TEXT,
                exhibit_type TEXT,
                target TEXT,
                acquirer TEXT,
                transaction_price_total REAL,
                transaction_price_stock REAL,
                transaction_price_cash REAL,
                transaction_price_assets REAL,
                transaction_price_rollover REAL,
                transaction_price_buyer_owned REAL,
                transaction_consideration TEXT,
                target_type TEXT,
                acquirer_type TEXT,
                target_counsel TEXT,
                acquirer_counsel TEXT,
                target_industry TEXT,
                acquirer_industry TEXT,
                announce_date TEXT,
                close_date TEXT,
                deal_status TEXT,
                attitude TEXT,
                deal_type TEXT,
                purpose TEXT,
                target_pe INTEGER,
                acquirer_pe INTEGER,
                verified INTEGER,
                url TEXT,
                section_standard_ids TEXT,
                article_title TEXT,
                section_title TEXT
            )
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            CREATE TABLE latest_sections_search_standard_ids (
                standard_id TEXT NOT NULL,
                section_uuid TEXT NOT NULL,
                agreement_uuid TEXT NOT NULL,
                PRIMARY KEY (standard_id, section_uuid)
            )
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO agreements (
                agreement_uuid, filing_date, target, acquirer, transaction_consideration,
                target_type, acquirer_type, target_counsel, acquirer_counsel,
                target_industry, acquirer_industry,
                deal_status, attitude, deal_type, purpose, target_pe, acquirer_pe,
                verified, url
            ) VALUES (
                'a1', '2020-01-01', 'Target A', 'Acquirer A', 'cash',
                'public', 'public', 'Target Counsel LLP', 'Acquirer Counsel LLP', '51', '51',
                'complete', 'friendly', 'merger', 'strategic', 0, 0,
                1, 'http://example.com/a1'
            )
            """
            )
        )

    def tearDown(self) -> None:
        if self.conn is not None:
            try:
                self.conn.rollback()
            except Exception:
                pass
            self.conn.close()
            self.conn = None
        if self.engine is not None:
            self.engine.dispose()
            self.engine = None

    def test_refresh_keeps_only_sections_from_latest_eligible_xml(self) -> None:
        assert self.conn is not None
        _ = self.conn.execute(
            text("INSERT INTO xml (agreement_uuid, version, status, latest) VALUES (:agreement_uuid, :version, :status, :latest)"),
            [
                {"agreement_uuid": "a1", "version": 1, "status": "verified", "latest": 0},
                {"agreement_uuid": "a1", "version": 2, "status": "verified", "latest": 1},
            ],
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO sections (
                section_uuid, agreement_uuid, article_title, section_title,
                section_standard_id, section_standard_id_gold_label, xml_version
            ) VALUES (
                :section_uuid, :agreement_uuid, :article_title, :section_title,
                :section_standard_id, :section_standard_id_gold_label, :xml_version
            )
            """
            ),
            [
                {
                    "section_uuid": "stale-section",
                    "agreement_uuid": "a1",
                    "article_title": "ARTICLE I",
                    "section_title": "Old",
                    "section_standard_id": "[\"old\"]",
                    "section_standard_id_gold_label": None,
                    "xml_version": 1,
                },
                {
                    "section_uuid": "fresh-section",
                    "agreement_uuid": "a1",
                    "article_title": "ARTICLE I",
                    "section_title": "New",
                    "section_standard_id": "[\"ma.notices\"]",
                    "section_standard_id_gold_label": "[\"0023564e1a34f3f3\"]",
                    "xml_version": 2,
                },
            ],
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO latest_sections_search (
                section_uuid, agreement_uuid, filing_date, target, acquirer, section_standard_ids
            ) VALUES ('stale-section', 'a1', '2020-01-01', 'Target A', 'Acquirer A', '["old"]')
            """
            )
        )

        inserted = refresh_latest_sections_search(self.conn, "", ["a1"])

        self.assertEqual(inserted, 1)
        rows = self.conn.execute(
            text(
                """
            SELECT section_uuid, section_standard_ids
            FROM latest_sections_search
            ORDER BY section_uuid
            """
            )
        ).fetchall()
        self.assertEqual(rows, [("fresh-section", '["ma.notices"]')])
        standard_id_rows = self.conn.execute(
            text(
                """
            SELECT standard_id, section_uuid, agreement_uuid
            FROM latest_sections_search_standard_ids
            ORDER BY standard_id, section_uuid
            """
            )
        ).fetchall()
        self.assertEqual(standard_id_rows, [("ma.notices", "fresh-section", "a1")])

    def test_refresh_populates_standard_id_mapping_for_multi_label_sections(self) -> None:
        assert self.conn is not None
        _ = self.conn.execute(
            text(
                """
                INSERT INTO xml (agreement_uuid, version, status, latest)
                VALUES ('a1', 2, 'verified', 1)
                """
            )
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO sections (
                section_uuid, agreement_uuid, article_title, section_title,
                section_standard_id, section_standard_id_gold_label, xml_version
            ) VALUES (
                'multi-section', 'a1', 'ARTICLE I', 'Multi',
                '["governing_law","other","governing_law"]', NULL, 2
            )
            """
            )
        )

        inserted = refresh_latest_sections_search(self.conn, "", ["a1"])

        self.assertEqual(inserted, 1)
        standard_id_rows = self.conn.execute(
            text(
                """
            SELECT standard_id, section_uuid, agreement_uuid
            FROM latest_sections_search_standard_ids
            ORDER BY standard_id
            """
            )
        ).fetchall()
        self.assertEqual(
            standard_id_rows,
            [
                ("governing_law", "multi-section", "a1"),
                ("other", "multi-section", "a1"),
            ],
        )

    def test_refresh_skips_sections_when_latest_xml_is_not_validated(self) -> None:
        # A NULL status means the latest XML has not been validated yet; the backend
        # serves only verified XML, so the search table must not hold its sections.
        assert self.conn is not None
        _ = self.conn.execute(
            text("INSERT INTO xml (agreement_uuid, version, status, latest) VALUES ('a1', 1, NULL, 1)")
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO sections (
                section_uuid, agreement_uuid, article_title, section_title,
                section_standard_id, section_standard_id_gold_label, xml_version
            ) VALUES ('unvalidated-section', 'a1', 'ARTICLE I', 'New', '["new"]', NULL, 1)
            """
            )
        )

        inserted = refresh_latest_sections_search(self.conn, "", ["a1"])

        self.assertEqual(inserted, 0)
        for table_name in ("latest_sections_search", "latest_sections_search_standard_ids"):
            count = self.conn.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar_one()
            self.assertEqual(count, 0, table_name)

    def test_refresh_deletes_rows_when_latest_xml_is_invalid(self) -> None:
        assert self.conn is not None
        _ = self.conn.execute(
            text("INSERT INTO xml (agreement_uuid, version, status, latest) VALUES (:agreement_uuid, :version, :status, :latest)"),
            [
                {"agreement_uuid": "a1", "version": 1, "status": "verified", "latest": 0},
                {"agreement_uuid": "a1", "version": 2, "status": "invalid", "latest": 1},
            ],
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO sections (
                section_uuid, agreement_uuid, article_title, section_title,
                section_standard_id, section_standard_id_gold_label, xml_version
            ) VALUES ('stale-section', 'a1', 'ARTICLE I', 'Old', '["old"]', NULL, 1)
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO latest_sections_search (
                section_uuid, agreement_uuid, filing_date, target, acquirer, section_standard_ids
            ) VALUES ('stale-section', 'a1', '2020-01-01', 'Target A', 'Acquirer A', '["old"]')
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO latest_sections_search_standard_ids (
                standard_id, section_uuid, agreement_uuid
            ) VALUES ('old', 'stale-section', 'a1')
            """
            )
        )

        inserted = refresh_latest_sections_search(self.conn, "", ["a1"])

        self.assertEqual(inserted, 0)
        remaining = self.conn.execute(text("SELECT COUNT(*) FROM latest_sections_search")).fetchone()
        self.assertEqual(remaining, (0,))
        remaining_standard_ids = self.conn.execute(
            text("SELECT COUNT(*) FROM latest_sections_search_standard_ids")
        ).fetchone()
        self.assertEqual(remaining_standard_ids, (0,))

    def test_refresh_prunes_section_text_rows_that_left_latest_sections_search(self) -> None:
        assert self.conn is not None
        _ = self.conn.execute(
            text(
                """
            CREATE TABLE section_text_search (
                section_uuid TEXT PRIMARY KEY,
                agreement_uuid TEXT NOT NULL,
                xml_version INTEGER,
                source_xml_sha256 BLOB,
                normalized_text TEXT NOT NULL
            )
            """
            )
        )
        _ = self.conn.execute(
            text("INSERT INTO xml (agreement_uuid, version, status, latest) VALUES (:agreement_uuid, :version, :status, :latest)"),
            [
                {"agreement_uuid": "a1", "version": 1, "status": "verified", "latest": 0},
                {"agreement_uuid": "a1", "version": 2, "status": "verified", "latest": 1},
            ],
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO sections (
                section_uuid, agreement_uuid, article_title, section_title,
                section_standard_id, section_standard_id_gold_label, xml_version
            ) VALUES
                ('stale-section', 'a1', 'ARTICLE I', 'Old', NULL, NULL, 1),
                ('fresh-section', 'a1', 'ARTICLE I', 'New', NULL, NULL, 2)
            """
            )
        )
        _ = self.conn.execute(
            text(
                """
            INSERT INTO section_text_search (
                section_uuid, agreement_uuid, xml_version, normalized_text
            ) VALUES
                ('stale-section', 'a1', 1, 'old'),
                ('fresh-section', 'a1', 2, 'new'),
                ('other-section', 'a2', 1, 'other agreement')
            """
            )
        )

        inserted = refresh_latest_sections_search(self.conn, "", ["a1"])

        self.assertEqual(inserted, 1)
        rows = self.conn.execute(
            text("SELECT section_uuid FROM section_text_search ORDER BY section_uuid")
        ).scalars().all()
        self.assertEqual(rows, ["fresh-section", "other-section"])

    def _add_agreement(self, agreement_uuid: str, *, xml_status: str = "verified") -> None:
        """One agreement with one section of its latest XML and a current search row."""
        assert self.conn is not None
        if agreement_uuid != "a1":
            _ = self.conn.execute(
                text("INSERT INTO agreements (agreement_uuid, target, announce_date) VALUES (:u, 'Target', '2020-01-02')"),
                {"u": agreement_uuid},
            )
        _ = self.conn.execute(
            text("INSERT INTO xml (agreement_uuid, version, status, latest) VALUES (:u, 1, :status, 1)"),
            {"u": agreement_uuid, "status": xml_status},
        )
        _ = self.conn.execute(
            text(
                """
                INSERT INTO sections (section_uuid, agreement_uuid, article_title, section_title,
                                      section_standard_id, xml_version)
                VALUES (:s, :u, 'ARTICLE I', 'Notices', '["ma.notices"]', 1)
                """
            ),
            {"s": f"{agreement_uuid}-s", "u": agreement_uuid},
        )
        _ = refresh_latest_sections_search(self.conn, "", [agreement_uuid])

    def _run_refresh(self, *argv: str, lock_checks: int = 99) -> tuple[int, dict[str, Any]]:
        """`etl.agent refresh` on the test tables, without gating, summary data and the MariaDB lock."""
        assert self.conn is not None
        checks = iter(range(lock_checks))

        def ensure_held() -> None:
            if next(checks, None) is None:
                raise WriterLockLost("the lock is gone")

        @contextmanager
        def no_lock(*_args: object, **_kwargs: object) -> Generator[SimpleNamespace]:
            yield SimpleNamespace(ensure_held=ensure_held)

        db = AgentFakeDB(self.conn, database="")
        runtime = Runtime(
            db=cast(DBResource, cast(object, db)),
            pipeline_config=PipelineConfig(),
            context=AgentContext("refresh", log=logging.getLogger("etl.agent.test")),
        )
        gated = SimpleNamespace(agreements_gated=0, pages_gated=0, tagged_outputs_gated=0, xml_gated=0)
        out = io.StringIO()
        with (
            patch.object(cli, "build_runtime", return_value=runtime),
            patch.object(cli, "writer_lock", no_lock),
            patch("etl.domain.gating.apply_gating", return_value=gated),
            patch("etl.utils.summary_data.refresh_summary_data"),
            redirect_stdout(out),
        ):
            code = cli.main(["refresh", *argv])
        return code, json.loads(out.getvalue().split("RESULT ", 1)[1])

    def test_drift_is_empty_when_the_rows_are_current(self) -> None:
        assert self.conn is not None
        self._add_agreement("a1")
        self._add_agreement("a2")
        self.assertEqual(find_search_row_drift(self.conn, ""), {})

    def test_drift_names_the_columns_a_plain_sql_correction_changed(self) -> None:
        assert self.conn is not None
        self._add_agreement("a1")
        self._add_agreement("a2")
        self._add_agreement("a3")
        # From NULL to a value, from a value to NULL, and a change of case only.
        _ = self.conn.execute(
            text("UPDATE agreements SET transaction_price_cash = 5, target_counsel = NULL WHERE agreement_uuid = 'a1'")
        )
        _ = self.conn.execute(text("UPDATE agreements SET target = 'TARGET' WHERE agreement_uuid = 'a2'"))
        _ = self.conn.execute(text("UPDATE sections SET section_title = 'Notice' WHERE agreement_uuid = 'a3'"))
        self.assertEqual(
            find_search_row_drift(self.conn, ""),
            {"a1": ["transaction_price_cash", "target_counsel"], "a2": ["target"], "a3": ["section_title"]},
        )

    def test_drift_sees_a_change_in_every_copied_column(self) -> None:
        # Table columns, insert columns and compared columns must be the same set: a column
        # missing from the shared list would be written as NULL and never compared.
        assert self.conn is not None
        self._add_agreement("a1")
        table = [str(row[1]) for row in self.conn.execute(text("PRAGMA table_info(latest_sections_search)"))]
        copied = [c for c in table if c not in {"section_uuid", "agreement_uuid"}]
        from_sections = {"section_standard_ids", "article_title", "section_title"}
        self.assertEqual({c for c in copied if c not in from_sections}, set(AGREEMENT_COLUMNS))
        for column in copied:
            with self.subTest(column=column):
                _ = refresh_latest_sections_search(self.conn, "", ["a1"])
                _ = self.conn.execute(text(f"UPDATE latest_sections_search SET {column} = 7777"))
                self.assertEqual(find_search_row_drift(self.conn, ""), {"a1": [column]})

    def test_mariadb_comparison_is_null_safe_and_compares_bytes(self) -> None:
        self.assertEqual(
            _differs_expression("mysql", "l.target", "a.target"), "NOT (BINARY l.target <=> BINARY a.target)"
        )

    def test_drift_finds_missing_and_extra_rows(self) -> None:
        assert self.conn is not None
        self._add_agreement("a1")
        self._add_agreement("a2")
        self._add_agreement("a3", xml_status="invalid")  # not served, so no row is right
        _ = self.conn.execute(text("DELETE FROM latest_sections_search WHERE agreement_uuid = 'a1'"))
        _ = self.conn.execute(text("UPDATE xml SET status = 'invalid' WHERE agreement_uuid = 'a2'"))
        self.assertEqual(find_search_row_drift(self.conn, ""), {"a1": ["missing_rows"], "a2": ["extra_rows"]})

    def test_refresh_command_repairs_rows_after_a_plain_sql_correction(self) -> None:
        # In December 2026, 1,209 agreements were corrected with plain SQL and the search
        # table kept the old values after `etl.agent refresh --apply`.
        assert self.conn is not None
        for agreement_uuid in ("a1", "a2", "a3"):
            self._add_agreement(agreement_uuid)
        _ = self.conn.execute(
            text("UPDATE agreements SET announce_date = '2021-05-05' WHERE agreement_uuid IN ('a1', 'a3')")
        )

        code, result = self._run_refresh()
        self.assertEqual((code, result["search_agreements_differ"]), (0, 2))
        self.assertEqual(result["search_columns_differ"], {"announce_date": 2})
        self.assertEqual(self._announce_dates(), [None, "2020-01-02", "2020-01-02"])  # dry run: no write

        with patch.object(cli, "SEARCH_REFRESH_BATCH", 1):
            code, result = self._run_refresh("--apply")
        self.assertEqual(self._announce_dates(), ["2021-05-05", "2020-01-02", "2021-05-05"])
        self.assertEqual((code, result["search_agreements_differ"], result["search_agreements_left"]), (0, 2, 0))

    def test_refresh_command_adds_text_rows_for_sections_that_had_no_search_row(self) -> None:
        assert self.conn is not None
        self._add_agreement("a1")
        self._add_agreement("a2")
        _ = self.conn.execute(text("UPDATE agreements SET purpose = 'financial' WHERE agreement_uuid = 'a2'"))
        _ = self.conn.execute(text("DELETE FROM latest_sections_search WHERE agreement_uuid = 'a1'"))
        with patch("etl.utils.section_text_search.refresh_section_text_search", return_value=1) as text_rows:
            code, result = self._run_refresh("--apply")
        self.assertEqual((code, result["search_agreements_left"]), (0, 0))
        self.assertEqual([call.args[2] for call in text_rows.call_args_list], [["a1"]])

    def test_refresh_command_repairs_a_row_filed_under_another_agreement(self) -> None:
        assert self.conn is not None
        self._add_agreement("a1")
        self._add_agreement("a2")
        self._add_agreement("a3")
        for table in ("latest_sections_search", "latest_sections_search_standard_ids"):
            _ = self.conn.execute(text(f"UPDATE {table} SET agreement_uuid = 'a2' WHERE section_uuid = 'a1-s'"))
        self.assertEqual(
            find_search_row_drift(self.conn, ""), {"a1": ["agreement_uuid"], "a2": ["extra_rows"]}
        )
        with (
            patch.object(cli, "SEARCH_REFRESH_BATCH", 1),
            patch("etl.utils.section_text_search.refresh_section_text_search", return_value=0) as text_rows,
        ):
            code, result = self._run_refresh("--apply")
        self.assertEqual((code, result["search_agreements_left"]), (0, 0))
        self.assertEqual(find_search_row_drift(self.conn, ""), {})
        self.assertEqual([call.args[2] for call in text_rows.call_args_list], [["a1"], []])
        self._assert_every_row_names_its_agreement(["a1", "a2", "a3"])

    def _assert_every_row_names_its_agreement(self, agreement_uuids: list[str]) -> None:
        assert self.conn is not None
        for table in ("latest_sections_search", "latest_sections_search_standard_ids"):
            rows = self.conn.execute(text(f"SELECT section_uuid, agreement_uuid FROM {table} ORDER BY section_uuid"))
            self.assertEqual([tuple(row) for row in rows], [(f"{u}-s", u) for u in agreement_uuids], table)

    def test_deleting_misfiled_rows_leaves_the_right_rows(self) -> None:
        assert self.conn is not None
        self._add_agreement("a1")
        self._add_agreement("a3")
        self.assertEqual(delete_wrong_agreement_rows(self.conn, ""), 0)
        self._assert_every_row_names_its_agreement(["a1", "a3"])

    def test_refresh_command_repairs_a_label_row_filed_under_another_agreement(self) -> None:
        # The search row is right, so only another changed column brings a1 into the run.
        assert self.conn is not None
        self._add_agreement("a1")
        self._add_agreement("a2")
        _ = self.conn.execute(
            text("UPDATE latest_sections_search_standard_ids SET agreement_uuid = 'a2' WHERE section_uuid = 'a1-s'")
        )
        _ = self.conn.execute(text("UPDATE agreements SET announce_date = '2021-05-05' WHERE agreement_uuid = 'a1'"))
        code, result = self._run_refresh("--apply")
        self.assertEqual((code, result["search_agreements_left"]), (0, 0))
        self._assert_every_row_names_its_agreement(["a1", "a2"])

    def test_refresh_command_stops_when_the_writer_lock_is_lost(self) -> None:
        assert self.conn is not None
        for agreement_uuid in ("a1", "a2"):
            self._add_agreement(agreement_uuid)
        _ = self.conn.execute(text("UPDATE agreements SET announce_date = '2021-05-05'"))
        with patch.object(cli, "SEARCH_REFRESH_BATCH", 1):
            code, result = self._run_refresh("--apply", lock_checks=2)
        self.assertEqual(code, cli.EXIT_ABORTED)
        self.assertEqual(result["not_finished"], ["search_rows", "summary_data"])
        self.assertEqual(self._announce_dates(), ["2021-05-05", "2020-01-02"])

    def test_refresh_command_fails_when_rows_still_differ(self) -> None:
        assert self.conn is not None
        self._add_agreement("a1")
        _ = self.conn.execute(text("UPDATE agreements SET purpose = 'financial' WHERE agreement_uuid = 'a1'"))
        with patch("etl.utils.latest_sections_search.refresh_latest_sections_search", return_value=0):
            code, result = self._run_refresh("--apply")
        self.assertEqual(code, cli.EXIT_FAILED)
        self.assertEqual(result["search_rows_left"], {"a1": ["purpose"]})

    def test_refresh_command_fails_while_a_served_agreement_has_an_unlisted_industry_code(self) -> None:
        assert self.conn is not None
        codes = {"a1": ("283", "325"), "a2": ("51", "516"), "a3": ("737", None), "a4": (None, None)}
        for agreement_uuid, (target, acquirer) in codes.items():
            # a3 is not served, so its code is on no page.
            self._add_agreement(agreement_uuid, xml_status="invalid" if agreement_uuid == "a3" else "verified")
            _ = self.conn.execute(
                text("UPDATE agreements SET target_industry = :t, acquirer_industry = :a WHERE agreement_uuid = :u"),
                {"t": target, "a": acquirer, "u": agreement_uuid},
            )
        code, result = self._run_refresh("--apply")
        self.assertEqual((code, result["unlisted_industry_codes"]), (cli.EXIT_FAILED, {"a1": ["283"]}))
        self.assertEqual(result["search_rows_left"], {})

        _ = self.conn.execute(text("UPDATE agreements SET target_industry = '325' WHERE agreement_uuid = 'a1'"))
        code, result = self._run_refresh("--apply")
        self.assertEqual((code, result["unlisted_industry_codes"]), (0, {}))

    def _announce_dates(self) -> list[str | None]:
        assert self.conn is not None
        return list(
            self.conn.execute(text("SELECT announce_date FROM latest_sections_search ORDER BY agreement_uuid")).scalars()
        )

    def test_refresh_fails_fast_when_projection_schema_is_missing_required_columns(self) -> None:
        assert self.conn is not None
        _ = self.conn.execute(text("DROP TABLE latest_sections_search"))
        _ = self.conn.execute(
            text(
                """
            CREATE TABLE latest_sections_search (
                section_uuid TEXT PRIMARY KEY,
                agreement_uuid TEXT NOT NULL,
                filing_date TEXT,
                prob_filing REAL,
                filing_company_name TEXT,
                filing_company_cik TEXT,
                form_type TEXT,
                exhibit_type TEXT,
                target TEXT,
                acquirer TEXT,
                transaction_price_total REAL,
                transaction_price_stock REAL,
                transaction_price_cash REAL,
                transaction_price_assets REAL,
                transaction_price_rollover REAL,
                transaction_price_buyer_owned REAL,
                transaction_consideration TEXT,
                target_type TEXT,
                acquirer_type TEXT,
                target_industry TEXT,
                acquirer_industry TEXT,
                announce_date TEXT,
                close_date TEXT,
                deal_status TEXT,
                attitude TEXT,
                deal_type TEXT,
                purpose TEXT,
                target_pe INTEGER,
                acquirer_pe INTEGER,
                verified INTEGER,
                url TEXT,
                section_standard_ids TEXT,
                article_title TEXT,
                section_title TEXT
            )
            """
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "latest_sections_search is missing required columns: target_counsel, acquirer_counsel",
        ):
            _ = refresh_latest_sections_search(self.conn, "", ["a1"])


if __name__ == "__main__":
    _ = unittest.main()
