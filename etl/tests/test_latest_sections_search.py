# pyright: reportAny=false
import unittest

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from etl.utils.latest_sections_search import refresh_latest_sections_search


class LatestSectionsSearchRefreshTests(unittest.TestCase):
    engine: Engine | None = None
    conn: Connection | None = None

    def setUp(self) -> None:
        self.engine = create_engine("sqlite+pysqlite:///:memory:")
        self.conn = self.engine.connect()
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
                'public', 'public', 'Target Counsel LLP', 'Acquirer Counsel LLP', 'tech', 'tech',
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
