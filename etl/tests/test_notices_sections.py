"""The shared notices-section finder that counsel uses (`etl.utils.notices_sections`)."""

import re
import unittest

from fakes import FakeResult, RecordingConnection

from etl.utils.notices_sections import (
    LEGACY_NOTICES_STANDARD_ID,
    NOTICES_CONCEPT_ID,
    NOTICES_TITLE_SQL_PARAM,
    SOURCE_LEGACY,
    SOURCE_TAXONOMY,
    SOURCE_TITLE,
    fetch_notices_sections,
    has_notices_section_sql,
    is_notices_title,
)


class TitleTests(unittest.TestCase):
    def test_notices_titles_match(self) -> None:
        for title in ("Notices", "Section 8.7 Notices.", "11.1 NOTICES.", "(d) Notice", " 9.2 Notices",
                      "Notices; Consents, Etc.", "Notices and Addresses.", "Notices and Other Communications",
                      "Notices to Sellers", "Notices, etc.", "Communications and Notices"):
            self.assertTrue(is_notices_title(title), title)

    def test_covenants_about_notice_do_not_match(self) -> None:
        for title in ("Notice of Certain Events", "8.2 Notice of Termination; Effect of Termination.",
                      "Third-Party Communications", "Miscellaneous", "", None,
                      "Notices and Consents", "Notice and Cure Provisions", "Notice and Opportunity to Defend",
                      "Communications with Employees", "Communications Regulatory Matters", "Communications",
                      "Notice to Stockholders", "Notices of Certain Events"):
            self.assertFalse(is_notices_title(title), title)

    def test_the_sql_pattern_is_the_python_pattern(self) -> None:
        self.assertTrue(NOTICES_TITLE_SQL_PARAM.startswith("(?i)"))
        self.assertIsNotNone(re.match(NOTICES_TITLE_SQL_PARAM, "SECTION 10.02 NOTICES."))


class ExistsSqlTests(unittest.TestCase):
    def test_without_the_taxonomy_tables_it_reads_the_legacy_label_and_the_title(self) -> None:
        sql = has_notices_section_sql("pdx", "a.agreement_uuid", taxonomy_tables=False)
        self.assertNotIn("section_taxonomy_labels", sql)
        self.assertIn(f"nlssi.standard_id = '{LEGACY_NOTICES_STANDARD_ID}'", sql)
        self.assertIn("REGEXP :notices_title_re", sql)

    def test_with_the_taxonomy_tables_it_reads_current_labels_of_served_sections(self) -> None:
        sql = has_notices_section_sql("pdx", "a.agreement_uuid", taxonomy_tables=True)
        self.assertIn(f"ntl.concept_id = '{NOTICES_CONCEPT_ID}'", sql)
        self.assertIn("ntl.superseded_by IS NULL", sql)
        self.assertIn("ntsx.status = 'verified'", sql)


def _row(agreement: str, section: str, **flags: int) -> dict[str, object]:
    return {
        "agreement_uuid": agreement,
        "section_uuid": section,
        "section_title": section,
        "xml_content": f"<p>{section}</p>",
        "article_order": 1,
        "section_order": 1,
        "is_taxonomy": flags.get("t", 0),
        "is_legacy": flags.get("l", 0),
        "is_title": flags.get("n", 0),
    }


class FetchTests(unittest.TestCase):
    def test_the_first_source_that_finds_a_section_wins_per_agreement(self) -> None:
        rows = [
            _row("labeled", "new", t=1),
            _row("labeled", "old", l=1, n=1),
            _row("legacy", "old", l=1),
            _row("legacy", "titled", n=1),
            _row("fresh", "titled", n=1),
        ]

        def respond(sql: str, params: object) -> FakeResult | None:
            if "information_schema.TABLES" in sql:
                return FakeResult([(2,)])
            if "AS is_title" in sql:
                self.assertEqual(params["notices_title_re"], NOTICES_TITLE_SQL_PARAM)  # pyright: ignore[reportIndexIssue]
                self.assertIn("section_taxonomy_labels", sql)
                return FakeResult(rows)
            return None

        found = fetch_notices_sections(RecordingConnection(respond), "pdx", ["labeled", "legacy", "fresh", "none"])  # pyright: ignore[reportArgumentType]
        self.assertEqual(
            {u: [(s.section_uuid, s.source) for s in v] for u, v in found.items()},
            {
                "labeled": [("new", SOURCE_TAXONOMY)],
                "legacy": [("old", SOURCE_LEGACY)],
                "fresh": [("titled", SOURCE_TITLE)],
            },
        )

    def test_without_the_taxonomy_tables_no_taxonomy_label_is_read(self) -> None:
        def respond(sql: str, _params: object) -> FakeResult | None:
            if "information_schema.TABLES" in sql:
                return FakeResult([(0,)])
            if "AS is_title" in sql:
                self.assertNotIn("section_taxonomy_labels", sql)
                return FakeResult([_row("fresh", "titled", n=1)])
            return None

        found = fetch_notices_sections(RecordingConnection(respond), "pdx", ["fresh"])  # pyright: ignore[reportArgumentType]
        self.assertEqual([s.source for s in found["fresh"]], [SOURCE_TITLE])

    def test_no_agreements_runs_no_query(self) -> None:
        conn = RecordingConnection()
        self.assertEqual(fetch_notices_sections(conn, "pdx", []), {})  # pyright: ignore[reportArgumentType]
        self.assertEqual(conn.executed, [])


if __name__ == "__main__":
    _ = unittest.main()
