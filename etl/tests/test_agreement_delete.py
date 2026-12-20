import re
import unittest
from pathlib import Path

from etl.utils.agreement_delete import (
    AGREEMENT_KEYED_DELETE_TABLES,
    KEPT_TABLES,
    OPTIONAL_AGREEMENT_KEYED_DELETE_TABLES,
    PAGE_KEYED_DELETE_TABLES,
    SIGNATURE_STORE_TABLES,
    delete_duplicate_agreements,
)
from fakes import FakeResult, RecordingConnection

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Every committed file with DDL for tables in the main schema. Tables that
# exist only in the live database (pages, tagged_outputs, ai_repair_*) have no
# committed DDL, so this test cannot see them.
_SCHEMA_FILES = (
    _REPO_ROOT / "bulk" / "schema_docs" / "pandects.dbml",
    *sorted((_REPO_ROOT / "etl" / "sql" / "migrations").glob("*.sql")),
    _REPO_ROOT / "db" / "section_text_search.sql",
    _REPO_ROOT / "backend" / "transaction_charts" / "transaction_charts.sql",
)
_KEY_COLUMNS = frozenset({"agreement_uuid", "page_uuid"})
# delete_duplicate_agreements deletes these itself, after the keyed tables.
_DELETED_LAST = frozenset({"agreements", "pages"})

_DBML_TABLE = re.compile(r"^Table (\w+) \{(.*?)^\}", re.S | re.M)
_DBML_COLUMN = re.compile(r"^\s+(\w+) ", re.M)
_SQL_TABLE = re.compile(
    r"CREATE TABLE(?: IF NOT EXISTS)?\s+(?:`?\w+`?\.)?`?(\w+)`?\s*\((.*?)\)\s*(?:ENGINE|;)",
    re.S | re.I,
)
_SQL_COLUMN = re.compile(r"^\s*`?(\w+)`?\s", re.M)


def _keyed_tables() -> dict[str, set[str]]:
    """Map each committed table with a key column to its key columns."""
    tables: dict[str, set[str]] = {}
    for path in _SCHEMA_FILES:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".dbml":
            found = [(m.group(1), _DBML_COLUMN.findall(m.group(2))) for m in _DBML_TABLE.finditer(text)]
        else:
            found = [(m.group(1), _SQL_COLUMN.findall(m.group(2))) for m in _SQL_TABLE.finditer(text)]
        for table, columns in found:
            keys = _KEY_COLUMNS.intersection(columns)
            if keys:
                tables.setdefault(table, set()).update(keys)
    return tables


class AgreementDeleteSchemaTests(unittest.TestCase):
    def test_schema_files_are_read(self) -> None:
        tables = _keyed_tables()
        # A parser that finds nothing would pass the drift check below.
        for table in ("agreements", "xml", "sections", "agreement_signatures", "section_text_search"):
            self.assertIn(table, tables)

    def test_every_keyed_table_is_deleted_or_listed(self) -> None:
        accounted = (
            set(AGREEMENT_KEYED_DELETE_TABLES)
            | set(OPTIONAL_AGREEMENT_KEYED_DELETE_TABLES)
            | set(PAGE_KEYED_DELETE_TABLES)
            | set(SIGNATURE_STORE_TABLES)
            | _DELETED_LAST
            | set(KEPT_TABLES)
        )
        missing = sorted(set(_keyed_tables()) - accounted)
        self.assertEqual(
            missing,
            [],
            "Add each table to a tuple in etl/src/etl/utils/agreement_delete.py, "
            + "or ask the owner whether its rows stay when an agreement is deleted.",
        )

    def test_listed_tables_have_the_key_they_are_deleted_by(self) -> None:
        tables = _keyed_tables()
        for table in AGREEMENT_KEYED_DELETE_TABLES:
            if table in tables:
                self.assertIn("agreement_uuid", tables[table], table)
        for table in PAGE_KEYED_DELETE_TABLES:
            if table in tables:
                self.assertIn("page_uuid", tables[table], table)

    def test_kept_tables_are_only_the_agent_review_log(self) -> None:
        # Owner ruling 2026-12-15. Do not add a table without a ruling.
        self.assertEqual(KEPT_TABLES, ("agent_review_log",))
        self.assertIn("agent_review_log", _keyed_tables())
        self.assertIn("reader_index", AGREEMENT_KEYED_DELETE_TABLES)
        self.assertNotIn("agent_review_log", AGREEMENT_KEYED_DELETE_TABLES)


class DeleteDuplicateAgreementsTests(unittest.TestCase):
    def test_deletes_page_rows_then_agreement_rows_then_pages_then_agreements(self) -> None:
        conn = RecordingConnection(lambda _sql, _params: FakeResult())

        delete_duplicate_agreements(conn, "pdx", ["b", "a", "b", ""])  # pyright: ignore[reportArgumentType]

        deletes = [(sql, params) for sql, params in conn.executed if "information_schema" not in sql]
        tables = [re.search(r"FROM pdx\.(\w+)", sql).group(1) for sql, _ in deletes]  # pyright: ignore[reportOptionalMemberAccess]
        self.assertEqual(
            tables,
            [*PAGE_KEYED_DELETE_TABLES, *AGREEMENT_KEYED_DELETE_TABLES, "pages", "agreements"],
        )
        self.assertTrue(all(params == {"agreement_uuids": ("a", "b")} for _, params in deletes))

    def test_deletes_the_taxonomy_label_tables_where_they_exist(self) -> None:
        def respond(sql: str, _params: object) -> FakeResult:
            if "information_schema" in sql:
                return FakeResult([("section_taxonomy_labels",)])
            return FakeResult()

        conn = RecordingConnection(respond)

        delete_duplicate_agreements(conn, "pdx", ["a"])  # pyright: ignore[reportArgumentType]

        joined = "\n".join(conn.executed_sql)
        self.assertIn("DELETE FROM pdx.section_taxonomy_labels", joined)
        self.assertNotIn("pdx.taxonomy_labeled_agreements", joined)
        self.assertLess(joined.index("section_taxonomy_labels WHERE"), joined.index("DELETE FROM pdx.pages"))

    def test_no_uuids_runs_no_statement(self) -> None:
        conn = RecordingConnection()

        delete_duplicate_agreements(conn, "pdx", ["", ""])  # pyright: ignore[reportArgumentType]

        self.assertEqual(conn.executed, [])


if __name__ == "__main__":
    _ = unittest.main()
