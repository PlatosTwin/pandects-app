"""Tests for the check of NULL claims in bulk/schema_docs/generate_schema_docs.py.

The check stops a release when a column is NULL in every dumped row and
table_docs.yml describes it as filled, or the other way round. SQLite stands in for MariaDB here.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import unittest
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml
from marshmallow import validate

from backend.schemas.ui_api import AgreementStatusYearRowSchema

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GENERATOR_PATH = _REPO_ROOT / "bulk" / "schema_docs" / "generate_schema_docs.py"
_TABLE_DOCS_PATH = _REPO_ROOT / "bulk" / "schema_docs" / "table_docs.yml"
_DBML_PATH = _REPO_ROOT / "bulk" / "schema_docs" / "pandects.dbml"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("schema_docs_generator", _GENERATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {_GENERATOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_GENERATOR = _load_generator()


class _Connection:
    """A SQLite connection with the cursor behavior of PyMySQL."""

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.queries: list[str] = []
        self.db.set_trace_callback(self.queries.append)

    @contextmanager
    def cursor(self) -> Generator[sqlite3.Cursor]:
        with closing(self.db.cursor()) as cur:
            yield cur


class EmptyColumnCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = _Connection()
        self.addCleanup(self.conn.db.close)

    def _table(self, name: str, columns: dict[str, str], rows: list[tuple[Any, ...]]) -> Any:
        """Create a table of nullable columns, given as name -> description."""
        self.conn.db.execute(f"CREATE TABLE {name} ({', '.join(columns)})")
        marks = ", ".join("?" for _ in columns)
        self.conn.db.executemany(f"INSERT INTO {name} VALUES ({marks})", rows)
        self.conn.queries.clear()
        table = _GENERATOR.Table(name)
        for column_name, description in columns.items():
            column = _GENERATOR.Column(
                {
                    "COLUMN_NAME": column_name,
                    "COLUMN_TYPE": "text",
                    "IS_NULLABLE": "YES",
                    "COLUMN_DEFAULT": None,
                    "EXTRA": "",
                }
            )
            column.description = description
            table.columns[column_name] = column
        return table

    def _check(
        self, table: Any, docs: dict[str, object] | None = None, filters: dict[str, str] | None = None
    ) -> list[str]:
        empty, self.filled = _GENERATOR.find_misdocumented_columns(
            self.conn, {table.name: table}, docs or {}, filters or {}
        )
        return empty

    def test_reports_an_empty_column_that_is_described_as_filled(self) -> None:
        table = self._table(
            "sections",
            {"title": "Title.", "embedding": "Embedding used for semantic search."},
            [("a", None), ("b", None)],
        )
        self.assertEqual(self._check(table), ["sections.embedding"])

    def test_a_note_on_some_null_rows_is_not_a_reason(self) -> None:
        table = self._table(
            "sections", {"label": "Labels. NULL when the section has no label."}, [(None,)]
        )
        self.assertEqual(self._check(table), ["sections.label"])

    def test_never_scans_a_column_documented_as_empty(self) -> None:
        table = self._table(
            "sections",
            {"title": "Title.", "embedding": "Always NULL. Reserved."},
            [("a", None)],
        )
        self.assertEqual(self._check(table), [])
        self.assertEqual(self.filled, [])
        self.assertFalse([query for query in self.conn.queries if "embedding" in query and "WHERE" in query])

    def test_reports_a_filled_column_that_is_documented_as_empty(self) -> None:
        table = self._table("sections", {"embedding": "Always NULL. Reserved."}, [(None,), ("x",)])
        self.assertEqual(self._check(table), [])
        self.assertEqual(self.filled, ["sections.embedding"])

    def test_accepts_a_listed_column(self) -> None:
        table = self._table("nodes", {"replaced_by": "Ids."}, [(None,)])
        docs: dict[str, object] = {"columns_that_can_be_empty": {"nodes.replaced_by": "None yet."}}
        self.assertEqual(self._check(table, docs), [])

    def test_finds_a_value_past_the_first_rows(self) -> None:
        table = self._table("labels", {"fixed_by": "Model."}, [(None,)] * 500 + [("x",)])
        self.assertEqual(self._check(table), [])

    def test_counts_only_the_dumped_rows(self) -> None:
        table = self._table("xml", {"latest": "Flag.", "reason": "Reason."}, [(0, "old"), (1, None)])
        self.assertEqual(self._check(table), [])
        self.assertEqual(self._check(table, filters={"xml": "latest = 1"}), ["xml.reason"])

    def test_skips_a_table_without_rows(self) -> None:
        table = self._table("clauses", {"text": "Text."}, [])
        self.assertEqual(self._check(table), [])


class TableDocsTests(unittest.TestCase):
    def test_columns_that_no_step_fills_are_documented_as_empty(self) -> None:
        tables = yaml.safe_load(_TABLE_DOCS_PATH.read_text())["tables"]
        for table, column in (
            ("sections", "embedding"),
            ("agreements", "verified"),
            ("latest_sections_search", "verified"),
        ):
            with self.subTest(column=f"{table}.{column}"):
                self.assertRegex(tables[table]["columns"][column], _GENERATOR.ALWAYS_NULL_RE)
        self.assertNotIn("embedding", tables["sections"]["description"])

    def test_every_status_color_of_the_api_is_described(self) -> None:
        tables = yaml.safe_load(_TABLE_DOCS_PATH.read_text())["tables"]
        [colors] = AgreementStatusYearRowSchema().fields["color"].validators
        assert isinstance(colors, validate.OneOf)
        description = tables["agreement_status_summary"]["columns"]["color"]
        for color in colors.choices:
            self.assertIn(f"{color} (", description)
        self.assertIn(f"'{description}'", _DBML_PATH.read_text())

    def test_label_tables_relate_to_the_table_that_holds_every_taxonomy_level(self) -> None:
        # A label can be a node of any level. A join to one level drops the others.
        relationships = yaml.safe_load(_TABLE_DOCS_PATH.read_text())["relationships"]
        for child in (
            "section_taxonomy_labels.concept_id",
            "tax_clause_assignments.standard_id",
            "latest_sections_search_standard_ids.standard_id",
        ):
            with self.subTest(child=child):
                parents = [ref.split(" > ")[1] for ref in relationships if ref.startswith(f"{child} ")]
                self.assertEqual(parents, ["taxonomy_nodes.node_id"])


if __name__ == "__main__":
    unittest.main()
