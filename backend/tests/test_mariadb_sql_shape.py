"""MariaDB-only SQL, checked by compiling with the MySQL dialect.

The suite runs on SQLite, so the statement timeout wrapper and the FULLTEXT
predicate never reach a real MariaDB here. These tests pin the SQL text that
production sends.
"""

import re
import unittest
from types import SimpleNamespace

from sqlalchemy import Column, MetaData, Table, Text, select
from sqlalchemy.dialects import mysql

from backend.core.config import bounded_statement
from backend.services.text_search_plans import (
    build_section_text_candidate_expression,
    build_section_text_match_expression,
)
from backend.core.text_search import compile_boolean_text_query

_TABLE = Table("section_text_search", MetaData(), Column("normalized_text", Text))
_BOOLEAN_TERM_RE = re.compile(r"^\+?[a-z0-9_'’]+\*?$")


def _compile(predicate: object) -> tuple[str, list[object]]:
    compiled = select(_TABLE.c.normalized_text).where(predicate).compile(dialect=mysql.dialect())
    return str(compiled), list(compiled.params.values())


class BoundedStatementShapeTests(unittest.TestCase):
    def test_fractional_timeout_is_written_without_padding(self) -> None:
        cases = (("mysql", 2.5, "2.5"), ("mariadb", 2.5, "2.5"), ("mariadb", 20.0, "20"))
        for dialect_name, seconds, written in cases:
            with self.subTest(dialect=dialect_name, seconds=seconds):
                statement, _ = bounded_statement(
                    SimpleNamespace(dialect=SimpleNamespace(name=dialect_name)),
                    None,
                    "SELECT normalized_text FROM section_text_search",
                    (),
                    SimpleNamespace(execution_options={"max_statement_time": seconds}),
                    False,
                )
                self.assertEqual(
                    statement,
                    f"SET STATEMENT max_statement_time={written} FOR SELECT normalized_text FROM section_text_search",
                )

    def test_non_numeric_timeout_is_ignored(self) -> None:
        statement, _ = bounded_statement(
            SimpleNamespace(dialect=SimpleNamespace(name="mariadb")),
            None,
            "SELECT 1",
            (),
            SimpleNamespace(execution_options={"max_statement_time": "20"}),
            False,
        )
        self.assertEqual(statement, "SELECT 1")


class FulltextPredicateShapeTests(unittest.TestCase):
    def test_all_terms_predicate_is_a_bound_boolean_mode_match(self) -> None:
        sql, params = _compile(
            build_section_text_match_expression(
                _TABLE.c.normalized_text, text_query='"ticking fee" -escrow', match_mode="all_terms"
            )
        )
        self.assertIn("MATCH (section_text_search.normalized_text) AGAINST (%s IN BOOLEAN MODE)", sql)
        self.assertNotIn("ticking", sql)
        self.assertEqual(params, ["+ticking +fee +escrow"])

    def test_any_terms_candidate_has_no_required_markers(self) -> None:
        sql, params = _compile(
            build_section_text_candidate_expression(
                _TABLE.c.normalized_text, text_query="ticking fee", match_mode="any_terms"
            )
        )
        self.assertIn("AGAINST (%s IN BOOLEAN MODE)", sql)
        self.assertEqual(params, ["ticking fee"])

    def test_user_boolean_operators_never_reach_against(self) -> None:
        hostile = '+ticking -fee ~escrow <@holdback> (earnout) "reverse termination" indemn*'
        for mode in ("all_terms", "any_terms", "phrase"):
            with self.subTest(mode=mode):
                compiled = compile_boolean_text_query(hostile, mode)
                for term in compiled.split(" "):
                    self.assertRegex(term, _BOOLEAN_TERM_RE)


if __name__ == "__main__":
    unittest.main()
