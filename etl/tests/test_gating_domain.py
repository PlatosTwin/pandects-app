# pyright: reportAny=false
"""Gating UPDATEs use MariaDB's multi-table UPDATE ... JOIN ... SET form.

SQLite cannot run that form, so no test executes these statements. These tests
record the statements on a fake connection and assert each predicate in the
whitespace-normalized SQL, so that dropping one of them fails a test.
"""

import unittest
from typing import cast

from fakes import FakeResult, RecordingConnection
from sqlalchemy.engine import Connection

from etl.utils.gating_sql import apply_tagged_outputs_gating, apply_xml_gating


def _normalize(sql: str) -> str:
    return " ".join(sql.split())


def _rowcount(count: int) -> RecordingConnection:
    return RecordingConnection(lambda _sql, _params: FakeResult(rowcount=count))


class ApplyTaggedOutputsGatingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = _rowcount(7)
        self.result = apply_tagged_outputs_gating(cast(Connection, cast(object, self.conn)), "pdx")
        self.statements = [_normalize(sql) for sql in self.conn.executed_sql]

    def test_returns_the_update_rowcount(self) -> None:
        self.assertEqual(self.result, 7)

    def test_runs_drop_create_insert_update_in_order(self) -> None:
        self.assertEqual(len(self.statements), 4)
        self.assertEqual(self.statements[0], "DROP TEMPORARY TABLE IF EXISTS tmp_flagged_tagged_agreements")
        self.assertTrue(self.statements[1].startswith("CREATE TEMPORARY TABLE tmp_flagged_tagged_agreements"))
        self.assertTrue(self.statements[2].startswith("INSERT INTO tmp_flagged_tagged_agreements"))
        self.assertTrue(self.statements[3].startswith("UPDATE pdx.tagged_outputs t"))

    def test_flags_agreements_that_have_any_label_error_page(self) -> None:
        self.assertEqual(
            self.statements[2],
            "INSERT INTO tmp_flagged_tagged_agreements (agreement_uuid) "
            + "SELECT DISTINCT p.agreement_uuid FROM pdx.tagged_outputs t "
            + "JOIN pdx.pages p ON t.page_uuid = p.page_uuid "
            + "WHERE t.label_error = 1 AND p.agreement_uuid IS NOT NULL",
        )

    def test_update_gates_every_page_of_a_flagged_agreement_and_only_changed_rows(self) -> None:
        flag = "CASE WHEN g.agreement_uuid IS NULL THEN 0 ELSE 1 END"
        self.assertEqual(
            self.statements[3],
            "UPDATE pdx.tagged_outputs t JOIN pdx.pages p ON t.page_uuid = p.page_uuid "
            + "LEFT JOIN tmp_flagged_tagged_agreements g ON g.agreement_uuid = p.agreement_uuid "
            + f"SET t.gated = {flag} "
            + f"WHERE ( t.gated IS NULL OR t.gated != {flag} )",
        )


class ApplyXmlGatingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = _rowcount(3)
        self.result = apply_xml_gating(
            cast(Connection, cast(object, self.conn)), "pdx", stage_state_table="tmp_stage"
        )

    def test_returns_the_update_rowcount(self) -> None:
        self.assertEqual(self.result, 3)

    def test_gates_only_latest_xml_of_red_xml_stage_agreements_and_only_changed_rows(self) -> None:
        self.assertEqual(len(self.conn.executed_sql), 1)
        flag = "CASE WHEN s.current_stage = '3_xml' AND s.color = 'red' THEN 1 ELSE 0 END"
        self.assertEqual(
            _normalize(self.conn.executed_sql[0]),
            "UPDATE pdx.xml x JOIN tmp_stage s ON s.agreement_uuid = x.agreement_uuid "
            + f"SET x.gated = {flag} "
            + f"WHERE ( x.latest = 1 AND ( x.gated IS NULL OR x.gated != {flag} ) )",
        )

    def test_zero_rowcount_returns_zero(self) -> None:
        conn = _rowcount(0)
        count = apply_xml_gating(cast(Connection, cast(object, conn)), "pdx", stage_state_table="s")
        self.assertEqual(count, 0)

if __name__ == "__main__":
    _ = unittest.main()
