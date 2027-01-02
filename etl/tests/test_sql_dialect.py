# pyright: reportPrivateUsage=false, reportAny=false, reportExplicitAny=false
"""The MariaDB SQL text, which the SQLite unit tests never send."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any, cast

from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from etl.utils import logical_job_runs, section_text_search
from etl.utils.sql_dialect import is_sqlite, qualified_table


class _Result:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows
        self.rowcount = 1

    def mappings(self) -> _Result:
        return self

    def scalars(self) -> _Result:
        return self

    def first(self) -> Any:
        return self._rows[0] if self._rows else None

    def all(self) -> list[Any]:
        return list(self._rows)


class _MariaDBConn:
    """Records the SQL text it is sent and answers with canned rows."""

    def __init__(self, answers: dict[str, list[Any]] | None = None) -> None:
        self.dialect = SimpleNamespace(name="mysql")
        self.statements: list[str] = []
        self._answers = answers or {}

    def execute(self, clause: Any, params: Any = None) -> _Result:
        del params
        sql = str(clause.text)
        self.statements.append(sql)
        for marker, rows in self._answers.items():
            if marker in sql:
                return _Result(rows)
        return _Result([])


def _mariadb() -> Connection:
    return cast(Connection, cast(object, _MariaDBConn()))


class SqlDialectHelperTests(unittest.TestCase):
    def test_is_sqlite(self) -> None:
        engine = create_engine("sqlite:///:memory:")
        with engine.connect() as conn:
            self.assertTrue(is_sqlite(conn))
        self.assertFalse(is_sqlite(_mariadb()))
        self.assertFalse(is_sqlite(object()))
        self.assertFalse(is_sqlite(None))

    def test_qualified_table(self) -> None:
        engine = create_engine("sqlite:///:memory:")
        self.assertEqual(qualified_table("pdx", "xml"), "pdx.xml")
        self.assertEqual(qualified_table("pdx", "xml", _mariadb()), "pdx.xml")
        self.assertEqual(qualified_table("", "xml"), "xml")
        self.assertEqual(qualified_table("", "xml", _mariadb()), "xml")
        with engine.connect() as conn:
            self.assertEqual(qualified_table("pdx", "xml", conn), "xml")


class LogicalJobRunsMariaDBTextTests(unittest.TestCase):
    def test_scope_insert_updates_on_duplicate_key(self) -> None:
        conn = _MariaDBConn()
        logical_job_runs._insert_agreement_scope(
            conn, schema="pdx", logical_run_id="run-1", agreement_uuids=["a1"]
        )
        self.assertEqual(
            conn.statements,
            [
                "\n"
                + "            INSERT INTO pdx.pipeline_job_run_agreements (\n"
                + "                logical_run_id,\n"
                + "                agreement_uuid,\n"
                + "                scope_position\n"
                + "            ) VALUES (\n"
                + "                :logical_run_id,\n"
                + "                :agreement_uuid,\n"
                + "                :scope_position\n"
                + "            )\n"
                + "            ON DUPLICATE KEY UPDATE\n"
                + "                scope_position = VALUES(scope_position)\n"
                + "            "
            ],
        )

    def test_fetch_active_run_selects_completed_stages_directly(self) -> None:
        conn = _MariaDBConn()
        self.assertIsNone(logical_job_runs.fetch_active_logical_run(conn, schema="pdx", job_name="regular_ingest"))
        self.assertEqual(
            conn.statements,
            [
            "\n"
            + "            SELECT logical_run_id, job_name, status, current_stage, dagster_run_id, completed_stages_json\n"
            + "            FROM pdx.pipeline_job_runs\n"
            + "            WHERE job_name = :job_name\n"
            + "              AND status = :status\n"
            + "            ORDER BY started_at DESC, logical_run_id DESC\n"
            + "            LIMIT 1\n"
            + "            "
            ],
        )

    def test_table_check_also_checks_the_completed_stages_column(self) -> None:
        tables = {"information_schema.tables": ["pipeline_job_runs", "pipeline_job_run_agreements"]}
        conn = _MariaDBConn({**tables, "information_schema.columns": [(1,)]})
        logical_job_runs.assert_logical_job_run_tables_exist(conn, schema="pdx")
        self.assertEqual(len(conn.statements), 2)
        self.assertEqual(
            conn.statements[1],
            "\n"
            + "            SELECT 1\n"
            + "            FROM information_schema.columns\n"
            + "            WHERE table_schema = :schema\n"
            + "              AND table_name = :table_name\n"
            + "              AND column_name = :column_name\n"
            + "            LIMIT 1\n"
            + "            ",
        )

        with self.assertRaisesRegex(
            RuntimeError,
            r"^pdx\.pipeline_job_runs has no completed_stages_json column\. "
            + r"Apply etl/sql/migrations/20260409_pipeline_job_run_completed_stages\.sql",
        ):
            logical_job_runs.assert_logical_job_run_tables_exist(_MariaDBConn(tables), schema="pdx")

    def test_claim_update_checks_the_expected_owner(self) -> None:
        conn = _MariaDBConn()
        self.assertTrue(
            logical_job_runs._claim_logical_run_row(
                conn,
                schema="pdx",
                logical_run={"logical_run_id": "run-1", "dagster_run_id": "old"},
                dagster_run_id="new",
            )
        )
        self.assertEqual(
            conn.statements,
            [
                "\n"
                + "            UPDATE pdx.pipeline_job_runs\n"
                + "            SET dagster_run_id = :dagster_run_id,\n"
                + "                status = :running_status,\n"
                + "                updated_at = CURRENT_TIMESTAMP,\n"
                + "                finished_at = NULL\n"
                + "            WHERE logical_run_id = :logical_run_id\n"
                + "              AND dagster_run_id = :expected_owner\n"
                + "            "
            ],
        )


class SectionTextSearchMariaDBTextTests(unittest.TestCase):
    def test_upsert_writes_only_changed_columns(self) -> None:
        sql = section_text_search._upsert_sql(_mariadb(), "pdx.section_text_search")
        self.assertEqual(
            sql.text,
            "\n"
            + "        INSERT INTO \n"
            + "        pdx.section_text_search (\n"
            + "            section_uuid,\n"
            + "            agreement_uuid,\n"
            + "            xml_version,\n"
            + "            source_xml_sha256,\n"
            + "            normalized_text\n"
            + "        ) VALUES (\n"
            + "            :section_uuid,\n"
            + "            :agreement_uuid,\n"
            + "            :xml_version,\n"
            + "            :source_xml_sha256,\n"
            + "            :normalized_text\n"
            + "        )\n"
            + "    \n"
            + "        ON DUPLICATE KEY UPDATE\n"
            + "            agreement_uuid = IF(\n"
            + "                NOT (agreement_uuid <=> VALUES(agreement_uuid)),\n"
            + "                VALUES(agreement_uuid), agreement_uuid\n"
            + "            ),\n"
            + "            xml_version = IF(\n"
            + "                NOT (xml_version <=> VALUES(xml_version)),\n"
            + "                VALUES(xml_version), xml_version\n"
            + "            ),\n"
            + "            source_xml_sha256 = IF(\n"
            + "                NOT (source_xml_sha256 <=> VALUES(source_xml_sha256)),\n"
            + "                VALUES(source_xml_sha256), source_xml_sha256\n"
            + "            ),\n"
            + "            normalized_text = IF(\n"
            + "                NOT (normalized_text <=> VALUES(normalized_text)),\n"
            + "                VALUES(normalized_text), normalized_text\n"
            + "            )\n"
            + "        ",
        )

    def test_version_diff_is_null_safe(self) -> None:
        self.assertEqual(
            section_text_search._version_diff_expression("mysql"),
            "NOT (t.xml_version <=> s.xml_version)",
        )


if __name__ == "__main__":
    _ = unittest.main()
