"""`python -m etl.agent taxonomy publish` and its migration."""

import io
import json
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any
from unittest.mock import patch

from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection

from etl.agent import cli
from etl.agent.runtime import ETL_ROOT, Runtime
from etl.agent.taxonomy import TABLES
from etl.agent.taxonomy_publish import (
    BACKUP_PREFIX,
    BACKUP_TABLES,
    COLUMNS_MIGRATION,
    LEVEL_TABLES,
    PARTIAL_PREFIX,
    _verify,
    migration_statements,
    plan_levels,
    run_publish,
)
from etl.domain import taxonomy_pack
from etl.domain.taxonomy_labels import node_rows, pack_release

_NODES = [
    {k: row[k] for k in ("node_id", "pack", "label", "nav_parent")}
    for row in node_rows(taxonomy_pack.load(), pack_release())
]
_LEVELS = plan_levels(_NODES)


class _Db:
    """Answers the command's statements for a database with one agreement and no labels to write."""

    def __init__(self, *, published: bool = False, backups: tuple[str, ...] = (), wide: bool = False) -> None:
        self.published = published
        self.backups = backups
        self.wide = wide
        self.pages = 1
        self.unknown: list[str] = []
        self.verify = 0

    def __call__(self, sql: str, params: object) -> FakeResult | None:
        sql = " ".join(sql.split())
        if "GET_LOCK" in sql or "IS_USED_LOCK" in sql:
            return FakeResult([(1,)])
        if "TABLE_NAME = 'pages'" in sql:
            return FakeResult([(self.pages,)])
        if "information_schema.TABLES" in sql:
            names = TABLES if isinstance(params, dict) and "names" in params else self.backups
            return FakeResult([(t,) for t in names])
        if "information_schema.COLUMNS" in sql:
            width = 4096 if self.wide else 16
            return FakeResult([{"TABLE_NAME": "taxonomy_l1", "COLUMN_NAME": "standard_id", "width": width}])
        if sql.startswith("SELECT node_id, pack"):
            return FakeResult(_NODES)
        if sql.startswith("SELECT DISTINCT l.concept_id"):
            return FakeResult([(c,) for c in self.unknown])
        if sql.startswith("SELECT agreement_uuid FROM pdx.sections UNION"):
            return FakeResult([("b",), ("a",)])
        if sql.startswith("SELECT COUNT(DISTINCT l.agreement_uuid)"):
            return FakeResult([{"labeled_agreements": 1, "sections_with_ids": 2}])
        if sql.startswith("SELECT COUNT(*) FROM pdx.taxonomy_l1"):
            return FakeResult([(int(self.published),)])
        if sql.startswith("SELECT COUNT(*)"):
            return FakeResult([(self.verify,)])
        level = re.match(r"SELECT standard_id, label.* FROM pdx\.(\w+)$", sql)
        if level and self.published:
            return FakeResult(list(_LEVELS[level.group(1)]))
        return FakeResult()


def _runtime(conn: RecordingConnection, host: str = "127.0.0.1") -> Runtime:
    runtime = fake_runtime(conn)
    runtime.db.host = host
    return runtime


def _run(db: _Db, **options: Any) -> tuple[dict[str, Any], bool, list[str]]:
    conn = RecordingConnection(db)
    with patch("etl.agent.taxonomy_publish.refresh_summary_data") as summary:
        result, ok, aborted = run_publish(_runtime(conn), workers=1, emit=lambda _line: None, **options)
    assert not aborted
    assert summary.called is (not options["dry_run"])
    return result, ok, [" ".join(sql.split()) for sql in conn.executed_sql]


def _writes(sql: list[str]) -> list[str]:
    return [s for s in sql if re.match(r"(INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|RENAME|TRUNCATE)\b", s)]


class LevelTests(unittest.TestCase):
    def test_every_node_lands_on_the_level_of_its_depth(self) -> None:
        self.assertEqual(sum(len(rows) for rows in _LEVELS.values()), len(_NODES))
        for tables in LEVEL_TABLES.values():
            above: set[str | None] = {None}
            for table in tables:
                self.assertTrue(_LEVELS[table])
                self.assertLessEqual({row["parent_id"] for row in _LEVELS[table]}, above, table)
                above = {row["standard_id"] for row in _LEVELS[table]}

    def test_a_missing_parent_and_a_fourth_level_are_refused(self) -> None:
        def node(node_id: str, parent: str | None) -> dict[str, Any]:
            return {"node_id": node_id, "pack": "ma", "label": node_id, "nav_parent": parent}

        with self.assertRaisesRegex(ValueError, "is not in taxonomy_nodes"):
            _ = plan_levels([node("ma.a", "ma.gone")])
        with self.assertRaisesRegex(ValueError, "more than 3 levels"):
            _ = plan_levels([node("ma.a", None), node("ma.b", "ma.a"), node("ma.c", "ma.b"), node("ma.d", "ma.c")])


class PublishTests(unittest.TestCase):
    def test_a_dry_run_writes_nothing_and_names_the_backups(self) -> None:
        result, ok, sql = _run(_Db(), dry_run=True)
        self.assertTrue(ok)
        self.assertEqual(_writes(sql), [])
        self.assertEqual(result["would_back_up"], [BACKUP_PREFIX + t for t in BACKUP_TABLES])
        self.assertEqual(result["agreements"], 2)

    def test_the_first_run_backs_up_before_it_changes_anything(self) -> None:
        result, ok, sql = _run(_Db(), dry_run=False)
        self.assertTrue(ok)
        writes = _writes(sql)
        last_rename = max(i for i, s in enumerate(writes) if s.startswith("RENAME TABLE"))
        for statement in writes[:last_rename]:
            self.assertIn(PARTIAL_PREFIX, statement)
        self.assertEqual(sum(s.startswith("RENAME TABLE") for s in writes), len(BACKUP_TABLES))
        self.assertTrue(writes[last_rename + 1].startswith("ALTER TABLE taxonomy_l1"))
        self.assertEqual(result["levels_changed"], [t for tables in LEVEL_TABLES.values() for t in tables])
        self.assertFalse([s for s in writes if s.startswith("TRUNCATE")])

    def test_an_existing_backup_is_not_written_again(self) -> None:
        present = tuple(BACKUP_PREFIX + t for t in BACKUP_TABLES if t != "clauses")
        result, _ok, sql = _run(_Db(backups=present), dry_run=False)
        self.assertEqual(result["backed_up"], [BACKUP_PREFIX + "clauses"])
        self.assertEqual([s for s in sql if s.startswith("RENAME")],
                         [f"RENAME TABLE pdx.{PARTIAL_PREFIX}clauses TO pdx.{BACKUP_PREFIX}clauses"])

    def test_a_published_database_is_never_backed_up_as_legacy(self) -> None:
        result, _ok, sql = _run(_Db(published=True, wide=True), dry_run=False)
        self.assertEqual((result["backed_up"], result["levels_changed"]), ([], []))
        self.assertFalse([s for s in _writes(sql) if BACKUP_PREFIX in s or PARTIAL_PREFIX in s or "ALTER" in s])

    def test_a_row_that_is_still_legacy_fails_the_run(self) -> None:
        db = _Db(published=True, wide=True)
        db.verify = 3
        result, ok, _sql = _run(db, dry_run=False)
        self.assertFalse(ok)
        self.assertIn("labeled_agreements_without_search_ids", result["verify"])
        self.assertIn("summary_sections_that_differ", result["verify"])
        self.assertIn("latest_xml_with_a_legacy_id", result["verify"])

    def test_a_limited_run_says_that_it_is_partial(self) -> None:
        result, ok, _sql = _run(_Db(published=True, wide=True), dry_run=False, limit_agreements=1)
        self.assertTrue(ok and result["partial"])
        self.assertEqual(result["agreements"], 1)
        self.assertNotIn("verify", result)

    def test_a_database_that_is_not_local_is_refused(self) -> None:
        tunnel = _Db()
        tunnel.pages = 0
        for host, db, message in (("db.example.com", _Db(), "local database only"), ("127.0.0.1", tunnel, "tunnel")):
            conn = RecordingConnection(db)
            with self.assertRaisesRegex(ValueError, message):
                _ = run_publish(_runtime(conn, host), dry_run=False, emit=lambda _line: None)
            self.assertEqual(_writes(conn.executed_sql), [])

    def test_a_label_with_an_unknown_concept_stops_the_run(self) -> None:
        db = _Db()
        db.unknown = ["ma.gone"]
        with self.assertRaisesRegex(RuntimeError, "ma.gone"):
            _ = _run(db, dry_run=False)


class SummaryCheckTests(unittest.TestCase):
    """Runs the real `summary_sections_that_differ` query on SQLite."""

    def _differ(self, overview_total: int | None) -> int:
        recorder = RecordingConnection(_Db())
        _ = _verify(recorder, "pdx")  # pyright: ignore[reportArgumentType]
        [check] = [sql for sql in recorder.executed_sql if "agreement_overview_summary" in sql]
        # uuid: (agreement status, gated, verified, sections' xml_version, latest XML version, latest XML status)
        agreements = {
            "served": ("verified", 0, 0, 1, 1, "verified"),
            "invalid-agreement": ("invalid", 0, 0, 1, 1, "verified"),
            "retired-xml": ("verified", 0, 0, 1, 1, "invalid"),
            "gated": ("verified", 1, 0, 1, 1, "verified"),
            "old-sections": ("verified", 0, 0, 1, 2, "verified"),
        }
        engine = create_engine("sqlite://", poolclass=StaticPool)
        with engine.connect() as conn:
            for ddl in (
                "ATTACH DATABASE ':memory:' AS pdx",
                "CREATE TABLE pdx.agreement_overview_summary (taxonomy_covered_sections INTEGER)",
                "CREATE TABLE pdx.agreements (agreement_uuid TEXT, status TEXT, gated INTEGER, verified INTEGER)",
                "CREATE TABLE pdx.xml (agreement_uuid TEXT, version INTEGER, latest INTEGER, status TEXT)",
                "CREATE TABLE pdx.sections (agreement_uuid TEXT, xml_version INTEGER, section_standard_id TEXT)",
            ):
                _ = conn.execute(text(ddl))
            _ = conn.execute(text("INSERT INTO pdx.agreement_overview_summary VALUES (:n)"), {"n": overview_total})
            for uuid, (status, gated, verified, sections_version, xml_version, xml_status) in agreements.items():
                _ = conn.execute(
                    text("INSERT INTO pdx.agreements VALUES (:u, :s, :g, :v)"),
                    {"u": uuid, "s": status, "g": gated, "v": verified},
                )
                _ = conn.execute(
                    text("INSERT INTO pdx.xml VALUES (:u, :v, 1, :s)"), {"u": uuid, "v": xml_version, "s": xml_status}
                )
                for ids in ('["ma.a"]', None):
                    _ = conn.execute(
                        text("INSERT INTO pdx.sections VALUES (:u, :v, :ids)"),
                        {"u": uuid, "v": sections_version, "ids": ids},
                    )
            return int(conn.execute(text(check)).scalar_one())

    def test_sections_that_the_site_does_not_serve_are_not_a_difference(self) -> None:
        self.assertEqual(self._differ(1), 0)

    def test_a_stale_overview_is_a_difference(self) -> None:
        self.assertEqual(self._differ(4), 3)
        self.assertEqual(self._differ(None), 1)


class CommandTests(unittest.TestCase):
    def test_publish_is_a_dry_run_by_default(self) -> None:
        out = io.StringIO()
        conn = RecordingConnection(_Db())
        with patch.object(cli, "build_runtime", return_value=_runtime(conn)), redirect_stdout(out):
            code = cli.main(["taxonomy", "publish", "--limit-agreements", "1"])
        self.assertEqual(code, cli.EXIT_OK)
        self.assertTrue(json.loads(out.getvalue().split("RESULT ", 1)[1])["dry_run"])

    def test_an_option_of_the_other_action_is_a_usage_error(self) -> None:
        for argv in (["publish", "--dir", "x"], ["load", "--limit-agreements", "2"]):
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(cli.main(["taxonomy", *argv]), cli.EXIT_USAGE)
            self.assertIn("belongs to taxonomy", err.getvalue())


class MigrationTests(unittest.TestCase):
    def test_it_widens_the_columns_and_keeps_the_primary_keys(self) -> None:
        statements = migration_statements(ETL_ROOT / COLUMNS_MIGRATION)
        self.assertEqual([s.split()[2] for s in statements], [*LEVEL_TABLES["ma"], "latest_sections_search"])
        for statement in statements:
            self.assertTrue(statement.startswith("ALTER TABLE"))
            self.assertNotIn("PRIMARY", statement)
        for statement in statements[:3]:
            self.assertRegex(statement, r"standard_id CHAR\(64\) .* NOT NULL")
        self.assertIn("section_standard_ids VARCHAR(2048)", statements[3])

    def test_backup_names_fit_in_a_table_name(self) -> None:
        for table in BACKUP_TABLES:
            self.assertLessEqual(len(BACKUP_PREFIX + table), 64)
            self.assertLessEqual(len(PARTIAL_PREFIX + table), 64)


if __name__ == "__main__":
    _ = unittest.main()
