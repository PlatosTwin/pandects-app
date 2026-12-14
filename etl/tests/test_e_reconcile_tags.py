# pyright: reportAny=false, reportPrivateUsage=false
import sqlite3
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import StaticPool
from sqlalchemy.sql import Executable

from etl.defs.e_reconcile_tags import _reconcile_tags_for_requests
from etl.defs.resources import DBResource, PipelineConfig
from fakes import FakeDB, FakeLog, FakeResult, RecordingConnection

def _normalized(sql: str) -> str:
    return " ".join(sql.split())


# The two SELECTs of the reconcile run unchanged on SQLite once SUBSTRING_INDEX
# is registered (SQLite accepts `CAST(... AS UNSIGNED)`). The UPDATE uses
# MariaDB's `<=>`, so the fake connection answers it instead.
_SCHEMA_DDL = (
    "CREATE TABLE pdx.ai_repair_requests (request_id TEXT PRIMARY KEY, page_uuid TEXT, status TEXT, mode TEXT)",
    "CREATE TABLE pdx.pages (page_uuid TEXT PRIMARY KEY, agreement_uuid TEXT)",
    "CREATE TABLE pdx.xml (agreement_uuid TEXT, version INTEGER, latest INTEGER)",
    "CREATE TABLE pdx.ai_repair_full_pages (request_id TEXT PRIMARY KEY, tagged_text TEXT)",
    "CREATE TABLE pdx.ai_repair_source_verdicts (request_id TEXT, agreement_uuid TEXT)",
)

# (request_id, page_uuid, agreement_uuid, status, mode, latest xml version of the agreement)
_FULL_PAGE_REQUESTS = (
    ("rid-1::1", "page-a", "agreement-a", "completed", "full", 1),
    ("rid-2::1", "page-b", "agreement-b", "completed", "full", 1),
    ("rid-3::1", "page-c", "agreement-c3", "failed", "full", 1),
    ("rid-4::1", "page-d", "agreement-d", "completed", "excerpt", 1),
    ("rid-5::1", "page-e", "agreement-e", "completed", "full", 2),
    ("rid-9::1", "page-z", "agreement-z", "completed", "full", 1),
)
# Older XML versions that are no longer latest: (agreement_uuid, version).
# rid-5::1 matches version 1 of agreement-e, which must not be read.
_OLD_XML = (("agreement-e", 1),)
# (request_id, agreement_uuid, status, mode)
_SOURCE_VERDICTS = (
    ("rid-7::1", "agreement-a", "completed", "source"),
    ("rid-8::1", "agreement-c", "completed", "source"),
    ("rid-10::1", "agreement-y", "completed", "source"),
    ("rid-11::1", "agreement-x", "failed", "source"),
    ("rid-12::1", "agreement-w", "completed", "full"),
)
# Every request above except rid-9 and rid-10, which were not polled.
_POLLED = [
    "rid-2::1", "rid-1::1", "rid-2::1", "rid-3::1", "rid-4::1", "rid-5::1",
    "rid-7::1", "rid-8::1", "rid-11::1", "rid-12::1",
]


def _substring_index(value: object, delimiter: object, count: object) -> str | None:
    if value is None:
        return None
    parts = str(value).split(str(delimiter))
    n = int(cast(int, count))
    return str(delimiter).join(parts[:n] if n >= 0 else parts[n:])


def _seeded_sqlite() -> Engine:
    engine = create_engine("sqlite://", poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn: sqlite3.Connection, _record: object) -> None:
        dbapi_conn.create_function("SUBSTRING_INDEX", 3, _substring_index)
        _ = dbapi_conn.execute("ATTACH DATABASE ':memory:' AS pdx")

    with engine.begin() as conn:
        for ddl in _SCHEMA_DDL:
            _ = conn.execute(text(ddl))
        for request_id, page_uuid, agreement_uuid, status, mode, latest_version in _FULL_PAGE_REQUESTS:
            _ = conn.execute(
                text("INSERT INTO pdx.ai_repair_requests VALUES (:r, :p, :s, :m)"),
                {"r": request_id, "p": page_uuid, "s": status, "m": mode},
            )
            _ = conn.execute(text("INSERT INTO pdx.pages VALUES (:p, :a)"), {"p": page_uuid, "a": agreement_uuid})
            _ = conn.execute(
                text("INSERT INTO pdx.xml VALUES (:a, :v, 1)"), {"a": agreement_uuid, "v": latest_version}
            )
            _ = conn.execute(
                text("INSERT INTO pdx.ai_repair_full_pages VALUES (:r, :t)"),
                {"r": request_id, "t": f"<page>{page_uuid}</page>"},
            )
        for agreement_uuid, version in _OLD_XML:
            _ = conn.execute(text("INSERT INTO pdx.xml VALUES (:a, :v, 0)"), {"a": agreement_uuid, "v": version})
        for request_id, agreement_uuid, status, mode in _SOURCE_VERDICTS:
            _ = conn.execute(
                text("INSERT INTO pdx.ai_repair_requests VALUES (:r, NULL, :s, :m)"),
                {"r": request_id, "s": status, "m": mode},
            )
            _ = conn.execute(
                text("INSERT INTO pdx.ai_repair_source_verdicts VALUES (:r, :a)"),
                {"r": request_id, "a": agreement_uuid},
            )
    return engine


class _ReconcileConn(RecordingConnection):
    """Runs the two SELECTs of the reconcile on the seeded SQLite database.

    The UPDATE of the corrected text reports a changed row only for
    `changed_pages`. The check for tags newer than the latest XML finds none.
    Any other statement fails the test.
    """

    def __init__(self, *, changed_pages: set[str]) -> None:
        super().__init__()
        self._changed_pages: set[str] = changed_pages
        self._engine: Engine = _seeded_sqlite()
        self._sqlite: Connection = self._engine.connect()
        self._statement: object = None

    def close(self) -> None:
        self._sqlite.close()
        self._engine.dispose()

    def execute(self, statement: object, params: object = None) -> FakeResult:
        self._statement = statement
        return super().execute(statement, params)

    def respond(self, sql: str, params: object) -> FakeResult | None:
        if "JOIN pdx.ai_repair_full_pages f" in sql or "JOIN pdx.ai_repair_source_verdicts v" in sql:
            rows = self._sqlite.execute(
                cast(Executable, self._statement), cast(dict[str, object], params)
            ).mappings()
            return FakeResult([dict(row) for row in rows])
        if "t.updated_date > x.created_date" in sql:
            return FakeResult([])
        if "UPDATE pdx.tagged_outputs" in sql:
            page_uuid = cast(dict[str, object], params)["pid"]
            return FakeResult(rowcount=1 if page_uuid in self._changed_pages else 0)
        return None

    def params_of(self, marker: str) -> list[dict[str, object]]:
        return [cast(dict[str, object], params) for sql, params in self.executed if marker in sql]


def _reconcile(conn: RecordingConnection, request_ids: list[str]) -> tuple[list[str], list[list[str]]]:
    bypass_calls: list[list[str]] = []

    def _record_bypass(_conn: object, _schema: str, agreement_uuids: list[str]) -> int:
        bypass_calls.append(list(agreement_uuids))
        return 0

    with patch(
        "etl.defs.e_reconcile_tags.apply_source_text_bypasses_for_agreements",
        side_effect=_record_bypass,
    ):
        result = _reconcile_tags_for_requests(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(log=FakeLog()))),
            cast(DBResource, cast(object, FakeDB(conn))),
            cast(PipelineConfig, cast(object, SimpleNamespace())),
            request_ids,
            log_prefix="reconcile_tags",
        )
    return result, bypass_calls


class ReconcileTagsForRequestsTests(unittest.TestCase):
    def _conn(self, changed_pages: set[str]) -> _ReconcileConn:
        conn = _ReconcileConn(changed_pages=changed_pages)
        self.addCleanup(conn.close)
        return conn

    def test_no_polled_request_ids_returns_empty_and_runs_no_sql(self) -> None:
        conn = RecordingConnection()

        result, bypass_calls = _reconcile(conn, [])

        self.assertEqual(result, [])
        self.assertEqual(conn.executed, [])
        self.assertEqual(bypass_calls, [])

    def test_reads_only_the_polled_completed_full_page_requests(self) -> None:
        conn = self._conn({"page-a", "page-b"})

        result, _ = _reconcile(conn, _POLLED)

        # rid-9 was not polled, rid-3 failed, rid-4 is an excerpt request and
        # rid-5 was made for version 1 of agreement-e, which is no longer the
        # latest XML: none of their pages is written.
        self.assertEqual(
            conn.params_of("UPDATE pdx.tagged_outputs"),
            [
                {"pid": "page-a", "txt": "<page>page-a</page>"},
                {"pid": "page-b", "txt": "<page>page-b</page>"},
            ],
        )
        self.assertEqual(result, ["agreement-a", "agreement-b"])
        polled = tuple(sorted(set(_POLLED)))
        self.assertEqual(conn.params_of("JOIN pdx.ai_repair_full_pages f"), [{"rids": polled}])
        self.assertEqual(conn.params_of("JOIN pdx.ai_repair_source_verdicts v"), [{"rids": polled}])

    def test_excerpt_rulings_are_not_read(self) -> None:
        conn = self._conn({"page-a"})

        _ = _reconcile(conn, ["rid-1::1"])

        for sql in conn.executed_sql:
            self.assertNotIn("ai_repair_rulings", sql)
            self.assertNotIn("label_error", sql)

    def test_returns_only_agreements_whose_corrected_text_changed(self) -> None:
        conn = self._conn({"page-a"})

        result, _ = _reconcile(conn, ["rid-1::1", "rid-2::1"])

        self.assertEqual(result, ["agreement-a"])
        self.assertEqual(
            conn.params_of("UPDATE pdx.tagged_outputs"),
            [
                {"pid": "page-a", "txt": "<page>page-a</page>"},
                {"pid": "page-b", "txt": "<page>page-b</page>"},
            ],
        )
        # The write skips unchanged pages in SQL, through MariaDB's null-safe
        # `<=>`. SQLite has no `<=>`, so the statement is checked, not run.
        update_sql = next(_normalized(sql) for sql in conn.executed_sql if "UPDATE pdx.tagged_outputs" in sql)
        self.assertEqual(
            update_sql,
            "UPDATE pdx.tagged_outputs SET tagged_text_corrected = :txt "
            + "WHERE page_uuid = :pid AND NOT (tagged_text_corrected <=> :txt)",
        )

    def test_source_verdict_agreements_without_tag_updates_go_to_the_bypass(self) -> None:
        conn = self._conn({"page-a"})

        result, bypass_calls = _reconcile(conn, _POLLED)

        # agreement-a has a source verdict but its page was updated. These are
        # not read: agreement-y (rid-10, not polled), agreement-x (rid-11,
        # failed) and agreement-w (rid-12, a full-page request, not a source one).
        self.assertEqual(result, ["agreement-a"])
        self.assertEqual(bypass_calls, [["agreement-c"]])


if __name__ == "__main__":
    _ = unittest.main()
