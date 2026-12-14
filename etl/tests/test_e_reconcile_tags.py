# pyright: reportAny=false, reportPrivateUsage=false
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext

from etl.defs.e_reconcile_tags import _reconcile_tags_for_requests
from etl.defs.resources import DBResource, PipelineConfig
from fakes import FakeDB, FakeLog, FakeResult, RecordingConnection

_FULL_PAGE_ROWS = [
    {"agreement_uuid": "agreement-a", "page_uuid": "page-a", "tagged_text": "<page>a</page>"},
    {"agreement_uuid": "agreement-b", "page_uuid": "page-b", "tagged_text": "<page>b</page>"},
]


def _normalized(sql: str) -> str:
    return " ".join(sql.split())


class _ReconcileConn(RecordingConnection):
    """Answers the two SELECTs of the reconcile. Only `changed_pages` report an update."""

    def __init__(self, *, source_verdict_agreements: list[str], changed_pages: set[str]) -> None:
        super().__init__()
        self._source_verdict_agreements = source_verdict_agreements
        self._changed_pages = changed_pages

    def respond(self, sql: str, params: object) -> FakeResult | None:
        if "JOIN pdx.ai_repair_full_pages f" in sql:
            return FakeResult(_FULL_PAGE_ROWS)
        if "JOIN pdx.ai_repair_source_verdicts v" in sql:
            return FakeResult([{"agreement_uuid": a} for a in self._source_verdict_agreements])
        if "UPDATE pdx.tagged_outputs" in sql:
            page_uuid = cast(dict[str, object], params)["pid"]
            return FakeResult(rowcount=1 if page_uuid in self._changed_pages else 0)
        return None

    def select_matching(self, marker: str) -> tuple[str, dict[str, object]]:
        matches = [(sql, params) for sql, params in self.executed if marker in sql]
        if len(matches) != 1:
            raise AssertionError(f"expected one statement with {marker!r}, got {len(matches)}")
        sql, params = matches[0]
        return _normalized(sql), cast(dict[str, object], params)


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
    def test_no_polled_request_ids_returns_empty_and_runs_no_sql(self) -> None:
        conn = RecordingConnection()

        result, bypass_calls = _reconcile(conn, [])

        self.assertEqual(result, [])
        self.assertEqual(conn.executed, [])
        self.assertEqual(bypass_calls, [])

    def test_reads_only_the_polled_completed_full_page_requests(self) -> None:
        conn = _ReconcileConn(source_verdict_agreements=[], changed_pages={"page-a"})

        _ = _reconcile(conn, ["rid-2::1", "rid-1::1", "rid-2::1"])

        full_sql, full_params = conn.select_matching("JOIN pdx.ai_repair_full_pages f")
        self.assertEqual(full_params, {"rids": ("rid-1::1", "rid-2::1")})
        where = full_sql.split(" WHERE ", 1)[1]
        self.assertIn("r.request_id IN (__[POSTCOMPILE_rids])", where)
        self.assertIn("r.status = 'completed'", where)
        self.assertIn("r.mode = 'full'", where)
        source_sql, source_params = conn.select_matching("JOIN pdx.ai_repair_source_verdicts v")
        self.assertEqual(source_params, {"rids": ("rid-1::1", "rid-2::1")})
        self.assertIn("r.request_id IN (__[POSTCOMPILE_rids])", source_sql)
        self.assertIn("r.mode = 'source'", source_sql)

    def test_excerpt_rulings_are_not_read(self) -> None:
        conn = _ReconcileConn(source_verdict_agreements=[], changed_pages={"page-a"})

        _ = _reconcile(conn, ["rid-1::1"])

        for sql in conn.executed_sql:
            self.assertNotIn("ai_repair_rulings", sql)
            self.assertNotIn("label_error", sql)

    def test_returns_only_agreements_whose_corrected_text_changed(self) -> None:
        conn = _ReconcileConn(source_verdict_agreements=[], changed_pages={"page-a"})

        result, _ = _reconcile(conn, ["rid-1::1", "rid-2::1"])

        self.assertEqual(result, ["agreement-a"])
        updates = [params for sql, params in conn.executed if "UPDATE pdx.tagged_outputs" in sql]
        self.assertEqual(
            updates,
            [
                {"pid": "page-a", "txt": "<page>a</page>"},
                {"pid": "page-b", "txt": "<page>b</page>"},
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
        conn = _ReconcileConn(
            source_verdict_agreements=["agreement-a", "agreement-c"], changed_pages={"page-a"}
        )

        result, bypass_calls = _reconcile(conn, ["rid-1::1"])

        self.assertEqual(result, ["agreement-a"])
        self.assertEqual(bypass_calls, [["agreement-c"]])


if __name__ == "__main__":
    _ = unittest.main()
