# pyright: reportAny=false, reportPrivateUsage=false
"""Each stage reads its work queue through its canonical queue SQL builder.

Every test wraps one `canonical_*_queue_sql` builder where a defs module
imported it. The wrapper keeps the real SQL and appends a marker comment, so
a test can see that the stage ran the builder's SQL and not a hand-written
copy.
"""

import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext

from etl.defs import (
    b_pre_processing_asset,
    c_tagging_asset,
    d_ai_repair_candidates,
    f_xml_asset,
    f_xml_repair_cycle_asset,
    g_sections_asset,
)
from etl.defs.f_xml_asset import XML_VERIFY_BATCH_SCOPE_DEFAULT, XML_VERIFY_BATCH_SCOPE_REPAIR
from etl.defs.resources import ClassifierModel, DBResource, PipelineConfig, ReviewModel, TaggingModel
from etl.utils import pipeline_state_sql
from etl.utils.batch_keys import agreement_version_batch_key
from fakes import FakeDB, FakeLog, FakeResult, RecordingConnection

_SCOPE = ["agreement-1", "agreement-2", "agreement-3"]
_PAGE_TEXT_CASE = "when coalesce(p.gold_label, p.source_page_type) = 'body' then"


class _StopAfterPageRead(Exception):
    """Raised in place of XML generation, once the build has read its pages."""


def _marker(builder_name: str) -> str:
    return f"/* queue builder: {builder_name} */"


@contextmanager
def _marked_builder(module: object, builder_name: str) -> Iterator[list[dict[str, object]]]:
    """Wrap a queue builder in `module`; yield the keyword arguments of each call."""
    real = cast(Callable[..., str], getattr(pipeline_state_sql, builder_name))
    calls: list[dict[str, object]] = []

    def builder(schema: str, **kwargs: object) -> str:
        calls.append(dict(kwargs))
        return f"{real(schema, **kwargs)}\n{_marker(builder_name)}"

    with patch.object(module, builder_name, new=builder):
        yield calls


def _queue_conn(builder_name: str, queue_rows: list[object] | None = None) -> RecordingConnection:
    """Answer the marked queue SQL with `queue_rows` once, then with nothing.

    Every other statement gets an empty result, so the stage stops after its
    first queue read.
    """
    remaining = list(queue_rows or [])

    def respond(sql: str, _params: object) -> FakeResult:
        if _marker(builder_name) in sql and remaining:
            rows = list(remaining)
            remaining.clear()
            return FakeResult(rows)
        return FakeResult()

    return RecordingConnection(respond)


def _queue_reads(conn: RecordingConnection, builder_name: str) -> list[tuple[str, object]]:
    return [(sql, params) for sql, params in conn.executed if _marker(builder_name) in sql]


def _review_model(**_kwargs: object) -> object:
    return object()


def _context() -> AssetExecutionContext:
    return cast(AssetExecutionContext, cast(object, SimpleNamespace(log=FakeLog(allow=("info", "warning")))))


def _db(conn: RecordingConnection) -> DBResource:
    return cast(DBResource, cast(object, FakeDB(conn)))


class StageQueueAlignmentTests(unittest.TestCase):
    def assert_queue_read(
        self, conn: RecordingConnection, builder_name: str, calls: list[dict[str, object]]
    ) -> list[tuple[str, object]]:
        reads = _queue_reads(conn, builder_name)
        self.assertTrue(calls, f"{builder_name} was not called")
        self.assertTrue(reads, f"the SQL of {builder_name} was not run")
        return reads

    def test_pre_processing_uses_canonical_queue(self) -> None:
        name = "canonical_pre_processing_queue_sql"
        for scope in (None, _SCOPE):
            with self.subTest(scoped=scope is not None):
                conn = _queue_conn(name)
                with _marked_builder(b_pre_processing_asset, name) as calls:
                    _ = b_pre_processing_asset._run_pre_processing_from_scratch(
                        _context(),
                        db=_db(conn),
                        pipeline_config=PipelineConfig(pre_processing_agreement_batch_size=1),
                        classifier_model=cast(ClassifierModel, cast(object, SimpleNamespace(model=lambda: object()))),
                        review_model=cast(
                            ReviewModel, cast(object, SimpleNamespace(model=_review_model))
                        ),
                        target_agreement_uuids=scope,
                        log_prefix="test",
                    )
                reads = self.assert_queue_read(conn, name, calls)
                self.assertEqual(calls[0], {"scoped": True} if scope else {})
                if scope:
                    self.assertEqual(cast(dict[str, object], reads[0][1])["batch_size"], len(_SCOPE))

    def test_tagging_uses_canonical_queue(self) -> None:
        name = "canonical_tagging_queue_sql"
        for scope in (None, _SCOPE):
            with self.subTest(scoped=scope is not None):
                conn = _queue_conn(name)
                with _marked_builder(c_tagging_asset, name) as calls:
                    _ = c_tagging_asset._run_tagging_for_agreements(
                        _context(),
                        db=_db(conn),
                        tagging_model=cast(TaggingModel, cast(object, SimpleNamespace(model=lambda: object()))),
                        pipeline_config=PipelineConfig(tagging_agreement_batch_size=1),
                        target_agreement_uuids=scope,
                        log_prefix="test",
                    )
                reads = self.assert_queue_read(conn, name, calls)
                self.assertEqual(calls[0], {"scoped": True} if scope else {})
                if scope:
                    self.assertEqual(cast(dict[str, object], reads[0][1])["batch_size"], len(_SCOPE))

        conn = _queue_conn(name)
        with _marked_builder(c_tagging_asset, name) as calls:
            _ = c_tagging_asset._select_tagging_scope(db=_db(conn), pipeline_config=PipelineConfig())
        _ = self.assert_queue_read(conn, name, calls)

    def test_xml_build_uses_canonical_queue_and_body_page_text(self) -> None:
        name = "canonical_fresh_xml_build_queue_sql"
        for scope in (None, _SCOPE):
            with self.subTest(scoped=scope is not None):
                conn = _queue_conn(name, [{"agreement_uuid": "agreement-1"}])
                with (
                    _marked_builder(f_xml_asset, name) as calls,
                    patch.object(f_xml_asset, "generate_xml", side_effect=_StopAfterPageRead),
                    self.assertRaises(_StopAfterPageRead),
                ):
                    _ = f_xml_asset._run_xml_build_for_agreements(
                        _context(),
                        db=_db(conn),
                        pipeline_config=PipelineConfig(xml_agreement_batch_size=1),
                        target_agreement_uuids=scope,
                        log_prefix="test",
                    )
                _ = self.assert_queue_read(conn, name, calls)
                self.assertEqual(calls[0], {"scoped": True} if scope else {})
                page_reads = [sql for sql in conn.executed_sql if _PAGE_TEXT_CASE in sql.lower() and _marker(name) not in sql]
                self.assertTrue(page_reads, "the page read does not pick tagged text for body pages")
                self.assertIn("else p.processed_page_content", page_reads[0].lower())

        conn = _queue_conn(name)
        with _marked_builder(f_xml_asset, name) as calls:
            _ = f_xml_asset._select_cleanup_c_scope(db=_db(conn), pipeline_config=PipelineConfig())
        _ = self.assert_queue_read(conn, name, calls)

    def test_xml_verify_queue_follows_the_batch_scope(self) -> None:
        cases = (
            (XML_VERIFY_BATCH_SCOPE_DEFAULT, "canonical_fresh_xml_verify_queue_sql"),
            (XML_VERIFY_BATCH_SCOPE_REPAIR, "canonical_post_repair_verify_queue_sql"),
        )
        for batch_scope, name in cases:
            with self.subTest(batch_scope=batch_scope):
                conn = _queue_conn(name, [{"agreement_uuid": "agreement-1"}])
                with _marked_builder(f_xml_asset, name) as calls:
                    queue = f_xml_asset._fetch_xml_verify_queue(
                        FakeDB(conn).get_engine(),
                        "pdx",
                        batch_scope=batch_scope,
                        target_agreement_uuids=_SCOPE,
                        limit=len(_SCOPE),
                    )
                _ = self.assert_queue_read(conn, name, calls)
                self.assertEqual(calls, [{"scoped": True}])
                self.assertEqual(queue, ["agreement-1"])

    def test_verify_reads_only_the_latest_xml(self) -> None:
        conn = RecordingConnection(lambda _sql, _params: FakeResult())
        selected, batch_applied = f_xml_asset._verify_xml_rows(
            _context(),
            FakeDB(conn).get_engine(),
            None,
            schema="pdx",
            agreement_uuids=_SCOPE,
            llm_verification_enabled=False,
            resume_openai_batches=False,
            batch_scope=XML_VERIFY_BATCH_SCOPE_REPAIR,
            batch_key_for=lambda _targets: None,
            request_filename="verify.jsonl",
            log_prefix="test",
        )
        self.assertEqual((selected, batch_applied), ([], False))
        xml_reads = [sql for sql in conn.executed_sql if "FROM pdx.xml" in sql and "SELECT agreement_uuid, version, xml" in sql]
        self.assertEqual(len(xml_reads), 1)
        self.assertIn("AND latest = 1", xml_reads[0])

    def test_managed_repair_verify_uses_the_repair_scope(self) -> None:
        conn = RecordingConnection(lambda _sql, _params: FakeResult())
        module = f_xml_repair_cycle_asset
        with (
            patch.object(module, "should_skip_managed_stage", return_value=(False, None)),
            patch.object(module, "load_active_scope_for_job", return_value=_SCOPE),
            patch.object(module, "assert_tables_exist", return_value=None),
            patch.object(module, "_fetch_xml_verify_queue", return_value=_SCOPE) as fetch_queue,
            patch.object(module, "_verify_xml_rows", return_value=([], False)) as verify_rows,
            patch.object(module, "_close_unpulled_verify_batches_of_stage", return_value=0),
            patch.object(module, "mark_logical_run_stage_completed", return_value=None),
        ):
            _ = module._run_managed_post_repair_verify(
                _context(),
                _db(conn),
                PipelineConfig(xml_enable_llm_verification=False),
                upstream_agreement_uuids=_SCOPE,
                job_name="regular_ingest",
                stage_name="regular_ingest_post_repair_verify_xml",
                request_filename="verify.jsonl",
            )
        self.assertEqual(fetch_queue.call_args.kwargs["batch_scope"], XML_VERIFY_BATCH_SCOPE_REPAIR)
        self.assertEqual(verify_rows.call_count, 1)
        self.assertEqual(verify_rows.call_args.kwargs["batch_scope"], XML_VERIFY_BATCH_SCOPE_REPAIR)

    def _run_xml_verify(self, conn: RecordingConnection, batch_scope: str) -> list[str]:
        return f_xml_asset._run_xml_verify(
            _context(),
            _db(conn),
            PipelineConfig(xml_agreement_batch_size=1, xml_enable_llm_verification=False),
            upstream_agreement_uuids=_SCOPE,
            batch_scope=batch_scope,
            log_prefix="test",
            request_filename="verify.jsonl",
            empty_scope_message="no scope",
            no_eligible_message="nothing eligible",
        )

    def test_fresh_verify_accepts_at_most_one_upstream_batch(self) -> None:
        with (
            patch.object(f_xml_asset, "assert_tables_exist", return_value=None),
            self.assertRaisesRegex(ValueError, "at most one upstream XML batch"),
        ):
            _ = self._run_xml_verify(RecordingConnection(), XML_VERIFY_BATCH_SCOPE_DEFAULT)

        # The repair cycle verifies its whole upstream set instead.
        with (
            patch.object(f_xml_asset, "assert_tables_exist", return_value=None),
            patch.object(f_xml_asset, "_fetch_xml_verify_queue", return_value=[]) as fetch_queue,
        ):
            _ = self._run_xml_verify(RecordingConnection(), XML_VERIFY_BATCH_SCOPE_REPAIR)
        self.assertEqual(fetch_queue.call_args.kwargs["limit"], len(_SCOPE))

    def test_unmanaged_verify_keys_batches_by_agreement_and_version(self) -> None:
        with (
            patch.object(f_xml_asset, "assert_tables_exist", return_value=None),
            patch.object(f_xml_asset, "_fetch_xml_verify_queue", return_value=_SCOPE[:1]),
            patch.object(f_xml_asset, "_verify_xml_rows", return_value=([], False)) as verify_rows,
        ):
            _ = f_xml_asset._run_xml_verify(
                _context(),
                _db(RecordingConnection()),
                PipelineConfig(xml_enable_llm_verification=False),
                upstream_agreement_uuids=_SCOPE[:1],
                batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                log_prefix="test",
                request_filename="verify.jsonl",
                empty_scope_message="no scope",
                no_eligible_message="nothing eligible",
            )
        self.assertIs(verify_rows.call_args.kwargs["batch_key_for"], agreement_version_batch_key)

    def test_unmanaged_repair_verify_uses_the_repair_scope(self) -> None:
        asset = f_xml_repair_cycle_asset.post_repair_verify_xml_asset
        decorated_fn = getattr(asset.op.compute_fn, "decorated_fn")
        with patch.object(f_xml_repair_cycle_asset, "_run_xml_verify", return_value=[]) as run_verify:
            _ = decorated_fn(_context(), _db(RecordingConnection()), PipelineConfig(), _SCOPE)
        self.assertEqual(run_verify.call_count, 1)
        self.assertEqual(run_verify.call_args.kwargs["batch_scope"], XML_VERIFY_BATCH_SCOPE_REPAIR)

    def test_sections_use_canonical_queue(self) -> None:
        name = "canonical_fresh_sections_queue_sql"
        for scope in (None, _SCOPE):
            with self.subTest(scoped=scope is not None):
                conn = _queue_conn(name)
                with _marked_builder(g_sections_asset, name) as calls:
                    _ = g_sections_asset._run_sections_for_agreements(
                        _context(),
                        _db(conn),
                        PipelineConfig(xml_agreement_batch_size=1),
                        target_agreement_uuids=scope,
                        log_prefix="test",
                    )
                reads = self.assert_queue_read(conn, name, calls)
                self.assertEqual(calls[0], {"scoped": scope is not None})
                if scope:
                    self.assertEqual(cast(dict[str, object], reads[0][1])["lim"], len(_SCOPE))

        conn = _queue_conn(name)
        with _marked_builder(g_sections_asset, name) as calls:
            _ = g_sections_asset._select_sections_cleanup_scope(db=_db(conn), pipeline_config=PipelineConfig())
        _ = self.assert_queue_read(conn, name, calls)

    def test_ai_repair_candidates_use_canonical_queue(self) -> None:
        name = "canonical_ai_repair_enqueue_queue_sql"
        fetchers = (d_ai_repair_candidates.fetch_candidates, d_ai_repair_candidates.fetch_source_verdict_candidates)
        for fetch in fetchers:
            for scope in (None, _SCOPE):
                with self.subTest(fetch=fetch.__name__, scoped=scope is not None):
                    conn = _queue_conn(name)
                    with _marked_builder(d_ai_repair_candidates, name) as calls:
                        rows = fetch(conn, "pdx", 10, target_agreement_uuids=scope)  # pyright: ignore[reportArgumentType]
                    _ = self.assert_queue_read(conn, name, calls)
                    self.assertEqual(calls, [{"scoped": scope is not None}])
                    self.assertEqual(rows, [])

    def test_post_repair_build_uses_canonical_queue_and_body_page_text(self) -> None:
        name = "canonical_post_repair_build_queue_sql"
        conn = _queue_conn(name, [{"agreement_uuid": "agreement-1"}])
        with (
            _marked_builder(f_xml_repair_cycle_asset, name) as calls,
            patch.object(f_xml_repair_cycle_asset, "should_skip_managed_stage", return_value=(False, None)),
            patch.object(f_xml_repair_cycle_asset, "load_active_scope_for_job", return_value=_SCOPE),
            patch.object(f_xml_repair_cycle_asset, "assert_tables_exist", return_value=None),
            patch.object(f_xml_repair_cycle_asset, "generate_xml", side_effect=_StopAfterPageRead),
            self.assertRaises(_StopAfterPageRead),
        ):
            _ = f_xml_repair_cycle_asset._run_post_repair_build(
                _context(),
                _db(conn),
                PipelineConfig(xml_agreement_batch_size=1),
                upstream_agreement_uuids=_SCOPE,
                job_name=None,
                stage_name=None,
                empty_scope_message="no scope",
            )
        reads = self.assert_queue_read(conn, name, calls)
        self.assertEqual(calls, [{"scoped": True}])
        params = cast(dict[str, object], reads[0][1])
        # The run-scoped repair set is read whole, whatever the batch size.
        self.assertEqual(params["limit"], len(_SCOPE))
        self.assertEqual(params["target_uuids"], _SCOPE)
        page_reads = [sql for sql in conn.executed_sql if _PAGE_TEXT_CASE in sql.lower() and _marker(name) not in sql]
        self.assertTrue(page_reads, "the page read does not pick tagged text for body pages")
        self.assertIn("else p.processed_page_content", page_reads[0].lower())


if __name__ == "__main__":
    _ = unittest.main()
