# pyright: reportAny=false, reportPrivateUsage=false
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, patch

from dagster import AssetExecutionContext

from etl.defs.d_ai_repair_asset import (
    AI_REPAIR_FIRST_PASS_MODEL,
    AI_REPAIR_RETRY_MODEL,
    _ai_repair_batch_key,
    _enqueue_ai_repair_for_agreements,
    ai_repair_enqueue_asset,
    regular_ingest_ai_repair_poll_asset,
    regular_ingest_ai_repair_enqueue_asset,
)
from etl.defs.resources import (
    AIRepairAttemptPriority,
    DBResource,
    PipelineConfig,
)
from fakes import FakeOpenAIShell


class _FakeBeginContext:
    def __enter__(self) -> "_FakeConn":
        return _FakeConn()

    def __exit__(self, *_exc: object) -> None:
        return None


class _FakeEngine:
    def begin(self) -> _FakeBeginContext:
        return _FakeBeginContext()


class _FakeConn:
    pass


class _FakeLog:
    def info(self, *_args: object, **_kwargs: object) -> None:
        return None

    def warning(self, *_args: object, **_kwargs: object) -> None:
        return None

    def error(self, *_args: object, **_kwargs: object) -> None:
        return None


class _FakeDB:
    def __init__(self) -> None:
        self.database = "pdx"
        self._engine = _FakeEngine()

    def get_engine(self) -> _FakeEngine:
        return self._engine


def _fallback_scope(
    _context: object,
    *,
    db: object,
    job_name: str,
    fallback_agreement_uuids: list[str],
) -> list[str]:
    _ = db
    _ = job_name
    return list(fallback_agreement_uuids)


class AIRepairEnqueueAssetTests(unittest.TestCase):
    def test_enqueue_attaches_toc_only_for_pure_section_non_sequential_candidates(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=25,
                    resume_openai_batches=False,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )

        build_calls: list[dict[str, object]] = []

        class _FakeFiles:
            def create(self, *, purpose: str, file: object) -> object:
                _ = purpose
                _ = file
                return SimpleNamespace(id="file-1")

        class _FakeBatches:
            def create(self, *, input_file_id: str, endpoint: str, completion_window: str) -> object:
                _ = input_file_id
                _ = endpoint
                _ = completion_window
                return SimpleNamespace(id="batch-1", status="queued")

        fake_client = FakeOpenAIShell(files=_FakeFiles(), batches=_FakeBatches())

        def _fake_build_jsonl_lines_for_page(**kwargs: object) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
            build_calls.append(dict(kwargs))
            page_uuid = cast(str, kwargs["page_uuid"])
            xml_version = cast(int, kwargs["xml_version"])
            return (
                [{"custom_id": f"{page_uuid}::full::{xml_version}", "body": {"input": []}}],
                [{"request_id": f"{page_uuid}::full::{xml_version}", "page_uuid": page_uuid, "mode": "full", "excerpt_start": 0, "excerpt_end": 1}],
            )

        candidates = [
            {
                "page_uuid": "page-gap",
                "agreement_uuid": "agreement-1",
                "text": "5.22 Customers and Suppliers.",
                "ai_repair_attempted": 0,
                "has_completed_requests": 0,
                "xml_version": 4,
                "page_order": 1,
            },
            {
                "page_uuid": "page-mixed",
                "agreement_uuid": "agreement-1",
                "text": "5.23 Accounts Receivable and Payable; Loans.",
                "ai_repair_attempted": 0,
                "has_completed_requests": 0,
                "xml_version": 4,
                "page_order": 2,
            },
        ]

        with (
            patch("etl.defs.d_ai_repair_asset.assert_tables_exist"),
            patch("etl.defs.d_ai_repair_asset._fetch_candidates", return_value=candidates),
            patch("etl.defs.d_ai_repair_asset._fetch_source_verdict_candidates", return_value=[]),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_candidate_page_reason_codes",
                return_value={
                    "page-gap": {"section_non_sequential"},
                    "page-mixed": {"section_non_sequential", "section_article_mismatch"},
                },
            ),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_latest_xml_text_by_agreement",
                return_value={"agreement-1": "<document />"},
            ),
            patch(
                "etl.defs.d_ai_repair_asset._build_toc_context_for_page",
                return_value="Article 5 TOC section numbering: 5.20, 5.21, 5.22, 5.23",
            ) as build_toc_context,
            patch("etl.defs.d_ai_repair_asset.build_jsonl_lines_for_page", side_effect=_fake_build_jsonl_lines_for_page),
            patch("etl.defs.d_ai_repair_asset._oai_client", return_value=fake_client),
            patch("etl.defs.d_ai_repair_asset._insert_batch_row"),
            patch("etl.defs.d_ai_repair_asset._insert_requests"),
            patch("etl.defs.d_ai_repair_asset._mark_xml_ai_repair_attempted", return_value=1),
        ):
            result = _enqueue_ai_repair_for_agreements(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                target_agreement_uuids=None,
                log_prefix="ai_repair_enqueue_asset",
            )

        self.assertEqual(result, ["agreement-1"])
        self.assertEqual(len(build_calls), 2)
        self.assertEqual(build_calls[0]["toc_context"], "Article 5 TOC section numbering: 5.20, 5.21, 5.22, 5.23")
        self.assertIsNone(build_calls[1]["toc_context"])
        self.assertEqual(build_toc_context.call_count, 1)

    def test_enqueue_omits_toc_when_numbering_candidate_has_no_parseable_toc(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=25,
                    resume_openai_batches=False,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )

        build_calls: list[dict[str, object]] = []

        class _FakeFiles:
            def create(self, *, purpose: str, file: object) -> object:
                _ = purpose
                _ = file
                return SimpleNamespace(id="file-1")

        class _FakeBatches:
            def create(self, *, input_file_id: str, endpoint: str, completion_window: str) -> object:
                _ = input_file_id
                _ = endpoint
                _ = completion_window
                return SimpleNamespace(id="batch-1", status="queued")

        fake_client = FakeOpenAIShell(files=_FakeFiles(), batches=_FakeBatches())

        def _fake_build_jsonl_lines_for_page(**kwargs: object) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
            build_calls.append(dict(kwargs))
            page_uuid = cast(str, kwargs["page_uuid"])
            xml_version = cast(int, kwargs["xml_version"])
            return (
                [{"custom_id": f"{page_uuid}::full::{xml_version}", "body": {"input": []}}],
                [{"request_id": f"{page_uuid}::full::{xml_version}", "page_uuid": page_uuid, "mode": "full", "excerpt_start": 0, "excerpt_end": 1}],
            )

        candidates = [
            {
                "page_uuid": "page-gap",
                "agreement_uuid": "agreement-1",
                "text": "5.22 Customers and Suppliers.",
                "ai_repair_attempted": 0,
                "has_completed_requests": 0,
                "xml_version": 4,
                "page_order": 1,
            },
        ]

        with (
            patch("etl.defs.d_ai_repair_asset.assert_tables_exist"),
            patch("etl.defs.d_ai_repair_asset._fetch_candidates", return_value=candidates),
            patch("etl.defs.d_ai_repair_asset._fetch_source_verdict_candidates", return_value=[]),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_candidate_page_reason_codes",
                return_value={"page-gap": {"section_non_sequential"}},
            ),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_latest_xml_text_by_agreement",
                return_value={"agreement-1": "<document />"},
            ),
            patch("etl.defs.d_ai_repair_asset._build_toc_context_for_page", return_value=None),
            patch("etl.defs.d_ai_repair_asset.build_jsonl_lines_for_page", side_effect=_fake_build_jsonl_lines_for_page),
            patch("etl.defs.d_ai_repair_asset._oai_client", return_value=fake_client),
            patch("etl.defs.d_ai_repair_asset._insert_batch_row"),
            patch("etl.defs.d_ai_repair_asset._insert_requests"),
            patch("etl.defs.d_ai_repair_asset._mark_xml_ai_repair_attempted", return_value=1),
        ):
            _ = _enqueue_ai_repair_for_agreements(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                target_agreement_uuids=None,
                log_prefix="ai_repair_enqueue_asset",
            )

        self.assertEqual(len(build_calls), 1)
        self.assertIsNone(build_calls[0]["toc_context"])

    def test_resume_prefers_oldest_stranded_batch_before_new_candidates(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=25,
                    resume_openai_batches=True,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )

        with (
            patch("etl.utils.logical_job_runs.should_skip_managed_stage", return_value=(False, None)),
            patch(
                "etl.defs.d_ai_repair_asset._oai_client",
                side_effect=AssertionError("resume path should not create an OpenAI client"),
            ),
            patch("etl.defs.d_ai_repair_asset.assert_tables_exist"),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_open_ai_repair_batch",
                return_value={"batch_id": "batch-old"},
            ) as fetch_open_batch,
            patch(
                "etl.defs.d_ai_repair_asset._fetch_batch_agreement_uuids",
                return_value=["agreement-old"],
            ) as fetch_batch_agreements,
            patch("etl.defs.d_ai_repair_asset._fetch_candidates") as fetch_candidates,
        ):
            enqueue_fn = getattr(ai_repair_enqueue_asset.op.compute_fn, "decorated_fn")
            result = enqueue_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
            )

        self.assertEqual(result, ["agreement-old"])
        fetch_open_batch.assert_called_once()
        fetch_batch_agreements.assert_called_once()
        fetch_candidates.assert_not_called()

    def test_regular_ingest_resume_only_checks_scope_specific_batch_keys(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=25,
                    resume_openai_batches=True,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )

        with (
            patch("etl.utils.logical_job_runs.should_skip_managed_stage", return_value=(False, None)),
            patch(
                "etl.defs.d_ai_repair_asset._oai_client",
                side_effect=AssertionError("resume path should not create an OpenAI client"),
            ),
            patch("etl.defs.d_ai_repair_asset.assert_tables_exist"),
            patch(
                "etl.defs.d_ai_repair_asset.load_active_scope_for_job",
                side_effect=_fallback_scope,
            ),
            patch("etl.defs.d_ai_repair_asset.load_active_logical_run", return_value=None),
            patch("etl.utils.logical_job_runs.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_open_ai_repair_batch_for_scope",
                return_value={"batch_id": "batch-scope"},
            ) as fetch_scoped_batch,
            patch(
                "etl.defs.d_ai_repair_asset._fetch_open_ai_repair_batch",
                side_effect=AssertionError("regular_ingest should not inspect unrelated global batches"),
            ),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_batch_agreement_uuids",
                return_value=["agreement-1"],
            ) as fetch_batch_agreements,
            patch("etl.defs.d_ai_repair_asset._fetch_candidates") as fetch_candidates,
        ):
            enqueue_fn = getattr(regular_ingest_ai_repair_enqueue_asset.op.compute_fn, "decorated_fn")
            result = enqueue_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, ["agreement-1"])
        fetch_scoped_batch.assert_called_once_with(
            ANY,
            "pdx",
            scoped_agreement_uuids=["agreement-1"],
        )
        fetch_batch_agreements.assert_called_once()
        fetch_candidates.assert_not_called()

    def test_regular_ingest_enqueue_noops_for_explicit_empty_scope(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=25,
                    resume_openai_batches=True,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )

        with (
            patch("etl.utils.logical_job_runs.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.d_ai_repair_asset.load_active_scope_for_job", return_value=[]),
            patch("etl.defs.d_ai_repair_asset.load_active_logical_run", return_value=None),
            patch("etl.utils.logical_job_runs.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_open_ai_repair_batch_for_scope",
                side_effect=AssertionError("empty scoped run should not inspect repair batches"),
            ),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_candidates",
                side_effect=AssertionError("empty scoped run should not select repair candidates"),
            ),
        ):
            enqueue_fn = getattr(regular_ingest_ai_repair_enqueue_asset.op.compute_fn, "decorated_fn")
            result = enqueue_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                [],
            )

        self.assertEqual(result, [])

    def test_regular_ingest_enqueue_uses_full_explicit_scope_limit(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=10,
                    resume_openai_batches=False,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )
        scoped_uuids = [f"agreement-{idx:02d}" for idx in range(12)]

        with (
            patch("etl.defs.d_ai_repair_asset.assert_tables_exist"),
            patch(
                "etl.defs.d_ai_repair_asset._fetch_candidates",
                return_value=[],
            ) as fetch_candidates,
            patch("etl.defs.d_ai_repair_asset._fetch_source_verdict_candidates", return_value=[]),
        ):
            result = _enqueue_ai_repair_for_agreements(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                target_agreement_uuids=scoped_uuids,
                log_prefix="regular_ingest_ai_repair_enqueue_asset",
            )

        self.assertEqual(result, [])
        fetch_candidates.assert_called_once_with(
            ANY,
            "pdx",
            agreement_limit=12,
            target_agreement_uuids=scoped_uuids,
            page_budget=None,
            attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
        )

    def test_regular_ingest_enqueue_skips_when_stage_already_completed(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=25,
                    resume_openai_batches=True,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )

        with (
            patch(
                "etl.utils.logical_job_runs.should_skip_managed_stage",
                return_value=(True, "regular_ingest_ai_repair_poll"),
            ),
            patch(
                "etl.defs.d_ai_repair_asset._enqueue_ai_repair_for_agreements",
                side_effect=AssertionError("regular_ingest enqueue should skip when already completed"),
            ),
        ):
            enqueue_fn = getattr(regular_ingest_ai_repair_enqueue_asset.op.compute_fn, "decorated_fn")
            result = enqueue_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, [])

    def test_regular_ingest_poll_skips_when_stage_already_completed(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(PipelineConfig, cast(object, SimpleNamespace()))

        with (
            patch(
                "etl.utils.logical_job_runs.should_skip_managed_stage",
                return_value=(True, "regular_ingest_reconcile_tags"),
            ),
            patch(
                "etl.defs.d_ai_repair_asset._poll_ai_repair_batches",
                side_effect=AssertionError("regular_ingest poll should skip when already completed"),
            ),
        ):
            poll_fn = getattr(regular_ingest_ai_repair_poll_asset.op.compute_fn, "decorated_fn")
            result = poll_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, [])


class _TransactionalConn:
    def __init__(self) -> None:
        self.pending: list[tuple[str, ...]] = []


class _TransactionalBegin:
    def __init__(self, engine: "_TransactionalEngine") -> None:
        self._engine = engine
        self._conn = _TransactionalConn()

    def __enter__(self) -> _TransactionalConn:
        self._engine.open_transactions += 1
        return self._conn

    def __exit__(self, exc_type: object, *_exc: object) -> None:
        self._engine.open_transactions -= 1
        if exc_type is None:
            self._engine.committed.extend(self._conn.pending)


class _TransactionalEngine:
    """Keeps a write only when the engine.begin() block that made it exits without an error."""

    def __init__(self) -> None:
        self.committed: list[tuple[str, ...]] = []
        self.open_transactions = 0

    def begin(self) -> _TransactionalBegin:
        return _TransactionalBegin(self)


class _TransactionalDB:
    def __init__(self) -> None:
        self.database = "pdx"
        self.engine = _TransactionalEngine()

    def get_engine(self) -> _TransactionalEngine:
        return self.engine


_SCOPE = ["agreement-1", "agreement-2"]
_SCOPE_TAG = "regular_ingest:regular_ingest_ai_repair_enqueue:logical-run-1"
# agreement-1 goes to the first-pass model, agreement-2 to the retry model. Models are
# submitted in sorted order, so the retry-model batch is created first.
_CANDIDATES: list[dict[str, object]] = [
    {
        "page_uuid": "page-1",
        "agreement_uuid": "agreement-1",
        "text": "Section 1.1 Definitions.",
        "ai_repair_attempted": 0,
        "has_completed_requests": 0,
        "xml_version": 3,
        "page_order": 1,
    },
    {
        "page_uuid": "page-2",
        "agreement_uuid": "agreement-2",
        "text": "Section 2.1 Representations.",
        "ai_repair_attempted": 1,
        "has_completed_requests": 1,
        "xml_version": 5,
        "page_order": 1,
    },
]


class _FakeOpenAI:
    def __init__(self, *, fail_on_batch_create: int | None = None) -> None:
        self.created_batches: list[str] = []
        self._fail_on_batch_create = fail_on_batch_create
        self.files = SimpleNamespace(create=self._create_file)
        self.batches = SimpleNamespace(create=self._create_batch)

    def with_options(self, **options: object) -> "_FakeOpenAI":
        _ = options
        return self

    def _create_file(self, *, purpose: str, file: object) -> object:
        _ = purpose
        return SimpleNamespace(id=f"file-{getattr(file, 'name')}")

    def _create_batch(self, *, input_file_id: str, endpoint: str, completion_window: str) -> object:
        _ = endpoint
        _ = completion_window
        if len(self.created_batches) + 1 == self._fail_on_batch_create:
            raise RuntimeError("batch create failed")
        self.created_batches.append(input_file_id)
        return SimpleNamespace(id=f"batch-{len(self.created_batches)}-{input_file_id}", status="validating")


def _run_scoped_enqueue(db: _TransactionalDB, client: _FakeOpenAI) -> list[str]:
    committed = db.engine.committed

    def _committed_request_ids() -> set[str]:
        return {row[1] for row in committed if row[0] == "ai_repair_requests"}

    def _fake_fetch_candidates(_conn: object, _schema: str, **kwargs: object) -> list[dict[str, object]]:
        # The real query skips pages that already have a queued, running or completed request.
        assert kwargs.get("exclude_in_flight", True)
        in_flight = _committed_request_ids()
        return [
            row
            for row in _CANDIDATES
            if f"{row['page_uuid']}::full::{row['xml_version']}" not in in_flight
        ]

    def _fake_fetch_open_batch(_conn: object, _schema: str, *, batch_key: str | None = None) -> dict[str, object] | None:
        for row in committed:
            if row[0] == "ai_repair_batches" and row[2] == batch_key:
                return {"batch_id": row[1], "status": "validating", "batch_key": batch_key}
        return None

    def _fake_build_lines(**kwargs: object) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        request_id = f"{kwargs['page_uuid']}::full::{kwargs['xml_version']}"
        return (
            [{"custom_id": request_id, "body": {"model": kwargs["model"]}}],
            [{"request_id": request_id, "page_uuid": kwargs["page_uuid"], "mode": "full", "excerpt_start": 0, "excerpt_end": 1}],
        )

    def _fake_insert_batch_row(
        conn: _TransactionalConn,
        _schema: str,
        batch: SimpleNamespace,
        completion_window: str,
        request_total: int,
        batch_key: str,
    ) -> None:
        conn.pending.append(("ai_repair_batches", str(batch.id), batch_key, completion_window, str(request_total)))

    def _fake_insert_requests(
        conn: _TransactionalConn,
        _schema: str,
        batch_id: str,
        lines_meta: list[dict[str, object]],
    ) -> None:
        for meta in lines_meta:
            conn.pending.append(("ai_repair_requests", str(meta["request_id"]), batch_id, "queued"))

    def _fake_mark_attempted(conn: _TransactionalConn, _schema: str, agreement_uuids: set[str]) -> int:
        already = {row[1] for row in [*committed, *conn.pending] if row[0] == "xml.ai_repair_attempted"}
        new = sorted(set(agreement_uuids) - already)
        conn.pending.extend(("xml.ai_repair_attempted", agreement_uuid) for agreement_uuid in new)
        return len(new)

    pipeline_config = cast(
        PipelineConfig,
        cast(
            object,
            SimpleNamespace(
                xml_agreement_batch_size=25,
                resume_openai_batches=True,
                ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                ai_repair_page_budget=0,
            ),
        ),
    )
    with (
        patch("etl.defs.d_ai_repair_asset.assert_tables_exist"),
        patch("etl.defs.d_ai_repair_asset._fetch_candidates", side_effect=_fake_fetch_candidates),
        patch("etl.defs.d_ai_repair_asset._fetch_source_verdict_candidates", return_value=[]),
        patch("etl.defs.d_ai_repair_asset._fetch_open_ai_repair_batch", side_effect=_fake_fetch_open_batch),
        patch("etl.defs.d_ai_repair_asset._fetch_candidate_page_reason_codes", return_value={}),
        patch("etl.defs.d_ai_repair_asset._fetch_latest_xml_text_by_agreement", return_value={}),
        patch("etl.defs.d_ai_repair_asset.build_jsonl_lines_for_page", side_effect=_fake_build_lines),
        patch("etl.defs.d_ai_repair_asset._oai_client", return_value=client),
        patch("etl.defs.d_ai_repair_asset._insert_batch_row", side_effect=_fake_insert_batch_row),
        patch("etl.defs.d_ai_repair_asset._insert_requests", side_effect=_fake_insert_requests),
        patch("etl.defs.d_ai_repair_asset._mark_xml_ai_repair_attempted", side_effect=_fake_mark_attempted),
    ):
        return _enqueue_ai_repair_for_agreements(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_FakeLog()))),
            cast(DBResource, cast(object, db)),
            pipeline_config,
            target_agreement_uuids=_SCOPE,
            batch_scope_tag=_SCOPE_TAG,
            log_prefix="regular_ingest_ai_repair_enqueue_asset",
        )


def _batch_key(model: str) -> str:
    return _ai_repair_batch_key(agreement_uuids=_SCOPE, model=model, scope_tag=_SCOPE_TAG)


class AIRepairEnqueueCommitTests(unittest.TestCase):
    retry_batch_id: str = "batch-1-file-ai_repair_requests_full_" + AI_REPAIR_RETRY_MODEL + ".jsonl"
    first_pass_batch_id: str = "batch-2-file-ai_repair_requests_full_" + AI_REPAIR_FIRST_PASS_MODEL + ".jsonl"

    def test_success_writes_the_same_rows_as_one_transaction(self) -> None:
        db = _TransactionalDB()
        client = _FakeOpenAI()

        result = _run_scoped_enqueue(db, client)

        self.assertEqual(result, ["agreement-1", "agreement-2"])
        self.assertEqual(
            sorted(db.engine.committed),
            sorted(
                [
                    ("ai_repair_batches", self.retry_batch_id, _batch_key(AI_REPAIR_RETRY_MODEL), "24h", "1"),
                    ("ai_repair_requests", "page-2::full::5", self.retry_batch_id, "queued"),
                    ("ai_repair_batches", self.first_pass_batch_id, _batch_key(AI_REPAIR_FIRST_PASS_MODEL), "24h", "1"),
                    ("ai_repair_requests", "page-1::full::3", self.first_pass_batch_id, "queued"),
                    ("xml.ai_repair_attempted", "agreement-1"),
                    ("xml.ai_repair_attempted", "agreement-2"),
                ]
            ),
        )

    def test_uploads_run_with_no_open_transaction(self) -> None:
        db = _TransactionalDB()
        client = _FakeOpenAI()
        open_at_upload: list[int] = []
        create_file = client.files.create

        def _record_open_transactions(*, purpose: str, file: object) -> object:
            open_at_upload.append(db.engine.open_transactions)
            return create_file(purpose=purpose, file=file)

        client.files = SimpleNamespace(create=_record_open_transactions)

        _ = _run_scoped_enqueue(db, client)

        self.assertEqual(open_at_upload, [0, 0])

    def test_failed_second_batch_create_keeps_the_first_batch_and_its_requests(self) -> None:
        db = _TransactionalDB()
        client = _FakeOpenAI(fail_on_batch_create=2)

        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _run_scoped_enqueue(db, client)

        self.assertEqual(
            db.engine.committed,
            [
                ("ai_repair_batches", self.retry_batch_id, _batch_key(AI_REPAIR_RETRY_MODEL), "24h", "1"),
                ("ai_repair_requests", "page-2::full::5", self.retry_batch_id, "queued"),
                ("xml.ai_repair_attempted", "agreement-2"),
            ],
        )

    def test_rerun_after_failed_batch_create_does_not_resubmit_committed_batch(self) -> None:
        db = _TransactionalDB()
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _run_scoped_enqueue(db, _FakeOpenAI(fail_on_batch_create=2))

        rerun_client = _FakeOpenAI()
        result = _run_scoped_enqueue(db, rerun_client)

        self.assertEqual(rerun_client.created_batches, ["file-ai_repair_requests_full_" + AI_REPAIR_FIRST_PASS_MODEL + ".jsonl"])
        self.assertEqual(result, ["agreement-1"])
        request_rows = [row for row in db.engine.committed if row[0] == "ai_repair_requests"]
        self.assertEqual(
            sorted(row[1] for row in request_rows),
            ["page-1::full::3", "page-2::full::5"],
        )
        self.assertEqual(
            sorted(row[1] for row in db.engine.committed if row[0] == "xml.ai_repair_attempted"),
            ["agreement-1", "agreement-2"],
        )
    def test_missing_agreement_mapping_raises_before_any_upload(self) -> None:
        class _RequestIdThatChanges:
            # Real metas are mapped when they are built, so a missing mapping cannot happen
            # with real inputs. This id gives a new text after its first use to force one.
            def __init__(self) -> None:
                self.uses = 0

            def __str__(self) -> str:
                self.uses += 1
                return "page-1::full::3" if self.uses == 1 else "page-1::full::unmapped"

        def _fake_build_lines(**kwargs: object) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
            page_uuid = str(kwargs["page_uuid"])
            plain_id = f"{page_uuid}::full::{kwargs['xml_version']}"
            request_id: object = _RequestIdThatChanges() if page_uuid == "page-1" else plain_id
            return (
                [{"custom_id": plain_id, "body": {"model": kwargs["model"]}}],
                [{"request_id": request_id, "page_uuid": page_uuid, "mode": "full", "excerpt_start": 0, "excerpt_end": 1}],
            )

        client = _FakeOpenAI()
        uploads: list[str] = []

        def _record_upload(*, purpose: str, file: object) -> object:
            _ = purpose
            uploads.append(str(getattr(file, "name")))
            return SimpleNamespace(id=f"file-{len(uploads)}")

        client.files = SimpleNamespace(create=_record_upload)
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    xml_agreement_batch_size=25,
                    resume_openai_batches=False,
                    ai_repair_attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
                    ai_repair_page_budget=0,
                ),
            ),
        )
        db = _TransactionalDB()
        with (
            patch("etl.defs.d_ai_repair_asset.assert_tables_exist"),
            patch("etl.defs.d_ai_repair_asset._fetch_candidates", return_value=_CANDIDATES),
            patch("etl.defs.d_ai_repair_asset._fetch_source_verdict_candidates", return_value=[]),
            patch("etl.defs.d_ai_repair_asset._fetch_candidate_page_reason_codes", return_value={}),
            patch("etl.defs.d_ai_repair_asset._fetch_latest_xml_text_by_agreement", return_value={}),
            patch("etl.defs.d_ai_repair_asset.build_jsonl_lines_for_page", side_effect=_fake_build_lines),
            patch("etl.defs.d_ai_repair_asset._oai_client", return_value=client),
            patch("etl.defs.d_ai_repair_asset._insert_batch_row"),
            patch("etl.defs.d_ai_repair_asset._insert_requests"),
            patch("etl.defs.d_ai_repair_asset._mark_xml_ai_repair_attempted", return_value=0),
            self.assertRaisesRegex(ValueError, "Missing agreement mapping"),
        ):
            _ = _enqueue_ai_repair_for_agreements(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_FakeLog()))),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                target_agreement_uuids=_SCOPE,
                batch_scope_tag=_SCOPE_TAG,
                log_prefix="regular_ingest_ai_repair_enqueue_asset",
            )

        self.assertEqual(uploads, [])
        self.assertEqual(client.created_batches, [])
        self.assertEqual(db.engine.committed, [])

if __name__ == "__main__":
    _ = unittest.main()
