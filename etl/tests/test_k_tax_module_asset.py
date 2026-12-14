"""Scoped regular_ingest tax-module resume guards."""
# pyright: reportAny=false, reportPrivateUsage=false

import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, patch

from dagster import AssetExecutionContext

from etl.defs.k_tax_module_asset import (
    TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH,
    _chunk_agreement_uuids,
    _run_tax_module_for_agreements,
    _tax_candidate_sql,
    regular_ingest_tax_module_asset,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.batch_keys import agreement_batch_key


class _FakeResult:
    def __init__(self, *, rows: list[dict[str, object]] | None = None) -> None:
        self._rows = rows or []

    def mappings(self) -> "_FakeResult":
        return self

    def fetchall(self) -> list[dict[str, object]]:
        return self._rows

    def first(self) -> dict[str, object] | None:
        return self._rows[0] if self._rows else None

    def scalars(self) -> "_FakeScalars":
        return _FakeScalars([next(iter(row.values()), None) for row in self._rows])


class _FakeScalars:
    def __init__(self, values: list[object]) -> None:
        self._values = values

    def all(self) -> list[object]:
        return self._values


class _FakeConn:
    def execute(self, statement: object, _params: object | None = None) -> _FakeResult:
        sql = str(statement)
        if "SELECT DISTINCT s.agreement_uuid" in sql:
            return _FakeResult(rows=[{"agreement_uuid": "agreement-1"}])
        if "FROM pdx.sections s" in sql and "section_uuid" in sql:
            return _FakeResult(
                rows=[
                    {
                        "agreement_uuid": "agreement-1",
                        "section_uuid": "section-1",
                        "article_title": "ARTICLE I",
                        "article_title_normed": "tax matters",
                        "section_title": "Section 1.1 Taxes",
                        "section_title_normed": "taxes",
                        "xml_content": "<section>Tax text</section>",
                        "xml_version": 2,
                        "section_standard_id": None,
                        "section_standard_id_gold_label": None,
                    }
                ]
            )
        return _FakeResult(rows=[])


class _FakeBeginContext:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    def __enter__(self) -> _FakeConn:
        return self._conn

    def __exit__(self, *_exc: object) -> None:
        return None


class _FakeEngine:
    def __init__(self) -> None:
        self._conn = _FakeConn()

    def begin(self) -> _FakeBeginContext:
        return _FakeBeginContext(self._conn)


class _FakeLog:
    def info(self, *_args: object, **_kwargs: object) -> None:
        return None

    def warning(self, *_args: object, **_kwargs: object) -> None:
        return None


class _FakeBatchFiles:
    def create(self, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(id="file-1")


class _FakeBatchAPI:
    def create(self, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            id="batch-1",
            status="in_progress",
            input_file_id="file-1",
            output_file_id=None,
            error_file_id=None,
        )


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


class TaxModuleAssetTests(unittest.TestCase):
    def test_chunk_agreement_uuids_splits_large_scope_into_openai_safe_groups(self) -> None:
        agreement_uuids = [f"agreement-{idx:03d}" for idx in range(548)]

        chunks = _chunk_agreement_uuids(
            agreement_uuids,
            chunk_size=TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH,
        )

        self.assertEqual([len(chunk) for chunk in chunks], [250, 250, 48])
        self.assertEqual(chunks[0][0], "agreement-000")
        self.assertEqual(chunks[-1][-1], "agreement-547")

    def test_tax_candidate_sql_includes_tax_code_signals(self) -> None:
        candidate_sql, params = _tax_candidate_sql(
            section_ids=set(),
            standard_id_column_sql="COALESCE(s.section_standard_id_gold_label, s.section_standard_id, '')",
        )

        self.assertIn("s.xml_content", candidate_sql)
        self.assertIn("s.section_title", candidate_sql)
        self.assertIn("%338%", params.values())
        self.assertIn("%firpta%", params.values())
        self.assertIn("%purchase price allocation%", params.values())
        self.assertIn("%golden parachute%", params.values())
        self.assertNotIn("%credit%", params.values())
        self.assertNotIn("%ric%", params.values())
        self.assertNotIn("%vat%", params.values())

    def test_regular_ingest_tax_module_uses_scope_batch_key_for_resume_and_create(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    enable_tax_taxonomy=True,
                    resume_openai_batches=True,
                    queue_run_mode="SINGLE_BATCH",
                    runs_single_batch=lambda: True,
                ),
            ),
        )
        expected_batch_key = agreement_batch_key(["agreement-1", "agreement-2"])

        with (
            patch("etl.defs.k_tax_module_asset.assert_tables_exist", return_value=None),
            patch("etl.defs.k_tax_module_asset.should_skip_managed_stage", return_value=(False, None)),
            patch(
                "etl.defs.k_tax_module_asset.load_active_scope_for_job",
                side_effect=_fallback_scope,
            ),
            patch("etl.defs.k_tax_module_asset.load_active_logical_run", return_value=None),
            patch("etl.defs.k_tax_module_asset.mark_logical_run_stage_completed", return_value=None),
            patch("etl.defs.k_tax_module_asset._fetch_unapplied_tax_module_batch", return_value=None) as fetch_batch,
            patch("etl.defs.k_tax_module_asset._fetch_tax_section_standard_ids", return_value={"tax"}),
            patch(
                "etl.defs.k_tax_module_asset.extract_tax_clauses",
                return_value=[
                    {
                        "clause_uuid": "clause-1",
                        "agreement_uuid": "agreement-1",
                        "section_uuid": "section-1",
                        "module": "tax",
                        "clause_text": "Tax clause",
                        "anchor_label": "tax",
                        "context_type": "body",
                        "xml_version": 2,
                    }
                ],
            ),
            patch("etl.defs.k_tax_module_asset.replace_module_clauses", return_value=None),
            patch("etl.defs.k_tax_module_asset._fetch_taxonomy_json", return_value=[]),
            patch("etl.defs.k_tax_module_asset._create_llm_lines", return_value=[{"custom_id": "line-1"}]) as create_lines,
            patch(
                "etl.defs.k_tax_module_asset._oai_client",
                return_value=SimpleNamespace(files=_FakeBatchFiles(), batches=_FakeBatchAPI()),
            ),
            patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch", return_value=None),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_tax_module_asset.op.compute_fn), "decorated_fn")
            _ = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1", "agreement-2"],
            )

        self.assertEqual(fetch_batch.call_args.kwargs["batch_key"], expected_batch_key)
        self.assertEqual(create_lines.call_args.kwargs["batch_key"], expected_batch_key)

    def test_regular_ingest_tax_module_noops_for_explicit_empty_scope(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    resume_openai_batches=True,
                    queue_run_mode="SINGLE_BATCH",
                    runs_single_batch=lambda: True,
                ),
            ),
        )

        with (
            patch("etl.defs.k_tax_module_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.k_tax_module_asset.load_active_scope_for_job", return_value=[]),
            patch("etl.defs.k_tax_module_asset.load_active_logical_run", return_value=None),
            patch("etl.defs.k_tax_module_asset.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.k_tax_module_asset._fetch_unapplied_tax_module_batch",
                side_effect=AssertionError("empty scoped run should not inspect tax-module batches"),
            ),
            patch(
                "etl.defs.k_tax_module_asset._create_llm_lines",
                side_effect=AssertionError("empty scoped run should not create tax-module requests"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_tax_module_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                [],
            )

        self.assertEqual(result, [])

    def test_regular_ingest_tax_module_skips_when_tax_taxonomy_disabled(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    enable_tax_taxonomy=False,
                    resume_openai_batches=True,
                    queue_run_mode="SINGLE_BATCH",
                    runs_single_batch=lambda: True,
                ),
            ),
        )

        with (
            patch("etl.defs.k_tax_module_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.k_tax_module_asset.load_active_scope_for_job", return_value=["agreement-1"]),
            patch("etl.defs.k_tax_module_asset.mark_logical_run_stage_completed", return_value=None) as mark_completed,
            patch(
                "etl.defs.k_tax_module_asset._fetch_unapplied_tax_module_batch",
                side_effect=AssertionError("disabled tax taxonomy should not inspect tax-module batches"),
            ),
            patch(
                "etl.defs.k_tax_module_asset._create_llm_lines",
                side_effect=AssertionError("disabled tax taxonomy should not create tax-module requests"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_tax_module_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, ["agreement-1"])
        mark_completed.assert_called_once_with(
            context=ANY,
            db=db,
            job_name="regular_ingest",
            stage_name="regular_ingest_tax_module",
        )

    def test_run_tax_module_splits_large_scope_into_multiple_openai_batches(self) -> None:
        context = SimpleNamespace(log=_FakeLog())
        db = _FakeDB()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    resume_openai_batches=True,
                    queue_run_mode="SINGLE_BATCH",
                    runs_single_batch=lambda: True,
                ),
            ),
        )
        scoped_uuids = [f"agreement-{idx:03d}" for idx in range(548)]
        fetch_sections_chunk_sizes: list[int] = []
        batch_create_calls: list[dict[str, object]] = []

        def _fake_fetch_sections(
            _conn: object,
            *,
            schema: str,
            agreement_uuids: list[str],
        ) -> list[dict[str, object]]:
            self.assertEqual(schema, "pdx")
            fetch_sections_chunk_sizes.append(len(agreement_uuids))
            return [
                {
                    "agreement_uuid": agreement_uuid,
                    "section_uuid": f"section-{agreement_uuid}",
                    "article_title": "ARTICLE I",
                    "article_title_normed": "tax matters",
                    "section_title": "Section 1.1 Taxes",
                    "section_title_normed": "taxes",
                    "xml_content": "<section>Tax text</section>",
                    "xml_version": 2,
                    "section_standard_id": None,
                    "section_standard_id_gold_label": None,
                }
                for agreement_uuid in agreement_uuids
            ]

        def _fake_extract_tax_clauses(section_row: dict[str, object]) -> list[dict[str, object]]:
            agreement_uuid = str(section_row["agreement_uuid"])
            section_uuid = str(section_row["section_uuid"])
            return [
                {
                    "clause_uuid": f"clause-{agreement_uuid}",
                    "agreement_uuid": agreement_uuid,
                    "section_uuid": section_uuid,
                    "module": "tax",
                    "clause_text": "Tax clause",
                    "anchor_label": "tax",
                    "context_type": "body",
                    "xml_version": 2,
                }
            ]

        class _RecordingBatchFiles:
            def __init__(self) -> None:
                self.create_calls = 0

            def create(self, **_kwargs: object) -> SimpleNamespace:
                self.create_calls += 1
                return SimpleNamespace(id=f"file-{self.create_calls}")

        class _RecordingBatchAPI:
            def create(self, **kwargs: object) -> SimpleNamespace:
                batch_create_calls.append(kwargs)
                batch_idx = len(batch_create_calls)
                return SimpleNamespace(
                    id=f"batch-{batch_idx}",
                    status="in_progress",
                    input_file_id=f"file-{batch_idx}",
                    output_file_id=None,
                    error_file_id=None,
                )

        client = SimpleNamespace(files=_RecordingBatchFiles(), batches=_RecordingBatchAPI())

        def _fake_create_llm_lines(
            *,
            clause_rows: list[dict[str, object]],
            section_rows_by_uuid: dict[str, dict[str, object]],
            taxonomy_json: list[dict[str, object]],
            model_name: str,
            clauses_per_request: int,
            batch_key: str,
        ) -> list[dict[str, object]]:
            _ = section_rows_by_uuid
            _ = taxonomy_json
            _ = model_name
            _ = clauses_per_request
            return [{"custom_id": f"{batch_key}:{row['clause_uuid']}"} for row in clause_rows]

        with (
            patch("etl.defs.k_tax_module_asset.assert_tables_exist", return_value=None),
            patch("etl.defs.k_tax_module_asset._fetch_unapplied_tax_module_batch", return_value=None),
            patch("etl.defs.k_tax_module_asset._fetch_tax_section_standard_ids", return_value={"tax"}),
            patch(
                "etl.defs.k_tax_module_asset._select_agreement_batch",
                side_effect=[scoped_uuids, []],
            ),
            patch(
                "etl.defs.k_tax_module_asset._fetch_sections_for_agreements",
                side_effect=_fake_fetch_sections,
            ),
            patch("etl.defs.k_tax_module_asset.is_tax_related_section", return_value=True),
            patch(
                "etl.defs.k_tax_module_asset.extract_tax_clauses",
                side_effect=_fake_extract_tax_clauses,
            ),
            patch("etl.defs.k_tax_module_asset.replace_module_clauses", return_value=None),
            patch("etl.defs.k_tax_module_asset._fetch_taxonomy_json", return_value=[]),
            patch(
                "etl.defs.k_tax_module_asset._create_llm_lines",
                side_effect=_fake_create_llm_lines,
            ),
            patch("etl.defs.k_tax_module_asset._oai_client", return_value=client),
            patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch", return_value=None),
        ):
            result = _run_tax_module_for_agreements(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                target_agreement_uuids=scoped_uuids,
                log_prefix="tax_module_from_fresh_xml_asset",
            )

        self.assertEqual(fetch_sections_chunk_sizes, [250, 250, 48])
        self.assertEqual(len(batch_create_calls), 3)
        self.assertEqual(result, scoped_uuids)


class _TransactionalConn:
    def __init__(self) -> None:
        self.pending: list[tuple[str, ...]] = []


class _TransactionalBegin:
    def __init__(self, committed: list[tuple[str, ...]]) -> None:
        self._committed = committed
        self._conn = _TransactionalConn()

    def __enter__(self) -> _TransactionalConn:
        return self._conn

    def __exit__(self, exc_type: object, *_exc: object) -> None:
        if exc_type is None:
            self._committed.extend(self._conn.pending)


class _TransactionalEngine:
    """Keeps a write only when the engine.begin() block that made it exits without an error."""

    def __init__(self) -> None:
        self.committed: list[tuple[str, ...]] = []

    def begin(self) -> _TransactionalBegin:
        return _TransactionalBegin(self.committed)


class _TransactionalDB:
    def __init__(self) -> None:
        self.database = "pdx"
        self.engine = _TransactionalEngine()

    def get_engine(self) -> _TransactionalEngine:
        return self.engine


_CHUNKED_SCOPE = ["agreement-1", "agreement-2"]
_CHUNKED_BATCH_KEY = "logical-run-1:regular_ingest_tax_module:scope"


class _ChunkedOpenAI:
    def __init__(self, *, fail_on_batch_create: int | None = None, batch_prefix: str = "batch") -> None:
        self.created_batches: list[str] = []
        self._fail_on_batch_create = fail_on_batch_create
        self._batch_prefix = batch_prefix
        self.files = SimpleNamespace(create=self._create_file)
        self.batches = SimpleNamespace(create=self._create_batch)

    def _create_file(self, **_kwargs: object) -> object:
        return SimpleNamespace(id=f"file-{len(self.created_batches) + 1}")

    def _create_batch(self, **_kwargs: object) -> object:
        if len(self.created_batches) + 1 == self._fail_on_batch_create:
            raise RuntimeError("batch create failed")
        batch_id = f"{self._batch_prefix}-{len(self.created_batches) + 1}"
        self.created_batches.append(batch_id)
        return SimpleNamespace(id=batch_id, status="validating", input_file_id="file", output_file_id=None, error_file_id=None)


def _run_chunked_tax_module(db: _TransactionalDB, client: _ChunkedOpenAI, resumed: list[str]) -> list[str]:
    committed = db.engine.committed

    def _clause_agreements() -> set[str]:
        return {row[2] for row in committed if row[0] == "tax_clauses"}

    def _fake_select(_conn: object, *, last_uuid: str, scoped_uuids: list[str] | None, **_kwargs: object) -> list[str]:
        # The real query returns scoped agreements that have no tax clause rows yet.
        return [uuid for uuid in scoped_uuids or [] if uuid > last_uuid and uuid not in _clause_agreements()]

    def _fake_fetch_sections(_conn: object, *, schema: str, agreement_uuids: list[str]) -> list[dict[str, object]]:
        _ = schema
        return [
            {
                "agreement_uuid": agreement_uuid,
                "section_uuid": f"section-{agreement_uuid}",
                "article_title": "ARTICLE I",
                "article_title_normed": "tax matters",
                "section_title": "Section 1.1 Taxes",
                "section_title_normed": "taxes",
                "xml_content": "<section>Tax text</section>",
                "xml_version": 2,
                "section_standard_id": None,
                "section_standard_id_gold_label": None,
            }
            for agreement_uuid in agreement_uuids
        ]

    def _fake_extract(section_row: dict[str, object]) -> list[dict[str, object]]:
        agreement_uuid = str(section_row["agreement_uuid"])
        return [
            {
                "clause_uuid": f"clause-{agreement_uuid}",
                "agreement_uuid": agreement_uuid,
                "section_uuid": str(section_row["section_uuid"]),
                "module": "tax",
                "clause_text": "Tax clause",
                "anchor_label": "tax",
                "context_type": "body",
                "xml_version": 2,
            }
        ]

    def _fake_replace_clauses(
        rows: list[dict[str, object]],
        *,
        agreement_uuids: list[str],
        module: str,
        schema: str,
        conn: _TransactionalConn,
    ) -> None:
        _ = (agreement_uuids, module, schema)
        conn.pending.extend(("tax_clauses", str(row["clause_uuid"]), str(row["agreement_uuid"])) for row in rows)

    def _fake_upsert_batch(
        conn: _TransactionalConn,
        _schema: str,
        *,
        batch: SimpleNamespace,
        completion_window: str,
        request_total: int,
        model_name: str,
        batch_key: str,
    ) -> None:
        _ = (completion_window, model_name)
        conn.pending.append(("tax_module_llm_batches", str(batch.id), batch_key, str(request_total)))

    def _fake_fetch_unapplied(_conn: object, _schema: str, *, batch_key: str | None = None) -> dict[str, object] | None:
        applied = {row[1] for row in committed if row[0] == "applied"}
        for row in committed:
            if row[0] == "tax_module_llm_batches" and row[2] == batch_key and row[1] not in applied:
                return {"batch_id": row[1], "batch_key": row[2]}
        return None

    def _fake_resume_and_apply(_context: object, *, batch_row: dict[str, object], **_kwargs: object) -> None:
        resumed.append(str(batch_row["batch_id"]))
        committed.append(("applied", str(batch_row["batch_id"])))

    pipeline_config = cast(
        PipelineConfig,
        cast(
            object,
            SimpleNamespace(
                tax_module_agreement_batch_size=10,
                tax_module_llm_clauses_per_request=5,
                tax_module_llm_model="gpt-5.4-mini",
                resume_openai_batches=True,
                runs_single_batch=lambda: True,
            ),
        ),
    )
    with (
        patch("etl.defs.k_tax_module_asset.TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH", 1),
        patch("etl.defs.k_tax_module_asset.assert_tables_exist", return_value=None),
        patch("etl.defs.k_tax_module_asset._fetch_unapplied_tax_module_batch", side_effect=_fake_fetch_unapplied),
        patch("etl.defs.k_tax_module_asset._fetch_tax_section_standard_ids", return_value={"tax"}),
        patch("etl.defs.k_tax_module_asset._select_agreement_batch", side_effect=_fake_select),
        patch("etl.defs.k_tax_module_asset._fetch_sections_for_agreements", side_effect=_fake_fetch_sections),
        patch("etl.defs.k_tax_module_asset.is_tax_related_section", return_value=True),
        patch("etl.defs.k_tax_module_asset.extract_tax_clauses", side_effect=_fake_extract),
        patch("etl.defs.k_tax_module_asset.replace_module_clauses", side_effect=_fake_replace_clauses),
        patch("etl.defs.k_tax_module_asset._fetch_taxonomy_json", return_value=[]),
        patch("etl.defs.k_tax_module_asset._oai_client", return_value=client),
        patch("etl.defs.k_tax_module_asset._upsert_tax_module_batch_row", side_effect=_fake_upsert_batch),
        patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch", side_effect=_fake_resume_and_apply),
    ):
        return _run_tax_module_for_agreements(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_FakeLog()))),
            cast(DBResource, cast(object, db)),
            pipeline_config,
            target_agreement_uuids=_CHUNKED_SCOPE,
            batch_key_override=_CHUNKED_BATCH_KEY,
            log_prefix="regular_ingest_tax_module_asset",
        )


class TaxModuleBatchCommitTests(unittest.TestCase):
    def test_success_writes_the_same_rows_as_one_transaction(self) -> None:
        db = _TransactionalDB()
        resumed: list[str] = []

        result = _run_chunked_tax_module(db, _ChunkedOpenAI(), resumed)

        self.assertEqual(result, _CHUNKED_SCOPE)
        self.assertEqual(resumed, ["batch-1", "batch-2"])
        self.assertEqual(
            sorted(db.engine.committed),
            sorted(
                [
                    ("tax_clauses", "clause-agreement-1", "agreement-1"),
                    ("tax_module_llm_batches", "batch-1", _CHUNKED_BATCH_KEY, "1"),
                    ("tax_clauses", "clause-agreement-2", "agreement-2"),
                    ("tax_module_llm_batches", "batch-2", _CHUNKED_BATCH_KEY, "1"),
                    ("applied", "batch-1"),
                    ("applied", "batch-2"),
                ]
            ),
        )

    def test_failed_second_batch_create_keeps_the_first_chunk_and_its_batch_row(self) -> None:
        db = _TransactionalDB()

        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _run_chunked_tax_module(db, _ChunkedOpenAI(fail_on_batch_create=2), [])

        self.assertEqual(
            db.engine.committed,
            [
                ("tax_clauses", "clause-agreement-1", "agreement-1"),
                ("tax_module_llm_batches", "batch-1", _CHUNKED_BATCH_KEY, "1"),
            ],
        )

    def test_rerun_after_failed_batch_create_resumes_first_batch_and_enqueues_only_the_rest(self) -> None:
        db = _TransactionalDB()
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _run_chunked_tax_module(db, _ChunkedOpenAI(fail_on_batch_create=2), [])

        rerun_client = _ChunkedOpenAI(batch_prefix="rerun-batch")
        resumed: list[str] = []
        result = _run_chunked_tax_module(db, rerun_client, resumed)

        # The rerun applies the stranded first batch, then submits one batch for agreement-2 only.
        self.assertEqual(rerun_client.created_batches, ["rerun-batch-1"])
        self.assertEqual(resumed, ["batch-1", "rerun-batch-1"])
        self.assertEqual(result, ["agreement-2"])
        self.assertEqual(
            sorted(row[2] for row in db.engine.committed if row[0] == "tax_clauses"),
            _CHUNKED_SCOPE,
        )

if __name__ == "__main__":
    _ = unittest.main()
