"""Scoped regular_ingest tax-module resume guards."""
# pyright: reportAny=false, reportPrivateUsage=false

import json
import re
import unittest
from pathlib import Path
from contextlib import ExitStack
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, MagicMock, patch

from dagster import AssetExecutionContext
from openai import OpenAI
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import StaticPool

from etl.defs.k_tax_module_asset import (
    TAX_MODULE_LLM_REQUESTS_MIGRATION,
    TAX_MODULE_LLM_REQUESTS_TABLE,
    TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH,
    _chunk_agreement_uuids,
    _count_agreements_with_other_model_labels,
    _create_llm_lines,
    _delete_tax_clauses_of_agreements,
    _fetch_agreement_uuids_for_tax_clauses,
    _fetch_taxonomy_json,
    _fetch_tax_clause_uuids_by_agreement,
    _fetch_tax_module_requests,
    _insert_tax_module_requests,
    _next_tax_request_attempts,
    _read_tax_module_batch_requests,
    _resume_and_apply_tax_module_batch,
    _run_tax_module_for_agreements,
    _select_agreement_batch,
    _set_pending_tax_module_requests_status,
    _split_tax_retries,
    _tax_candidate_sql,
    ingestion_cleanup_a_tax_module_asset,
    ingestion_cleanup_b_tax_module_asset,
    ingestion_cleanup_c_tax_module_asset,
    ingestion_cleanup_d_tax_module_asset,
    regular_ingest_tax_module_asset,
    tax_module_asset,
    tax_module_from_fresh_xml_asset,
    tax_module_from_repair_xml_asset,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.tax_module import TaxClauseRecord, TaxSectionRow
from etl.utils.batch_keys import agreement_batch_key
from fakes import FakeDB, FakeLog, FakeOpenAIClient, FakeOpenAIShell, FakeResult, RecordingConnection, result_spec


def _section_scan_response(sql: str, _params: object) -> FakeResult:
    if "SELECT DISTINCT s.agreement_uuid" in sql:
        return FakeResult([{"agreement_uuid": "agreement-1"}])
    if "FROM pdx.sections s" in sql and "section_uuid" in sql:
        return FakeResult(
            [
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
    return FakeResult()


def _fake_db() -> FakeDB[RecordingConnection]:
    return FakeDB(
        RecordingConnection(
            _section_scan_response,
            result_spec=result_spec("mappings", "fetchall", "first", "scalars", scalars=result_spec("all")),
        )
    )


def _fake_log() -> FakeLog:
    return FakeLog(allow=("info", "warning"))


def _batch_client() -> FakeOpenAIClient:
    return FakeOpenAIClient(offer=("files.create", "batches.create"))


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
        context = SimpleNamespace(log=_fake_log())
        db = _fake_db()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    tax_module_relabel_on_model_change=False,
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
            patch("etl.defs.k_tax_module_asset._oai_client", return_value=_batch_client()),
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
        context = SimpleNamespace(log=_fake_log())
        db = _fake_db()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    tax_module_relabel_on_model_change=False,
                    enable_tax_taxonomy=True,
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
        context = SimpleNamespace(log=_fake_log())
        db = _fake_db()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    tax_module_relabel_on_model_change=False,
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
        context = SimpleNamespace(log=_fake_log())
        db = _fake_db()
        pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    tax_module_relabel_on_model_change=False,
                    resume_openai_batches=True,
                    queue_run_mode="SINGLE_BATCH",
                    runs_single_batch=lambda: True,
                ),
            ),
        )
        scoped_uuids = [f"agreement-{idx:03d}" for idx in range(548)]
        fetch_sections_chunk_sizes: list[int] = []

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

        client = _batch_client()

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
        self.assertEqual(len(client.batches.created), 3)
        self.assertEqual(len(client.files.created), 3)
        self.assertEqual(client.with_options_calls, [{"max_retries": 0}] * 3)
        self.assertEqual(result, scoped_uuids)


class XmlPipelineTaxModuleGateTests(unittest.TestCase):
    """08-01 and 08-02 run in xml_fresh_pipeline and xml_repair_cycle_pipeline."""

    ASSETS = (
        (tax_module_from_fresh_xml_asset, "tax_module_from_fresh_xml_asset"),
        (tax_module_from_repair_xml_asset, "tax_module_from_repair_xml_asset"),
    )

    @staticmethod
    def _config(*, enabled: bool) -> PipelineConfig:
        return cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=10,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    tax_module_relabel_on_model_change=False,
                    enable_tax_taxonomy=enabled,
                    resume_openai_batches=True,
                    queue_run_mode="SINGLE_BATCH",
                    runs_single_batch=lambda: True,
                ),
            ),
        )

    def test_skips_without_client_or_db_when_disabled(self) -> None:
        for asset_def, log_prefix in self.ASSETS:
            with self.subTest(asset=log_prefix):
                log = FakeLog()
                context = SimpleNamespace(log=log)
                db = MagicMock()
                db.get_engine.side_effect = AssertionError("disabled tax taxonomy must not touch the database")
                with (
                    patch(
                        "etl.defs.k_tax_module_asset._oai_client",
                        side_effect=AssertionError("disabled tax taxonomy must not create an OpenAI client"),
                    ) as oai_client,
                    patch(
                        "etl.defs.k_tax_module_asset._run_tax_module_for_agreements",
                        side_effect=AssertionError("disabled tax taxonomy must not run the tax module"),
                    ) as run_tax_module,
                ):
                    decorated_fn = getattr(cast(object, asset_def.op.compute_fn), "decorated_fn")
                    result = decorated_fn(
                        cast(AssetExecutionContext, cast(object, context)),
                        cast(DBResource, cast(object, db)),
                        self._config(enabled=False),
                        ["agreement-1", "agreement-2"],
                    )

                self.assertEqual(result, [])
                oai_client.assert_not_called()
                run_tax_module.assert_not_called()
                self.assertEqual(db.mock_calls, [])
                self.assertEqual(
                    log.infos, [f"{log_prefix}: skipping tax taxonomy because enable_tax_taxonomy=false."]
                )

    def test_runs_tax_module_unchanged_when_enabled(self) -> None:
        for asset_def, log_prefix in self.ASSETS:
            with self.subTest(asset=log_prefix):
                context = SimpleNamespace(log=_fake_log())
                db = _fake_db()
                pipeline_config = self._config(enabled=True)
                with patch(
                    "etl.defs.k_tax_module_asset._run_tax_module_for_agreements",
                    return_value=["agreement-1"],
                ) as run_tax_module:
                    decorated_fn = getattr(cast(object, asset_def.op.compute_fn), "decorated_fn")
                    result = decorated_fn(
                        cast(AssetExecutionContext, cast(object, context)),
                        cast(DBResource, cast(object, db)),
                        pipeline_config,
                        ["agreement-1", "agreement-2"],
                    )

                self.assertEqual(result, ["agreement-1"])
                run_tax_module.assert_called_once_with(
                    context,
                    db,
                    pipeline_config,
                    target_agreement_uuids=["agreement-1", "agreement-2"],
                    log_prefix=log_prefix,
                )


_TAX_SECTION_SUFFIX = "tax"
# "technology" contains "nol", so the SQL substring filter selects this section, but
# is_tax_related_section rejects it and it never gets a clause row.
_SQL_ONLY_SECTION_SUFFIX = "ip"


def _section_row(agreement_uuid: str, suffix: str) -> dict[str, object]:
    is_tax = suffix == _TAX_SECTION_SUFFIX
    return {
        "agreement_uuid": agreement_uuid,
        "section_uuid": f"{agreement_uuid}-{suffix}",
        "article_title": "ARTICLE VI" if is_tax else "ARTICLE III",
        "article_title_normed": "tax matters" if is_tax else "representations",
        "section_title": "Section 6.1 Taxes" if is_tax else "Section 3.9 Intellectual Property",
        "section_title_normed": "taxes" if is_tax else "intellectual property",
        "xml_content": "<text>Seller shall pay all Taxes.</text>" if is_tax else "<text>The Company owns its technology.</text>",
        "xml_version": 2,
        "section_standard_id": None,
        "section_standard_id_gold_label": None,
    }


def _clause_for_section(section_row: dict[str, object]) -> list[dict[str, object]]:
    section_uuid = str(section_row["section_uuid"])
    return [
        {
            "clause_uuid": f"clause-{section_uuid}",
            "agreement_uuid": section_row["agreement_uuid"],
            "section_uuid": section_uuid,
            "xml_version": 2,
            "module": "tax",
            "clause_order": 0,
            "anchor_label": None,
            "start_char": 0,
            "end_char": 10,
            "clause_text": "Seller shall pay all Taxes.",
            "source_method": "section",
            "context_type": "operative",
        }
    ]


def _store_result(rows: list[dict[str, object]]) -> FakeResult:
    return FakeResult(rows, spec=result_spec("mappings", "fetchall", "first"))


class _StoreConn(RecordingConnection):
    """Answers the module's own read queries from the store's committed state."""

    def __init__(self, store: "_TaxStore") -> None:
        super().__init__()
        self._store = store
        self.pending: list[tuple[object, ...]] = []
        # Writes to tax_module_llm_requests. Kept apart from `pending` so the clause and batch
        # assertions stay as they are; both commit together.
        self.pending_requests: list[tuple[object, ...]] = []

    def respond(self, sql: str, params: object) -> FakeResult | None:
        sql = " ".join(sql.split())
        args = cast(dict[str, object], params or {})
        clauses = self._store.clause_uuids_by_agreement()
        if sql.startswith("SELECT agreement_uuid, clause_uuid") and "module = 'tax'" in sql:
            agreement_uuids = cast(tuple[str, ...], args["agreement_uuids"])
            return _store_result(
                [
                    {"agreement_uuid": agreement_uuid, "clause_uuid": clause_uuid}
                    for agreement_uuid in agreement_uuids
                    for clause_uuid in sorted(clauses.get(agreement_uuid, set()))
                ]
            )
        if sql.startswith("SELECT DISTINCT c.agreement_uuid, a.model_name") and "a.model_name IS NOT NULL" in sql:
            agreement_uuids = cast(tuple[str, ...], args["agreement_uuids"])
            labels = self._store.labels_by_clause()
            return _store_result(
                [
                    {"agreement_uuid": agreement_uuid, "model_name": model_name}
                    for agreement_uuid in agreement_uuids
                    for model_name in sorted(
                        {model for clause_uuid in clauses.get(agreement_uuid, set()) for _, model in labels.get(clause_uuid, set())}
                    )
                ]
            )
        if sql.startswith("SELECT DISTINCT agreement_uuid") and "WHERE clause_uuid IN" in sql:
            wanted = set(cast(tuple[str, ...], args["clause_uuids"]))
            return _store_result(
                [
                    {"agreement_uuid": agreement_uuid}
                    for agreement_uuid, clause_uuids in sorted(clauses.items())
                    if clause_uuids & wanted
                ]
            )
        if "WHERE applied = 0 ORDER BY created_at ASC" in sql and "LIMIT" not in sql:
            return _store_result(self._store.unapplied_batches())
        if sql.startswith("SELECT applied FROM pdx.tax_module_llm_batches") and sql.endswith("FOR UPDATE"):
            self._store.lock_queries += 1
            batch_id = str(args["batch_id"])
            if batch_id in self._store.applied_batch_ids():
                return _store_result([{"applied": 1}])
            known = any(op[0] == "batch" and op[1] == batch_id for op in self._store.committed)
            return _store_result([{"applied": 0}] if known else [])
        if sql.startswith("SELECT COUNT(DISTINCT c.agreement_uuid) AS agreement_count"):
            labels = self._store.labels_by_clause()
            scope = cast(tuple[str, ...] | None, args.get("agreement_uuids"))
            count = sum(
                1
                for agreement_uuid, clause_uuids in clauses.items()
                if (scope is None or agreement_uuid in scope)
                and any(
                    model != args["label_model_name"]
                    for clause_uuid in clause_uuids
                    for _, model in labels.get(clause_uuid, set())
                )
            )
            return _store_result([{"agreement_count": count}])
        return None


class _StoreBegin:
    def __init__(self, store: "_TaxStore") -> None:
        self._store = store
        self._conn = _StoreConn(store)

    def __enter__(self) -> _StoreConn:
        return self._conn

    def __exit__(self, exc_type: object, *_exc: object) -> None:
        if exc_type is None:
            self._store.committed.extend(self._conn.pending)
            self._store.transactions.append(list(self._conn.pending))
            self._store.request_ops.extend(self._conn.pending_requests)
            self._store.request_transactions.append(list(self._conn.pending_requests))


def _agreement_of_clause(clause_uuid: str) -> str:
    return clause_uuid.removeprefix("clause-").rsplit("-", 1)[0]


class _TaxStore:
    """A database that keeps a write only when the engine.begin() block that made it exits
    without an error. Reads see committed writes only."""

    def __init__(self, sections_by_agreement: dict[str, list[str]]) -> None:
        self.database = "pdx"
        self.sections = {
            agreement_uuid: [_section_row(agreement_uuid, suffix) for suffix in suffixes]
            for agreement_uuid, suffixes in sections_by_agreement.items()
        }
        self.committed: list[tuple[object, ...]] = []
        self.transactions: list[list[tuple[object, ...]]] = []
        self.request_ops: list[tuple[object, ...]] = []
        # Request-table writes of each transaction, in the same order as `transactions`.
        self.request_transactions: list[list[tuple[object, ...]]] = []
        self.lock_queries = 0

    def get_engine(self) -> "_TaxStore":
        return self

    def begin(self) -> _StoreBegin:
        return _StoreBegin(self)

    def _replay(self) -> tuple[dict[str, set[str]], dict[str, set[tuple[str, str]]]]:
        clauses: dict[str, set[str]] = {}
        labels: dict[str, set[tuple[str, str]]] = {}
        for op in self.committed:
            if op[0] == "clauses":
                for agreement_uuid in cast(tuple[str, ...], op[1]):
                    for clause_uuid in clauses.pop(agreement_uuid, set()):
                        _ = labels.pop(clause_uuid, None)
                    clauses[agreement_uuid] = set()
                for clause_uuid in cast(tuple[str, ...], op[2]):
                    clauses[_agreement_of_clause(clause_uuid)].add(clause_uuid)
            elif op[0] == "assign":
                for clause_uuid, standard_id, model_name in cast(tuple[tuple[str, str, str], ...], op[1]):
                    labels.setdefault(clause_uuid, set()).add((standard_id, model_name))
            elif op[0] == "delete_agreements":
                for agreement_uuid in cast(tuple[str, ...], op[1]):
                    for clause_uuid in clauses.pop(agreement_uuid, set()):
                        _ = labels.pop(clause_uuid, None)
        return clauses, labels

    def requests(self) -> list[dict[str, object]]:
        """Rows of tax_module_llm_requests, oldest first."""
        rows: list[dict[str, object]] = []
        for op in self.request_ops:
            if op[0] == "insert":
                for agreement_uuid, attempt in cast(tuple[tuple[str, int], ...], op[2]):
                    rows.append(
                        {
                            "id": len(rows) + 1,
                            "batch_id": op[1],
                            "agreement_uuid": agreement_uuid,
                            "attempt": attempt,
                            "status": "pending",
                        }
                    )
            else:
                _, batch_id, status, agreement_uuids = op
                for row in rows:
                    if (
                        row["batch_id"] == batch_id
                        and row["status"] == "pending"
                        and (agreement_uuids is None or row["agreement_uuid"] in cast(tuple[str, ...], agreement_uuids))
                    ):
                        row["status"] = status
        return rows

    def applied_batch_ids(self) -> set[str]:
        return {str(op[1]) for op in self.committed if op[0] == "applied"}

    def clause_uuids_by_agreement(self) -> dict[str, set[str]]:
        return {agreement_uuid: clause_uuids for agreement_uuid, clause_uuids in self._replay()[0].items() if clause_uuids}

    def labels_by_clause(self) -> dict[str, set[tuple[str, str]]]:
        return self._replay()[1]

    def unapplied_batches(self) -> list[dict[str, object]]:
        batches: dict[str, dict[str, object]] = {}
        applied: set[str] = set()
        for committed_op in self.committed:
            op: list[object] = list(committed_op)
            if op[0] == "batch" and str(op[1]) not in applied:
                batches[str(op[1])] = {
                    "batch_id": op[1],
                    "batch_key": op[2],
                    "request_total": op[3],
                    # Rows from the stub apply mode carry no input file or model.
                    "input_file_id": op[4] if len(op) > 4 else None,
                    "completion_window": "24h",
                    "model_name": op[5] if len(op) > 5 else "gpt-5.4-mini",
                }
            elif op[0] == "applied":
                applied.add(str(op[1]))
                _ = batches.pop(str(op[1]), None)
        return list(batches.values())

    def select(
        self, *, last_uuid: str, limit: int, scoped_uuids: list[str] | None, label_model_name: str | None
    ) -> list[str]:
        # Same rule as _select_agreement_batch: a section that matches the SQL filter (every
        # fixture section does) and has no tax clause row, or, with label_model_name set, a
        # label from another model.
        clauses = self.clause_uuids_by_agreement()
        clause_uuids = set[str]().union(*clauses.values())
        labels = self.labels_by_clause()
        selected = [
            agreement_uuid
            for agreement_uuid, rows in sorted(self.sections.items())
            if agreement_uuid > last_uuid
            and (scoped_uuids is None or agreement_uuid in scoped_uuids)
            and (
                any(f"clause-{row['section_uuid']}" not in clause_uuids for row in rows)
                or any(
                    label_model_name is not None and model != label_model_name
                    for clause_uuid in clauses.get(agreement_uuid, set())
                    for _, model in labels.get(clause_uuid, set())
                )
            )
        ]
        return selected[:limit]


class _FileGone(Exception):
    """Stands in for openai.NotFoundError: the code reads only its status_code."""

    status_code: int = 404


class _RecordingOpenAI:
    """Fake OpenAI client. `outcomes` maps a batch number (1-based, in create order) to how the
    batch ends: "expired" or "failed", or ("completed", clauses whose request line is missing
    from the output, clauses whose output line does not parse[, clauses the model leaves out
    of its answer]). Unlisted batches complete with one category per clause. A file id in
    `gone_file_ids` answers 404, like an expired file."""

    def __init__(
        self,
        name: str,
        *,
        fail_on_batch_create: int | None = None,
        outcomes: dict[int, object] | None = None,
    ) -> None:
        self.name = name
        self.uploaded_clause_uuids: list[list[str]] = []
        self.uploads: list[tuple[str, str, bytes]] = []
        self.batch_creates: list[dict[str, str]] = []
        self.created_batch_ids: list[str] = []
        self.files_by_id: dict[str, str] = {}
        self.peers: list[_RecordingOpenAI] = []
        self.batch_input_file_ids: dict[str, str] = {}
        self.gone_file_ids: set[str] = set()
        self.read_errors: dict[str, Exception] = {}
        self.read_file_ids: list[str] = []
        self._fail_on_batch_create = fail_on_batch_create
        self._outcomes = outcomes or {}
        self.shell = FakeOpenAIShell(
            files=SimpleNamespace(create=self._create_file, content=self._content),
            batches=SimpleNamespace(create=self._create_batch),
        )

    def _create_file(self, *, purpose: str, file: object) -> object:
        raw = cast(bytes, getattr(file, "getvalue")())
        self.uploads.append((purpose, str(getattr(file, "name")), raw))
        payload = raw.decode("utf-8")
        self.uploaded_clause_uuids.append(sorted(re.findall(r"Clause UUID: ([^.]+)\.", payload)))
        file_id = f"{self.name}-file-{len(self.uploaded_clause_uuids)}"
        self.files_by_id[file_id] = payload
        return SimpleNamespace(id=file_id)

    def _content(self, file_id: str) -> object:
        # One OpenAI account: a run can read files that an earlier run's client uploaded.
        self.read_file_ids.append(file_id)
        if file_id in self.read_errors:
            raise self.read_errors[file_id]
        for client in (self, *self.peers):
            if file_id in client.gone_file_ids:
                raise _FileGone(file_id)
            if file_id in client.files_by_id:
                return SimpleNamespace(text=client.files_by_id[file_id])
        raise KeyError(file_id)

    def _create_batch(self, *, input_file_id: str, endpoint: str, completion_window: str) -> object:
        self.batch_creates.append(
            {"input_file_id": input_file_id, "endpoint": endpoint, "completion_window": completion_window}
        )
        if len(self.created_batch_ids) + 1 == self._fail_on_batch_create:
            raise RuntimeError("batch create failed")
        batch_id = f"{self.name}-batch-{len(self.created_batch_ids) + 1}"
        self.created_batch_ids.append(batch_id)
        self.batch_input_file_ids[batch_id] = input_file_id
        return SimpleNamespace(
            id=batch_id,
            status="validating",
            input_file_id=input_file_id,
            output_file_id=None,
            error_file_id=None,
        )

    def terminal(self, batch_id: str) -> SimpleNamespace:
        input_file_id = self.batch_input_file_ids[batch_id]
        outcome = self._outcomes.get(self.created_batch_ids.index(batch_id) + 1, ("completed", (), ()))
        if isinstance(outcome, str):
            return SimpleNamespace(
                id=batch_id, status=outcome, input_file_id=input_file_id, output_file_id=None, error_file_id=None
            )
        outcome_parts = cast(tuple[object, ...], outcome)
        status = str(outcome_parts[0])
        missing = cast(tuple[str, ...], outcome_parts[1])
        garbled = cast(tuple[str, ...], outcome_parts[2])
        left_out = cast(tuple[str, ...], outcome_parts[3]) if len(outcome_parts) > 3 else ()
        # Clauses whose request line goes to the error file with this HTTP status.
        line_errors = cast(dict[str, int], outcome_parts[4]) if len(outcome_parts) > 4 else {}
        out_lines: list[str] = []
        error_lines: list[str] = []
        for line in self.files_by_id[input_file_id].splitlines():
            request = cast(dict[str, object], json.loads(line))
            line_clause_uuids = re.findall(r"Clause UUID: ([^.]+)\.", line)
            if set(line_clause_uuids) & set(missing):
                continue
            error_status = next((line_errors[c] for c in line_clause_uuids if c in line_errors), None)
            if error_status is not None:
                error_lines.append(
                    json.dumps(
                        {
                            "custom_id": request["custom_id"],
                            "response": {"status_code": error_status, "body": {"error": {"message": "x"}}},
                            "error": None,
                        }
                    )
                )
                continue
            if set(line_clause_uuids) & set(garbled):
                out_lines.append(
                    json.dumps({"custom_id": request["custom_id"], "response": {"status_code": 200, "body": {"output": []}}})
                )
                continue
            answer = {
                "assignments": [
                    {"clause_uuid": c, "categories": [f"T-{c}"]} for c in line_clause_uuids if c not in left_out
                ]
            }
            body = {"output": [{"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}]}
            out_lines.append(
                json.dumps({"custom_id": request["custom_id"], "response": {"status_code": 200, "body": body}})
            )
        output_file_id = f"{batch_id}-output"
        self.files_by_id[output_file_id] = "\n".join(out_lines)
        error_file_id = None
        if error_lines:
            error_file_id = f"{batch_id}-errors"
            self.files_by_id[error_file_id] = "\n".join(error_lines)
        return SimpleNamespace(
            id=batch_id,
            status=status,
            input_file_id=input_file_id,
            output_file_id=output_file_id,
            error_file_id=error_file_id,
        )


class _TaxRun:
    """One run of a tax-module caller against a _TaxStore and a fake OpenAI client.

    With real_apply=False the apply step is a stub that only marks the batch applied. With
    real_apply=True the real _resume_and_apply_tax_module_batch runs against the fake client."""

    def __init__(
        self,
        store: _TaxStore,
        client: _RecordingOpenAI,
        *,
        single_batch: bool = True,
        real_apply: bool = False,
        model: str = "gpt-5.4-mini",
        resume: bool = True,
        relabel: bool = False,
        billed_allowed: bool = True,
        agreement_batch_size: int = 25,
        clients_by_batch_prefix: dict[str, _RecordingOpenAI] | None = None,
    ) -> None:
        self.store = store
        self.client = client
        self.real_apply = real_apply
        self.billed_allowed = billed_allowed
        self.clients_by_batch_prefix = {client.name: client, **(clients_by_batch_prefix or {})}
        client.peers = list((clients_by_batch_prefix or {}).values())
        self.resumed_batch_ids: list[str] = []
        self.stage_completed_calls = 0
        self.log = MagicMock()
        self.pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=agreement_batch_size,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model=model,
                    tax_module_relabel_on_model_change=relabel,
                    enable_tax_taxonomy=True,
                    resume_openai_batches=resume,
                    runs_single_batch=lambda: single_batch,
                ),
            ),
        )

    def _client_for(self, batch_id: str) -> _RecordingOpenAI:
        return self.clients_by_batch_prefix[batch_id.split("-batch-")[0]]

    def _select(self, _conn: object, **kwargs: object) -> list[str]:
        return self.store.select(
            last_uuid=str(kwargs["last_uuid"]),
            limit=cast(int, kwargs["agreement_batch_size"]),
            scoped_uuids=cast(list[str] | None, kwargs["scoped_uuids"]),
            label_model_name=cast(str | None, kwargs["label_model_name"]),
        )

    def _fetch_sections(self, _conn: object, *, schema: str, agreement_uuids: list[str]) -> list[dict[str, object]]:
        _ = schema
        return [row for agreement_uuid in agreement_uuids for row in self.store.sections[agreement_uuid]]

    def _fetch_unapplied(self, _conn: object, _schema: str, *, batch_key: str | None = None) -> dict[str, object] | None:
        for batch in self.store.unapplied_batches():
            if batch_key is None or batch["batch_key"] == batch_key:
                return batch
        return None

    def _stub_apply(self, _context: object, *, engine: _TaxStore, batch_row: dict[str, object], **_kwargs: object) -> None:
        self.resumed_batch_ids.append(str(batch_row["batch_id"]))
        with engine.begin() as conn:
            conn.pending.append(("applied", batch_row["batch_id"]))

    def _poll(self, _context: object, _client: object, batch_id: str, **_kwargs: object) -> SimpleNamespace:
        self.resumed_batch_ids.append(batch_id)
        return self._client_for(batch_id).terminal(batch_id)

    @staticmethod
    def _replace(
        staged_clauses: list[dict[str, object]],
        *,
        agreement_uuids: list[str],
        module: str,
        schema: str,
        conn: _StoreConn,
    ) -> None:
        _ = module
        _ = schema
        conn.pending.append(
            ("clauses", tuple(agreement_uuids), tuple(sorted(str(row["clause_uuid"]) for row in staged_clauses)))
        )

    def _upsert_batch(
        self,
        conn: _StoreConn,
        _schema: str,
        *,
        batch: SimpleNamespace,
        request_total: int,
        batch_key: str,
        model_name: str,
        **_kwargs: object,
    ) -> None:
        if self.real_apply:
            conn.pending.append(("batch", batch.id, batch_key, request_total, batch.input_file_id, model_name))
        else:
            conn.pending.append(("batch", batch.id, batch_key, request_total))

    @staticmethod
    def _upsert_assignments(staged: list[dict[str, object]], *, schema: str, conn: _StoreConn) -> None:
        _ = schema
        conn.pending.append(
            (
                "assign",
                tuple(sorted((str(row["clause_uuid"]), str(row["standard_id"]), str(row["model_name"])) for row in staged)),
            )
        )

    def _fetch_requests(self, _conn: object, _schema: str, *, agreement_uuids: list[str]) -> list[dict[str, object]]:
        return [row for row in self.store.requests() if row["agreement_uuid"] in agreement_uuids]

    @staticmethod
    def _insert_requests(
        conn: _StoreConn, _schema: str, *, batch_id: str, attempt_by_agreement: dict[str, int]
    ) -> None:
        conn.pending_requests.append(("insert", batch_id, tuple(sorted(attempt_by_agreement.items()))))

    @staticmethod
    def _set_request_status(
        conn: _StoreConn,
        _schema: str,
        *,
        batch_id: str,
        status: str,
        agreement_uuids: list[str] | None = None,
    ) -> None:
        if agreement_uuids is not None and not agreement_uuids:
            return
        conn.pending_requests.append(
            ("status", batch_id, status, None if agreement_uuids is None else tuple(agreement_uuids))
        )

    @staticmethod
    def _delete_agreements(conn: _StoreConn, _schema: str, *, agreement_uuids: list[str]) -> None:
        conn.pending.append(("delete_agreements", tuple(agreement_uuids)))

    @staticmethod
    def _mark_applied(conn: _StoreConn, _schema: str, *, batch_id: str) -> None:
        conn.pending.append(("applied", batch_id))

    def _mark_stage_completed(self, **_kwargs: object) -> None:
        self.stage_completed_calls += 1

    def call(self, asset_def: object, scope: list[str] | None) -> list[str]:
        decorated_fn = getattr(cast(object, getattr(asset_def, "op").compute_fn), "decorated_fn")
        args: list[object] = [
            cast(AssetExecutionContext, cast(object, SimpleNamespace(log=self.log))),
            cast(DBResource, cast(object, self.store)),
            self.pipeline_config,
        ]
        if scope is not None:
            args.append(scope)
        apply_patches = (
            (
                patch("etl.defs.k_tax_module_asset.poll_batch_until_terminal", side_effect=self._poll),
                patch("etl.defs.k_tax_module_asset.upsert_tax_clause_assignments", side_effect=self._upsert_assignments),
                patch(
                    "etl.defs.k_tax_module_asset._delete_tax_clauses_of_agreements",
                    side_effect=self._delete_agreements,
                ),
                patch("etl.defs.k_tax_module_asset._mark_tax_module_batch_applied", side_effect=self._mark_applied),
            )
            if self.real_apply
            else (patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch", side_effect=self._stub_apply),)
        ) + (
            patch("etl.defs.k_tax_module_asset._fetch_tax_module_requests", side_effect=self._fetch_requests),
            patch("etl.defs.k_tax_module_asset._insert_tax_module_requests", side_effect=self._insert_requests),
            patch(
                "etl.defs.k_tax_module_asset._set_pending_tax_module_requests_status",
                side_effect=self._set_request_status,
            ),
        )
        with (
            patch("etl.defs.k_tax_module_asset.TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH", 2),
            patch("etl.defs.k_tax_module_asset.assert_tables_exist"),
            patch("etl.defs.k_tax_module_asset._fetch_tax_section_standard_ids", return_value=set()),
            patch("etl.defs.k_tax_module_asset._select_agreement_batch", side_effect=self._select),
            patch("etl.defs.k_tax_module_asset._fetch_sections_for_agreements", side_effect=self._fetch_sections),
            patch("etl.defs.k_tax_module_asset.extract_tax_clauses", side_effect=_clause_for_section),
            patch("etl.defs.k_tax_module_asset.replace_module_clauses", side_effect=self._replace),
            patch("etl.defs.k_tax_module_asset._fetch_taxonomy_json", return_value=[]),
            patch("etl.defs.k_tax_module_asset._oai_client", return_value=self.client.shell),
            patch("etl.utils.billed.billed_providers_allowed", return_value=self.billed_allowed),
            patch("etl.defs.k_tax_module_asset._upsert_tax_module_batch_row", side_effect=self._upsert_batch),
            patch("etl.defs.k_tax_module_asset._fetch_unapplied_tax_module_batch", side_effect=self._fetch_unapplied),
            patch("etl.defs.k_tax_module_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.k_tax_module_asset.load_active_scope_for_job", side_effect=_fallback_scope),
            patch(
                "etl.defs.k_tax_module_asset.load_active_logical_run",
                return_value={"logical_run_id": "logical-run-1"},
            ),
            patch(
                "etl.defs.k_tax_module_asset.mark_logical_run_stage_completed",
                side_effect=self._mark_stage_completed,
            ),
            ExitStack() as stack,
        ):
            for apply_patch in apply_patches:
                _ = stack.enter_context(apply_patch)
            return cast(list[str], decorated_fn(*args))


# a-1 and a-2 form chunk 1, a-3 is chunk 2. a-1 also has a section that only the SQL
# filter matches, so the selection returns a-1 again after its clause rows are written.
_SECTIONS = {
    "a-1": [_TAX_SECTION_SUFFIX, _SQL_ONLY_SECTION_SUFFIX],
    "a-2": [_TAX_SECTION_SUFFIX],
    "a-3": [_TAX_SECTION_SUFFIX],
}
_SCOPE = ["a-1", "a-2", "a-3"]
_CHUNK_1_CLAUSES = ("clause-a-1-tax", "clause-a-2-tax")
_CHUNK_2_CLAUSES = ("clause-a-3-tax",)
_SCOPED_CALLERS: tuple[tuple[str, object, str, bool], ...] = (
    ("08-01", tax_module_from_fresh_xml_asset, agreement_batch_key(_SCOPE), False),
    ("08-02", tax_module_from_repair_xml_asset, agreement_batch_key(_SCOPE), False),
    (
        "08-03",
        regular_ingest_tax_module_asset,
        f"logical-run-1:regular_ingest_tax_module:{agreement_batch_key(_SCOPE)}",
        True,
    ),
    (
        "08-04",
        ingestion_cleanup_a_tax_module_asset,
        f"logical-run-1:ingestion_cleanup_a_tax_module:{agreement_batch_key(_SCOPE)}",
        True,
    ),
    (
        "08-05",
        ingestion_cleanup_b_tax_module_asset,
        f"logical-run-1:ingestion_cleanup_b_tax_module:{agreement_batch_key(_SCOPE)}",
        True,
    ),
    (
        "08-06",
        ingestion_cleanup_c_tax_module_asset,
        f"logical-run-1:ingestion_cleanup_c_tax_module:{agreement_batch_key(_SCOPE)}",
        True,
    ),
    (
        "08-07",
        ingestion_cleanup_d_tax_module_asset,
        f"logical-run-1:ingestion_cleanup_d_tax_module:{agreement_batch_key(_SCOPE)}",
        True,
    ),
)


class TaxModuleChunkCommitTests(unittest.TestCase):
    def test_success_writes_the_same_rows_as_one_transaction(self) -> None:
        for name, asset_def, batch_key, _managed in _SCOPED_CALLERS:
            with self.subTest(caller=name):
                store = _TaxStore(_SECTIONS)
                client = _RecordingOpenAI("run")

                result = _TaxRun(store, client).call(asset_def, _SCOPE)

                self.assertEqual(result, _SCOPE)
                self.assertEqual(client.uploaded_clause_uuids, [list(_CHUNK_1_CLAUSES), list(_CHUNK_2_CLAUSES)])
                for purpose, filename, raw in client.uploads:
                    self.assertEqual((purpose, filename), ("batch", "tax_module_llm_requests.jsonl"))
                    request_lines = raw.decode("utf-8").splitlines(keepends=True)
                    self.assertEqual(
                        "".join(request_lines).encode("utf-8"),
                        "".join(
                            json.dumps(json.loads(line), ensure_ascii=False) + "\n" for line in request_lines
                        ).encode("utf-8"),
                    )
                    self.assertEqual(
                        {json.loads(line)["body"]["model"] for line in request_lines}, {"gpt-5.4-mini"}
                    )
                self.assertEqual(
                    client.batch_creates,
                    [
                        {"input_file_id": f"run-file-{n}", "endpoint": "/v1/responses", "completion_window": "24h"}
                        for n in (1, 2)
                    ],
                )
                self.assertEqual(
                    store.committed,
                    [
                        ("clauses", ("a-1", "a-2"), _CHUNK_1_CLAUSES),
                        ("batch", "run-batch-1", batch_key, 2),
                        ("clauses", ("a-3",), _CHUNK_2_CLAUSES),
                        ("batch", "run-batch-2", batch_key, 1),
                        ("applied", "run-batch-1"),
                        ("applied", "run-batch-2"),
                    ],
                )

    def test_failed_second_batch_create_keeps_the_first_chunk(self) -> None:
        for name, asset_def, batch_key, _managed in _SCOPED_CALLERS:
            with self.subTest(caller=name):
                store = _TaxStore(_SECTIONS)
                run = _TaxRun(store, _RecordingOpenAI("failed", fail_on_batch_create=2))

                with self.assertRaisesRegex(RuntimeError, "batch create failed"):
                    _ = run.call(asset_def, _SCOPE)

                self.assertEqual(
                    store.committed,
                    [
                        ("clauses", ("a-1", "a-2"), _CHUNK_1_CLAUSES),
                        ("batch", "failed-batch-1", batch_key, 2),
                    ],
                )
                self.assertEqual(run.stage_completed_calls, 0)

    def test_scoped_rerun_applies_the_committed_batch_and_sends_only_the_rest(self) -> None:
        for name, asset_def, batch_key, managed in _SCOPED_CALLERS:
            with self.subTest(caller=name):
                store = _TaxStore(_SECTIONS)
                with self.assertRaisesRegex(RuntimeError, "batch create failed"):
                    _ = _TaxRun(store, _RecordingOpenAI("failed", fail_on_batch_create=2)).call(asset_def, _SCOPE)
                failed_run_rows = list(store.committed)

                rerun_client = _RecordingOpenAI("rerun")
                rerun = _TaxRun(store, rerun_client)
                result = rerun.call(asset_def, _SCOPE)

                self.assertEqual(rerun.resumed_batch_ids, ["failed-batch-1", "rerun-batch-1"])
                self.assertEqual(rerun_client.uploaded_clause_uuids, [list(_CHUNK_2_CLAUSES)])
                self.assertEqual(
                    store.committed[len(failed_run_rows) :],
                    [
                        ("applied", "failed-batch-1"),
                        ("clauses", ("a-3",), _CHUNK_2_CLAUSES),
                        ("batch", "rerun-batch-1", batch_key, 1),
                        ("applied", "rerun-batch-1"),
                    ],
                )
                self.assertEqual(result, ["a-1", "a-3"])
                self.assertEqual(store.unapplied_batches(), [])
                if managed:
                    self.assertEqual(rerun.stage_completed_calls, 1)

    def test_manual_rerun_applies_the_committed_batch_then_sends_only_the_rest(self) -> None:
        store = _TaxStore(_SECTIONS)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, _RecordingOpenAI("failed", fail_on_batch_create=2)).call(tax_module_asset, None)
        self.assertEqual(
            store.committed,
            [
                ("clauses", ("a-1", "a-2"), _CHUNK_1_CLAUSES),
                ("batch", "failed-batch-1", agreement_batch_key(_SCOPE), 2),
            ],
        )

        # The manual asset has no scope, so in single_batch mode the resume is the run's one batch.
        resume_client = _RecordingOpenAI("resume")
        resume_run = _TaxRun(store, resume_client)
        self.assertEqual(resume_run.call(tax_module_asset, None), [])
        self.assertEqual(resume_run.resumed_batch_ids, ["failed-batch-1"])
        self.assertEqual(resume_client.uploaded_clause_uuids, [])

        next_client = _RecordingOpenAI("next")
        next_run = _TaxRun(store, next_client)
        self.assertEqual(next_run.call(tax_module_asset, None), ["a-1", "a-3"])
        self.assertEqual(next_client.uploaded_clause_uuids, [list(_CHUNK_2_CLAUSES)])
        self.assertEqual(store.unapplied_batches(), [])

    def test_manual_rerun_in_all_mode_finishes_in_one_run(self) -> None:
        store = _TaxStore(_SECTIONS)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, _RecordingOpenAI("failed", fail_on_batch_create=2), single_batch=False).call(
                tax_module_asset, None
            )

        rerun_client = _RecordingOpenAI("rerun")
        rerun = _TaxRun(store, rerun_client, single_batch=False)
        _ = rerun.call(tax_module_asset, None)

        self.assertEqual(rerun.resumed_batch_ids, ["failed-batch-1", "rerun-batch-1"])
        self.assertEqual(rerun_client.uploaded_clause_uuids, [list(_CHUNK_2_CLAUSES)])
        self.assertEqual(store.unapplied_batches(), [])

    def test_agreement_with_current_clause_rows_is_not_sent_again(self) -> None:
        store = _TaxStore({"a-1": [_TAX_SECTION_SUFFIX, _SQL_ONLY_SECTION_SUFFIX]})
        store.committed.append(("clauses", ("a-1",), ("clause-a-1-tax",)))
        client = _RecordingOpenAI("run")

        result = _TaxRun(store, client).call(tax_module_from_fresh_xml_asset, ["a-1"])

        self.assertEqual(result, ["a-1"])
        self.assertEqual(client.uploaded_clause_uuids, [])
        self.assertEqual(store.committed, [("clauses", ("a-1",), ("clause-a-1-tax",))])

    def test_changed_clause_rows_are_replaced_and_sent(self) -> None:
        store = _TaxStore({"a-1": [_TAX_SECTION_SUFFIX], "a-2": [_TAX_SECTION_SUFFIX]})
        # a-1 has a clause row that the current sections no longer give; a-2 has none.
        store.committed.append(("clauses", ("a-1",), ("clause-a-1-old",)))
        client = _RecordingOpenAI("run")

        _ = _TaxRun(store, client).call(tax_module_from_fresh_xml_asset, ["a-1", "a-2"])

        self.assertEqual(client.uploaded_clause_uuids, [["clause-a-1-tax", "clause-a-2-tax"]])
        self.assertEqual(store.committed[1], ("clauses", ("a-1", "a-2"), ("clause-a-1-tax", "clause-a-2-tax")))

    def test_chunk_without_tax_clauses_uploads_nothing_and_clears_stale_rows(self) -> None:
        store = _TaxStore({"a-1": [_SQL_ONLY_SECTION_SUFFIX], "a-2": [_SQL_ONLY_SECTION_SUFFIX]})
        store.committed.append(("clauses", ("a-1",), ("clause-a-1-old",)))
        client = _RecordingOpenAI("run")

        _ = _TaxRun(store, client).call(tax_module_from_fresh_xml_asset, ["a-1", "a-2"])

        self.assertEqual(client.uploaded_clause_uuids, [])
        self.assertEqual(client.created_batch_ids, [])
        self.assertEqual(store.committed[1:], [("clauses", ("a-1",), ())])

    def test_failure_while_building_requests_uploads_nothing(self) -> None:
        store = _TaxStore(_SECTIONS)
        client = _RecordingOpenAI("run")

        with (
            patch(
                "etl.defs.k_tax_module_asset._create_llm_lines",
                side_effect=KeyError("section-missing"),
            ),
            self.assertRaises(KeyError),
        ):
            _ = _TaxRun(store, client).call(tax_module_from_fresh_xml_asset, _SCOPE)

        self.assertEqual(client.uploaded_clause_uuids, [])
        self.assertEqual(client.created_batch_ids, [])
        self.assertEqual(store.committed, [])

    def test_fetch_tax_clause_uuids_groups_by_agreement(self) -> None:
        store = _TaxStore({})
        store.committed.append(("clauses", ("a-1", "a-2"), ("clause-a-1-x", "clause-a-1-y", "clause-a-2-x")))

        with store.begin() as conn:
            result = _fetch_tax_clause_uuids_by_agreement(
                cast(Connection, cast(object, conn)),
                schema="pdx",
                agreement_uuids=["a-1", "a-2", "a-3"],
            )

        self.assertEqual(result, {"a-1": {"clause-a-1-x", "clause-a-1-y"}, "a-2": {"clause-a-2-x"}})


_THREE = {"a-1": [_TAX_SECTION_SUFFIX], "a-2": [_TAX_SECTION_SUFFIX], "a-3": [_TAX_SECTION_SUFFIX]}
_CTX = cast(AssetExecutionContext, cast(object, SimpleNamespace(log=MagicMock())))


class TaxModuleRetryAndRelabelTests(unittest.TestCase):
    """Runs use the real apply step (_resume_and_apply_tax_module_batch) against a fake client."""

    def test_unlabeled_clauses_are_sent_again_once(self) -> None:
        # Chunk 1 is a-1 and a-2, one request line per clause. Chunk 2 (a-3) always succeeds.
        # Only requests that did not reach the model are sent again.
        cases: tuple[tuple[str, object, list[str]], ...] = (
            ("expired batch", "expired", ["clause-a-1-tax", "clause-a-2-tax"]),
            ("failed batch", "failed", ["clause-a-1-tax", "clause-a-2-tax"]),
            ("cancelled batch", "cancelled", ["clause-a-1-tax", "clause-a-2-tax"]),
            ("failed request line", ("completed", ("clause-a-2-tax",), ()), ["clause-a-2-tax"]),
        )
        for name, outcome, resent in cases:
            with self.subTest(case=name):
                store = _TaxStore(_THREE)
                first = _RecordingOpenAI("first", outcomes={1: outcome})
                first_run = _TaxRun(store, first, real_apply=True)
                _ = first_run.call(tax_module_from_fresh_xml_asset, _SCOPE)
                self.assertEqual(store.unapplied_batches(), [])
                resent_agreements = tuple(_agreement_of_clause(clause_uuid) for clause_uuid in resent)
                self.assertIn(("delete_agreements", resent_agreements), store.committed)
                warnings = [str(call.args) for call in first_run.log.warning.call_args_list]
                self.assertTrue(
                    any("did not reach the model" in w and all(a in w for a in resent_agreements) for w in warnings)
                )

                second = _RecordingOpenAI("second")
                second_run = _TaxRun(store, second, real_apply=True)
                _ = second_run.call(tax_module_from_fresh_xml_asset, _SCOPE)
                self.assertEqual(second.uploaded_clause_uuids, [resent])

                third = _RecordingOpenAI("third")
                _ = _TaxRun(store, third, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
                self.assertEqual(third.uploaded_clause_uuids, [])
                self.assertEqual(
                    sorted(store.labels_by_clause()),
                    ["clause-a-1-tax", "clause-a-2-tax", "clause-a-3-tax"],
                )

    def test_delete_and_applied_mark_commit_in_one_transaction(self) -> None:
        store = _TaxStore(_THREE)
        first = _RecordingOpenAI("first", outcomes={1: ("completed", ("clause-a-2-tax",), ())})
        _ = _TaxRun(store, first, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
        apply_transaction = next(
            transaction for transaction in store.transactions if ("delete_agreements", ("a-2",)) in transaction
        )
        self.assertEqual(
            apply_transaction,
            [
                ("assign", (("clause-a-1-tax", "T-clause-a-1-tax", "gpt-5.4-mini"),)),
                ("delete_agreements", ("a-2",)),
                ("applied", "first-batch-1"),
            ],
        )

    def test_clause_labeled_with_no_category_is_not_sent_again(self) -> None:
        store = _TaxStore({"a-1": [_TAX_SECTION_SUFFIX]})
        client = _RecordingOpenAI("first")
        original_terminal = client.terminal

        def _empty_categories(batch_id: str) -> SimpleNamespace:
            batch = original_terminal(batch_id)
            output_file_id = str(batch.output_file_id)
            client.files_by_id[output_file_id] = client.files_by_id[output_file_id].replace(
                '\\"categories\\": [\\"T-clause-a-1-tax\\"]', '\\"categories\\": []'
            )
            return batch

        client.terminal = _empty_categories
        _ = _TaxRun(store, client, real_apply=True).call(tax_module_from_fresh_xml_asset, ["a-1"])
        self.assertEqual(store.labels_by_clause(), {})
        self.assertEqual(store.clause_uuids_by_agreement(), {"a-1": {"clause-a-1-tax"}})

        rerun = _RecordingOpenAI("rerun")
        _ = _TaxRun(store, rerun, real_apply=True).call(tax_module_from_fresh_xml_asset, ["a-1"])
        self.assertEqual(rerun.uploaded_clause_uuids, [])

    def test_model_change_relabels_once(self) -> None:
        store = _TaxStore(_THREE)
        _ = _TaxRun(store, _RecordingOpenAI("old"), real_apply=True, model="model-old").call(
            tax_module_from_fresh_xml_asset, _SCOPE
        )

        same = _RecordingOpenAI("same")
        _ = _TaxRun(store, same, real_apply=True, model="model-old", relabel=True).call(
            tax_module_from_fresh_xml_asset, _SCOPE
        )
        self.assertEqual(same.uploaded_clause_uuids, [])

        new = _RecordingOpenAI("new")
        _ = _TaxRun(store, new, real_apply=True, model="model-new", relabel=True).call(
            tax_module_from_fresh_xml_asset, _SCOPE
        )
        self.assertEqual(new.uploaded_clause_uuids, [["clause-a-1-tax", "clause-a-2-tax"], ["clause-a-3-tax"]])
        self.assertEqual(
            {model for labels in store.labels_by_clause().values() for _, model in labels},
            {"model-new"},
        )

        again = _RecordingOpenAI("again")
        _ = _TaxRun(store, again, real_apply=True, model="model-new", relabel=True).call(
            tax_module_from_fresh_xml_asset, _SCOPE
        )
        self.assertEqual(again.uploaded_clause_uuids, [])

    def test_model_change_without_the_opt_in_sends_nothing_and_warns_once(self) -> None:
        store = _TaxStore(_THREE)
        _ = _TaxRun(store, _RecordingOpenAI("old"), real_apply=True, model="model-old").call(
            tax_module_from_fresh_xml_asset, _SCOPE
        )

        new = _RecordingOpenAI("new")
        run = _TaxRun(store, new, real_apply=True, model="model-new")
        _ = run.call(tax_module_from_fresh_xml_asset, _SCOPE)

        self.assertEqual(new.uploaded_clause_uuids, [])
        self.assertEqual(
            {model for labels in store.labels_by_clause().values() for _, model in labels},
            {"model-old"},
        )
        warnings = [call.args for call in run.log.warning.call_args_list if "tax_module_relabel_on_model_change" in call.args[0]]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0][2], 3)

    def test_left_out_and_unparsable_clauses_keep_their_rows_and_are_named(self) -> None:
        cases: tuple[tuple[str, object], ...] = (
            ("model left the clause out", ("completed", (), (), ("clause-a-2-tax",))),
            ("answer did not parse", ("completed", (), ("clause-a-2-tax",))),
        )
        for name, outcome in cases:
            with self.subTest(case=name):
                store = _TaxStore(_THREE)
                first_run = _TaxRun(store, _RecordingOpenAI("first", outcomes={1: outcome}), real_apply=True)
                _ = first_run.call(tax_module_from_fresh_xml_asset, _SCOPE)

                self.assertEqual(store.unapplied_batches(), [])
                self.assertFalse(any(op[0] == "delete_agreements" for op in store.committed))
                self.assertEqual(store.clause_uuids_by_agreement()["a-2"], {"clause-a-2-tax"})
                self.assertNotIn("clause-a-2-tax", store.labels_by_clause())
                warnings = [str(call.args) for call in first_run.log.warning.call_args_list]
                self.assertTrue(any("got no label" in w and "a-2" in w for w in warnings))

                rerun = _RecordingOpenAI("rerun")
                _ = _TaxRun(store, rerun, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
                self.assertEqual(rerun.uploaded_clause_uuids, [])

    def test_line_errors_retry_all_but_a_rejected_request(self) -> None:
        cases: tuple[tuple[int, bool], ...] = (
            (400, False),
            (413, False),
            (422, False),
            (401, True),
            (403, True),
            (404, True),
            (408, True),
            (409, True),
            (429, True),
            (500, True),
        )
        for status_code, retried in cases:
            with self.subTest(status_code=status_code):
                store = _TaxStore(_THREE)
                outcome = ("completed", (), (), (), {"clause-a-2-tax": status_code})
                first_run = _TaxRun(store, _RecordingOpenAI("first", outcomes={1: outcome}), real_apply=True)
                _ = first_run.call(tax_module_from_fresh_xml_asset, _SCOPE)

                self.assertEqual(sorted(store.labels_by_clause()), ["clause-a-1-tax", "clause-a-3-tax"])
                self.assertEqual(("delete_agreements", ("a-2",)) in store.committed, retried)
                warnings = [str(call.args) for call in first_run.log.warning.call_args_list]
                marker = "did not reach the model" if retried else "got no label"
                self.assertTrue(any(marker in w and "a-2" in w for w in warnings))

                rerun = _RecordingOpenAI("rerun")
                _ = _TaxRun(store, rerun, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
                self.assertEqual(rerun.uploaded_clause_uuids, [["clause-a-2-tax"]] if retried else [])

    def test_expired_batch_with_a_partial_output_file_applies_what_finished(self) -> None:
        store = _TaxStore(_THREE)
        first = _RecordingOpenAI("first", outcomes={1: ("expired", ("clause-a-2-tax",), ())})
        _ = _TaxRun(store, first, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)

        self.assertEqual(sorted(store.labels_by_clause()), ["clause-a-1-tax", "clause-a-3-tax"])
        self.assertIn(("delete_agreements", ("a-2",)), store.committed)
        rerun = _RecordingOpenAI("rerun")
        _ = _TaxRun(store, rerun, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
        self.assertEqual(rerun.uploaded_clause_uuids, [["clause-a-2-tax"]])

    def test_input_file_that_does_not_parse_is_handled_like_a_missing_one(self) -> None:
        for payload in ("not json", json.dumps({"custom_id": "k:0", "body": {"input": [{"content": "no uuid"}]}})):
            with self.subTest(payload=payload):
                log = MagicMock()
                def _content(_file_id: str, text_value: str = payload) -> SimpleNamespace:
                    return SimpleNamespace(text=text_value)

                client = SimpleNamespace(files=SimpleNamespace(content=_content))
                result = _read_tax_module_batch_requests(
                    cast(AssetExecutionContext, cast(object, SimpleNamespace(log=log))),
                    cast(OpenAI, cast(object, client)),
                    batch_id="b-9",
                    input_file_id="file-9",
                )
                self.assertIsNone(result)
                self.assertIn("b-9", str(log.error.call_args))

    def test_scoped_run_skips_an_other_key_batch_whose_input_read_fails(self) -> None:
        class _ServerError(Exception):
            status_code: int = 503

        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)

        other = _RecordingOpenAI("other")
        other.read_errors["failed-file-1"] = _ServerError("busy")
        run = _TaxRun(store, other, real_apply=True, clients_by_batch_prefix={"failed": failed})
        _ = run.call(tax_module_from_fresh_xml_asset, ["a-3"])

        self.assertEqual(run.resumed_batch_ids, ["other-batch-1"])
        self.assertEqual([row["batch_id"] for row in store.unapplied_batches()], ["failed-batch-1"])
        warnings = [str(call.args) for call in run.log.warning.call_args_list]
        self.assertTrue(any("skipped for this run" in w and "failed-batch-1" in w for w in warnings))

    def test_billed_providers_off_skips_the_other_key_pass_with_one_warning(self) -> None:
        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)

        other = _RecordingOpenAI("other")
        run = _TaxRun(store, other, real_apply=True, billed_allowed=False, clients_by_batch_prefix={"failed": failed})
        with patch("etl.defs.k_tax_module_asset._read_tax_module_batch_requests") as read_requests:
            _ = run.call(tax_module_from_fresh_xml_asset, ["a-9"])

        read_requests.assert_not_called()
        warnings = [call.args for call in run.log.warning.call_args_list if "billed providers are off" in call.args[0]]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0][2], 1)

    def test_missing_input_file_applies_the_output_and_unblocks_later_runs(self) -> None:
        # The unscoped manual run resumes the oldest unapplied batch, whatever its key.
        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2, outcomes={1: ("completed", ("clause-a-2-tax",), ())})
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_asset, None)
        failed.gone_file_ids.add("failed-file-1")

        resume = _TaxRun(store, _RecordingOpenAI("resume"), real_apply=True, clients_by_batch_prefix={"failed": failed})
        _ = resume.call(tax_module_asset, None)

        self.assertEqual(resume.resumed_batch_ids, ["failed-batch-1"])
        self.assertEqual(store.unapplied_batches(), [])
        self.assertEqual(sorted(store.labels_by_clause()), ["clause-a-1-tax"])
        self.assertFalse(any(op[0] == "delete_agreements" for op in store.committed))
        errors = [str(call.args) for call in resume.log.error.call_args_list]
        self.assertTrue(any("failed-batch-1" in e and "input file" in e for e in errors))

    def test_scoped_run_applies_an_other_key_batch_whose_input_file_is_gone(self) -> None:
        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
        failed.gone_file_ids.add("failed-file-1")

        # A scope that does not cover a-1 or a-2: the batch is applied anyway, since no later
        # run could read its input file either.
        run = _TaxRun(store, _RecordingOpenAI("other"), real_apply=True, clients_by_batch_prefix={"failed": failed})
        _ = run.call(tax_module_from_fresh_xml_asset, ["a-3"])

        self.assertEqual(run.resumed_batch_ids, ["failed-batch-1", "other-batch-1"])
        self.assertEqual(store.unapplied_batches(), [])

    def test_other_errors_reading_the_input_file_still_raise(self) -> None:
        class _ServerError(Exception):
            status_code: int = 500

        def _content(_file_id: str) -> object:
            raise _ServerError("boom")

        client = SimpleNamespace(files=SimpleNamespace(content=_content))
        with self.assertRaises(_ServerError):
            _ = _read_tax_module_batch_requests(_CTX, cast(OpenAI, cast(object, client)), batch_id="b-1", input_file_id="file-1")

    def test_a_second_apply_of_one_batch_writes_nothing(self) -> None:
        store = _TaxStore(_THREE)
        first = _RecordingOpenAI("first", outcomes={1: ("completed", ("clause-a-2-tax",), ())})
        run = _TaxRun(store, first, real_apply=True)
        _ = run.call(tax_module_from_fresh_xml_asset, _SCOPE)
        # A newer send of a-2 now waits in another batch.
        store.committed.append(("clauses", ("a-2",), ("clause-a-2-tax",)))
        committed_before = list(store.committed)
        batch_row = {
            "batch_id": "first-batch-1",
            "batch_key": agreement_batch_key(_SCOPE),
            "request_total": 2,
            "input_file_id": "first-file-1",
            "completion_window": "24h",
            "model_name": "gpt-5.4-mini",
        }

        with (
            patch("etl.defs.k_tax_module_asset.poll_batch_until_terminal", side_effect=run._poll),
            patch("etl.defs.k_tax_module_asset._upsert_tax_module_batch_row"),
            patch(
                "etl.defs.k_tax_module_asset._delete_tax_clauses_of_agreements",
                side_effect=run._delete_agreements,
            ),
            patch("etl.defs.k_tax_module_asset._mark_tax_module_batch_applied", side_effect=run._mark_applied),
            patch("etl.defs.k_tax_module_asset.upsert_tax_clause_assignments", side_effect=run._upsert_assignments),
        ):
            _resume_and_apply_tax_module_batch(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=MagicMock()))),
                engine=store,
                client=cast(OpenAI, cast(object, first.shell)),
                db=cast(DBResource, cast(object, store)),
                batch_row=batch_row,
            )

        self.assertEqual(store.committed, committed_before)
        self.assertEqual(store.clause_uuids_by_agreement()["a-2"], {"clause-a-2-tax"})

    def test_other_key_batch_with_no_current_clause_rows_is_closed_out(self) -> None:
        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
        # The sections of a-1 and a-2 changed and their clause rows were replaced.
        store.committed.append(("clauses", ("a-1", "a-2"), ()))

        other = _RecordingOpenAI("other")
        run = _TaxRun(store, other, real_apply=True, clients_by_batch_prefix={"failed": failed})
        _ = run.call(tax_module_from_fresh_xml_asset, ["a-3"])

        self.assertEqual(run.resumed_batch_ids, ["other-batch-1"])
        self.assertIn(("applied", "failed-batch-1"), store.committed)
        self.assertNotIn("failed-batch-1-output", other.read_file_ids)

        later = _RecordingOpenAI("later")
        _ = _TaxRun(store, later, real_apply=True, clients_by_batch_prefix={"failed": failed}).call(
            tax_module_from_fresh_xml_asset, ["a-3"]
        )
        self.assertEqual(later.read_file_ids, [])

    def test_scoped_run_reads_at_most_the_cap_of_other_key_batches(self) -> None:
        store = _TaxStore(_THREE)
        clients: dict[str, _RecordingOpenAI] = {}
        for idx, agreement_uuid in enumerate(_SCOPE):
            client = _RecordingOpenAI(f"old{idx}")
            clients[client.name] = client
            # Three runs that sent a batch each and stopped before the apply.
            with patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch"):
                _ = _TaxRun(store, client, real_apply=True, resume=False).call(
                    tax_module_from_fresh_xml_asset, [agreement_uuid]
                )
        self.assertEqual(len(store.unapplied_batches()), 3)

        reader = _RecordingOpenAI("reader")
        run = _TaxRun(store, reader, real_apply=True, clients_by_batch_prefix=clients)
        with patch("etl.defs.k_tax_module_asset.TAX_MODULE_MAX_OTHER_KEY_BATCHES_PER_RUN", 1):
            with patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch") as apply:
                _ = run.call(tax_module_from_fresh_xml_asset, ["a-9"])

        self.assertEqual(reader.read_file_ids, ["old0-file-1"])
        apply.assert_not_called()
        warnings = [call.args for call in run.log.warning.call_args_list if "under other keys" in call.args[0]]
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0][2:], (3, 1, 2))

    def test_scoped_run_applies_a_batch_recorded_under_another_key(self) -> None:
        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)
        self.assertEqual([row["batch_key"] for row in store.unapplied_batches()], [agreement_batch_key(_SCOPE)])

        # 08-03 keys its batches by logical run, so its key lookup cannot find failed-batch-1.
        managed = _RecordingOpenAI("managed")
        run = _TaxRun(store, managed, real_apply=True, clients_by_batch_prefix={"failed": failed})
        _ = run.call(regular_ingest_tax_module_asset, _SCOPE)

        self.assertEqual(run.resumed_batch_ids, ["failed-batch-1", "managed-batch-1"])
        self.assertEqual(managed.uploaded_clause_uuids, [["clause-a-3-tax"]])
        self.assertEqual(store.unapplied_batches(), [])
        self.assertEqual(sorted(store.labels_by_clause()), ["clause-a-1-tax", "clause-a-2-tax", "clause-a-3-tax"])

    def test_scoped_run_leaves_a_batch_under_another_key_that_covers_other_agreements(self) -> None:
        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)

        other = _RecordingOpenAI("other")
        run = _TaxRun(store, other, real_apply=True, clients_by_batch_prefix={"failed": failed})
        _ = run.call(tax_module_from_fresh_xml_asset, ["a-3"])

        self.assertEqual(run.resumed_batch_ids, ["other-batch-1"])
        self.assertEqual([row["batch_id"] for row in store.unapplied_batches()], ["failed-batch-1"])

    def test_resume_off_warns_about_unapplied_batches(self) -> None:
        store = _TaxStore(_THREE)
        failed = _RecordingOpenAI("failed", fail_on_batch_create=2)
        with self.assertRaisesRegex(RuntimeError, "batch create failed"):
            _ = _TaxRun(store, failed, real_apply=True).call(tax_module_from_fresh_xml_asset, _SCOPE)

        later = _RecordingOpenAI("later")
        run = _TaxRun(store, later, real_apply=True, resume=False)
        _ = run.call(tax_module_from_fresh_xml_asset, _SCOPE)

        self.assertEqual(later.uploaded_clause_uuids, [["clause-a-3-tax"]])
        warnings = [call.args for call in run.log.warning.call_args_list if "resume_openai_batches=false" in call.args[0]]
        self.assertEqual(len(warnings), 1)
        self.assertIn("failed-batch-1", warnings[0])

    def test_manual_single_batch_run_goes_past_current_agreements(self) -> None:
        store = _TaxStore({"a-1": [_TAX_SECTION_SUFFIX, _SQL_ONLY_SECTION_SUFFIX], "a-2": [_TAX_SECTION_SUFFIX]})
        store.committed.append(("clauses", ("a-1",), ("clause-a-1-tax",)))
        client = _RecordingOpenAI("run")

        result = _TaxRun(store, client, agreement_batch_size=1).call(tax_module_asset, None)

        self.assertEqual(client.uploaded_clause_uuids, [["clause-a-2-tax"]])
        self.assertEqual(result, ["a-1", "a-2"])

    def test_read_batch_requests_from_real_request_lines(self) -> None:
        line = _create_llm_lines(
            clause_rows=cast(list[TaxClauseRecord], cast(object, _clause_for_section(_section_row("a-1", "tax")))),
            section_rows_by_uuid=cast(dict[str, TaxSectionRow], {"a-1-tax": _section_row("a-1", "tax")}),
            taxonomy_json=[],
            model_name="gpt-5.4-mini",
            clauses_per_request=1,
            batch_key="key",
        )
        def _content(_file_id: str) -> SimpleNamespace:
            return SimpleNamespace(text=json.dumps(line[0]))

        client = SimpleNamespace(files=SimpleNamespace(content=_content))

        result = _read_tax_module_batch_requests(_CTX, cast(OpenAI, cast(object, client)), batch_id="b-1", input_file_id="file-1")

        self.assertEqual(result, {"key:0": {"clause-a-1-tax"}})
        self.assertIsNone(_read_tax_module_batch_requests(_CTX, cast(OpenAI, cast(object, client)), batch_id="b-1", input_file_id=None))

        def _gone(file_id: str) -> SimpleNamespace:
            raise _FileGone(file_id)

        gone_client = SimpleNamespace(files=SimpleNamespace(content=_gone))
        self.assertIsNone(_read_tax_module_batch_requests(
                _CTX, cast(OpenAI, cast(object, gone_client)), batch_id="b-1", input_file_id="file-1"
            ))


class TaxModuleRequestTableTests(unittest.TestCase):
    """tax_module_llm_requests: the resend cap and failed batches that a newer batch replaced."""

    def test_request_that_never_reaches_the_model_is_sent_three_times_then_kept(self) -> None:
        store = _TaxStore({"a-2": [_TAX_SECTION_SUFFIX]})
        uploads: list[list[list[str]]] = []
        runs: list[_TaxRun] = []
        for idx in range(4):
            client = _RecordingOpenAI(f"run{idx}", outcomes={1: "expired"})
            run = _TaxRun(store, client, real_apply=True)
            _ = run.call(tax_module_from_fresh_xml_asset, ["a-2"])
            uploads.append(client.uploaded_clause_uuids)
            runs.append(run)

        self.assertEqual(uploads, [[["clause-a-2-tax"]]] * 3 + [[]])
        self.assertEqual(
            [(row["batch_id"], row["attempt"], row["status"]) for row in store.requests()],
            [("run0-batch-1", 1, "failed"), ("run1-batch-1", 2, "failed"), ("run2-batch-1", 3, "exhausted")],
        )
        self.assertEqual(store.clause_uuids_by_agreement(), {"a-2": {"clause-a-2-tax"}})
        self.assertEqual(sum(1 for op in store.committed if op[0] == "delete_agreements"), 2)
        warnings = [str(call.args) for call in runs[2].log.warning.call_args_list]
        self.assertTrue(any("exhausted" in w and "a-2" in w for w in warnings))

    def test_request_rows_commit_with_the_batch_row(self) -> None:
        store = _TaxStore(_THREE)
        _ = _TaxRun(store, _RecordingOpenAI("run")).call(tax_module_from_fresh_xml_asset, _SCOPE)

        batch_transactions = [
            idx for idx, transaction in enumerate(store.transactions) if any(op[0] == "batch" for op in transaction)
        ]
        self.assertEqual(len(batch_transactions), 2)
        self.assertEqual(
            [store.request_transactions[idx] for idx in batch_transactions],
            [
                [("insert", "run-batch-1", (("a-1", 1), ("a-2", 1)))],
                [("insert", "run-batch-2", (("a-3", 1),))],
            ],
        )

    def test_answered_send_resets_the_attempt_count(self) -> None:
        store = _TaxStore({"a-2": [_TAX_SECTION_SUFFIX]})
        _ = _TaxRun(store, _RecordingOpenAI("first", outcomes={1: "expired"}), real_apply=True).call(
            tax_module_from_fresh_xml_asset, ["a-2"]
        )
        _ = _TaxRun(store, _RecordingOpenAI("second"), real_apply=True).call(tax_module_from_fresh_xml_asset, ["a-2"])
        # The sections changed, so a-2 is sent again: a new count starts.
        store.committed.append(("clauses", ("a-2",), ()))
        _ = _TaxRun(store, _RecordingOpenAI("third"), real_apply=True).call(tax_module_from_fresh_xml_asset, ["a-2"])

        self.assertEqual(
            [(row["attempt"], row["status"]) for row in store.requests()],
            [(1, "failed"), (2, "applied"), (1, "applied")],
        )

    def test_old_failed_batch_keeps_the_rows_of_a_newer_send(self) -> None:
        store = _TaxStore({"a-2": [_TAX_SECTION_SUFFIX]})
        old = _RecordingOpenAI("old", outcomes={1: "expired"})
        with patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch"):
            _ = _TaxRun(store, old, real_apply=True, resume=False).call(tax_module_from_fresh_xml_asset, ["a-2"])
        # Another apply removed the rows of a-2, as a failed batch does, so a-2 is sent again
        # while the old batch is still unapplied. Clause uuids are stable, so the new rows
        # have the old batch's clause uuids.
        store.committed.append(("delete_agreements", ("a-2",)))
        new = _RecordingOpenAI("new")
        with patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch"):
            _ = _TaxRun(store, new, real_apply=True, resume=False).call(tax_module_from_fresh_xml_asset, ["a-2"])
        self.assertEqual(new.uploaded_clause_uuids, [["clause-a-2-tax"]])

        applier = _RecordingOpenAI("applier")
        run = _TaxRun(store, applier, real_apply=True, clients_by_batch_prefix={"old": old, "new": new})
        _ = run.call(tax_module_from_fresh_xml_asset, ["a-2"])

        self.assertEqual(run.resumed_batch_ids, ["old-batch-1", "new-batch-1"])
        self.assertEqual(sum(1 for op in store.committed if op[0] == "delete_agreements"), 1)
        self.assertEqual(store.clause_uuids_by_agreement(), {"a-2": {"clause-a-2-tax"}})
        self.assertEqual(sorted(store.labels_by_clause()), ["clause-a-2-tax"])
        self.assertEqual(applier.uploaded_clause_uuids, [])
        self.assertEqual(
            [(row["batch_id"], row["status"]) for row in store.requests()],
            [("old-batch-1", "superseded"), ("new-batch-1", "applied")],
        )
        warnings = [str(call.args) for call in run.log.warning.call_args_list]
        self.assertTrue(any("newer batch" in w and "a-2" in w for w in warnings))

    def test_split_tax_retries(self) -> None:
        requests: list[dict[str, object]] = [
            {"id": 1, "batch_id": "b-old", "agreement_uuid": "a-new", "attempt": 1, "status": "pending"},
            {"id": 2, "batch_id": "b-1", "agreement_uuid": "a-new", "attempt": 1, "status": "pending"},
            {"id": 3, "batch_id": "b-1", "agreement_uuid": "a-last", "attempt": 3, "status": "pending"},
            {"id": 4, "batch_id": "b-1", "agreement_uuid": "a-later", "attempt": 3, "status": "pending"},
            {"id": 5, "batch_id": "b-2", "agreement_uuid": "a-later", "attempt": 1, "status": "pending"},
            {"id": 6, "batch_id": "b-2", "agreement_uuid": "a-pre-table", "attempt": 1, "status": "pending"},
        ]
        resend, exhausted, superseded = _split_tax_retries(
            requests,
            batch_id="b-1",
            agreement_uuids={"a-new", "a-last", "a-later", "a-pre-table", "a-none"},
        )
        # a-pre-table and a-none have no row for b-1 (a batch sent before the table existed).
        self.assertEqual(resend, {"a-new", "a-none"})
        self.assertEqual(exhausted, {"a-last"})
        self.assertEqual(superseded, {"a-later", "a-pre-table"})

    def test_missing_request_table_names_the_migration(self) -> None:
        def _assert_tables_exist(_conn: object, *, schema: str, table_names: tuple[str, ...]) -> None:
            if TAX_MODULE_LLM_REQUESTS_TABLE in table_names:
                raise RuntimeError(f"Missing required table(s) in schema '{schema}': {TAX_MODULE_LLM_REQUESTS_TABLE}.")

        store = _TaxStore({"a-1": [_TAX_SECTION_SUFFIX]})
        run = _TaxRun(store, _RecordingOpenAI("run"))
        with (
            patch("etl.defs.k_tax_module_asset.assert_tables_exist", side_effect=_assert_tables_exist),
            self.assertRaisesRegex(RuntimeError, re.escape(TAX_MODULE_LLM_REQUESTS_MIGRATION)),
        ):
            _ = _run_tax_module_for_agreements(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=MagicMock()))),
                cast(DBResource, cast(object, store)),
                run.pipeline_config,
                target_agreement_uuids=["a-1"],
                log_prefix="tax_module_asset",
            )
        self.assertEqual(store.committed, [])

    def test_migration_creates_the_table_the_code_uses(self) -> None:
        migration = Path(__file__).resolve().parents[2] / TAX_MODULE_LLM_REQUESTS_MIGRATION
        ddl = migration.read_text(encoding="utf-8")
        self.assertIn(f"CREATE TABLE IF NOT EXISTS {TAX_MODULE_LLM_REQUESTS_TABLE} (", ddl)
        for column in ("id", "batch_id", "agreement_uuid", "attempt", "status", "created_at", "updated_at"):
            self.assertRegex(ddl, rf"\n    {column} [A-Z]")
        self.assertNotRegex(ddl.upper(), r"\b(ALTER|DROP|DELETE|UPDATE|INSERT)\b")


def _sqlite_request_engine() -> Engine:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _add_utc_timestamp(dbapi_connection: object, _record: object) -> None:  # pyright: ignore[reportUnusedFunction]
        getattr(dbapi_connection, "create_function")("UTC_TIMESTAMP", 0, lambda: "2026-12-15 00:00:00")

    with engine.begin() as conn:
        _ = conn.execute(text("ATTACH DATABASE ':memory:' AS pdx"))
        _ = conn.execute(
            text(
                "CREATE TABLE pdx.tax_module_llm_requests (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                + "batch_id TEXT NOT NULL, agreement_uuid TEXT NOT NULL, attempt INTEGER NOT NULL, "
                + "status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
                + "UNIQUE (batch_id, agreement_uuid))"
            )
        )
    return engine


class TaxModuleRequestSqlTests(unittest.TestCase):
    """The real request-table SQL on SQLite."""

    def test_insert_fetch_and_status_updates(self) -> None:
        engine = _sqlite_request_engine()
        with engine.begin() as conn:
            _insert_tax_module_requests(conn, "pdx", batch_id="b-1", attempt_by_agreement={"a-2": 2, "a-1": 1})
            _insert_tax_module_requests(conn, "pdx", batch_id="b-2", attempt_by_agreement={"a-1": 1})
            _set_pending_tax_module_requests_status(
                conn, "pdx", batch_id="b-1", status="failed", agreement_uuids=["a-2"]
            )
            _set_pending_tax_module_requests_status(conn, "pdx", batch_id="b-1", status="exhausted", agreement_uuids=[])
            _set_pending_tax_module_requests_status(conn, "pdx", batch_id="b-1", status="applied")
            # Only pending rows change.
            _set_pending_tax_module_requests_status(conn, "pdx", batch_id="b-1", status="closed")

            rows = _fetch_tax_module_requests(conn, "pdx", agreement_uuids=["a-1", "a-2", "a-3"])
            self.assertEqual(_fetch_tax_module_requests(conn, "pdx", agreement_uuids=[]), [])

        self.assertEqual(
            [(row["batch_id"], row["agreement_uuid"], row["attempt"], row["status"]) for row in rows],
            [("b-1", "a-1", 1, "applied"), ("b-1", "a-2", 2, "failed"), ("b-2", "a-1", 1, "pending")],
        )
        self.assertEqual(
            _next_tax_request_attempts(rows, ["a-1", "a-2", "a-3"]),
            {"a-1": 1, "a-2": 3, "a-3": 1},
        )


def _sqlite_engine() -> Engine:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with engine.begin() as conn:
        _ = conn.execute(text("ATTACH DATABASE ':memory:' AS pdx"))
        _ = conn.execute(
            text(
                "CREATE TABLE pdx.sections (agreement_uuid TEXT, section_uuid TEXT, xml_version INTEGER, "
                + "article_title TEXT, article_title_normed TEXT, section_title TEXT, section_title_normed TEXT, "
                + "xml_content TEXT, section_standard_id TEXT, section_standard_id_gold_label TEXT, "
                + "article_order INTEGER, section_order INTEGER)"
            )
        )
        _ = conn.execute(
            text("CREATE TABLE pdx.xml (agreement_uuid TEXT, version INTEGER, latest INTEGER, status TEXT)")
        )
        _ = conn.execute(
            text(
                "CREATE TABLE pdx.clauses (clause_uuid TEXT, agreement_uuid TEXT, section_uuid TEXT, "
                + "xml_version INTEGER, module TEXT)"
            )
        )
        _ = conn.execute(
            text("CREATE TABLE pdx.tax_clause_assignments (clause_uuid TEXT, standard_id TEXT, model_name TEXT)")
        )
        for agreement_uuid in ("a-1", "a-2"):
            _ = conn.execute(
                text("INSERT INTO pdx.xml VALUES (:a, 2, 1, 'verified')"),
                {"a": agreement_uuid},
            )
            _ = conn.execute(
                text(
                    "INSERT INTO pdx.sections VALUES (:a, :s, 2, 'ARTICLE VI', 'tax matters', 'Section 6.1 Taxes', "
                    + "'taxes', '<text>Seller shall pay all Taxes.</text>', NULL, NULL, 6, 1)"
                ),
                {"a": agreement_uuid, "s": f"{agreement_uuid}-tax"},
            )
            # One section gives three clauses, each with a label.
            for idx in range(3):
                clause_uuid = f"clause-{agreement_uuid}-tax-{idx}"
                _ = conn.execute(
                    text("INSERT INTO pdx.clauses VALUES (:c, :a, :s, 2, 'tax')"),
                    {"c": clause_uuid, "a": agreement_uuid, "s": f"{agreement_uuid}-tax"},
                )
                _ = conn.execute(
                    text("INSERT INTO pdx.tax_clause_assignments VALUES (:c, 'T1', 'model-old')"),
                    {"c": clause_uuid},
                )
        # A clause row of another module, on the same agreement and section.
        _ = conn.execute(text("INSERT INTO pdx.clauses VALUES ('other-a-1', 'a-1', 'a-1-tax', 2, 'other')"))
    return engine


def _select(conn: Connection, *, label_model_name: str | None) -> list[str]:
    return _select_agreement_batch(
        conn,
        schema="pdx",
        agreement_batch_size=25,
        last_uuid="",
        tax_section_standard_ids=set(),
        scoped_uuids=None,
        label_model_name=label_model_name,
    )


class TaxModuleSelectionSqlTests(unittest.TestCase):
    """The real selection SQL and delete helpers on SQLite."""

    def test_partly_unlabeled_section_is_selected_again_after_the_agreement_delete(self) -> None:
        engine = _sqlite_engine()
        with engine.begin() as conn:
            self.assertEqual(_select(conn, label_model_name=None), [])
            # Deleting only the one clause that got no label leaves the section with clause rows,
            # so the selection would never return the agreement.
            _ = conn.execute(text("DELETE FROM pdx.clauses WHERE clause_uuid = 'clause-a-1-tax-1'"))
            _ = conn.execute(text("DELETE FROM pdx.tax_clause_assignments WHERE clause_uuid = 'clause-a-1-tax-1'"))
            self.assertEqual(_select(conn, label_model_name=None), [])

            retry = _fetch_agreement_uuids_for_tax_clauses(conn, schema="pdx", clause_uuids=["clause-a-1-tax-0"])
            self.assertEqual(retry, {"a-1"})
            _delete_tax_clauses_of_agreements(conn, "pdx", agreement_uuids=sorted(retry))

            self.assertEqual(_select(conn, label_model_name=None), ["a-1"])
            clauses = conn.execute(text("SELECT clause_uuid FROM pdx.clauses ORDER BY 1")).scalars().all()
            assignments = conn.execute(
                text("SELECT clause_uuid FROM pdx.tax_clause_assignments ORDER BY 1")
            ).scalars().all()
        self.assertEqual(clauses, ["clause-a-2-tax-0", "clause-a-2-tax-1", "clause-a-2-tax-2", "other-a-1"])
        self.assertEqual(assignments, ["clause-a-2-tax-0", "clause-a-2-tax-1", "clause-a-2-tax-2"])

    def test_model_rule_runs_only_with_the_opt_in(self) -> None:
        engine = _sqlite_engine()
        with engine.begin() as conn:
            _ = conn.execute(
                text("UPDATE pdx.tax_clause_assignments SET model_name = 'model-new' WHERE clause_uuid LIKE 'clause-a-2%'")
            )
            self.assertEqual(_select(conn, label_model_name=None), [])
            self.assertEqual(_select(conn, label_model_name="model-new"), ["a-1"])
            self.assertEqual(_select(conn, label_model_name="model-x"), ["a-1", "a-2"])
            self.assertEqual(
                _count_agreements_with_other_model_labels(
                    conn, schema="pdx", scoped_uuids=["a-2"], label_model_name="model-new"
                ),
                0,
            )
            self.assertEqual(
                _count_agreements_with_other_model_labels(
                    conn, schema="pdx", scoped_uuids=None, label_model_name="model-new"
                ),
                1,
            )

    def test_merged_rules_keep_the_limit_and_the_order(self) -> None:
        engine = _sqlite_engine()
        with engine.begin() as conn:
            # a-2 has a section with no clause row; a-1 has labels from another model.
            _ = conn.execute(text("DELETE FROM pdx.clauses WHERE agreement_uuid = 'a-2'"))
            selected = _select_agreement_batch(
                conn,
                schema="pdx",
                agreement_batch_size=1,
                last_uuid="",
                tax_section_standard_ids=set(),
                scoped_uuids=["a-1", "a-2"],
                label_model_name="model-new",
            )
            self.assertEqual(selected, ["a-1"])
            selected = _select_agreement_batch(
                conn,
                schema="pdx",
                agreement_batch_size=1,
                last_uuid="a-1",
                tax_section_standard_ids=set(),
                scoped_uuids=["a-1", "a-2"],
                label_model_name="model-new",
            )
            self.assertEqual(selected, ["a-2"])


class TaxClauseTaxonomyTreeSqlTests(unittest.TestCase):
    def test_tree_reads_the_tax_clause_tables_in_standard_id_order(self) -> None:
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        with engine.begin() as conn:
            _ = conn.execute(text("ATTACH DATABASE ':memory:' AS pdx"))
            for level in ("l1", "l2", "l3"):
                parent = "" if level == "l1" else ", parent_id TEXT"
                _ = conn.execute(
                    text(f"CREATE TABLE pdx.tax_clause_taxonomy_{level} (standard_id TEXT, label TEXT{parent})")
                )
                # A same-named table outside the tax module must not be read.
                _ = conn.execute(text(f"CREATE TABLE pdx.taxonomy_{level} (standard_id TEXT, label TEXT{parent})"))
            _ = conn.execute(text("INSERT INTO pdx.taxonomy_l1 VALUES ('s1', 'Section tree')"))
            _ = conn.execute(text("INSERT INTO pdx.tax_clause_taxonomy_l1 VALUES ('t2', 'Tax B'), ('t1', 'Tax A')"))
            _ = conn.execute(text("INSERT INTO pdx.tax_clause_taxonomy_l2 VALUES ('t1.b', 'B', 't1'), ('t1.a', 'A', 't1')"))
            _ = conn.execute(text("INSERT INTO pdx.tax_clause_taxonomy_l3 VALUES ('t1.a.1', 'A1', 't1.a')"))

            rows = _fetch_taxonomy_json(cast(Connection, conn), "pdx")

        self.assertEqual(
            [(r["l1_standard_id"], r["l2_standard_id"], r["l3_standard_id"]) for r in rows],
            [("t1", "t1.a", "t1.a.1"), ("t1", "t1.b", None), ("t2", None, None)],
        )
        self.assertEqual(
            rows[0],
            {
                "l1_standard_id": "t1",
                "l1_label": "Tax A",
                "l2_standard_id": "t1.a",
                "l2_label": "A",
                "l3_standard_id": "t1.a.1",
                "l3_label": "A1",
            },
        )


if __name__ == "__main__":
    _ = unittest.main()
