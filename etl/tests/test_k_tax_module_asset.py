"""Scoped regular_ingest tax-module resume guards."""
# pyright: reportAny=false, reportPrivateUsage=false

import re
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, MagicMock, patch

from dagster import AssetExecutionContext
from sqlalchemy.engine import Connection

from etl.defs.k_tax_module_asset import (
    TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH,
    _chunk_agreement_uuids,
    _fetch_tax_clause_uuids_by_agreement,
    _run_tax_module_for_agreements,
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
from etl.utils.batch_keys import agreement_batch_key
from fakes import FakeOpenAIShell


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
                return_value=FakeOpenAIShell(files=_FakeBatchFiles(), batches=_FakeBatchAPI()),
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

        client = FakeOpenAIShell(files=_RecordingBatchFiles(), batches=_RecordingBatchAPI())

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
                log = MagicMock()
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
                log.info.assert_called_once_with(
                    "%s: skipping tax taxonomy because enable_tax_taxonomy=false.",
                    log_prefix,
                )

    def test_runs_tax_module_unchanged_when_enabled(self) -> None:
        for asset_def, log_prefix in self.ASSETS:
            with self.subTest(asset=log_prefix):
                context = SimpleNamespace(log=_FakeLog())
                db = _FakeDB()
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


class _StoreResult:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def mappings(self) -> "_StoreResult":
        return self

    def fetchall(self) -> list[dict[str, object]]:
        return self._rows


class _StoreConn:
    def __init__(self, store: "_TaxStore") -> None:
        self._store = store
        self.pending: list[tuple[object, ...]] = []

    def execute(self, statement: object, params: dict[str, object]) -> _StoreResult:
        sql = str(statement)
        assert "SELECT agreement_uuid, clause_uuid" in sql and "module = 'tax'" in sql, sql
        agreement_uuids = cast(tuple[str, ...], params["agreement_uuids"])
        clause_uuids_by_agreement = self._store.clause_uuids_by_agreement()
        return _StoreResult(
            [
                {"agreement_uuid": agreement_uuid, "clause_uuid": clause_uuid}
                for agreement_uuid in agreement_uuids
                for clause_uuid in sorted(clause_uuids_by_agreement.get(agreement_uuid, set()))
            ]
        )


class _StoreBegin:
    def __init__(self, store: "_TaxStore") -> None:
        self._store = store
        self._conn = _StoreConn(store)

    def __enter__(self) -> _StoreConn:
        return self._conn

    def __exit__(self, exc_type: object, *_exc: object) -> None:
        if exc_type is None:
            self._store.committed.extend(self._conn.pending)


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

    def get_engine(self) -> "_TaxStore":
        return self

    def begin(self) -> _StoreBegin:
        return _StoreBegin(self)

    def clause_uuids_by_agreement(self) -> dict[str, set[str]]:
        state: dict[str, set[str]] = {}
        for op in self.committed:
            if op[0] == "clauses":
                for agreement_uuid in cast(tuple[str, ...], op[1]):
                    state[agreement_uuid] = set()
                for clause_uuid in cast(tuple[str, ...], op[2]):
                    agreement_uuid = clause_uuid.removeprefix("clause-").rsplit("-", 1)[0]
                    state[agreement_uuid].add(clause_uuid)
        return state

    def unapplied_batches(self) -> list[dict[str, object]]:
        batches: dict[str, dict[str, object]] = {}
        for op in self.committed:
            if op[0] == "batch":
                batches[str(op[1])] = {
                    "batch_id": op[1],
                    "batch_key": op[2],
                    "request_total": op[3],
                    "completion_window": "24h",
                    "model_name": "gpt-5.4-mini",
                }
            elif op[0] == "applied":
                _ = batches.pop(str(op[1]))
        return list(batches.values())

    def select(self, *, last_uuid: str, limit: int, scoped_uuids: list[str] | None) -> list[str]:
        # Same rule as _select_agreement_batch: a section that matches the SQL filter (every
        # fixture section does) and has no tax clause row.
        clause_uuids = set[str]().union(*self.clause_uuids_by_agreement().values())
        selected = [
            agreement_uuid
            for agreement_uuid, rows in sorted(self.sections.items())
            if agreement_uuid > last_uuid
            and (scoped_uuids is None or agreement_uuid in scoped_uuids)
            and any(f"clause-{row['section_uuid']}" not in clause_uuids for row in rows)
        ]
        return selected[:limit]


class _RecordingOpenAI:
    def __init__(self, name: str, *, fail_on_batch_create: int | None = None) -> None:
        self._name = name
        self.uploaded_clause_uuids: list[list[str]] = []
        self.created_batch_ids: list[str] = []
        self._fail_on_batch_create = fail_on_batch_create
        self.shell = FakeOpenAIShell(
            files=SimpleNamespace(create=self._create_file),
            batches=SimpleNamespace(create=self._create_batch),
        )

    def _create_file(self, *, purpose: str, file: object) -> object:
        _ = purpose
        payload = cast(bytes, getattr(file, "getvalue")()).decode("utf-8")
        self.uploaded_clause_uuids.append(sorted(re.findall(r"Clause UUID: ([^.]+)\.", payload)))
        return SimpleNamespace(id=f"file-{len(self.uploaded_clause_uuids)}")

    def _create_batch(self, *, input_file_id: str, endpoint: str, completion_window: str) -> object:
        _ = endpoint
        _ = completion_window
        if len(self.created_batch_ids) + 1 == self._fail_on_batch_create:
            raise RuntimeError("batch create failed")
        batch_id = f"{self._name}-batch-{len(self.created_batch_ids) + 1}"
        self.created_batch_ids.append(batch_id)
        return SimpleNamespace(
            id=batch_id,
            status="validating",
            input_file_id=input_file_id,
            output_file_id=None,
            error_file_id=None,
        )


class _TaxRun:
    """One run of a tax-module caller against a _TaxStore and a fake OpenAI client."""

    def __init__(self, store: _TaxStore, client: _RecordingOpenAI, *, single_batch: bool = True) -> None:
        self.store = store
        self.client = client
        self.resumed_batch_ids: list[str] = []
        self.stage_completed_calls = 0
        self.pipeline_config = cast(
            PipelineConfig,
            cast(
                object,
                SimpleNamespace(
                    tax_module_agreement_batch_size=25,
                    tax_module_llm_clauses_per_request=1,
                    tax_module_llm_model="gpt-5.4-mini",
                    enable_tax_taxonomy=True,
                    resume_openai_batches=True,
                    runs_single_batch=lambda: single_batch,
                ),
            ),
        )

    def _select(self, _conn: object, **kwargs: object) -> list[str]:
        return self.store.select(
            last_uuid=str(kwargs["last_uuid"]),
            limit=cast(int, kwargs["agreement_batch_size"]),
            scoped_uuids=cast(list[str] | None, kwargs["scoped_uuids"]),
        )

    def _fetch_sections(self, _conn: object, *, schema: str, agreement_uuids: list[str]) -> list[dict[str, object]]:
        _ = schema
        return [row for agreement_uuid in agreement_uuids for row in self.store.sections[agreement_uuid]]

    def _fetch_unapplied(self, _conn: object, _schema: str, *, batch_key: str | None = None) -> dict[str, object] | None:
        for batch in self.store.unapplied_batches():
            if batch_key is None or batch["batch_key"] == batch_key:
                return batch
        return None

    def _resume(self, _context: object, *, engine: _TaxStore, batch_row: dict[str, object], **_kwargs: object) -> None:
        self.resumed_batch_ids.append(str(batch_row["batch_id"]))
        with engine.begin() as conn:
            conn.pending.append(("applied", batch_row["batch_id"]))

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

    @staticmethod
    def _upsert_batch(conn: _StoreConn, _schema: str, *, batch: SimpleNamespace, request_total: int, batch_key: str, **_kwargs: object) -> None:
        conn.pending.append(("batch", batch.id, batch_key, request_total))

    def _mark_stage_completed(self, **_kwargs: object) -> None:
        self.stage_completed_calls += 1

    def call(self, asset_def: object, scope: list[str] | None) -> list[str]:
        decorated_fn = getattr(cast(object, getattr(asset_def, "op").compute_fn), "decorated_fn")
        args: list[object] = [
            cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_FakeLog()))),
            cast(DBResource, cast(object, self.store)),
            self.pipeline_config,
        ]
        if scope is not None:
            args.append(scope)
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
            patch("etl.defs.k_tax_module_asset._upsert_tax_module_batch_row", side_effect=self._upsert_batch),
            patch("etl.defs.k_tax_module_asset._fetch_unapplied_tax_module_batch", side_effect=self._fetch_unapplied),
            patch("etl.defs.k_tax_module_asset._resume_and_apply_tax_module_batch", side_effect=self._resume),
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
        ):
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


if __name__ == "__main__":
    _ = unittest.main()
