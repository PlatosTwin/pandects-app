"""Scoped regular_ingest resume guards."""
# pyright: reportAny=false

import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, patch

from dagster import AssetExecutionContext

from etl.defs.a_staging_asset import regular_ingest_staging_asset
from etl.defs.b_pre_processing_asset import regular_ingest_pre_processing_asset
from etl.defs.c_tagging_asset import regular_ingest_tagging_asset
from etl.defs.e_reconcile_tags import ingestion_cleanup_b_reconcile_tags, regular_ingest_reconcile_tags
from etl.defs.f_xml_asset import regular_ingest_xml_asset, regular_ingest_xml_verify_asset
from etl.defs.f_xml_repair_cycle_asset import (
    ingestion_cleanup_b_post_repair_build_xml_asset,
    ingestion_cleanup_b_post_repair_verify_xml_asset,
    regular_ingest_post_repair_build_xml_asset,
    regular_ingest_post_repair_verify_xml_asset,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.logical_job_runs import MANAGED_JOB_STAGE_SEQUENCE


class _FakeLog:
    def info(self, *_args: object, **_kwargs: object) -> None:
        return None

    def warning(self, *_args: object, **_kwargs: object) -> None:
        return None


class _FakeResult:
    def __init__(self, *, rows: list[dict[str, object]] | None = None) -> None:
        self._rows = rows or []

    class _Scalars:
        def __init__(self, values: list[object]) -> None:
            self._values = values

        def all(self) -> list[object]:
            return self._values

    def mappings(self) -> "_FakeResult":
        return self

    def fetchall(self) -> list[dict[str, object]]:
        return self._rows

    def scalars(self) -> "_FakeResult._Scalars":
        values = [next(iter(row.values()), None) for row in self._rows]
        return _FakeResult._Scalars(values)


class _FakeConn:
    def execute(self, statement: object, _params: dict[str, object] | None = None) -> _FakeResult:
        sql = str(statement)
        if "AND status = 'verified'" in sql:
            return _FakeResult(rows=[])
        if "latest ai_repair_attempted XML rows" in sql:
            return _FakeResult(rows=[])
        if "latest=1, and ai_repair_attempted=0" in sql:
            return _FakeResult(rows=[])
        if "canonical_post_repair_build_queue_sql" in sql:
            return _FakeResult(rows=[])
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


class _StageBodyRan(Exception):
    pass


_REGULAR_REPAIR_STAGES = (
    ("regular_ingest_reconcile_tags", regular_ingest_reconcile_tags, ingestion_cleanup_b_reconcile_tags),
    (
        "regular_ingest_post_repair_build_xml",
        regular_ingest_post_repair_build_xml_asset,
        ingestion_cleanup_b_post_repair_build_xml_asset,
    ),
    (
        "regular_ingest_post_repair_verify_xml",
        regular_ingest_post_repair_verify_xml_asset,
        ingestion_cleanup_b_post_repair_verify_xml_asset,
    ),
)


class _CountingDB(_FakeDB):
    def __init__(self) -> None:
        super().__init__()
        self.engine_requests = 0

    def get_engine(self) -> _FakeEngine:
        self.engine_requests += 1
        return super().get_engine()


def _logical_run_with_completed(job_name: str, failed_stage: str) -> dict[str, object]:
    """An active logical run that completed every stage before failed_stage."""
    stage_sequence = MANAGED_JOB_STAGE_SEQUENCE[job_name]
    completed = list(stage_sequence[: stage_sequence.index(failed_stage)])
    return {
        "logical_run_id": "logical-run-1",
        "current_stage": completed[-1] if completed else None,
        "completed_stages": completed,
    }


def _run_stage_on_resume(asset: object, active_run: dict[str, object]) -> dict[str, object]:
    """Run one repair-cycle asset against a resumed logical run and record its side effects."""
    db = _CountingDB()
    with (
        patch("etl.utils.logical_job_runs.load_active_logical_run", return_value=active_run),
        patch("etl.defs.e_reconcile_tags._reconcile_tags_for_requests", side_effect=_StageBodyRan),
        patch("etl.defs.f_xml_repair_cycle_asset.load_active_scope_for_job", side_effect=_StageBodyRan),
        patch("etl.defs.f_xml_repair_cycle_asset._oai_client") as oai_client,
        patch("etl.utils.logical_job_runs.mark_logical_run_stage_completed") as wrapper_mark,
        patch("etl.defs.f_xml_repair_cycle_asset.mark_logical_run_stage_completed") as asset_mark,
    ):
        decorated_fn = getattr(getattr(asset, "op").compute_fn, "decorated_fn")
        try:
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_FakeLog()))),
                cast(DBResource, cast(object, db)),
                PipelineConfig(),
                ["agreement-1"],
            )
            ran = False
        except _StageBodyRan:
            result = None
            ran = True
    return {
        "ran": ran,
        "result": result,
        "engine_requests": db.engine_requests,
        "marks": wrapper_mark.call_count + asset_mark.call_count,
        "openai_clients": oai_client.call_count,
    }


class RegularIngestScopeResumeTests(unittest.TestCase):
    def test_regular_ingest_staging_skips_when_stage_already_completed(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = PipelineConfig()

        with (
            patch(
                "etl.defs.a_staging_asset.start_or_resume_logical_run",
                return_value=SimpleNamespace(agreement_uuids=["agreement-1"], resumed_existing=True),
            ),
            patch(
                "etl.defs.a_staging_asset.should_skip_managed_stage",
                return_value=(True, "regular_ingest_tx_metadata_offline"),
            ),
            patch(
                "etl.defs.a_staging_asset._run_staging",
                side_effect=AssertionError("regular_ingest_staging_asset should not restage a resumed run"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_staging_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
            )

        self.assertEqual(result, ["agreement-1"])

    def test_regular_ingest_pre_processing_skips_pre_gating_for_empty_scope(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = PipelineConfig()
        classifier_model = cast(object, SimpleNamespace())
        review_model = cast(object, SimpleNamespace())

        with (
            patch.object(PipelineConfig, "is_pre_processing_cleanup_mode", return_value=False),
            patch("etl.defs.b_pre_processing_asset.start_or_resume_logical_run", return_value=None),
            patch("etl.utils.logical_job_runs.should_skip_managed_stage", return_value=(False, None)),
            patch(
                "etl.defs.b_pre_processing_asset.run_pre_asset_gating",
                side_effect=AssertionError("regular_ingest_pre_processing_asset should not gate an empty staged scope"),
            ),
            patch("etl.utils.logical_job_runs.mark_logical_run_stage_completed", return_value=None) as mark_stage,
        ):
            decorated_fn = getattr(cast(object, regular_ingest_pre_processing_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                classifier_model,
                review_model,
                pipeline_config,
                [],
            )

        self.assertEqual(result, [])
        mark_stage.assert_called_once_with(
            context=ANY,
            db=ANY,
            job_name="regular_ingest",
            stage_name="regular_ingest_pre_processing",
        )

    def test_regular_ingest_pre_processing_skips_completed_stage(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = PipelineConfig()
        classifier_model = cast(object, SimpleNamespace())
        review_model = cast(object, SimpleNamespace())

        with (
            patch.object(PipelineConfig, "is_pre_processing_cleanup_mode", return_value=False),
            patch(
                "etl.defs.b_pre_processing_asset.start_or_resume_logical_run",
                return_value=SimpleNamespace(agreement_uuids=["agreement-1"], resumed_existing=True),
            ),
            patch(
                "etl.utils.logical_job_runs.should_skip_managed_stage",
                return_value=(True, "regular_ingest_tx_metadata_offline"),
            ),
            patch(
                "etl.defs.b_pre_processing_asset._run_pre_processing_from_scratch",
                side_effect=AssertionError("regular_ingest_pre_processing_asset should skip completed stage work"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_pre_processing_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                classifier_model,
                review_model,
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, ["agreement-1"])

    def test_regular_ingest_tagging_skips_completed_stage(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = PipelineConfig()
        tagging_model = cast(object, SimpleNamespace())

        with (
            patch("etl.defs.c_tagging_asset.load_active_scope_for_job", return_value=["agreement-1"]),
            patch(
                "etl.utils.logical_job_runs.should_skip_managed_stage",
                return_value=(True, "regular_ingest_tx_metadata_offline"),
            ),
            patch(
                "etl.defs.c_tagging_asset._run_tagging_for_agreements",
                side_effect=AssertionError("regular_ingest_tagging_asset should skip completed stage work"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_tagging_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                tagging_model,
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, ["agreement-1"])

    def test_regular_ingest_xml_build_skips_completed_stage(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = PipelineConfig()

        with (
            patch("etl.defs.f_xml_asset.load_active_scope_for_job", return_value=["agreement-1"]),
            patch(
                "etl.utils.logical_job_runs.should_skip_managed_stage",
                return_value=(True, "regular_ingest_tx_metadata_offline"),
            ),
            patch(
                "etl.defs.f_xml_asset._run_xml_build_for_agreements",
                side_effect=AssertionError("regular_ingest_xml_asset should skip completed stage work"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_xml_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, ["agreement-1"])

    def test_regular_ingest_xml_verify_does_not_resume_unrelated_stranded_batch(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = cast(
            PipelineConfig,
            cast(object, SimpleNamespace(xml_agreement_batch_size=10, resume_openai_batches=True, xml_enable_llm_verification=True)),
        )

        with (
            patch("etl.defs.f_xml_asset._oai_client", return_value=SimpleNamespace()),
            patch("etl.defs.f_xml_asset.assert_tables_exist", return_value=None),
            patch(
                "etl.defs.f_xml_asset.load_active_scope_for_job",
                side_effect=_fallback_scope,
            ),
            patch("etl.defs.f_xml_asset.load_active_logical_run", return_value=None),
            patch("etl.defs.f_xml_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.f_xml_asset.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.f_xml_asset._fetch_unpulled_xml_verify_batch",
                side_effect=AssertionError("regular_ingest_xml_verify_asset should not inspect unrelated stranded batches"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_xml_verify_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, [])

    def test_regular_ingest_post_repair_build_does_not_defer_for_unrelated_verify_batch(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = cast(
            PipelineConfig,
            cast(object, SimpleNamespace(xml_agreement_batch_size=10, resume_openai_batches=True, xml_enable_llm_verification=True)),
        )

        with (
            patch("etl.defs.f_xml_repair_cycle_asset.should_skip_managed_stage", return_value=(False, None)),
            patch(
                "etl.defs.f_xml_repair_cycle_asset.load_active_scope_for_job",
                side_effect=_fallback_scope,
            ),
            patch("etl.defs.f_xml_repair_cycle_asset.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.f_xml_repair_cycle_asset._fetch_unpulled_xml_verify_batch",
                side_effect=AssertionError("regular_ingest_post_repair_build_xml_asset should not be blocked by unrelated verify batches"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_post_repair_build_xml_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, [])

    def test_regular_ingest_post_repair_verify_does_not_resume_unrelated_stranded_batch(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(log=_FakeLog())
        pipeline_config = cast(
            PipelineConfig,
            cast(object, SimpleNamespace(xml_agreement_batch_size=10, resume_openai_batches=True, xml_enable_llm_verification=True)),
        )

        with (
            patch("etl.defs.f_xml_repair_cycle_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.f_xml_repair_cycle_asset._oai_client", return_value=SimpleNamespace()),
            patch("etl.defs.f_xml_repair_cycle_asset.assert_tables_exist", return_value=None),
            patch(
                "etl.defs.f_xml_repair_cycle_asset.load_active_scope_for_job",
                side_effect=_fallback_scope,
            ),
            patch("etl.defs.f_xml_repair_cycle_asset.load_active_logical_run", return_value=None),
            patch("etl.defs.f_xml_repair_cycle_asset.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.f_xml_repair_cycle_asset._fetch_unpulled_xml_verify_batch",
                side_effect=AssertionError("regular_ingest_post_repair_verify_xml_asset should not inspect unrelated stranded batches"),
            ),
        ):
            decorated_fn = getattr(cast(object, regular_ingest_post_repair_verify_xml_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                pipeline_config,
                ["agreement-1"],
            )

        self.assertEqual(result, [])

    def test_regular_ingest_repair_cycle_stages_skip_when_completed_on_resume(self) -> None:
        later_failure = _logical_run_with_completed("regular_ingest", "regular_ingest_sections_from_repair_xml")
        for stage_name, asset, sibling_asset in _REGULAR_REPAIR_STAGES:
            with self.subTest(stage_name=stage_name):
                outcome = _run_stage_on_resume(asset, later_failure)
                self.assertEqual(
                    outcome,
                    {"ran": False, "result": [], "engine_requests": 0, "marks": 0, "openai_clients": 0},
                )
                sibling_outcome = _run_stage_on_resume(
                    sibling_asset,
                    _logical_run_with_completed("ingestion_cleanup_b", "ingestion_cleanup_b_sections_from_repair_xml"),
                )
                self.assertEqual(outcome, sibling_outcome)

    def test_regular_ingest_repair_cycle_stages_run_when_not_completed(self) -> None:
        for stage_name, asset, _sibling_asset in _REGULAR_REPAIR_STAGES:
            with self.subTest(stage_name=stage_name):
                outcome = _run_stage_on_resume(asset, _logical_run_with_completed("regular_ingest", stage_name))
                self.assertTrue(outcome["ran"])
                self.assertEqual(outcome["marks"], 0)

    def test_regular_ingest_resume_after_later_failure_skips_exactly_the_completed_stages(self) -> None:
        stage_names = [stage_name for stage_name, _asset, _sibling in _REGULAR_REPAIR_STAGES]
        for failed_stage in (*stage_names, "regular_ingest_sections_from_repair_xml"):
            with self.subTest(failed_stage=failed_stage):
                active_run = _logical_run_with_completed("regular_ingest", failed_stage)
                completed = cast(list[str], active_run["completed_stages"])
                ran = [
                    stage_name
                    for stage_name, asset, _sibling in _REGULAR_REPAIR_STAGES
                    if _run_stage_on_resume(asset, active_run)["ran"]
                ]
                self.assertEqual(ran, [stage_name for stage_name in stage_names if stage_name not in completed])

if __name__ == "__main__":
    _ = unittest.main()
