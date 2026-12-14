# pyright: reportAny=false, reportPrivateUsage=false
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext

from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.post_asset_refresh import _END_OF_JOB_REFRESH_ASSET_NAMES, run_post_asset_refresh

_DEFS_DIR = Path(__file__).resolve().parents[1] / "src" / "etl" / "defs"


def _asset_name(node: ast.FunctionDef) -> str | None:
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        if not (isinstance(target, ast.Attribute) and target.attr == "asset"):
            continue
        if isinstance(decorator, ast.Call):
            for keyword in decorator.keywords:
                if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                    return str(keyword.value.value)
        return node.name
    return None


def _refresh_calls_outside_end_of_job_assets() -> tuple[int, list[str]]:
    """Find refresh calls that no end-of-job asset in the same module can reach."""
    call_count = 0
    unreachable: list[str] = []
    for path in sorted(_DEFS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        reachable: set[str] = set()
        pending = [
            name for name, node in functions.items() if _asset_name(node) in _END_OF_JOB_REFRESH_ASSET_NAMES
        ]
        while pending:
            name = pending.pop()
            if name in reachable:
                continue
            reachable.add(name)
            pending.extend(
                sub.id for sub in ast.walk(functions[name]) if isinstance(sub, ast.Name) and sub.id in functions
            )
        for name, node in functions.items():
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "run_post_asset_refresh":
                    call_count += 1
                    if name not in reachable:
                        unreachable.append(f"{path.name}:{sub.lineno} in {name}")
    return call_count, unreachable


class PostAssetRefreshTests(unittest.TestCase):
    def test_refresh_disabled_is_no_op(self) -> None:
        context = SimpleNamespace(asset_key=SimpleNamespace(path=["03_tagging_asset"]))
        db = SimpleNamespace(database="pdx")
        pipeline_config = SimpleNamespace(refresh=False)

        with (
            patch("etl.utils.post_asset_refresh.apply_gating") as apply_gating,
            patch("etl.utils.post_asset_refresh.refresh_summary_data") as refresh_summary_data,
        ):
            run_post_asset_refresh(
                cast(AssetExecutionContext, cast(object, context)),
                cast(DBResource, cast(object, db)),
                cast(PipelineConfig, cast(object, pipeline_config)),
            )
            apply_gating.assert_not_called()
            refresh_summary_data.assert_not_called()

    def test_refresh_enabled_runs_only_for_terminal_assets(self) -> None:
        db = SimpleNamespace(database="pdx", get_engine=lambda: SimpleNamespace(begin=lambda: None))
        pipeline_config = SimpleNamespace(refresh=True)

        class _FakeBegin:
            def __enter__(self) -> object:
                return object()

            def __exit__(self, *_exc: object) -> None:
                return None

        db = SimpleNamespace(database="pdx", get_engine=lambda: SimpleNamespace(begin=lambda: _FakeBegin()))

        for asset_name in (
            "07_taxonomy_asset",
            "10_tx_metadata_asset",
            "10-02_regular_ingest_tx_metadata_web_search_asset",
            "10-04_ingestion_cleanup_a_tx_metadata_web_search_asset",
            "10-06_ingestion_cleanup_b_tx_metadata_web_search_asset",
            "10-08_ingestion_cleanup_c_tx_metadata_web_search_asset",
            "10-10_ingestion_cleanup_d_tx_metadata_web_search_asset",
            "11_embed_sections",
        ):
            context = SimpleNamespace(asset_key=SimpleNamespace(path=[asset_name]))
            with (
                patch("etl.utils.post_asset_refresh.apply_gating") as apply_gating,
                patch("etl.utils.post_asset_refresh.refresh_summary_data") as refresh_summary_data,
            ):
                run_post_asset_refresh(
                    cast(AssetExecutionContext, cast(object, context)),
                    cast(DBResource, cast(object, db)),
                    cast(PipelineConfig, cast(object, pipeline_config)),
                )
                apply_gating.assert_called_once()
                refresh_summary_data.assert_called_once()

    def test_refresh_enabled_skips_non_terminal_assets(self) -> None:
        class _FakeBegin:
            def __enter__(self) -> object:
                return object()

            def __exit__(self, *_exc: object) -> None:
                return None

        db = SimpleNamespace(database="pdx", get_engine=lambda: SimpleNamespace(begin=lambda: _FakeBegin()))
        pipeline_config = SimpleNamespace(refresh=True)

        for asset_name in (
            "03_tagging_asset",
            "10-01_regular_ingest_tx_metadata_offline_asset",
            "10-03_ingestion_cleanup_a_tx_metadata_offline_asset",
            "10-05_ingestion_cleanup_b_tx_metadata_offline_asset",
            "10-07_ingestion_cleanup_c_tx_metadata_offline_asset",
            "10-09_ingestion_cleanup_d_tx_metadata_offline_asset",
        ):
            context = SimpleNamespace(asset_key=SimpleNamespace(path=[asset_name]))
            with (
                patch("etl.utils.post_asset_refresh.apply_gating") as apply_gating,
                patch("etl.utils.post_asset_refresh.refresh_summary_data") as refresh_summary_data,
            ):
                run_post_asset_refresh(
                    cast(AssetExecutionContext, cast(object, context)),
                    cast(DBResource, cast(object, db)),
                    cast(PipelineConfig, cast(object, pipeline_config)),
                )
                apply_gating.assert_not_called()
                refresh_summary_data.assert_not_called()

    def test_refresh_is_called_only_where_an_end_of_job_asset_reaches_it(self) -> None:
        # run_post_asset_refresh returns early for any other asset, so a call
        # elsewhere would look like a refresh but do nothing.
        call_count, unreachable = _refresh_calls_outside_end_of_job_assets()

        self.assertGreater(call_count, 0)
        self.assertEqual(unreachable, [])


if __name__ == "__main__":
    _ = unittest.main()
