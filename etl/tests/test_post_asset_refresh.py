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


def _body_nodes(node: ast.FunctionDef) -> list[ast.AST]:
    # Body only: decorators such as ins={...: AssetIn(key=other_asset.key)} and
    # default arguments name other functions without calling them.
    return [sub for statement in node.body for sub in ast.walk(statement)]


def _refresh_lines(node: ast.FunctionDef) -> list[int]:
    return [
        sub.lineno
        for sub in _body_nodes(node)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "run_post_asset_refresh"
    ]


def _reachable(functions: dict[str, ast.FunctionDef], start: str) -> set[str]:
    reachable: set[str] = set()
    pending = [start]
    while pending:
        name = pending.pop()
        if name in reachable:
            continue
        reachable.add(name)
        pending.extend(
            sub.id for sub in _body_nodes(functions[name]) if isinstance(sub, ast.Name) and sub.id in functions
        )
    return reachable


def _defs_modules() -> list[tuple[str, dict[str, ast.FunctionDef]]]:
    modules: list[tuple[str, dict[str, ast.FunctionDef]]] = []
    for path in sorted(_DEFS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules.append((path.name, {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}))
    return modules


def _refresh_calls_outside_end_of_job_assets() -> tuple[int, list[str]]:
    """Find refresh calls that no end-of-job asset in the same module can reach."""
    call_count = 0
    unreachable: list[str] = []
    for module_name, functions in _defs_modules():
        reachable: set[str] = set()
        for name, node in functions.items():
            if _asset_name(node) in _END_OF_JOB_REFRESH_ASSET_NAMES:
                reachable |= _reachable(functions, name)
        for name, node in functions.items():
            for lineno in _refresh_lines(node):
                call_count += 1
                if name not in reachable:
                    unreachable.append(f"{module_name}:{lineno} in {name}")
    return call_count, unreachable


# Returns that leave without a refresh today: the resume skip and the empty
# target scope of the web-search stage. Giving them a refresh would change behavior.
_EXITS_WITHOUT_REFRESH = {"_run_managed_tx_metadata_web_search_asset": 2}


def _is_refresh(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == "run_post_asset_refresh"
    )


def _uncovered_returns(statements: list[ast.stmt], covered: bool) -> int:
    """Count return statements with no refresh call earlier in their block or an enclosing one."""
    count = 0
    for index, statement in enumerate(statements):
        statement_covered = covered or any(_is_refresh(earlier) for earlier in statements[:index])
        if isinstance(statement, ast.Return) and not statement_covered:
            count += 1
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        blocks: list[list[ast.stmt]] = []
        for field in ("body", "orelse", "finalbody"):
            block = getattr(statement, field, None)
            if isinstance(block, list):
                blocks.append(cast(list[ast.stmt], block))
        blocks.extend(handler.body for handler in getattr(statement, "handlers", []))
        if isinstance(statement, ast.Match):
            blocks.extend(case.body for case in statement.cases)
        count += sum(_uncovered_returns(block, statement_covered) for block in blocks)
    return count


def _end_of_job_refresh_gaps() -> tuple[set[str], list[str]]:
    """Find end-of-job assets that reach no refresh call, and refresh functions with an uncovered exit."""
    found: set[str] = set()
    gaps: list[str] = []
    for module_name, functions in _defs_modules():
        for name, node in functions.items():
            asset_name = _asset_name(node)
            if asset_name not in _END_OF_JOB_REFRESH_ASSET_NAMES:
                continue
            found.add(asset_name)
            refresh_functions = [reached for reached in _reachable(functions, name) if _refresh_lines(functions[reached])]
            if not refresh_functions:
                gaps.append(f"{asset_name} reaches no refresh call")
            for reached in sorted(refresh_functions):
                body = functions[reached].body
                uncovered = _uncovered_returns(body, covered=False)
                if not isinstance(body[-1], ast.Return) and not any(_is_refresh(statement) for statement in body):
                    uncovered += 1
                if uncovered != _EXITS_WITHOUT_REFRESH.get(reached, 0):
                    gaps.append(f"{module_name}:{reached} has {uncovered} exits without a refresh")
    return found, sorted(set(gaps))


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

    def test_every_end_of_job_asset_refreshes_before_it_returns(self) -> None:
        found, gaps = _end_of_job_refresh_gaps()

        self.assertEqual(found, _END_OF_JOB_REFRESH_ASSET_NAMES)
        self.assertEqual(gaps, [])


if __name__ == "__main__":
    _ = unittest.main()
