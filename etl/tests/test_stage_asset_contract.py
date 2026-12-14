# pyright: reportAny=false, reportPrivateUsage=false
"""Names that link logical runs, Dagster assets and the end-of-job refresh.

These tests only build the Dagster definitions; they never materialize an asset.
"""

import ast
import unittest
from pathlib import Path

import etl.defs
from etl.defs.jobs import defs
from etl.utils.logical_job_runs import MANAGED_JOB_STAGE_SEQUENCE, normalize_managed_stage_name
from etl.utils.post_asset_refresh import _END_OF_JOB_REFRESH_ASSET_NAMES


def _stage_name_literals() -> set[str]:
    defs_dir = Path(next(iter(etl.defs.__path__)))
    literals: set[str] = set()
    for path in sorted(defs_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.keyword) or node.arg != "stage_name":
                continue
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                literals.add(node.value.value)
    return literals


class StageAssetContractTests(unittest.TestCase):
    def test_end_of_job_refresh_names_are_real_assets(self) -> None:
        repo = defs.get_repository_def()
        asset_keys = {key.path[-1] for key in repo.asset_graph.get_all_asset_keys()}

        self.assertLessEqual(_END_OF_JOB_REFRESH_ASSET_NAMES, asset_keys)

    def test_each_managed_stage_is_a_step_of_its_job(self) -> None:
        repo = defs.get_repository_def()

        for job_name, stage_sequence in MANAGED_JOB_STAGE_SEQUENCE.items():
            with self.subTest(job_name=job_name):
                job = repo.get_job(job_name)
                # The failure hook records context.step_key, which is the op name.
                step_stages = {
                    normalize_managed_stage_name(node_def.name)
                    for node_def in job.graph.node_defs
                }
                self.assertEqual(step_stages, set(stage_sequence))

    def test_stage_name_literals_in_defs_are_managed_stages(self) -> None:
        known_stages = {
            stage for stage_sequence in MANAGED_JOB_STAGE_SEQUENCE.values() for stage in stage_sequence
        }
        literals = _stage_name_literals()

        self.assertEqual(
            literals,
            known_stages,
            f"missing from defs: {sorted(known_stages - literals)}; "
            f"unknown in defs: {sorted(literals - known_stages)}",
        )


if __name__ == "__main__":
    _ = unittest.main()
