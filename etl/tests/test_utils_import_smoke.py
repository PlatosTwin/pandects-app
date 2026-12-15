"""Every tracked etl.utils module imports cleanly, without reading .env or opening a socket."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

# Listed by name: the owner keeps git-ignored local scripts in the same folder,
# and this test must not import them.
_UTILS_MODULES = (
    "agreement_delete",
    "agreement_signature_store",
    "backfill_agreement_signatures",
    "backfill_auto_verify_edgar",
    "batch_keys",
    "billed",
    "build_dedupe_eval_corpus",
    "db_env",
    "db_utils",
    "dedupe_eval_dataset",
    "eval_dedupe_similarity",
    "gating_sql",
    "latest_sections_search",
    "llm_models",
    "logical_job_runs",
    "openai_batch",
    "pipeline_state_sql",
    "post_asset_refresh",
    "reader_gold",
    "schema_guards",
    "sec_fetch",
    "sec_utils",
    "staging_cli",
    "section_text_search",
    "section_text_search_backfill",
    "sql_dialect",
    "summary_data",
    "taxonomy_tree_sql",
    "toc_validation_audit",
    "xml_builder_change_report",
)

# Runs in a child process because an audit hook cannot be removed once added.
_IMPORT_SCRIPT = """
import importlib
import json
import sys

events = []

def _hook(event, args):
    if event == "open" and args and isinstance(args[0], str) and args[0].endswith(".env"):
        events.append(f"open {args[0]}")
    elif event in ("socket.connect", "socket.getaddrinfo"):
        events.append(event)

sys.addaudithook(_hook)
results = {}
for name in json.loads(sys.argv[1]):
    before = len(events)
    try:
        importlib.import_module(f"etl.utils.{name}")
        error = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    results[name] = {"error": error, "events": events[before:]}
print(json.dumps(results))
"""


def _tracked_utils_modules() -> set[str] | None:
    repo_root = Path(__file__).resolve().parents[2]
    git = shutil.which("git")
    if git is None or not (repo_root / ".git").exists():
        return None
    completed = subprocess.run(
        [git, "ls-files", "etl/src/etl/utils/*.py"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    # A package counts once, by its folder name.
    return {
        Path(line).relative_to("etl/src/etl/utils").with_suffix("").parts[0]
        for line in completed.stdout.split()
    }


class UtilsImportSmokeTests(unittest.TestCase):
    def test_module_list_matches_git_ls_files(self) -> None:
        tracked = _tracked_utils_modules()
        if tracked is None:
            self.skipTest("git is not available or the repo is not a git checkout")
        listed = set(_UTILS_MODULES)
        self.assertEqual(
            listed,
            tracked,
            f"tracked but not listed: {sorted(tracked - listed)}; "
            f"listed but not tracked: {sorted(listed - tracked)}",
        )

    def test_module_list_matches_the_tracked_files(self) -> None:
        utils_dir = Path(__file__).resolve().parents[1] / "src" / "etl" / "utils"
        for name in _UTILS_MODULES:
            self.assertTrue(
                (utils_dir / f"{name}.py").is_file() or (utils_dir / name / "__init__.py").is_file(),
                name,
            )

    def test_modules_import_without_env_reads_or_network(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-c", _IMPORT_SCRIPT, json.dumps(list(_UTILS_MODULES))],
            capture_output=True,
            text=True,
            check=True,
        )
        results = json.loads(completed.stdout.strip().splitlines()[-1])

        for name in _UTILS_MODULES:
            with self.subTest(module=name):
                self.assertEqual(results[name], {"error": None, "events": []})


if __name__ == "__main__":
    _ = unittest.main()
