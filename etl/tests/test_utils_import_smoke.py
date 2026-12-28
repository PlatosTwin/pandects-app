"""Every tracked etl.utils and etl.tools module imports cleanly, without reading .env or opening a socket."""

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
    "batch_keys",
    "billed",
    "db_env",
    "db_utils",
    "dedupe_eval_dataset",
    "gating_sql",
    "latest_sections_search",
    "llm_models",
    "logical_job_runs",
    "notices_sections",
    "openai_batch",
    "openai_responses",
    "pipeline_state_sql",
    "post_asset_refresh",
    "schema_guards",
    "sec_fetch",
    "sec_utils",
    "staging_cli",
    "section_text_search",
    "served_taxonomy",
    "sql_dialect",
    "summary_data",
    "tx_metadata_sql",
)

_TOOLS_MODULES = (
    "backfill_agreement_signatures",
    "backfill_auto_verify_edgar",
    "build_dedupe_eval_corpus",
    "eval_dedupe_similarity",
    "reader_gold",
    "section_text_search_backfill",
    "toc_validation_audit",
    "xml_builder_change_report",
)

_PACKAGES: dict[str, tuple[str, ...]] = {"utils": _UTILS_MODULES, "tools": _TOOLS_MODULES}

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
        importlib.import_module(f"etl.{name}")
        error = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    results[name] = {"error": error, "events": events[before:]}
print(json.dumps(results))
"""


def _tracked_modules(package: str) -> set[str] | None:
    repo_root = Path(__file__).resolve().parents[2]
    git = shutil.which("git")
    if git is None or not (repo_root / ".git").exists():
        return None
    completed = subprocess.run(
        [git, "ls-files", f"etl/src/etl/{package}/*.py"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    # A package counts once, by its folder name.
    return {
        Path(line).relative_to(f"etl/src/etl/{package}").with_suffix("").parts[0]
        for line in completed.stdout.split()
    }


class UtilsImportSmokeTests(unittest.TestCase):
    def test_module_list_matches_git_ls_files(self) -> None:
        for package, modules in _PACKAGES.items():
            tracked = _tracked_modules(package)
            if tracked is None:
                self.skipTest("git is not available or the repo is not a git checkout")
            listed = set(modules)
            self.assertEqual(
                listed,
                tracked,
                f"etl.{package}: tracked but not listed: {sorted(tracked - listed)}; "
                f"listed but not tracked: {sorted(listed - tracked)}",
            )

    def test_module_list_matches_the_tracked_files(self) -> None:
        src_dir = Path(__file__).resolve().parents[1] / "src" / "etl"
        for package, modules in _PACKAGES.items():
            for name in modules:
                self.assertTrue(
                    (src_dir / package / f"{name}.py").is_file()
                    or (src_dir / package / name / "__init__.py").is_file(),
                    f"{package}.{name}",
                )

    def test_modules_import_without_env_reads_or_network(self) -> None:
        dotted = [f"{package}.{name}" for package, modules in _PACKAGES.items() for name in modules]
        completed = subprocess.run(
            [sys.executable, "-c", _IMPORT_SCRIPT, json.dumps(dotted)],
            capture_output=True,
            text=True,
            check=True,
        )
        results = json.loads(completed.stdout.strip().splitlines()[-1])

        for name in dotted:
            with self.subTest(module=name):
                self.assertEqual(results[name], {"error": None, "events": []})


if __name__ == "__main__":
    _ = unittest.main()
