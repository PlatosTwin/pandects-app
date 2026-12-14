"""Every tracked etl.utils module imports cleanly, without reading .env or opening a socket."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

# Listed by name: the owner keeps git-ignored local scripts in the same folder,
# and this test must not import them.
_UTILS_MODULES = (
    "agreement_signature_store",
    "backfill_agreement_signatures",
    "backfill_auto_verify_edgar",
    "batch_keys",
    "build_dedupe_eval_corpus",
    "db_env",
    "db_utils",
    "dedupe_eval_dataset",
    "eval_dedupe_similarity",
    "latest_sections_search",
    "logical_job_runs",
    "openai_batch",
    "pipeline_state_sql",
    "post_asset_refresh",
    "reader_gold",
    "run_config",
    "schema_guards",
    "sec_utils",
    "section_text_search",
    "section_text_search_backfill",
    "summary_data",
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


class UtilsImportSmokeTests(unittest.TestCase):
    def test_module_list_matches_the_tracked_files(self) -> None:
        utils_dir = Path(__file__).resolve().parents[1] / "src" / "etl" / "utils"
        for name in _UTILS_MODULES:
            self.assertTrue((utils_dir / f"{name}.py").is_file(), name)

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
