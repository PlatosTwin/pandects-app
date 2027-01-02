# pyright: reportAny=false, reportPrivateUsage=false
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection

from etl.agent import cli
from etl.agent.runtime import WriterBusyError
from etl.agent.steps import StepResult


def _main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = cli.main(argv)
        except SystemExit as exc:  # argparse usage errors
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


class UuidFileTests(unittest.TestCase):
    def test_reads_lines_comments_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lines = Path(tmp) / "u.txt"
            _ = lines.write_text("a-1\n\n# note\na-2  # trailing\n")
            self.assertEqual(cli.read_uuid_file(lines), ["a-1", "a-2"])
            as_json = Path(tmp) / "u.json"
            _ = as_json.write_text('["a-3", " a-4 "]')
            self.assertEqual(cli.read_uuid_file(as_json), ["a-3", "a-4"])
            bad = Path(tmp) / "bad.json"
            _ = bad.write_text('[{"uuid": "a"}]')
            with self.assertRaises(ValueError):
                _ = cli.read_uuid_file(bad)


class StepCommandTests(unittest.TestCase):
    def _run(self, argv: list[str], result: StepResult | Exception) -> tuple[int, str, str, dict[str, Any]]:
        seen: dict[str, Any] = {}

        def fake_run_step(_runtime: object, step: str, uuids: list[str], **kwargs: Any) -> StepResult:
            seen.update(step=step, uuids=list(uuids), **kwargs)
            if isinstance(result, Exception):
                raise result
            return result

        runtime = fake_runtime(RecordingConnection(lambda _sql, _params: FakeResult([("s-1",), ("s-2",)])))
        with (
            patch.object(cli, "build_runtime", return_value=runtime),
            patch("etl.agent.steps.run_step", fake_run_step),
            patch("etl.agent.steps.queued_uuids", return_value=["q-1"]),
        ):
            code, out, err = _main(argv)
        return code, out, err, seen

    def test_a_scope_is_required(self) -> None:
        code, _, err, _ = self._run(["step", "tagging"], StepResult("tagging", True, 0))
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("--uuids", err)

    def test_dry_run_is_the_default(self) -> None:
        code, out, _, seen = self._run(["step", "tagging", "--uuids", "b, a,a"], StepResult("tagging", True, 2))
        self.assertEqual(code, cli.EXIT_OK)
        self.assertTrue(seen["dry_run"])
        self.assertEqual(seen["uuids"], ["a", "b"])
        self.assertTrue(json.loads(out.split("RESULT ", 1)[1])["dry_run"])

    def test_apply_runs_and_a_failure_sets_the_exit_code(self) -> None:
        result = StepResult("sections", False, 2, done=["a"], failed={"b": "boom"})
        code, out, _, seen = self._run(["step", "sections", "--uuids", "a,b", "--apply", "--wait-lock", "30"], result)
        self.assertEqual(code, cli.EXIT_FAILED)
        self.assertFalse(seen["dry_run"])
        self.assertEqual(seen["wait_lock_seconds"], 30)
        self.assertEqual(json.loads(out.split("RESULT ", 1)[1])["failed"], {"b": "boom"})

    def test_a_step_that_stopped_early_has_its_own_exit_code(self) -> None:
        result = StepResult("sections", False, 2, done=["a"], failed={"b": "not run: lock lost"}, aborted="lock lost")
        code, out, _, _ = self._run(["step", "sections", "--uuids", "a,b", "--apply"], result)
        self.assertEqual(code, cli.EXIT_ABORTED)
        self.assertEqual(json.loads(out.split("RESULT ", 1)[1])["aborted"], "lock lost")

    def test_since_selects_by_ingested_date(self) -> None:
        _, _, _, seen = self._run(["step", "tagging", "--since", "2026-12-13"], StepResult("tagging", True, 2))
        self.assertEqual(seen["uuids"], ["s-1", "s-2"])

    def test_the_backlog_is_pulled_only_with_all_queued(self) -> None:
        _, _, _, seen = self._run(["step", "tagging", "--all-queued"], StepResult("tagging", True, 1))
        self.assertEqual(seen["uuids"], ["q-1"])

    def test_result_file_holds_the_full_result(self) -> None:
        result = StepResult("tagging", True, 1, would_run=["a"], skipped={"b": "why"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out" / "r.json"
            _, out, _, _ = self._run(["step", "tagging", "--uuids", "a,b", "--result", str(path)], result)
            self.assertEqual(json.loads(path.read_text())["skipped"], {"b": "why"})
        summary = json.loads(out.split("RESULT ", 1)[1])
        self.assertNotIn("skipped", summary)
        self.assertEqual(summary["counts"]["skipped"], 1)

    def test_a_busy_writer_has_its_own_exit_code(self) -> None:
        code, _, err, _ = self._run(["step", "tagging", "--uuids", "a", "--apply"], WriterBusyError("busy"))
        self.assertEqual(code, cli.EXIT_BUSY)
        self.assertIn("busy", err)

    def test_an_unknown_step_is_a_usage_error(self) -> None:
        code, _, err, _ = self._run(["step", "staging_everything", "--uuids", "a"], StepResult("x", True, 0))
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("invalid choice", err)


class OtherCommandTests(unittest.TestCase):
    def test_steps_lists_the_registry(self) -> None:
        code, out, _ = _main(["steps"])
        listed = json.loads(out.split("RESULT ", 1)[1])["steps"]
        self.assertEqual(code, cli.EXIT_OK)
        self.assertIn("xml_verify", listed)

    def test_refresh_dry_run_reports_search_rows_and_writes_nothing(self) -> None:
        conn = RecordingConnection()  # any SQL fails the test
        drift = {"a-1": ["announce_date", "transaction_price_cash"], "a-2": ["announce_date"]}
        with (
            patch.object(cli, "build_runtime", return_value=fake_runtime(conn)),
            patch("etl.utils.latest_sections_search.find_search_row_drift", return_value=drift),
            patch("etl.utils.latest_sections_search.find_unlisted_industry_codes", return_value={"a-2": ["283"]}),
        ):
            code, out, _ = _main(["refresh"])
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(conn.executed, [])
        self.assertIn("PROGRESS refresh 0/3 dry_run=1", out)
        result = json.loads(out.split("RESULT ", 1)[1])
        self.assertEqual(result["search_agreements_differ"], 2)
        self.assertEqual(result["search_columns_differ"], {"announce_date": 2, "transaction_price_cash": 1})
        self.assertEqual(result["unlisted_industry_codes"], {"a-2": ["283"]})

    def test_missing_database_settings_are_a_setup_error(self) -> None:
        with patch.object(cli, "build_runtime", side_effect=RuntimeError("Missing database settings: MARIADB_USER")):
            code, _, err = _main(["step", "tagging", "--uuids", "a"])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("MARIADB_USER", err)


class ReviewCommandTests(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, str, dict[str, Any]]:
        seen: dict[str, Any] = {}

        def record(name: str, value: Any):
            def call(_contract: object, *args: Any, **kwargs: Any) -> Any:
                seen[name] = {"args": args, **kwargs}
                return value

            return call

        runtime = fake_runtime(RecordingConnection(lambda _sql, _params: FakeResult([("s-1",)])))
        with (
            patch.object(cli, "build_runtime", return_value=runtime),
            patch("etl.agent.review.base.run_prepare", record("prepare", {"counts": {}})),
            patch("etl.agent.review.base.run_validate", record("validate", ({"ok": False}, False))),
            patch("etl.agent.review.base.run_apply", record("apply", ({"counts": {}}, True))),
        ):
            code, out, err = _main(argv)
        return code, out, err, seen

    def test_list_names_the_contracts(self) -> None:
        code, out, _, _ = self._run(["review", "list"])
        self.assertEqual(code, cli.EXIT_OK)
        contracts = json.loads(out.split("RESULT ", 1)[1])["contracts"]
        self.assertIn("metadata", contracts)
        self.assertNotIn("taxonomy", contracts)

    def test_prepare_needs_a_scope_and_is_a_dry_run_by_default(self) -> None:
        code, _, err, _ = self._run(["review", "metadata", "prepare", "--dir", "/x"])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("needs a scope", err)

        code, _, _, seen = self._run(["review", "metadata", "prepare", "--dir", "/x", "--uuids", "b,a"])
        self.assertEqual(code, cli.EXIT_OK)
        self.assertTrue(seen["prepare"]["dry_run"])
        self.assertEqual(seen["prepare"]["args"][1], ["a", "b"])

        _, _, _, seen = self._run(["review", "metadata", "prepare", "--dir", "/x", "--all-waiting", "--apply"])
        self.assertIsNone(seen["prepare"]["args"][1])
        self.assertFalse(seen["prepare"]["dry_run"])

    def test_validate_fails_the_command_when_outputs_are_rejected(self) -> None:
        code, _, _, seen = self._run(["review", "metadata", "validate", "--dir", "/x"])
        self.assertEqual(code, cli.EXIT_FAILED)
        self.assertIn("validate", seen)

    def test_apply_is_a_dry_run_without_the_flag(self) -> None:
        code, _, _, seen = self._run(["review", "metadata", "apply", "--dir", "/x", "--run-tag", "r7"])
        self.assertEqual(code, cli.EXIT_OK)
        self.assertTrue(seen["apply"]["dry_run"])
        self.assertEqual((seen["apply"]["run_tag"], seen["apply"]["only"]), ("r7", None))

        _, _, _, seen = self._run(["review", "metadata", "apply", "--dir", "/x", "--apply", "--uuids", "a"])
        self.assertFalse(seen["apply"]["dry_run"])
        self.assertEqual(seen["apply"]["only"], ["a"])

    def test_usage_errors(self) -> None:
        for argv, message in (
            (["review", "nope", "validate", "--dir", "/x"], "unknown review contract"),
            (["review", "metadata"], "needs an action"),
            (["review", "metadata", "apply"], "needs an action"),
        ):
            code, _, err, _ = self._run(argv)
            self.assertEqual(code, cli.EXIT_USAGE)
            self.assertIn(message, err)


class ScanCommandTests(unittest.TestCase):
    def test_list_names_the_scans(self) -> None:
        code, out, _ = _main(["scan", "--list"])
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(sorted(json.loads(out.split("RESULT ", 1)[1])["scans"]), ["article_gaps", "last_section", "sig_swallow"])

    def test_a_scan_needs_a_scope(self) -> None:
        code, _, err = _main(["scan"])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("needs a scope", err)

    def test_an_empty_scan_list_is_a_usage_error(self) -> None:
        for value in (" ", ",", ""):
            with patch.object(cli, "build_runtime") as build:
                code, _, err = _main(["scan", "--uuids", "a", "--scans", value])
            self.assertEqual(code, cli.EXIT_USAGE, value)
            self.assertIn("names no scan", err)
            build.assert_not_called()

    def test_a_scope_with_no_agreements_is_a_usage_error(self) -> None:
        runtime = fake_runtime(RecordingConnection(lambda _sql, _params: FakeResult()))
        with patch.object(cli, "build_runtime", return_value=runtime), patch("etl.agent.scans.run_scans") as run:
            code, _, err = _main(["scan", "--uuids", ","])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("no agreements", err)
        run.assert_not_called()

    def test_findings_do_not_fail_the_command(self) -> None:
        seen: dict[str, Any] = {}

        def run(_runtime: object, uuids: list[str], **kwargs: Any) -> dict[str, Any]:
            seen.update(uuids=uuids, scans=kwargs["scans"])
            return {"counts": {"findings": 2}, "findings": [{}, {}]}

        runtime = fake_runtime(RecordingConnection(lambda _sql, _params: FakeResult()))
        with patch.object(cli, "build_runtime", return_value=runtime), patch("etl.agent.scans.run_scans", run):
            code, out, _ = _main(["scan", "--uuids", "b,a", "--scans", "last_section"])
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(seen, {"uuids": ["a", "b"], "scans": ["last_section"]})
        self.assertIn("RESULT", out)


if __name__ == "__main__":
    _ = unittest.main()
