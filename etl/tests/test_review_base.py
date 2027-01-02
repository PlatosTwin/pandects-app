# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""The review-contract drivers: prepare, validate, judge and apply, on a tiny fake contract."""
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection
from typing_extensions import override

from etl.agent.review import base
from etl.agent.review.base import Contract, Printer, ReviewDir, ReviewLog, SkipApply, problems
from etl.agent.runtime import Runtime, WriterBusyError
from etl.utils import billed


class _Fake(Contract):
    """Takes every uuid but `gated`. A judgment is {"value": int}; `stale` is refused at apply."""

    name = "fake"
    summary = "test contract"
    next_steps = ("sections",)

    def __init__(self) -> None:
        self.applied: list[str] = []

    @override
    def backlog(self, conn: Any, schema: str) -> list[str]:
        return ["b-1", "b-2"]

    @override
    def eligible(self, conn: Any, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        return {u: "held by a gate" for u in agreement_uuids or () if u == "gated"}

    @override
    def prepare(
        self, runtime: Runtime, conn: Any, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        for u in agreement_uuids:
            _ = rdir.input_path(u).write_text(f"# {u}\n")
        _ = rdir.brief_path.write_text("brief\n")
        return {"items": {u: {} for u in agreement_uuids}}

    @override
    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        if not isinstance(output.get("value"), int):
            raise problems(["value must be an integer", "second problem"])
        return output, ["a note"] if output["value"] == 0 else []

    @override
    def check_one(self, runtime: Runtime, conn: Any, agreement_uuid: str, judgment: Any, manifest: Any) -> str:
        if agreement_uuid == "stale":
            raise SkipApply("changed since prepare")
        return "would set value"

    @override
    def apply_one(
        self, runtime: Runtime, conn: Any, agreement_uuid: str, judgment: Any, manifest: Any, log: ReviewLog
    ) -> str:
        if agreement_uuid == "stale":
            raise SkipApply("changed since prepare")
        if agreement_uuid == "boom":
            raise RuntimeError("db error")
        log.record(
            agreement_uuid=agreement_uuid,
            target_table="agreements",
            target_key=agreement_uuid,
            action="set",
            before={"value": None},
            after=judgment,
        )
        self.applied.append(agreement_uuid)
        return "value set"


class _Billed(_Fake):
    """Writes the output of `x`, then fails."""

    @override
    def billed_label(self, runtime: Runtime) -> str:
        return "billed:test-model"

    @override
    def judge_billed(self, runtime: Runtime, rdir: ReviewDir, manifest: dict[str, Any], emit: Printer) -> str:
        base.write_json(rdir.output_path("x"), {"value": 5})
        raise RuntimeError("api down")


def _conn(lock: int = 1, *, log_table: bool = True) -> RecordingConnection:
    def answer(sql: str, _params: object) -> FakeResult:
        if "GET_LOCK" in sql:
            return FakeResult([(lock,)])
        if "IS_USED_LOCK" in sql:
            return FakeResult([(1,)])
        if "information_schema.tables" in sql:
            return FakeResult([{"table_name": base.REVIEW_LOG_TABLE}] if log_table else [])
        return FakeResult()

    return RecordingConnection(answer)


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rdir: ReviewDir = ReviewDir(Path(tmp.name) / "run")
        self.contract: _Fake = _Fake()
        self.lines: list[str] = []

    def _prepare(self, uuids: Sequence[str] | None, *, dry_run: bool = False, conn: RecordingConnection | None = None):
        return base.run_prepare(
            self.contract, fake_runtime(conn or _conn()), uuids, self.rdir, dry_run=dry_run, emit=self.lines.append
        )

    def _out(self, uuid: str, value: Any) -> None:
        _ = self.rdir.output_path(uuid).write_text(value if isinstance(value, str) else json.dumps(value))

    def _apply(self, *, dry_run: bool, conn: RecordingConnection | None = None, **kwargs: Any):
        conn = conn or _conn()
        result, ok = base.run_apply(
            self.contract, fake_runtime(conn), self.rdir, dry_run=dry_run, run_tag="t1", emit=self.lines.append, **kwargs
        )
        return result, ok, conn


class PrepareTests(_Case):
    def test_dry_run_selects_and_writes_no_file(self) -> None:
        conn = _conn()
        result = self._prepare(["a", "gated", "a"], dry_run=True, conn=conn)

        self.assertEqual(result["would_prepare"], ["a"])
        self.assertEqual(result["skipped"], {"gated": "held by a gate"})
        self.assertEqual(result["counts"], {"requested": 2, "prepared": 0, "skipped": 1})
        self.assertFalse(self.rdir.root.exists())
        self.assertIn("READ ONLY", conn.executed_sql[0])
        self.assertEqual(self.lines, ["PROGRESS review_fake_prepare 0/1 dry_run=1 skipped=1"])

    def test_writes_inputs_brief_and_manifest(self) -> None:
        result = self._prepare(["a", "gated"])

        manifest = self.rdir.read_manifest("fake")
        self.assertEqual(sorted(manifest["items"]), ["a"])
        self.assertEqual((manifest["contract"], manifest["schema"]), ("fake", "pdx"))
        self.assertTrue(self.rdir.input_path("a").is_file())
        self.assertTrue(self.rdir.brief_path.is_file())
        self.assertTrue(self.rdir.out_dir.is_dir())
        self.assertEqual(result["prepared"], ["a"])

    def test_nothing_to_review_writes_no_folder(self) -> None:
        result = self._prepare(["gated"])

        self.assertEqual(result["counts"], {"requested": 1, "prepared": 0, "skipped": 1})
        self.assertFalse(self.rdir.root.exists())

    def test_uuids_are_compared_without_case(self) -> None:
        self.assertEqual(self._prepare(["A", "a", "GATED"], dry_run=True)["would_prepare"], ["a"])

    def test_no_scope_means_the_whole_backlog(self) -> None:
        self.assertEqual(self._prepare(None, dry_run=True)["would_prepare"], ["b-1", "b-2"])

    def test_a_used_folder_is_refused(self) -> None:
        _ = self._prepare(["a"])
        with self.assertRaisesRegex(ValueError, "new folder"):
            _ = self._prepare(["a"])

    def test_a_manifest_of_another_contract_is_refused(self) -> None:
        _ = self._prepare(["a"])
        with self.assertRaisesRegex(ValueError, "belongs to the 'fake' contract"):
            _ = self.rdir.read_manifest("taxonomy")
        with self.assertRaisesRegex(FileNotFoundError, "prepare"):
            _ = ReviewDir(self.rdir.root / "nowhere").read_manifest("fake")


class ValidateTests(_Case):
    def test_every_agreement_lands_in_exactly_one_group(self) -> None:
        _ = self._prepare(["ok", "zero", "bad", "broken", "none"])
        self._out("ok", {"value": 3})
        self._out("zero", {"value": 0})
        self._out("bad", {"value": "x"})
        self._out("broken", "{not json")

        result, ok = base.run_validate(self.contract, self.rdir, emit=self.lines.append)

        self.assertFalse(ok)
        self.assertEqual(result["accepted"], ["ok", "zero"])
        self.assertEqual(result["rejected"]["bad"], ["value must be an integer", "second problem"])
        self.assertIn("not valid JSON", result["rejected"]["broken"][0])
        self.assertEqual(result["missing"], ["none"])
        self.assertEqual(result["notes"], {"zero": ["a note"]})
        self.assertEqual(result["counts"], {"accepted": 2, "rejected": 2, "missing": 1})
        self.assertIn("accepted=2 rejected=2 missing=1", self.lines[-1])

    def test_all_accepted_is_ok(self) -> None:
        _ = self._prepare(["ok"])
        self._out("ok", {"value": 1})
        self.assertTrue(base.run_validate(self.contract, self.rdir, emit=self.lines.append)[1])


class ApplyTests(_Case):
    def _folder(self) -> None:
        _ = self._prepare(["ok", "stale", "bad", "none"])
        self._out("ok", {"value": 3})
        self._out("stale", {"value": 4})
        self._out("bad", {"value": "x"})

    def test_dry_run_checks_and_writes_nothing(self) -> None:
        self._folder()
        result, ok, conn = self._apply(dry_run=True)

        self.assertTrue(ok)
        self.assertEqual(result["would_apply"], {"ok": "would set value"})
        self.assertEqual(result["skipped"], {"stale": "changed since prepare"})
        self.assertEqual((list(result["rejected"]), result["missing"]), (["bad"], ["none"]))
        self.assertEqual(self.contract.applied, [])
        self.assertEqual(conn.executed_sql, ["SET SESSION TRANSACTION READ ONLY"])
        self.assertFalse((self.rdir.root / "applied_uuids.txt").exists())

    def test_apply_writes_accepted_judgments_with_a_log_row_each(self) -> None:
        self._folder()
        result, ok, conn = self._apply(dry_run=False)

        self.assertTrue(ok)
        self.assertEqual(result["applied"], {"ok": "value set"})
        self.assertEqual(result["skipped"], {"stale": "changed since prepare"})
        self.assertEqual(result["next_steps"], ["sections"])
        self.assertEqual((result["providers"], result["run_tag"]), ({"agent": 1}, "t1"))
        logged = [params for sql, params in conn.executed if "INSERT INTO pdx.agent_review_log" in sql]
        self.assertEqual(len(logged), 1)
        self.assertEqual(
            {k: logged[0][k] for k in ("contract", "provider", "run_tag", "agreement_uuid", "target_table", "action")},
            {
                "contract": "fake", "provider": "agent", "run_tag": "t1",
                "agreement_uuid": "ok", "target_table": "agreements", "action": "set",
            },
        )
        self.assertEqual(json.loads(logged[0]["before_json"]), {"value": None})
        self.assertEqual(json.loads(logged[0]["after_json"]), {"value": 3})
        self.assertEqual((self.rdir.root / "applied_uuids.txt").read_text(), "ok\n")
        self.assertTrue(any("RELEASE_LOCK" in sql for sql in conn.executed_sql))

    def test_one_failing_agreement_does_not_stop_the_rest(self) -> None:
        _ = self._prepare(["boom", "ok"])
        self._out("boom", {"value": 1})
        self._out("ok", {"value": 2})
        result, ok, _ = self._apply(dry_run=False)

        self.assertFalse(ok)
        self.assertEqual(list(result["applied"]), ["ok"])
        self.assertEqual(result["failed"], {"boom": "RuntimeError: db error"})

    def test_only_limits_the_apply_to_the_named_agreements(self) -> None:
        _ = self._prepare(["a", "b"])
        self._out("a", {"value": 1})
        self._out("b", {"value": 2})
        result, _, _ = self._apply(dry_run=False, only=["b", "elsewhere"])

        self.assertEqual(list(result["applied"]), ["b"])
        self.assertEqual(result["skipped"], {"elsewhere": "not in this review folder"})

    def test_a_busy_writer_lock_stops_the_apply(self) -> None:
        self._folder()
        with self.assertRaises(WriterBusyError):
            _ = self._apply(dry_run=False, conn=_conn(lock=0))
        self.assertEqual(self.contract.applied, [])

    def test_a_missing_log_table_stops_the_apply_before_any_write(self) -> None:
        self._folder()
        with self.assertRaises(Exception) as caught:
            _ = self._apply(dry_run=False, conn=_conn(log_table=False))
        self.assertIn("agent_review_log", str(caught.exception))
        self.assertEqual(self.contract.applied, [])

    def test_the_provider_is_recorded_per_output_file(self) -> None:
        _ = self._prepare(["mine", "theirs"])
        self._out("mine", {"value": 1})
        self._out("theirs", {"value": 2})
        self.rdir.record_provider(["theirs"], "billed:gpt-5.4-mini")
        result, _, conn = self._apply(dry_run=False)

        self.assertEqual(result["providers"], {"agent": 1, "billed:gpt-5.4-mini": 1})
        logged = {p["agreement_uuid"]: p["provider"] for sql, p in conn.executed if "agent_review_log" in sql and "INSERT" in sql}
        self.assertEqual(logged, {"mine": "agent", "theirs": "billed:gpt-5.4-mini"})

    def test_the_applied_list_grows_across_runs_of_one_folder(self) -> None:
        _ = self._prepare(["a", "b"])
        self._out("a", {"value": 1})
        _ = self._apply(dry_run=False)
        self._out("b", {"value": 2})
        _ = self._apply(dry_run=False, only=["B"])

        self.assertEqual((self.rdir.root / "applied_uuids.txt").read_text(), "a\nb\n")

    def test_the_applied_list_is_written_after_each_agreement(self) -> None:
        listed: list[str | None] = []
        applied_file = self.rdir.root / "applied_uuids.txt"

        class _Reads(_Fake):
            @override
            def apply_one(self, *args: Any, **kwargs: Any) -> str:
                listed.append(applied_file.read_text() if applied_file.is_file() else None)
                return super().apply_one(*args, **kwargs)

        self.contract = _Reads()
        _ = self._prepare(["a", "b"])
        self._out("a", {"value": 1})
        self._out("b", {"value": 2})
        _ = self._apply(dry_run=False)

        self.assertEqual(listed, [None, "a\n"])

    def test_only_names_what_it_could_not_apply(self) -> None:
        self._folder()
        result, _, _ = self._apply(dry_run=False, only=["bad", "none", "OK"])

        self.assertEqual(list(result["applied"]), ["ok"])
        self.assertIn("missing or rejected", result["skipped"]["bad"])
        self.assertIn("missing or rejected", result["skipped"]["none"])


class JudgeTests(_Case):
    def setUp(self) -> None:
        super().setUp()
        billed.reset()
        self.addCleanup(billed.reset)

    def test_judge_is_refused_while_billed_providers_are_off(self) -> None:
        _ = self._prepare(["a"])
        with patch.dict("os.environ", {"PANDECTS_ALLOW_BILLED_PROVIDERS": ""}):
            with self.assertRaises(billed.BilledProvidersDisabled):
                _ = base.run_judge(self.contract, fake_runtime(_conn()), self.rdir, emit=self.lines.append)
        self.assertFalse(self.rdir.provider_path.exists())

    def test_judge_records_only_the_files_it_wrote_even_when_it_fails(self) -> None:
        contract = _Billed()
        self.contract = contract
        _ = self._prepare(["agent-wrote", "x", "y"])
        self._out("agent-wrote", {"value": 1})
        billed.configure(True)
        with self.assertRaisesRegex(RuntimeError, "api down"):
            _ = base.run_judge(contract, fake_runtime(_conn()), self.rdir, emit=self.lines.append)

        self.assertEqual(self.rdir.providers(), {"x": "billed:test-model"})
        self.assertEqual(self.rdir.provider_of("agent-wrote"), "agent")

    def test_a_contract_without_a_billed_provider_says_so(self) -> None:
        _ = self._prepare(["a"])
        billed.configure(True)
        with self.assertRaisesRegex(NotImplementedError, "no billed provider"):
            _ = base.run_judge(self.contract, fake_runtime(_conn()), self.rdir, emit=self.lines.append)
        self.assertFalse(self.rdir.provider_path.exists())


if __name__ == "__main__":
    _ = unittest.main()
