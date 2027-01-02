# pyright: reportAny=false, reportPrivateUsage=false
import unittest
from collections.abc import Sequence
from typing import Any
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection

from etl.agent import steps
from etl.agent.runtime import Runtime, WriterBusyError
from etl.agent.state import AgreementState
from etl.agent.steps import STEPS, StepSpec, run_step
from etl.utils import logical_job_runs
from etl.utils.sec_fetch import SecRequestRefused


class _Queue:
    """A stage queue in memory: `eligible` reads it, `run` removes what it processes."""

    def __init__(self, queued: Sequence[str], *, stuck: Sequence[str] = (), raise_on: Sequence[str] = ()) -> None:
        self.queued: set[str] = set(queued)
        self.stuck: set[str] = set(stuck)
        self.raise_on: set[str] = set(raise_on)
        self.run_calls: list[list[str]] = []
        self.eligible_calls: list[Sequence[str] | None] = []

    def eligible(self, _conn: object, _schema: str, uuids: Sequence[str] | None) -> list[str]:
        self.eligible_calls.append(uuids)
        return sorted(self.queued if uuids is None else self.queued & set(uuids))

    def run(self, _runtime: Runtime, uuids: list[str]) -> list[str]:
        self.run_calls.append(list(uuids))
        if self.raise_on & set(uuids):
            raise RuntimeError("model file missing")
        processed = [u for u in uuids if u not in self.stuck]
        self.queued -= set(processed)
        return processed

    def spec(self, **overrides: Any) -> StepSpec:
        values: dict[str, Any] = {
            "name": "fake",
            "summary": "test step",
            "eligible": self.eligible,
            "run": self.run,
            "reason": lambda _state: "not queued",
            "chunk_size": lambda _config: 2,
        }
        values.update(overrides)
        return StepSpec(**values)


def _lock_conn(got: int = 1, *, held_checks: int = 1000) -> RecordingConnection:
    """A lock connection. The lock reads as held for the first `held_checks` checks."""
    checks = {"n": 0}

    def answer(sql: str, _params: object) -> FakeResult:
        if "GET_LOCK" in sql:
            return FakeResult([(got,)])
        if "IS_USED_LOCK" in sql:
            checks["n"] += 1
            return FakeResult([(1 if checks["n"] <= held_checks else 0,)])
        return FakeResult()

    return RecordingConnection(answer)


def _states(uuids: Sequence[str]) -> dict[str, AgreementState]:
    return {u: AgreementState(u, exists=u != "ghost", in_pipeline=u != "ghost") for u in uuids}


class RunStepTests(unittest.TestCase):
    def _run(self, queue: _Queue, uuids: Sequence[str], *, dry_run: bool, conn: RecordingConnection | None = None, **spec: Any):
        lines: list[str] = []
        runtime = fake_runtime(conn or _lock_conn())
        with (
            patch.dict(STEPS, {"fake": queue.spec(**spec)}),
            patch.object(steps, "fetch_states", lambda _c, _s, uuids: _states(uuids)),
        ):
            result = run_step(runtime, "fake", uuids, dry_run=dry_run, emit=lines.append)
        return result, lines

    def test_dry_run_reports_and_never_runs_or_locks(self) -> None:
        queue = _Queue(["a", "b", "old-backlog"])
        conn = _lock_conn()
        result, lines = self._run(queue, ["a", "b", "c", "ghost"], dry_run=True, conn=conn)

        self.assertEqual(result.would_run, ["a", "b"])
        self.assertEqual(result.skipped, {"c": "not queued", "ghost": "unknown agreement uuid"})
        self.assertEqual(queue.run_calls, [])
        self.assertEqual(conn.executed, [])
        self.assertEqual(lines, ["PROGRESS fake 0/2 dry_run=1 skipped=2"])
        self.assertTrue(result.ok)

    def test_runs_only_the_listed_agreements_in_chunks(self) -> None:
        queue = _Queue(["a", "b", "c", "old-backlog"])
        result, lines = self._run(queue, ["c", "a", "b", "z"], dry_run=False)

        self.assertEqual(queue.run_calls, [["a", "b"], ["c"]])
        self.assertEqual(result.done, ["a", "b", "c"])
        self.assertEqual(result.skipped, {"z": "not queued"})
        self.assertIn("old-backlog", queue.queued)
        # The whole queue is never asked for.
        self.assertNotIn(None, queue.eligible_calls)
        self.assertEqual(
            lines,
            ["PROGRESS fake 0/3", "PROGRESS fake 2/3 done=2 failed=0", "PROGRESS fake 3/3 done=3 failed=0"],
        )
        self.assertEqual(result.counts(), {"requested": 4, "would_run": 0, "done": 3, "skipped": 1, "failed": 0})

    def test_an_agreement_still_queued_after_the_run_is_failed(self) -> None:
        # For example a body page over the tagger's word limit: the helper reports the
        # agreement as processed, and the tagging queue lists it again.
        queue = _Queue(["a", "b"], stuck=["b"])
        result, _ = self._run(queue, ["a", "b"], dry_run=False)

        self.assertEqual(result.done, ["a"])
        self.assertIn("still in the stage's queue", result.failed["b"])
        self.assertFalse(result.ok)

    def test_sec_refusal_keeps_committed_work_and_aborts_remaining_chunks(self) -> None:
        uuids = ["a", "b", "c", "d", "e"]
        queue = _Queue(uuids)

        def fetch(runtime: Runtime, chunk: list[str]) -> list[str]:
            if "c" in chunk:
                raise SecRequestRefused("https://example.com/c.htm", 403)
            return queue.run(runtime, chunk)

        result, _ = self._run(queue, uuids, dry_run=False, run=fetch)
        self.assertIn("HTTP 403", result.aborted or "")
        self.assertEqual(result.done, ["a", "b"])
        self.assertEqual(queue.queued, {"c", "d", "e"})
        self.assertEqual(sorted(result.failed), ["c", "d", "e"])
        self.assertIn("HTTP 403", result.failed["c"])
        self.assertTrue(result.failed["e"].startswith("not run: "))

    def test_a_failing_chunk_does_not_stop_the_next_one(self) -> None:
        queue = _Queue(["a", "b", "c"], raise_on=["a"])
        result, lines = self._run(queue, ["a", "b", "c"], dry_run=False)

        self.assertEqual(sorted(result.failed), ["a", "b"])
        self.assertIn("RuntimeError: model file missing", result.failed["a"])
        self.assertEqual(result.done, ["c"])
        self.assertEqual(lines[-1], "PROGRESS fake 3/3 done=1 failed=2")

    def test_a_step_without_a_draining_queue_trusts_the_helper(self) -> None:
        queue = _Queue(["a", "b"], stuck=["b"])
        result, _ = self._run(queue, ["a", "b"], dry_run=False, queue_drains=False)

        self.assertEqual(result.done, ["a"])
        self.assertIn("returned without processing", result.failed["b"])

    def test_outcomes_are_read_after_the_run(self) -> None:
        queue = _Queue(["a"])
        result, _ = self._run(queue, ["a"], dry_run=False, outcome=lambda state: f"seen {state.agreement_uuid}")
        self.assertEqual(result.outcomes, {"a": "seen a"})

    def test_a_busy_writer_lock_stops_the_step_before_any_work(self) -> None:
        queue = _Queue(["a"])
        with self.assertRaises(WriterBusyError):
            _ = self._run(queue, ["a"], dry_run=False, conn=_lock_conn(got=0))
        self.assertEqual(queue.run_calls, [])

    def test_nothing_eligible_takes_no_lock(self) -> None:
        conn = _lock_conn()
        result, lines = self._run(_Queue([]), ["a"], dry_run=False, conn=conn)
        self.assertEqual((result.done, conn.executed, lines), ([], [], ["PROGRESS fake 0/0 skipped=1"]))

    def test_result_json_accounts_for_every_requested_agreement(self) -> None:
        queue = _Queue(["a", "b"], stuck=["b"])
        result, _ = self._run(queue, ["a", "b", "c"], dry_run=False)
        payload = result.to_json()
        self.assertEqual(sorted([*payload["done"], *payload["skipped"], *payload["failed"]]), ["a", "b", "c"])
        self.assertEqual(payload["counts"]["requested"], 3)
        self.assertFalse(payload["ok"])


    def test_uuids_are_matched_without_case(self) -> None:
        queue = _Queue(["a", "b"])
        result, _ = self._run(queue, ["A", " b ", "C"], dry_run=False)

        self.assertEqual(result.requested, 3)
        self.assertEqual(result.done, ["a", "b"])
        self.assertEqual(list(result.skipped), ["c"])

    def test_a_lost_writer_lock_stops_the_step_and_names_what_did_not_run(self) -> None:
        queue = _Queue(["a", "b", "c", "d", "e"])
        result, lines = self._run(queue, ["a", "b", "c", "d", "e"], dry_run=False, conn=_lock_conn(held_checks=1))

        self.assertEqual(queue.run_calls, [["a", "b"]])
        self.assertEqual(result.done, ["a", "b"])
        self.assertEqual(sorted(result.failed), ["c", "d", "e"])
        self.assertTrue(all(reason.startswith("not run: ") for reason in result.failed.values()))
        self.assertIn("no longer held", result.aborted or "")
        self.assertEqual(result.to_json()["aborted"], result.aborted)
        self.assertEqual(lines[-1], "PROGRESS fake 2/5 done=2 failed=0")

    def test_a_failed_result_check_keeps_the_record_of_earlier_chunks(self) -> None:
        queue = _Queue(["a", "b", "c", "d"])
        real_eligible = queue.eligible
        calls = {"n": 0}

        def flaky(conn: object, schema: str, uuids: Sequence[str] | None) -> list[str]:
            calls["n"] += 1
            if calls["n"] == 4:  # plan, plan under the lock, settle chunk 1, settle chunk 2
                raise RuntimeError("connection dropped")
            return real_eligible(conn, schema, uuids)

        result, _ = self._run(queue, ["a", "b", "c", "d"], dry_run=False, eligible=flaky)

        self.assertEqual(result.done, ["a", "b"])
        self.assertEqual(sorted(result.failed), ["c", "d"])
        self.assertIn("could not be checked", result.failed["c"])
        self.assertIsNone(result.aborted)

    def test_the_plan_is_made_again_under_the_lock(self) -> None:
        queue = _Queue(["a", "b"])
        real_eligible = queue.eligible
        calls = {"n": 0}

        def moving(conn: object, schema: str, uuids: Sequence[str] | None) -> list[str]:
            calls["n"] += 1
            if calls["n"] == 2:  # another step took "b" while this one waited for the lock
                queue.queued.discard("b")
            return real_eligible(conn, schema, uuids)

        result, _ = self._run(queue, ["a", "b"], dry_run=False, eligible=moving)

        self.assertEqual(queue.run_calls, [["a"]])
        self.assertEqual(result.done, ["a"])
        self.assertEqual(result.skipped, {"b": "not queued"})

    def test_a_still_queued_agreement_gets_the_steps_own_reason(self) -> None:
        queue = _Queue(["a", "b"], stuck=["b"])
        result, _ = self._run(queue, ["a", "b"], dry_run=False, still_queued=lambda _state: "no XML was built")

        self.assertEqual(result.failed, {"b": "no XML was built"})


class XmlBuildEligibleTests(unittest.TestCase):
    """A built XML that waits for verify is in the Dagster build queue but not the agent's."""

    def _eligible(self, states: dict[str, AgreementState]) -> list[str]:
        with (
            patch.object(steps, "_canonical_queue", lambda *_a: lambda _c, _s, _u: sorted(states)),
            patch.object(steps, "fetch_states", lambda _c, _s, uuids: {u: states[u] for u in uuids}),
        ):
            return steps._xml_build_eligible(object(), "pdx", sorted(states))  # pyright: ignore[reportArgumentType]

    def test_keeps_agreements_that_need_a_build_and_drops_the_ones_that_wait_for_verify(self) -> None:
        def state(u: str, **values: Any) -> AgreementState:
            return AgreementState(u, exists=True, in_pipeline=True, **values)

        states = {
            "no-xml": state("no-xml"),
            "built": state("built", has_latest_xml=True),
            "stale": state("stale", has_latest_xml=True, has_stale_body_tags=True),
            "no-sections": state("no-sections", has_latest_xml=True, latest_xml_status="verified"),
        }

        self.assertEqual(self._eligible(states), ["no-sections", "no-xml", "stale"])

    def test_a_built_agreement_leaves_the_agent_queue_so_the_step_reports_it_done(self) -> None:
        self.assertIs(STEPS["xml_build"].eligible, steps._xml_build_eligible)
        self.assertTrue(STEPS["xml_build"].queue_drains)
        built = AgreementState("u", exists=True, in_pipeline=True, has_latest_xml=True, latest_xml_version=3)
        self.assertEqual(self._eligible({"u": built}), [])
        outcome = STEPS["xml_build"].outcome
        assert outcome is not None
        self.assertEqual(outcome(built), "XML version 3 built; run xml_verify next")


class RegistryTests(unittest.TestCase):
    def test_every_step_passes_its_helper_an_explicit_list(self) -> None:
        """No step may call a stage helper with None, which means "drain the queue"."""
        runtime = fake_runtime(RecordingConnection(lambda _sql, _params: FakeResult()))
        targets = {
            "pre_processing": ("etl.defs.b_pre_processing_asset._run_pre_processing_from_scratch", "target_agreement_uuids"),
            "tagging": ("etl.defs.c_tagging_asset._run_tagging_for_agreements", "target_agreement_uuids"),
            "xml_build": ("etl.defs.f_xml_asset._run_xml_build_for_agreements", "target_agreement_uuids"),
            "xml_verify": ("etl.defs.f_xml_asset._run_scoped_fresh_xml_verify", "target_scope"),
            "sections": ("etl.defs.g_sections_asset._run_sections_for_agreements", "target_agreement_uuids"),
            "reader_index": ("etl.defs.l_reader_index_asset._run_reader_index", "target_agreement_uuids"),
        }
        for name, (target, keyword) in targets.items():
            with self.subTest(step=name), patch(target, return_value=["a"]) as helper:
                self.assertEqual(STEPS[name].run(runtime, ["a", "b"]), ["a"])
                self.assertEqual(helper.call_args.kwargs[keyword], ["a", "b"])
        self.assertEqual(set(STEPS), set(targets))

    def test_agent_job_name_is_not_a_managed_job(self) -> None:
        # The verify helper skips its logical-run bookkeeping for an unmanaged job name.
        self.assertNotIn(steps.AGENT_JOB_NAME, logical_job_runs.MANAGED_JOB_STAGE_SEQUENCE)

    def test_canonical_queue_is_scoped_unless_the_whole_queue_is_asked_for(self) -> None:
        conn = RecordingConnection(lambda _sql, _params: FakeResult([("a",)]))
        eligible = STEPS["sections"].eligible

        self.assertEqual(eligible(conn, "pdx", ["b", "a"]), ["a"])  # pyright: ignore[reportArgumentType]
        sql, params = conn.executed[0]
        self.assertIn("agreement_uuid IN", sql)
        self.assertEqual(params["auuids"], ("a", "b"))

        _ = eligible(conn, "pdx", None)  # pyright: ignore[reportArgumentType]
        sql, params = conn.executed[1]
        self.assertIn("agreement_uuid > ", sql)
        self.assertEqual(params["last_uuid"], "")


if __name__ == "__main__":
    _ = unittest.main()
