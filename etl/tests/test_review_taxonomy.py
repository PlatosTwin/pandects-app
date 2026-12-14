# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""The `taxonomy` review contract: codes, validation, apply, and the billed provider."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection

from etl.agent.review import CONTRACTS, taxonomy
from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply
from etl.agent.review.taxonomy import CONTRACT, build_codes, gold_label_model_for
from etl.agent.state import AgreementState
from etl.utils import billed

TAXONOMY_ROWS = [
    {"l1_label": "Deal Protection", "l2_standard_id": "p1", "l2_label": "No-Shop", "l3_standard_id": "c1", "l3_label": "Go-Shop"},
    {"l1_label": "Deal Protection", "l2_standard_id": "p1", "l2_label": "No-Shop", "l3_standard_id": "c2", "l3_label": "Fiduciary Out"},
    {"l1_label": "General", "l2_standard_id": "p2", "l2_label": "Notices", "l3_standard_id": None, "l3_label": None},
    {"l1_label": "Empty", "l2_standard_id": None, "l2_label": None, "l3_standard_id": None, "l3_label": None},
]
CODES = {"T001": "p1", "T002": "c1", "T003": "c2", "T004": "p2"}
PARENTS = {"c1": "p1", "c2": "p1"}


def _manifest(n: int = 3) -> dict[str, Any]:
    sections = [{"section_uuid": f"s{i}", "article_title": "ARTICLE V", "section_title": f"5.{i}"} for i in range(1, n + 1)]
    return {"items": {"a": {"sections": sections}}, "codes": CODES, "parents": PARENTS}


def _section_rows(gold: dict[str, str | None], *, agreement: str = "a") -> list[dict[str, Any]]:
    return [
        {"section_uuid": s, "agreement_uuid": agreement, "section_standard_id_gold_label": g, "gold_label_model": None}
        for s, g in gold.items()
    ]


def _conn(rows: list[dict[str, Any]]) -> RecordingConnection:
    return RecordingConnection(lambda sql, _p: FakeResult(rows) if "FROM pdx.sections" in sql else FakeResult(rowcount=1))


def _log(conn: RecordingConnection, provider: str = "agent") -> ReviewLog:
    return ReviewLog(conn, "pdx", contract="taxonomy", provider=provider, run_tag="t", source_dir="/x")  # pyright: ignore[reportArgumentType]


class CodeTests(unittest.TestCase):
    def test_every_l2_and_l3_gets_a_code_and_l3_knows_its_parent(self) -> None:
        codes, parents, lines = build_codes(TAXONOMY_ROWS)

        self.assertEqual(codes, CODES)
        self.assertEqual(parents, PARENTS)
        text = "\n".join(lines)
        self.assertIn("## Deal Protection\n- T001 (L2) No-Shop\n  - T002 (L3) No-Shop > Go-Shop", text)
        self.assertIn("- T004 (L2) Notices", text)
        self.assertNotIn("## Empty", text)

    def test_the_agent_label_is_stored_as_agent_and_a_billed_one_by_model_name(self) -> None:
        self.assertEqual(gold_label_model_for("agent"), "agent")
        self.assertEqual(gold_label_model_for("billed:gpt-5.4-mini"), "gpt-5.4-mini")

    def test_the_contract_is_registered(self) -> None:
        self.assertIs(CONTRACTS["taxonomy"], CONTRACT)
        self.assertTrue(CONTRACT.has_billed_provider)
        self.assertEqual(CONTRACT.next_steps, ("taxonomy_gold_backfill",))


class ValidateTests(unittest.TestCase):
    def _check(self, output: Any) -> tuple[Any, list[str]]:
        return CONTRACT.validate_one("a", output, _manifest())

    def test_codes_become_standard_ids_keyed_by_section(self) -> None:
        judgment, notes = self._check({"1": ["T002"], "2": [], "3": ["T004", " T003 "]})
        self.assertEqual(judgment, {"s1": ["c1"], "s2": [], "s3": ["p2", "c2"]})
        self.assertEqual(notes, [])

    def test_a_parent_given_with_its_child_is_dropped_and_noted(self) -> None:
        judgment, notes = self._check({"1": ["T001", "T002", "T002"], "2": [], "3": ["T001"]})
        self.assertEqual(judgment, {"s1": ["c1"], "s2": [], "s3": ["p1"]})
        self.assertEqual(notes, ["dropped 1 parent codes that came with their child"])

    def test_each_problem_is_reported(self) -> None:
        cases: list[tuple[Any, str]] = [
            ([["T001"]], "one JSON object"),
            ({"1": [], "2": []}, "1 line numbers have no entry (first: 3)"),
            ({"1": [], "2": [], "3": [], "4": []}, "1 keys are not line numbers"),
            ({"1": "T001", "2": [], "3": []}, "line 1: the value must be a list of code strings"),
            ({"1": ["T999"], "2": [], "3": []}, "line 1: unknown code T999"),
            ({"1": ["p1"], "2": [], "3": []}, "line 1: unknown code p1"),
        ]
        for output, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message.replace("(", r"\(").replace(")", r"\)")):
                _ = self._check(output)

    def test_more_than_four_codes_is_rejected(self) -> None:
        manifest = _manifest(1)
        manifest["codes"] = {f"T{i:03d}": f"x{i}" for i in range(1, 7)}
        manifest["parents"] = {}
        with self.assertRaisesRegex(ValueError, "5 codes, the limit is 4"):
            _ = CONTRACT.validate_one("a", {"1": ["T001", "T002", "T003", "T004", "T005"]}, manifest)

    def test_a_file_with_no_category_at_all_is_refused_and_a_mostly_empty_one_is_noted(self) -> None:
        manifest = _manifest(10)
        with self.assertRaisesRegex(ValueError, "every one of the 10 lines"):
            _ = CONTRACT.validate_one("a", {str(n): [] for n in range(1, 11)}, manifest)
        _, notes = CONTRACT.validate_one("a", {**{str(n): [] for n in range(1, 10)}, "10": ["T004"]}, manifest)
        self.assertEqual(notes, ["9 of 10 sections have no category: check that the file is complete"])

    def test_all_problems_of_a_file_come_back_together(self) -> None:
        with self.assertRaises(ValueError) as caught:
            _ = self._check({"1": ["T999"], "2": 5})
        self.assertEqual(len(str(caught.exception).split("\n")), 3)


class ApplyTests(unittest.TestCase):
    JUDGMENT: dict[str, list[str]] = {"s1": ["c1"], "s2": [], "s3": ["p2"]}

    def test_only_sections_without_a_gold_label_are_written_and_logged(self) -> None:
        conn = _conn(_section_rows({"s1": None, "s2": " ", "s3": '["old"]'}))
        outcome = CONTRACT.apply_one(fake_runtime(conn), conn, "a", self.JUDGMENT, _manifest(), _log(conn))  # pyright: ignore[reportArgumentType]

        self.assertEqual(outcome, "labeled 2 sections; 1 already had a gold label")
        updates = [p for sql, p in conn.executed if "UPDATE pdx.sections" in sql]
        self.assertEqual(
            updates,
            [
                {"payload": '["c1"]', "model": "agent", "section_uuid": "s1"},
                {"payload": "[]", "model": "agent", "section_uuid": "s2"},
            ],
        )
        update_sql = next(sql for sql in conn.executed_sql if "UPDATE pdx.sections" in sql)
        self.assertIn("section_standard_id_gold_label IS NULL OR TRIM(section_standard_id_gold_label) = ''", update_sql)
        logged = [p for sql, p in conn.executed if "agent_review_log" in sql]
        self.assertEqual([p["target_key"] for p in logged], ["s1", "s2"])
        self.assertEqual(json.loads(logged[0]["before_json"]), {"section_standard_id_gold_label": None, "gold_label_model": None})
        self.assertEqual(json.loads(logged[0]["after_json"]), {"section_standard_id_gold_label": '["c1"]', "gold_label_model": "agent"})

    def test_a_label_set_by_another_writer_during_apply_fails_the_agreement(self) -> None:
        conn = RecordingConnection(
            lambda sql, _p: FakeResult(_section_rows({"s1": None, "s2": None, "s3": None}))
            if "FROM pdx.sections" in sql
            else FakeResult(rowcount=0 if "UPDATE pdx.sections" in sql else 1)
        )
        with self.assertRaisesRegex(RuntimeError, "another writer"):
            _ = CONTRACT.apply_one(fake_runtime(conn), conn, "a", self.JUDGMENT, _manifest(), _log(conn))  # pyright: ignore[reportArgumentType]

    def test_a_billed_provider_is_recorded_by_model_name(self) -> None:
        conn = _conn(_section_rows({"s1": None, "s2": None, "s3": None}))
        _ = CONTRACT.apply_one(fake_runtime(conn), conn, "a", self.JUDGMENT, _manifest(), _log(conn, "billed:gpt-5.4-mini"))  # pyright: ignore[reportArgumentType]
        self.assertEqual({p["model"] for sql, p in conn.executed if "UPDATE pdx.sections" in sql}, {"gpt-5.4-mini"})

    def test_sections_that_no_longer_exist_stop_the_agreement(self) -> None:
        for rows in (_section_rows({"s1": None}), _section_rows({"s1": None, "s2": None, "s3": None}, agreement="other")):
            conn = _conn(rows)
            with self.subTest(rows=len(rows)), self.assertRaisesRegex(SkipApply, "Prepare this agreement again"):
                _ = CONTRACT.apply_one(fake_runtime(conn), conn, "a", self.JUDGMENT, _manifest(), _log(conn))  # pyright: ignore[reportArgumentType]
            self.assertFalse(any("UPDATE" in sql or "INSERT" in sql for sql in conn.executed_sql))

    def test_the_dry_run_check_reads_only(self) -> None:
        conn = _conn(_section_rows({"s1": None, "s2": None, "s3": '["old"]'}))
        outcome = CONTRACT.check_one(fake_runtime(conn), conn, "a", self.JUDGMENT, _manifest())  # pyright: ignore[reportArgumentType]

        self.assertEqual(outcome, "would label 2 sections; 1 already have a gold label")
        self.assertTrue(all(sql.lstrip().upper().startswith("SELECT") for sql in conn.executed_sql))


class EligibleTests(unittest.TestCase):
    def test_each_agreement_not_taken_gets_a_reason(self) -> None:
        def state(u: str, **values: Any) -> AgreementState:
            return AgreementState(u, exists=True, in_pipeline=True, paginated=True, **values)

        states = {
            "ghost": AgreementState("ghost"),
            "unverified": state("unverified", has_latest_xml=True),
            "nosections": state("nosections", has_latest_xml=True, latest_xml_status="verified"),
            "labeled": state("labeled", has_latest_xml=True, latest_xml_status="verified", latest_section_count=80),
        }
        with (
            patch.object(taxonomy, "_eligible_section_counts", return_value={"waiting": 12}),
            patch.object(taxonomy, "fetch_states", lambda _c, _s, uuids: {u: states[u] for u in uuids}),
        ):
            skipped = CONTRACT.eligible(object(), "pdx", ["waiting", *states])  # pyright: ignore[reportArgumentType]

        self.assertNotIn("waiting", skipped)
        self.assertEqual(skipped["ghost"], "unknown agreement uuid")
        self.assertIn("not verified", skipped["unverified"])
        self.assertIn("run the sections step first", skipped["nosections"])
        self.assertIn("already has a gold taxonomy label", skipped["labeled"])

    def test_the_selection_is_the_pipelines_own_rule_and_scoped(self) -> None:
        conn = RecordingConnection(lambda _sql, _p: FakeResult([{"agreement_uuid": "A", "n": 4}]))
        counts = taxonomy._eligible_section_counts(conn, "pdx", ["a"])  # pyright: ignore[reportArgumentType]

        self.assertEqual(counts, {"a": 4})
        sql, params = conn.executed[0]
        self.assertEqual(params, {"auuids": ("a",)})
        for clause in ("x.latest = 1", "x.status = 'verified'", "section_standard_id_gold_label IS NULL", "[reserved]"):
            self.assertIn(clause, sql)


class PrepareTests(unittest.TestCase):
    def test_writes_one_line_per_section_and_the_code_table(self) -> None:
        rows = [
            {"agreement_uuid": "A", "section_uuid": "s1", "article_title": "ARTICLE V\n COVENANTS", "section_title": "No | Shop"},
            {"agreement_uuid": "A", "section_uuid": "s2", "article_title": None, "section_title": "x" * 400},
        ]
        lines: list[str] = []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("etl.defs.h_taxonomy_asset._fetch_taxonomy_json", return_value=TAXONOMY_ROWS),
            patch("etl.defs.h_taxonomy_asset._fetch_prediction_rows", return_value=rows) as fetch,
        ):
            rdir = ReviewDir(Path(tmp))
            rdir.in_dir.mkdir()
            conn = RecordingConnection(lambda _sql, _p: FakeResult())
            body = CONTRACT.prepare(fake_runtime(conn), conn, ["a"], rdir, lines.append)  # pyright: ignore[reportArgumentType]
            text = rdir.input_path("a").read_text()
            brief = rdir.brief_path.read_text()
            taxonomy_md = (rdir.root / "TAXONOMY.md").read_text()

        self.assertEqual(fetch.call_args.kwargs["agreement_uuids"], ["a"])
        self.assertEqual(text.splitlines()[:3], ["# a", "n | article title | section title", "1 | ARTICLE V COVENANTS | No / Shop"])
        self.assertEqual(len(text.splitlines()[3]), len("2 |  | ") + 160)
        self.assertEqual([s["section_uuid"] for s in body["items"]["a"]["sections"]], ["s1", "s2"])
        self.assertEqual((body["codes"], body["parents"]), (CODES, PARENTS))
        self.assertIn('{"1": ["T019"], "2": [], "3": ["T045", "T051"]}', brief)
        self.assertNotIn("{{RULES}}", brief)
        self.assertIn("T002 (L3)", taxonomy_md)
        self.assertEqual(lines[0], "PROGRESS review_taxonomy_prepare 0/1")


class BilledProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        billed.reset()
        self.addCleanup(billed.reset)

    def test_refused_while_billed_providers_are_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"PANDECTS_ALLOW_BILLED_PROVIDERS": "", "OPENAI_API_KEY": "k"}):
            conn = RecordingConnection(lambda _sql, _p: FakeResult())
            with self.assertRaises(billed.BilledProvidersDisabled):
                _ = CONTRACT.judge_billed(fake_runtime(conn), ReviewDir(Path(tmp)), _manifest(), lambda _line: None)

    def test_writes_the_same_output_format_and_skips_finished_agreements(self) -> None:
        requests: list[dict[str, Any]] = []
        answers: list[dict[str, list[str]]] = [
            {"s1": ["c1"], "s2": [], "s3": ["p2", "unknown-id"], "not-mine": ["c1"]},
            {"h1": ["c1"]},  # leaves h2 unanswered
        ]

        def create(**body: Any) -> Any:
            requests.append(body)
            return SimpleNamespace(output_text=json.dumps(answers.pop(0)))

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        manifest = _manifest()
        manifest["items"]["done"] = {"sections": [{"section_uuid": "d1", "article_title": "A", "section_title": "B"}]}
        manifest["items"]["half"] = {
            "sections": [{"section_uuid": f"h{i}", "article_title": "A", "section_title": "B"} for i in (1, 2)]
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("etl.defs.h_taxonomy_asset._oai_client", return_value=client),
            patch("etl.defs.h_taxonomy_asset._fetch_taxonomy_json", return_value=TAXONOMY_ROWS),
        ):
            rdir = ReviewDir(Path(tmp))
            rdir.out_dir.mkdir()
            _ = rdir.output_path("done").write_text('{"1": []}')
            conn = RecordingConnection(lambda _sql, _p: FakeResult())
            provider = CONTRACT.judge_billed(fake_runtime(conn), rdir, manifest, lambda _line: None)
            output = json.loads(rdir.output_path("a").read_text())
            untouched = rdir.output_path("done").read_text()
            half_written = rdir.output_path("half").exists()

        self.assertEqual(provider, "billed:gpt-5.4-mini")
        self.assertEqual(output, {"1": ["T002"], "2": [], "3": ["T004"]})
        self.assertEqual(untouched, '{"1": []}')
        self.assertEqual(len(requests), 2)
        # A section the model left out is not "no category": no file, so it is asked again.
        self.assertFalse(half_written)
        self.assertEqual(CONTRACT.billed_label(fake_runtime(conn)), "billed:gpt-5.4-mini")
        self.assertEqual(requests[0]["model"], "gpt-5.4-mini")
        # The billed output passes the same validator as an agent's file.
        self.assertEqual(CONTRACT.validate_one("a", output, manifest)[0], {"s1": ["c1"], "s2": [], "s3": ["p2"]})


if __name__ == "__main__":
    _ = unittest.main()
