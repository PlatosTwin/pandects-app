# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""The `page-labels` review contract, on fake connections (no database)."""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection

from etl.agent.review import page_labels
from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply, run_apply, run_validate, write_json
from etl.agent.review.page_labels import CONTRACT
from etl.agent.state import PAGINATION_GATE_REASON, AgreementState

UUID = "aaaaaaaa-0000-0000-0000-000000000001"

# Ten pages: 0 front_matter, 1 toc, 2-7 body, 8 sig, 9 back_matter.
MODEL = ["front_matter", "toc"] + ["body"] * 6 + ["sig", "back_matter"]
FLAGGED = {3, 8}  # review-flagged pages
KEEP_ALL = "2 of 2 review-flagged pages keep the model label"
GOOD_RUNS: list[dict[str, Any]] = [
    {"from": 0, "to": 0, "label": "front_matter"},
    {"from": 1, "to": 1, "label": "toc"},
    {"from": 2, "to": 7, "label": "body"},
    {"from": 8, "to": 8, "label": "sig"},
    {"from": 9, "to": 9, "label": "back_matter"},
]


def _page_uuid(order: int) -> str:
    return f"pppppppp-0000-0000-0000-{order:012d}"


def _manifest(gold: dict[int, str] | None = None) -> dict[str, Any]:
    gold = gold or {}
    return {
        "contract": "page-labels",
        "items": {
            UUID: {
                "pages": [
                    {"order": o, "page_uuid": _page_uuid(o), "model": MODEL[o], "gold": gold.get(o),
                     "flagged": o in FLAGGED}
                    for o in range(len(MODEL))
                ]
            }
        },
    }


def _state(**values: Any) -> AgreementState:
    base: dict[str, Any] = {"exists": True, "status": "verified", "in_pipeline": True, "paginated": True}
    base.update(values)
    return AgreementState(agreement_uuid=UUID, **base)


class EligibleTests(unittest.TestCase):
    def test_reasons_for_every_agreement_not_taken(self) -> None:
        states = {
            "u-unknown": AgreementState(agreement_uuid="u-unknown"),
            "u-invalid": AgreementState(agreement_uuid="u-invalid", exists=True, status="invalid"),
            "u-paginate": _state(paginated=False),
            "u-nopages": _state(),
            "u-validity": _state(agreement_is_gated=True),
            "u-free": _state(page_count=20, body_page_count=15, tagged_body_page_count=3),
            "u-held": _state(
                page_count=20, body_page_count=15, page_is_gated=True, review_flagged_pages=2,
                pages_without_gold_label=20,
            ),
        }
        with patch.object(page_labels, "fetch_states", return_value=states):
            skipped = CONTRACT.eligible(RecordingConnection(), "pdx", list(states))  # pyright: ignore[reportArgumentType]
        self.assertNotIn("u-held", skipped)
        self.assertEqual(skipped["u-unknown"], "unknown agreement uuid")
        self.assertIn("not a valid agreement", skipped["u-invalid"])
        self.assertEqual(skipped["u-paginate"], PAGINATION_GATE_REASON)
        self.assertEqual(skipped["u-nopages"], "no pages yet: run pre_processing first")
        self.assertIn("validity gate", skipped["u-validity"])
        self.assertIn("not held by the page-review gate (pipeline position: waiting:tagging)", skipped["u-free"])
        self.assertEqual(len(skipped), 6)

    def test_uppercase_uuids_keep_their_case_in_the_reasons(self) -> None:
        upper_held, upper_unknown = "AAAA-HELD", "BBBB-UNKNOWN"
        states = {
            "aaaa-held": _state(page_count=20, body_page_count=3, page_is_gated=True),
            "bbbb-unknown": AgreementState(agreement_uuid="bbbb-unknown"),
        }
        with patch.object(page_labels, "fetch_states", return_value=states) as fetch:
            skipped = CONTRACT.eligible(RecordingConnection(), "pdx", [upper_held, upper_unknown])  # pyright: ignore[reportArgumentType]
        self.assertEqual(skipped, {upper_unknown: "unknown agreement uuid"})
        self.assertEqual(sorted(fetch.call_args.args[2]), [upper_held, upper_unknown])

    def test_backlog_is_the_status_gate_position(self) -> None:
        states = {
            "b": _state(page_count=8, body_page_count=3, page_is_gated=True),
            "a": _state(page_count=8, body_page_count=8, tagged_body_page_count=8, page_is_gated=True),
            "c": _state(page_count=8, body_page_count=8, page_is_gated=False),
        }
        with patch.object(page_labels, "fetch_states", return_value=states):
            backlog = CONTRACT.backlog(RecordingConnection(), "pdx")  # pyright: ignore[reportArgumentType]
        self.assertEqual(backlog, ["b"])


class PrepareTests(unittest.TestCase):
    def test_writes_the_page_view_the_full_pages_and_the_manifest(self) -> None:
        long_text = "Start " + "x" * 600 + " End"

        def answer(sql: str, _params: object) -> FakeResult:
            if "FROM pdx.agreements" in sql:
                return FakeResult([{"target": "T Co", "acquirer": "A Co", "filing_date": "2026-12-01", "url": "U"}])
            if "FROM pdx.pages" in sql:
                return FakeResult(
                    [
                        {
                            "page_order": 0, "page_uuid": _page_uuid(0), "source_page_type": "toc",
                            "gold_label": None, "review_flag": 1, "page_type_prob_front_matter": 0.1,
                            "page_type_prob_toc": 0.6, "page_type_prob_body": 0.3, "page_type_prob_sig": 0,
                            "page_type_prob_back_matter": None, "processed_page_content": "Table  of\nContents",
                        },
                        {
                            "page_order": 1, "page_uuid": _page_uuid(1), "source_page_type": "body",
                            "gold_label": "body", "review_flag": 0, "page_type_prob_front_matter": 0,
                            "page_type_prob_toc": 0, "page_type_prob_body": 1, "page_type_prob_sig": 0,
                            "page_type_prob_back_matter": 0, "processed_page_content": long_text,
                        },
                    ]
                )
            return FakeResult()

        conn = RecordingConnection(answer)
        lines: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            rdir.in_dir.mkdir()
            body = CONTRACT.prepare(fake_runtime(conn), conn, [UUID], rdir, lines.append)  # pyright: ignore[reportArgumentType]
            view = rdir.input_path(UUID).read_text()
            full = json.loads(rdir.input_path(UUID, ".pages.json").read_text())
            brief = rdir.brief_path.read_text()
        self.assertIn("T Co / A Co | filed 2026-12-01 | U", view)
        self.assertIn("2 pages (orders 0 to 1)", view)
        self.assertIn(
            f"--- p0 {_page_uuid(0)} model=toc (f=0.10 t=0.60 b=0.30 s=0.00 m=0.00) REVIEW len=17", view
        )
        self.assertIn(f"--- p1 {_page_uuid(1)} model=body (f=0.00 t=0.00 b=1.00 s=0.00 m=0.00) gold=body len=", view)
        self.assertIn("Start x", view)
        self.assertIn(" … ", view)
        self.assertEqual(full, {"0": "Table  of\nContents", "1": long_text})
        self.assertEqual(
            body["items"][UUID]["pages"],
            [
                {"order": 0, "page_uuid": _page_uuid(0), "model": "toc", "gold": None, "flagged": True},
                {"order": 1, "page_uuid": _page_uuid(1), "model": "body", "gold": "body", "flagged": False},
            ],
        )
        self.assertEqual(body["page_orders_start_at"], 0)
        self.assertIn("Any body text makes the page body", brief)
        self.assertIn("Page orders start at 0", brief)
        self.assertEqual(lines, ["PROGRESS review_page-labels_prepare 0/1", "PROGRESS review_page-labels_prepare 1/1 pages=2"])
        self.assertTrue(all(sql.lstrip().startswith("SELECT") for sql in conn.executed_sql))


class ValidateTests(unittest.TestCase):
    def _check(self, output: Any, gold: dict[int, str] | None = None) -> tuple[Any, list[str]]:
        return CONTRACT.validate_one(UUID, output, _manifest(gold))

    def _rejected(self, output: Any) -> str:
        with self.assertRaises(ValueError) as ctx:
            _ = self._check(output)
        return str(ctx.exception)

    def test_accepts_good_runs_and_counts_pages_that_differ_from_the_model(self) -> None:
        runs = [dict(r) for r in GOOD_RUNS]
        runs[2] = {"from": 2, "to": 8, "label": "body"}
        runs[3] = {"from": 9, "to": 9, "label": "back_matter"}
        del runs[4]
        judgment, notes = self._check({"usable": True, "runs": runs, "notes": " ok "})
        self.assertEqual(judgment["labels"]["8"], "body")
        self.assertEqual(len(judgment["labels"]), 10)
        self.assertEqual(judgment["notes"], "ok")
        self.assertEqual(
            notes,
            ["1 of 10 pages differ from the model label", "1 of 2 review-flagged pages keep the model label"],
        )

    def test_gap(self) -> None:
        runs = [GOOD_RUNS[0], GOOD_RUNS[1], {"from": 3, "to": 7, "label": "body"}, *GOOD_RUNS[3:]]
        self.assertIn("pages 2 to 2 are in no run", self._rejected({"usable": True, "runs": runs}))

    def test_gap_at_start_and_end(self) -> None:
        message = self._rejected({"usable": True, "runs": GOOD_RUNS[1:4]})
        self.assertIn("run 1 starts at page 1: pages 0 to 0 are in no run", message)
        self.assertIn("pages 9 to 9 are in no run", message)

    def test_overlap(self) -> None:
        runs = [GOOD_RUNS[0], {"from": 1, "to": 2, "label": "toc"}, *GOOD_RUNS[2:]]
        self.assertIn("starts at page 2, which run 2 (1-2) already covers", self._rejected({"usable": True, "runs": runs}))

    def test_wrong_order(self) -> None:
        runs = [GOOD_RUNS[0], GOOD_RUNS[2], GOOD_RUNS[1], *GOOD_RUNS[3:]]
        self.assertIn("is out of order", self._rejected({"usable": True, "runs": runs}))

    def test_unknown_label(self) -> None:
        runs = [*GOOD_RUNS[:4], {"from": 9, "to": 9, "label": "exhibit"}]
        self.assertIn("unknown label 'exhibit'", self._rejected({"usable": True, "runs": runs}))

    def test_off_by_one_is_rejected_not_shifted(self) -> None:
        runs = [{"from": r["from"] + 1, "to": r["to"] + 1, "label": r["label"]} for r in GOOD_RUNS]
        message = self._rejected({"usable": True, "runs": runs})
        self.assertIn("off by one", message)
        self.assertIn("pages are 0 to 9", message)

    def test_page_that_does_not_exist(self) -> None:
        runs = [*GOOD_RUNS[:4], {"from": 9, "to": 12, "label": "back_matter"}]
        self.assertIn("page 12 does not exist", self._rejected({"usable": True, "runs": runs}))

    def test_bad_run_shapes(self) -> None:
        runs = [
            {"from": 0, "to": 0},
            {"from": 1, "to": 1, "label": "toc", "x": 1},
            {"from": "2", "to": 7, "label": "body"},
            {"from": True, "to": 8, "label": "sig"},
            {"from": 9, "to": 8, "label": "back_matter"},
        ]
        message = self._rejected({"usable": True, "runs": runs})
        self.assertIn("run 1: needs exactly from, to and label (missing label)", message)
        self.assertIn("run 2: needs exactly from, to and label (unknown x)", message)
        self.assertIn("run 3: from and to must be whole numbers", message)
        self.assertIn("run 4: from and to must be whole numbers", message)
        self.assertIn("run 5: from 9 is after to 8", message)

    def test_no_body_page(self) -> None:
        runs = [GOOD_RUNS[0], {"from": 1, "to": 9, "label": "back_matter"}]
        self.assertIn("no page is labeled body", self._rejected({"usable": True, "runs": runs}))

    def test_not_usable_needs_notes_and_no_runs(self) -> None:
        self.assertIn("needs `notes`", self._rejected({"usable": False}))
        self.assertIn("needs `notes`", self._rejected({"usable": False, "notes": "  "}))
        self.assertIn("takes no runs", self._rejected({"usable": False, "notes": "proxy", "runs": GOOD_RUNS}))
        judgment, notes = self._check({"usable": False, "notes": "a proxy statement"})
        self.assertEqual(judgment, {"usable": False, "notes": "a proxy statement"})
        self.assertEqual(notes, ["not usable: nothing will be written"])

    def test_usable_must_be_a_boolean_and_keys_are_known(self) -> None:
        self.assertIn("`usable` must be true or false", self._rejected({"usable": "yes", "runs": GOOD_RUNS}))
        self.assertIn("unknown keys extra", self._rejected({"usable": True, "runs": GOOD_RUNS, "extra": 1}))
        self.assertIn("`notes` must be a string", self._rejected({"usable": True, "runs": GOOD_RUNS, "notes": 3}))
        self.assertIn("does not match", self._rejected({"usable": True, "runs": GOOD_RUNS, "agreement_uuid": "x"}))
        self.assertIn("one JSON object", self._rejected([GOOD_RUNS]))
        self.assertIn("non-empty `runs`", self._rejected({"usable": True, "runs": []}))

    def test_notes_for_few_body_pages_and_unusual_order(self) -> None:
        runs = [
            {"from": 0, "to": 0, "label": "toc"},
            {"from": 1, "to": 1, "label": "front_matter"},
            {"from": 2, "to": 3, "label": "body"},
            {"from": 4, "to": 4, "label": "sig"},
            {"from": 5, "to": 6, "label": "body"},
            {"from": 7, "to": 9, "label": "back_matter"},
        ]
        _, notes = self._check({"usable": True, "runs": runs})
        self.assertIn("only 4 body pages: the agreement stays at the page gate (needs 5)", notes)
        self.assertIn("labels are not in the usual order front_matter, toc, body, sig, back_matter", notes)

    def test_a_judgment_equal_to_the_model_everywhere_is_accepted_with_a_plain_note(self) -> None:
        judgment, notes = self._check({"usable": True, "runs": GOOD_RUNS})
        self.assertTrue(judgment["usable"])
        self.assertEqual(
            notes,
            [
                "0 of 10 pages differ from the model label",
                "the judgment equals the model label on every page: confirm that each flagged page was read",
                KEEP_ALL,
            ],
        )

    def test_agreement_uuid_in_the_file_matches_without_case(self) -> None:
        manifest = _manifest()
        manifest["items"] = {UUID.upper(): manifest["items"][UUID]}
        judgment, _ = CONTRACT.validate_one(UUID.upper(), {"usable": True, "runs": GOOD_RUNS, "agreement_uuid": UUID}, manifest)
        self.assertTrue(judgment["usable"])

    def test_toc_then_front_matter_then_body_is_the_usual_order(self) -> None:
        runs = [
            {"from": 0, "to": 0, "label": "toc"},
            {"from": 1, "to": 1, "label": "front_matter"},
            *GOOD_RUNS[2:],
        ]
        _, notes = self._check({"usable": True, "runs": runs})
        self.assertEqual(notes, ["2 of 10 pages differ from the model label", KEEP_ALL])

    def test_run_validate_reads_the_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            write_json(rdir.manifest_path, _manifest())
            result, ok = run_validate(CONTRACT, rdir, emit=lambda _line: None)
            self.assertEqual((ok, result["missing"]), (False, [UUID]))
            write_json(rdir.output_path(UUID), {"usable": True, "runs": GOOD_RUNS, "notes": ""})
            result, ok = run_validate(CONTRACT, rdir, emit=lambda _line: None)
        self.assertTrue(ok)
        self.assertEqual(result["accepted"], [UUID])


class _PagesConn(RecordingConnection):
    """Answers the apply step's page read; every other SELECT is unexpected, writes are recorded."""

    def __init__(self, rows: list[dict[str, Any]], *, update_rowcount: int = 1) -> None:
        super().__init__()
        self.rows: list[dict[str, Any]] = rows
        self.update_rowcount: int = update_rowcount

    def respond(self, sql: str, params: object) -> FakeResult | None:
        if "FROM pdx.pages p" in sql and "LEFT JOIN pdx.tagged_outputs" in sql:
            return FakeResult(self.rows)
        if sql.lstrip().startswith(("UPDATE pdx.pages", "INSERT INTO pdx.agent_review_log")):
            if not isinstance(params, dict):
                raise AssertionError(f"write without params: {sql}")
            return FakeResult(rowcount=self.update_rowcount if sql.lstrip().startswith("UPDATE") else 1)
        if sql == "SET SESSION TRANSACTION READ ONLY":
            return FakeResult()
        return None


def _rows(gold: dict[int, str] | None = None, tags: set[int] | None = None, model: list[str] | None = None) -> list[dict[str, Any]]:
    gold, tags, model = gold or {}, tags or set(), model or MODEL
    return [
        {
            "page_uuid": _page_uuid(o), "page_order": o, "gold_label": gold.get(o),
            "source_page_type": model[o], "has_tags": 1 if o in tags else 0,
        }
        for o in range(len(model))
    ]


def _judgment(runs: list[dict[str, Any]] | None = None, gold: dict[int, str] | None = None) -> Any:
    judgment, _ = CONTRACT.validate_one(UUID, {"usable": True, "runs": runs or GOOD_RUNS}, _manifest(gold))
    return judgment


class ApplyTests(unittest.TestCase):
    def _apply(self, conn: _PagesConn, judgment: Any, gold: dict[int, str] | None = None) -> str:
        log = ReviewLog(conn, "pdx", contract="page-labels", provider="agent", run_tag="t", source_dir="/r")  # pyright: ignore[reportArgumentType]
        return CONTRACT.apply_one(fake_runtime(conn), conn, UUID, judgment, _manifest(gold), log)  # pyright: ignore[reportArgumentType]

    def test_writes_every_page_and_logs_each_changed_page(self) -> None:
        conn = _PagesConn(_rows(gold={0: "front_matter"}))
        outcome = self._apply(conn, _judgment(gold={0: "front_matter"}), gold={0: "front_matter"})
        self.assertEqual(outcome, f"set gold labels on 9 of 10 pages; 6 body pages; {KEEP_ALL}")
        updates = [(sql, p) for sql, p in conn.executed if sql.lstrip().startswith("UPDATE")]
        logs = [p for sql, p in conn.executed if "agent_review_log" in sql]
        self.assertEqual(len(updates), 9)
        self.assertEqual(len(logs), 9)
        self.assertEqual({p["page_uuid"] for _, p in updates}, {_page_uuid(o) for o in range(1, 10)})
        first = logs[0]
        self.assertEqual(
            (first["target_table"], first["target_key"], first["action"], first["agreement_uuid"]),
            ("pages", _page_uuid(1), "gold_label", UUID),
        )
        self.assertEqual(json.loads(first["before_json"]), {"gold_label": None})
        self.assertEqual(json.loads(first["after_json"]), {"gold_label": "toc"})

    def test_only_pages_gold_label_is_written(self) -> None:
        conn = _PagesConn(_rows())
        _ = self._apply(conn, _judgment())
        writes = [sql for sql in conn.executed_sql if not sql.lstrip().startswith("SELECT")]
        for sql in writes:
            if "agent_review_log" in sql:
                continue
            flat = " ".join(sql.split())
            self.assertTrue(flat.startswith("UPDATE pdx.pages SET gold_label = :gold_label WHERE"), flat)
            self.assertNotIn("review_flag", flat)
            self.assertNotIn("source_page_type", flat)
        self.assertEqual(len(writes), 20)

    def test_check_one_writes_nothing(self) -> None:
        conn = _PagesConn(_rows())
        outcome = CONTRACT.check_one(fake_runtime(conn), conn, UUID, _judgment(), _manifest())  # pyright: ignore[reportArgumentType]
        self.assertEqual(outcome, f"would set gold labels on 10 of 10 pages; 6 body pages; {KEEP_ALL}")
        self.assertTrue(all(sql.lstrip().startswith("SELECT") for sql in conn.executed_sql))

    def test_outcome_warns_about_few_body_pages_and_tagged_pages_leaving_body(self) -> None:
        runs = [
            GOOD_RUNS[0], GOOD_RUNS[1], {"from": 2, "to": 4, "label": "body"},
            {"from": 5, "to": 5, "label": "sig"}, {"from": 6, "to": 9, "label": "back_matter"},
        ]
        conn = _PagesConn(_rows(tags={2, 3, 4, 5, 6}))
        outcome = self._apply(conn, _judgment(runs))
        self.assertIn("3 body pages; 1 of 2 review-flagged pages keep the model label", outcome)
        self.assertIn("stays at the page gate: fewer than 5 body pages", outcome)
        self.assertIn("2 tagged pages leave body", outcome)

    def test_skip_when_not_usable(self) -> None:
        conn = _PagesConn(_rows())
        with self.assertRaises(SkipApply) as ctx:
            _ = self._apply(conn, {"usable": False, "notes": "proxy statement"})
        self.assertIn("proxy statement", str(ctx.exception))
        self.assertEqual(conn.executed, [])
        with self.assertRaises(SkipApply):
            _ = CONTRACT.check_one(fake_runtime(conn), conn, UUID, {"usable": False, "notes": "x"}, _manifest())  # pyright: ignore[reportArgumentType]

    def test_skip_when_a_page_was_added_or_removed(self) -> None:
        for rows in (_rows()[:-1], [*_rows(), {**_rows()[0], "page_uuid": "new", "page_order": 10}]):
            conn = _PagesConn(rows)
            with self.assertRaises(SkipApply) as ctx:
                _ = self._apply(conn, _judgment())
            self.assertIn("page set changed since prepare", str(ctx.exception))
            self.assertFalse(any(sql.lstrip().startswith(("UPDATE", "INSERT")) for sql in conn.executed_sql))

    def test_skip_when_pages_were_reordered_or_got_new_uuids(self) -> None:
        swapped = _rows()
        swapped[0]["page_order"], swapped[1]["page_order"] = 1, 0
        renamed = _rows()
        renamed[3]["page_uuid"] = "other"
        for rows in (swapped, renamed):
            with self.assertRaises(SkipApply):
                _ = self._apply(_PagesConn(rows), _judgment())

    def test_skip_when_gold_labels_changed_after_prepare(self) -> None:
        conn = _PagesConn(_rows(gold={4: "sig"}))
        with self.assertRaises(SkipApply) as ctx:
            _ = self._apply(conn, _judgment())
        self.assertIn("different gold label after prepare", str(ctx.exception))

    def test_apply_locks_the_pages_and_writes_only_while_the_old_value_holds(self) -> None:
        conn = _PagesConn(_rows(gold={0: "front_matter"}))
        _ = self._apply(conn, _judgment(gold={0: "front_matter"}), gold={0: "front_matter"})
        reads = [sql for sql in conn.executed_sql if sql.lstrip().startswith("SELECT")]
        self.assertEqual(len(reads), 1)
        self.assertIn("FOR UPDATE", reads[0])
        updates = [(sql, p) for sql, p in conn.executed if sql.lstrip().startswith("UPDATE")]
        self.assertTrue(all("AND gold_label <=> :old" in sql for sql, _ in updates))
        self.assertEqual(updates[0][1]["old"], None)
        logs = [p for sql, p in conn.executed if "agent_review_log" in sql]
        self.assertEqual([json.loads(p["before_json"])["gold_label"] for p in logs], [u[1]["old"] for u in updates])

    def test_dry_run_does_not_lock(self) -> None:
        conn = _PagesConn(_rows())
        _ = CONTRACT.check_one(fake_runtime(conn), conn, UUID, _judgment(), _manifest())  # pyright: ignore[reportArgumentType]
        self.assertFalse(any("FOR UPDATE" in sql for sql in conn.executed_sql))

    def test_a_page_changed_during_apply_raises_so_the_transaction_rolls_back(self) -> None:
        conn = _PagesConn(_rows(), update_rowcount=0)
        with self.assertRaises(SkipApply) as ctx:
            _ = self._apply(conn, _judgment())
        self.assertIn("changed during apply", str(ctx.exception))
        self.assertIn("nothing was written", str(ctx.exception))
        self.assertEqual(sum(1 for sql in conn.executed_sql if sql.lstrip().startswith("UPDATE")), 1)

    def test_a_second_apply_skips_as_already_applied(self) -> None:
        applied = {o: MODEL[o] for o in range(len(MODEL))}
        for check in (False, True):
            conn = _PagesConn(_rows(gold=applied))
            with self.assertRaises(SkipApply) as ctx:
                if check:
                    _ = CONTRACT.check_one(fake_runtime(conn), conn, UUID, _judgment(), _manifest())  # pyright: ignore[reportArgumentType]
                else:
                    _ = self._apply(conn, _judgment())
            self.assertIn("already applied", str(ctx.exception))
            self.assertNotIn("different gold label", str(ctx.exception))
            self.assertFalse(any(sql.lstrip().startswith(("UPDATE", "INSERT")) for sql in conn.executed_sql))

    def test_run_apply_dry_run_lists_not_usable_for_the_owner(self) -> None:
        conn = _PagesConn(_rows())
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            manifest = _manifest()
            manifest["items"]["bbbbbbbb-0000-0000-0000-000000000002"] = manifest["items"][UUID]
            write_json(rdir.manifest_path, manifest)
            write_json(rdir.output_path(UUID), {"usable": True, "runs": GOOD_RUNS})
            write_json(rdir.output_path("bbbbbbbb-0000-0000-0000-000000000002"), {"usable": False, "notes": "scrambled"})
            result, ok = run_apply(CONTRACT, fake_runtime(conn), rdir, dry_run=True, run_tag="t", emit=lambda _l: None)
        self.assertTrue(ok)
        self.assertEqual(result["would_apply"], {UUID: f"would set gold labels on 10 of 10 pages; 6 body pages; {KEEP_ALL}"})
        self.assertIn("scrambled", result["skipped"]["bbbbbbbb-0000-0000-0000-000000000002"])
        self.assertEqual(result["next_steps"], ["tagging", "xml_build", "xml_verify", "sections"])


class ContractShapeTests(unittest.TestCase):
    def test_contract_facts(self) -> None:
        self.assertEqual(CONTRACT.name, "page-labels")
        self.assertFalse(CONTRACT.has_billed_provider)
        self.assertEqual(CONTRACT.gate, "page_review")
        self.assertEqual(CONTRACT.next_steps, ("tagging", "xml_build", "xml_verify", "sections"))


if __name__ == "__main__":
    _ = unittest.main()
