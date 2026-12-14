# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection
from sqlalchemy.engine import Connection

from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply, run_apply, run_prepare, run_validate
from etl.agent.review.duplicates import BRIEF, DuplicatesContract

NEW = "11111111-1111-5111-8111-111111111111"
NEW2 = "44444444-4444-5444-8444-444444444444"
OLD_A = "22222222-2222-5222-8222-222222222222"
OLD_B = "33333333-3333-5333-8333-333333333333"
URL = "https://www.sec.gov/Archives/edgar/data/1/000/ex2-1.htm"
OLD_B_URL = "https://www.sec.gov/Archives/edgar/data/2/000/old-b.htm"


def _agreement(uuid: str, *, status: str | None = None, page_count: int = 0) -> dict[str, Any]:
    return {
        "agreement_uuid": uuid,
        "url": URL,
        "secondary_filing_url": None,
        "filing_date": "2026-12-01",
        "form_type": "8-K",
        "exhibit_type": "2",
        "filing_company_name": "Buyer Inc.",
        "target": "Target Corp.",
        "acquirer": "Buyer Inc.",
        "status": status,
        "source": "edgar",
        "paginated": None,
        "page_count": page_count,
    }


def _pair(review_id: int, new: str, existing: str, *, resolved: int = 0) -> dict[str, Any]:
    return {
        "existing_url": OLD_B_URL if existing == OLD_B else URL,
        "review_id": review_id,
        "created_at": "2026-12-12 00:00:00",
        "new_agreement_uuid": new,
        "new_url": URL,
        "existing_agreement_uuid": existing,
        "jaccard": 0.75,
        "containment": None,
        "fingerprint_match": 1,
        "reason": "cover_party_conflict",
        "resolved": resolved,
    }


class _DB:
    def __init__(
        self,
        agreements: Sequence[dict[str, Any]] = (),
        pairs: Sequence[dict[str, Any]] = (),
        pages: dict[str, list[str]] | None = None,
        rowcount: int = 1,
    ) -> None:
        self.agreements: dict[str, dict[str, Any]] = {a["agreement_uuid"]: a for a in agreements}
        self.pairs: list[dict[str, Any]] = list(pairs)
        self.pages: dict[str, list[str]] = pages or {}
        self.rowcount: int = rowcount
        self.conn: RecordingConnection = RecordingConnection(self.answer)

    @property
    def sa(self) -> Connection:
        return cast(Connection, cast(object, self.conn))

    def answer(self, sql: str, params: Any) -> FakeResult | None:
        if "agent_review_log" in sql:
            return FakeResult(rowcount=1)
        if sql.lstrip().startswith("UPDATE"):
            return FakeResult(rowcount=self.rowcount)
        if "SET SESSION TRANSACTION READ ONLY" in sql:
            return FakeResult()
        if "SELECT DISTINCT new_agreement_uuid" in sql:
            return FakeResult([(p["new_agreement_uuid"],) for p in self.pairs if not p["resolved"]])
        if "WHERE review_id IN" in sql:
            return FakeResult([p for p in self.pairs if p["review_id"] in set(params["ids"])])
        if "agreement_dedupe_review" in sql:
            wanted = set(params["auuids"])
            if "OR existing_agreement_uuid IN" in sql:
                hit = [p for p in self.pairs if wanted & {p["new_agreement_uuid"], p["existing_agreement_uuid"]}]
            else:
                hit = [p for p in self.pairs if p["new_agreement_uuid"] in wanted]
            return FakeResult([p for p in hit if not p["resolved"]])
        if "processed_page_content" in sql:
            return FakeResult([{"content": c} for c in self.pages.get(params["uuid"], [])])
        if "SELECT a.agreement_uuid, a.status" in sql:
            wanted = set(params["auuids"])
            return FakeResult(
                [
                    {"agreement_uuid": u, "status": a["status"], "page_count": a["page_count"]}
                    for u, a in self.agreements.items()
                    if u in wanted
                ]
            )
        if "a.secondary_filing_url" in sql:
            return FakeResult([a for u, a in self.agreements.items() if u in set(params["auuids"])])
        return None


MANIFEST: dict[str, Any] = {"items": {NEW: {"pairs": {"5": OLD_A, "6": OLD_B}}}}


def _out(*pairs: tuple[int, str, str]) -> dict[str, Any]:
    return {"pairs": [{"review_id": r, "verdict": v, "keep": k, "reason": "parties and dates compared"} for r, v, k in pairs]}


def _no_delete(test: unittest.TestCase, conn: RecordingConnection) -> None:
    for sql in conn.executed_sql:
        test.assertNotIn("DELETE", sql.upper())


class EligibleTests(unittest.TestCase):
    def test_reasons(self) -> None:
        db = _DB(pairs=[_pair(5, NEW, OLD_A), _pair(7, NEW2, OLD_B, resolved=1)])
        skipped = DuplicatesContract().eligible(db.sa, "pdx", [NEW, OLD_A, NEW2, "ghost"])
        self.assertNotIn(NEW, skipped)
        self.assertIn("only the existing side", skipped[OLD_A])
        self.assertIn(NEW, skipped[OLD_A])
        self.assertEqual(skipped[NEW2], "no open duplicate pairs")
        self.assertEqual(skipped["ghost"], "no open duplicate pairs")

    def test_backlog(self) -> None:
        db = _DB(pairs=[_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B), _pair(7, NEW2, OLD_B, resolved=1)])
        self.assertEqual(DuplicatesContract().backlog(db.sa, "pdx"), [NEW])


class PrepareTests(unittest.TestCase):
    def test_writes_input_brief_and_manifest(self) -> None:
        db = _DB(
            [_agreement(NEW), _agreement(OLD_A, status="verified", page_count=50)],
            [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)],
            pages={OLD_A: ["OLD A PAGE ONE", "OLD A PAGE TWO"]},
        )
        lines: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            result = run_prepare(DuplicatesContract(), fake_runtime(db.conn), None, ReviewDir(root), dry_run=False,
                                 emit=lines.append)
            self.assertEqual(result["prepared"], [NEW])
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["items"][NEW], {"pairs": {"5": OLD_A, "6": OLD_B}})
            body = (root / "in" / f"{NEW}.md").read_text()
            self.assertIn("## Pair 5", body)
            self.assertIn("## Pair 6", body)
            self.assertIn("jaccard: 0.750; containment: (none); fingerprint match: yes", body)
            self.assertIn("cover_party_conflict", body)
            self.assertIn("OLD A PAGE ONE", body)
            self.assertIn("This agreement has no pages in the database", body)  # the new side
            self.assertIn("no agreements row", body)  # OLD_B
            self.assertIn(f"- URL (from the dedupe pair): {OLD_B_URL}", body)
            self.assertIn("Stored target: Target Corp.", body)
            self.assertIn("version in force at closing", (root / "BRIEF.md").read_text())
        self.assertIn("PROGRESS review_duplicates_prepare 1/1", lines)
        _no_delete(self, db.conn)


class ValidateTests(unittest.TestCase):
    contract: DuplicatesContract = DuplicatesContract()

    def _errors(self, output: Any) -> str:
        with self.assertRaises(ValueError) as caught:
            _ = self.contract.validate_one(NEW, output, MANIFEST)
        return str(caught.exception)

    def test_accepts_a_good_output(self) -> None:
        judgment, notes = self.contract.validate_one(
            NEW, _out((6, "same_document", "existing"), (5, "different", "both")), MANIFEST
        )
        self.assertEqual([p["review_id"] for p in judgment], [5, 6])
        self.assertEqual(judgment[1]["existing_uuid"], OLD_B)
        self.assertEqual(notes, [])

    def test_rules(self) -> None:
        good = {"review_id": 6, "verdict": "different", "keep": "both", "reason": "r"}
        cases: list[tuple[Any, str]] = [
            ([], "one JSON object"),
            ({"pairs": {}}, "one JSON object"),
            ({"pairs": [], "notes": 1}, "one JSON object"),
            ({"pairs": ["x", good]}, "pairs[0]: must be an object"),
            ({"pairs": [{**good, "extra": 1}]}, "unknown keys extra"),
            ({"pairs": [{"review_id": 5, "verdict": "different", "keep": "both"}, good]}, "missing keys reason"),
            ({"pairs": [{**good, "review_id": "5"}, good]}, "review_id must be an integer"),
            ({"pairs": [{**good, "review_id": True}, good]}, "review_id must be an integer"),
            ({"pairs": [{**good, "review_id": 9}, good]}, "review_id 9: not an open pair"),
            ({"pairs": [good, good]}, "review_id 6: given more than once"),
            (_out((5, "same", "both"), (6, "different", "both")), "verdict must be one of"),
            (_out((5, "different", "old"), (6, "different", "both")), "keep must be one of"),
            (_out((5, "different", "new"), (6, "different", "both")), "a 'different' verdict keeps both"),
            (_out((5, "same_document", "both"), (6, "different", "both")), "keeps one side"),
            (_out((5, "same_deal_new_version", "both"), (6, "different", "both")), "keeps one side"),
            ({"pairs": [{**good, "reason": " "}, {**good, "review_id": 5}]}, "reason must be a non-empty string"),
            (_out((6, "different", "both")), "1 open pairs have no entry: review_id 5"),
            (_out((5, "same_document", "existing"), (6, "same_document", "new")), "contradict each other"),
            (_out((5, "same_deal_new_version", "new"), (6, "same_document", "existing")), "contradict each other"),
        ]
        for output, expected in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected, self._errors(output))

    def test_a_bad_entry_is_not_also_reported_missing(self) -> None:
        errors = self._errors(_out((5, "same", "both"), (6, "different", "both")))
        self.assertNotIn("have no entry", errors)


def _verified(*uuids: str) -> list[dict[str, Any]]:
    return [_agreement(u, status="verified", page_count=30) for u in uuids]


class ApplyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.folder: Path = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _apply(self, db: _DB, output: dict[str, Any], *, manifest: dict[str, Any] = MANIFEST) -> str:
        judgment, _ = DuplicatesContract().validate_one(NEW, output, manifest)
        log = ReviewLog(db.sa, "pdx", contract="duplicates", provider="agent", run_tag="t", source_dir=str(self.folder))
        return DuplicatesContract().apply_one(fake_runtime(db.conn), db.sa, NEW, judgment, manifest, log)

    def _owner_file(self) -> list[dict[str, Any]]:
        path = self.folder / "owner_actions.json"
        return json.loads(path.read_text()) if path.is_file() else []

    @staticmethod
    def _logs(db: _DB) -> list[dict[str, Any]]:
        return [e[1] for e in db.conn.executed if "agent_review_log" in e[0]]

    @staticmethod
    def _updates(db: _DB) -> list[tuple[str, Any]]:
        return [e for e in db.conn.executed if e[0].lstrip().startswith("UPDATE")]

    def test_different_resolves_every_pair(self) -> None:
        db = _DB([_agreement(NEW)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        outcome = self._apply(db, _out((5, "different", "both"), (6, "different", "both")))
        self.assertEqual(outcome, "resolved 2 pairs (different 2)")
        logs = self._logs(db)
        self.assertEqual([(lg["target_table"], lg["target_key"], lg["action"]) for lg in logs],
                         [("agreement_dedupe_review", "5", "resolve"), ("agreement_dedupe_review", "6", "resolve")])
        self.assertEqual(json.loads(logs[0]["before_json"]), {"resolved": 0})
        self.assertEqual(
            json.loads(logs[0]["after_json"]),
            {"resolved": 1, "verdict": "different", "keep": "both", "other_uuid": OLD_A,
             "reason": "parties and dates compared"},
        )
        updates = self._updates(db)
        self.assertEqual(len(updates), 2)
        self.assertIn("SET resolved = 1", updates[0][0])
        self.assertIn("resolved = 0", updates[0][0])
        self.assertEqual(updates[0][1], {"review_id": 5})
        self.assertFalse(any("agreements SET" in u[0] for u in updates))
        self.assertTrue(any("FOR UPDATE" in s for s in db.conn.executed_sql))
        self.assertEqual(self._owner_file(), [])
        self.assertFalse((self.folder / "owner_actions.json").exists())
        _no_delete(self, db.conn)

    def test_copy_of_existing_sets_the_new_agreement_invalid_once(self) -> None:
        db = _DB([_agreement(NEW), *_verified(OLD_A, OLD_B)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        outcome = self._apply(db, _out((5, "same_document", "existing"), (6, "same_document", "existing")))
        self.assertIn("set the new agreement's status to invalid", outcome)
        status_updates = [u for u in self._updates(db) if "agreements SET status" in u[0]]
        self.assertEqual(len(status_updates), 1)
        self.assertIn("status IS NULL", status_updates[0][0])
        self.assertEqual(status_updates[0][1], {"uuid": NEW})
        status_log = [lg for lg in self._logs(db) if lg["target_table"] == "agreements"]
        self.assertEqual(len(status_log), 1)
        self.assertEqual(json.loads(status_log[0]["before_json"]), {"status": None})
        self.assertEqual(json.loads(status_log[0]["after_json"]), {"status": "invalid"})
        _no_delete(self, db.conn)

    def test_never_sets_invalid_while_the_kept_copy_is_not_verified(self) -> None:
        # The kept copy still waits at the validity gate: if it is rejected later, no copy is left.
        db = _DB([_agreement(NEW), _agreement(OLD_A), *_verified(OLD_B)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        with self.assertRaisesRegex(SkipApply, f"{OLD_A} is not verified yet: judge its validity first"):
            _ = self._apply(db, _out((5, "same_document", "existing"), (6, "same_document", "existing")))
        self.assertEqual(self._updates(db), [])

    def test_a_verified_or_paged_copy_is_named_for_the_owner(self) -> None:
        for row in (_agreement(NEW, status="verified", page_count=40), _agreement(NEW, page_count=12)):
            with self.subTest(status=row["status"]):
                db = _DB([row, *_verified(OLD_A)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
                outcome = self._apply(db, _out((5, "same_document", "existing"), (6, "different", "both")))
                self.assertIn(f"owner: retire {NEW}, a copy of {OLD_A}", outcome)
                self.assertIn("left unchanged", outcome)
                self.assertFalse(any("agreements SET" in u[0] for u in self._updates(db)))
                self.assertEqual(len(self._updates(db)), 2)
                _no_delete(self, db.conn)
        owner = self._owner_file()
        # one line per subtest: the two lines differ in the status and page count they name
        self.assertEqual(len([e for e in owner if f"retire {NEW}, a copy of {OLD_A}" in e["action"]]), 2)
        self.assertEqual({e["contract"] for e in owner}, {"duplicates"})
        self.assertEqual({e["agreement_uuid"] for e in owner}, {NEW})

    def test_owner_lines_are_not_written_twice(self) -> None:
        for _ in range(2):
            db = _DB([_agreement(NEW, status="verified", page_count=40), *_verified(OLD_A)],
                     [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
            _ = self._apply(db, _out((5, "same_document", "existing"), (6, "different", "both")))
        self.assertEqual(len(self._owner_file()), 1)

    def test_an_invalid_copy_needs_nothing(self) -> None:
        db = _DB([_agreement(NEW, status="invalid"), *_verified(OLD_A)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        outcome = self._apply(db, _out((5, "same_document", "existing"), (6, "different", "both")))
        self.assertNotIn("owner", outcome)
        self.assertFalse(any("agreements SET" in u[0] for u in self._updates(db)))

    def test_versions_and_existing_copies_are_only_named(self) -> None:
        db = _DB([_agreement(NEW)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        outcome = self._apply(db, _out((5, "same_deal_new_version", "new"), (6, "same_document", "new")))
        self.assertIn(f"owner: {OLD_A} is superseded by {NEW}", outcome)
        self.assertIn(f"owner: retire {OLD_B}, a copy of the new agreement {NEW}", outcome)
        self.assertFalse(any("agreements SET" in u[0] for u in self._updates(db)))
        actions = [e["action"] for e in self._owner_file()]
        self.assertEqual(len(actions), 2)
        self.assertTrue(any(f"{OLD_A} is superseded by {NEW}" in a for a in actions))
        db = _DB([_agreement(NEW), *_verified(OLD_A)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        outcome = self._apply(db, _out((5, "same_deal_new_version", "existing"), (6, "different", "both")))
        self.assertIn(f"owner: {NEW} is superseded by {OLD_A}", outcome)
        self.assertFalse(any("agreements SET" in u[0] for u in self._updates(db)))
        self.assertEqual(len(self._owner_file()), 3)
        _no_delete(self, db.conn)

    def test_some_pairs_already_resolved(self) -> None:
        db = _DB([_agreement(NEW)], [_pair(5, NEW, OLD_A, resolved=1), _pair(6, NEW, OLD_B)])
        outcome = self._apply(db, _out((5, "different", "both"), (6, "different", "both")))
        self.assertEqual(outcome, "resolved 1 pairs (different 1); 1 already resolved")
        self.assertEqual(len(self._updates(db)), 1)

    def test_skips(self) -> None:
        both = _out((5, "different", "both"), (6, "different", "both"))
        copy = _out((5, "same_document", "existing"), (6, "different", "both"))
        version_new = _out((5, "same_deal_new_version", "new"), (6, "different", "both"))
        pairs = [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)]
        cases: list[tuple[_DB, dict[str, Any], str]] = [
            (_DB([], [_pair(5, NEW, OLD_A, resolved=1), _pair(6, NEW, OLD_B, resolved=1)]), both, "already resolved"),
            (_DB([], [_pair(6, NEW, OLD_B)]), both, "pair 5 no longer exists"),
            (_DB([], [_pair(5, NEW2, OLD_A), _pair(6, NEW, OLD_B)]), both, "now names other agreements"),
            (_DB([], [_pair(5, NEW, OLD_B), _pair(6, NEW, OLD_B)]), both, "now names other agreements"),
            (_DB([], pairs, rowcount=0), both, "changed during apply"),
            (_DB([_agreement(NEW), *_verified(OLD_A)], pairs, rowcount=0), copy, "changed"),
            (_DB([_agreement(NEW)], pairs), copy, f"the kept existing side {OLD_A} no longer exists"),
            (_DB([_agreement(NEW), _agreement(OLD_A, status="invalid")], pairs), copy,
             f"the kept existing side {OLD_A} is invalid: needs a second review"),
            (_DB([], pairs), version_new, f"the kept new side {NEW} no longer exists"),
            (_DB([_agreement(NEW, status="invalid")], pairs), version_new, f"the kept new side {NEW} is invalid"),
        ]
        for db, output, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(SkipApply) as caught:
                    _ = self._apply(db, output)
                self.assertIn(expected, str(caught.exception))
                if "changed" not in expected:
                    self.assertEqual(self._updates(db), [])
                _no_delete(self, db.conn)
        self.assertEqual(self._owner_file(), [])

    def test_never_sets_invalid_for_a_gone_or_invalid_existing_side(self) -> None:
        for existing in ([], [_agreement(OLD_A, status="invalid")]):
            db = _DB([_agreement(NEW), *existing], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
            with self.assertRaises(SkipApply):
                _ = self._apply(db, _out((5, "same_document", "existing"), (6, "different", "both")))
            self.assertEqual(self._updates(db), [])
            self.assertEqual(self._logs(db), [])

    def test_a_deleted_new_agreement_is_named(self) -> None:
        db = _DB(_verified(OLD_A), [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        outcome = self._apply(db, _out((5, "same_document", "existing"), (6, "different", "both")))
        self.assertIn("no longer exists", outcome)
        self.assertFalse(any("agreements SET" in u[0] for u in self._updates(db)))


class RoundTripTests(unittest.TestCase):
    def test_validate_and_dry_run_apply(self) -> None:
        db = _DB([_agreement(NEW), *_verified(OLD_A)], [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        contract = DuplicatesContract()
        runtime = fake_runtime(db.conn)
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp) / "run")
            _ = run_prepare(contract, runtime, [NEW], rdir, dry_run=False, emit=lambda _l: None)
            _ = rdir.output_path(NEW).write_text(json.dumps(_out((5, "same_document", "existing"), (6, "different", "both"))))
            result, ok = run_validate(contract, rdir, emit=lambda _l: None)
            self.assertTrue(ok, result)
            applied, ok = run_apply(contract, runtime, rdir, dry_run=True, run_tag="t", emit=lambda _l: None)
            self.assertFalse((rdir.root / "owner_actions.json").exists())
        self.assertTrue(ok)
        self.assertEqual(
            applied["would_apply"][NEW],
            "would resolve 2 pairs (different 1, same_document 1); would set the new agreement's status to invalid",
        )
        self.assertEqual(applied["next_steps"], [])
        self.assertFalse(any(s.lstrip().startswith(("UPDATE", "INSERT", "DELETE")) for s in db.conn.executed_sql))
        self.assertFalse(any("FOR UPDATE" in s for s in db.conn.executed_sql))

    def test_dry_run_owner_lines_go_to_no_file(self) -> None:
        db = _DB([_agreement(NEW, status="verified", page_count=40), *_verified(OLD_A)],
                 [_pair(5, NEW, OLD_A), _pair(6, NEW, OLD_B)])
        contract = DuplicatesContract()
        runtime = fake_runtime(db.conn)
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp) / "run")
            _ = run_prepare(contract, runtime, [NEW], rdir, dry_run=False, emit=lambda _l: None)
            _ = rdir.output_path(NEW).write_text(json.dumps(_out((5, "same_document", "existing"), (6, "different", "both"))))
            applied, _ = run_apply(contract, runtime, rdir, dry_run=True, run_tag="t", emit=lambda _l: None)
            self.assertIn("owner: retire", applied["would_apply"][NEW])
            self.assertFalse((rdir.root / "owner_actions.json").exists())


class BriefTests(unittest.TestCase):
    def test_brief_and_flags(self) -> None:
        self.assertIn("Code never deletes or retires an agreement", BRIEF)
        self.assertIn("Blank or bracketed dates do not make an agreement invalid", BRIEF)
        self.assertEqual(DuplicatesContract.gate, "duplicates")
        self.assertEqual(DuplicatesContract.next_steps, ())
        self.assertFalse(DuplicatesContract.has_billed_provider)


if __name__ == "__main__":
    _ = unittest.main()
