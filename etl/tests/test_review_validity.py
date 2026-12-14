# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
import json
import tempfile
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import requests
from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection
from sqlalchemy.engine import Connection

from etl.agent.review import validity
from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply, run_apply, run_prepare, run_validate
from etl.agent.review.validity import BRIEF, FetchRefused, ValidityContract
from etl.agent.state import AgreementState

NEW = "11111111-1111-5111-8111-111111111111"
OTHER = "22222222-2222-5222-8222-222222222222"
EXISTING = "33333333-3333-5333-8333-333333333333"
URL = "https://www.sec.gov/Archives/edgar/data/1/000/ex2-1.htm"
HTML = (
    "<html><body><p>AGREEMENT AND PLAN OF MERGER</p><p>among Buyer Inc. and Target Corp.</p>"
    + '<hr style="page-break-after:always"/><p>ARTICLE I THE MERGER</p>'
    + '<div style="page-break-before:always"></div><p>IN WITNESS WHEREOF the parties have signed.</p>'
    + "</body></html>"
)


def _agreement(uuid: str, **values: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "agreement_uuid": uuid,
        "url": URL,
        "secondary_filing_url": None,
        "filing_date": "2026-12-01",
        "form_type": "8-K",
        "exhibit_type": "2",
        "filing_company_name": "Buyer Inc.",
        "target": None,
        "acquirer": None,
        "status": None,
        "source": "edgar",
        "paginated": None,
        "page_count": 0,
    }
    row.update(values)
    return row


def _pair(review_id: int, new: str, existing: str) -> dict[str, Any]:
    return {
        "review_id": review_id,
        "created_at": "2026-12-12 00:00:00",
        "new_agreement_uuid": new,
        "new_url": URL,
        "existing_agreement_uuid": existing,
        "existing_url": URL,
        "jaccard": 0.81,
        "containment": 0.9,
        "fingerprint_match": 0,
        "reason": "dated_as_of_mismatch",
    }


class _DB:
    """A database in memory that answers the contract's SQL."""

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
        if "agreement_dedupe_review" in sql:
            wanted = set(params["auuids"])
            return FakeResult(
                [p for p in self.pairs if p["new_agreement_uuid"] in wanted or p["existing_agreement_uuid"] in wanted]
            )
        if "processed_page_content" in sql:
            return FakeResult([{"content": c} for c in self.pages.get(params["uuid"], [])])
        if "SELECT status FROM" in sql:
            row = self.agreements.get(params["uuid"])
            return FakeResult([] if row is None else [{"status": row["status"]}])
        if "SELECT agreement_uuid, url FROM" in sql or "a.secondary_filing_url" in sql:
            return FakeResult([a for u, a in self.agreements.items() if u in set(params["auuids"])])
        if "SELECT a.agreement_uuid" in sql:  # backlog
            return FakeResult([(u,) for u, a in self.agreements.items() if a["status"] is None])
        return None


def _output(**values: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "verdict": "valid",
        "confidence": "high",
        "category": "merger",
        "title": "Agreement and Plan of Merger",
        "target": "Target Corp.",
        "acquirer": "Buyer Inc.",
        "agreement_date": "2026-12-01",
        "duplicate_of": None,
        "supersedes": None,
        "reason": "Buyer acquires all of Target by merger; full reps, conditions, termination; signed.",
    }
    out.update(values)
    return out


MANIFEST: dict[str, Any] = {
    "items": {NEW: {"url": URL, "words": 10, "pages": 3, "hints": [{"review_id": 5, "other_uuid": EXISTING}]}}
}


def _no_delete(test: unittest.TestCase, conn: RecordingConnection) -> None:
    for sql in conn.executed_sql:
        test.assertNotIn("DELETE", sql.upper())


class EligibleTests(unittest.TestCase):
    def test_reasons(self) -> None:
        states = {
            "ghost": AgreementState("ghost"),
            "bad": AgreementState("bad", exists=True, status="invalid"),
            "done": AgreementState("done", exists=True, in_pipeline=True, status="verified"),
            "dma": AgreementState("dma", exists=True, in_pipeline=True, source="dma"),
            "unpaged": AgreementState("unpaged", exists=True, in_pipeline=True, source="edgar", paginated=False),
            "paged": AgreementState("paged", exists=True, in_pipeline=True, source="edgar", page_count=40),
            "odd": AgreementState("odd", exists=True, in_pipeline=True, source="edgar"),
            "held": AgreementState("held", exists=True, in_pipeline=True, source="edgar", agreement_is_gated=True),
        }
        db = _DB([_agreement(u) for u in states if u not in ("ghost", "odd")] + [_agreement("odd", url="https://x/a.pdf")])
        with patch.object(validity, "fetch_states", lambda _c, _s, uuids: {u: states[u] for u in uuids}):
            skipped = ValidityContract(fetch=lambda _u: HTML).eligible(db.sa, "pdx", list(states))
        self.assertEqual(skipped["ghost"], "unknown agreement uuid")
        self.assertIn("not a valid agreement", skipped["bad"])
        self.assertIn("already 'verified'", skipped["done"])
        self.assertIn("DMA", skipped["dma"])
        self.assertIn("pagination gate", skipped["unpaged"])
        self.assertIn("already has 40 pages", skipped["paged"])
        self.assertIn("unknown filing extension", skipped["odd"])
        self.assertNotIn("held", skipped)

    def test_backlog_sql_follows_the_gate_rule(self) -> None:
        db = _DB([_agreement(NEW)])
        self.assertEqual(ValidityContract().backlog(db.sa, "pdx"), [NEW])
        sql = db.conn.executed_sql[0]
        for part in ("a.status IS NULL", "NOT (a.source <=> 'dma')", "NOT (a.paginated <=> 0)", "NOT EXISTS"):
            self.assertIn(part, sql)


class SourceKindTests(unittest.TestCase):
    def test_extensions(self) -> None:
        self.assertEqual(validity.source_kind("view-source:https://x/a.HTM"), ("https://x/a.HTM", True, False))
        self.assertEqual(validity.source_kind("https://x/a.txt"), ("https://x/a.txt", False, True))
        self.assertIsNone(validity.source_kind("https://x/a.pdf"))


class PrepareTests(unittest.TestCase):
    def _prepare(self, db: _DB, fetch: Callable[[str], str], root: Path) -> dict[str, Any]:
        contract = ValidityContract(fetch=fetch)
        runtime = fake_runtime(db.conn)
        lines: list[str] = []
        states = {NEW: AgreementState(NEW, exists=True, in_pipeline=True, source="edgar", agreement_is_gated=True)}
        with (
            patch.object(validity, "fetch_states", lambda _c, _s, uuids: {u: states[u] for u in uuids}),
            patch.object(validity, "CONTRACT", contract),
        ):
            return run_prepare(contract, runtime, [NEW], ReviewDir(root), dry_run=False, emit=lines.append)

    def test_writes_input_brief_and_manifest(self) -> None:
        db = _DB(
            [_agreement(NEW), _agreement(EXISTING, target="Target Corp.", page_count=2)],
            [_pair(5, NEW, EXISTING)],
            pages={EXISTING: ["EXISTING PAGE ONE", "EXISTING PAGE TWO"]},
        )
        fetched: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"

            def fetch(url: str) -> str:
                fetched.append(url)
                return HTML

            result = self._prepare(db, fetch, root)
            self.assertEqual(result["prepared"], [NEW])
            self.assertEqual(fetched, [URL])
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["contract"], "validity")
            item = manifest["items"][NEW]
            self.assertEqual(item["pages"], 3)
            self.assertEqual(item["hints"], [{"review_id": 5, "other_uuid": EXISTING}])
            body = (root / "in" / f"{NEW}.md").read_text()
            self.assertIn(f"URL: {URL}", body)
            self.assertIn("Filing date: 2026-12-01", body)
            self.assertIn("Form type: 8-K", body)
            self.assertIn("WORDS: ", body)
            self.assertIn(f"possible duplicate of {EXISTING}", body)
            self.assertIn("EXISTING PAGE ONE", body)
            self.assertEqual(body.count(validity.PAGE_BREAK), 2)
            self.assertIn("AGREEMENT AND PLAN OF MERGER", body)
            brief = (root / "BRIEF.md").read_text()
            self.assertNotIn("{{", brief)
            self.assertIn("Blank dates never make an agreement", brief)
            self.assertIn("non_us", brief)
        _no_delete(self, db.conn)

    def test_a_hint_whose_other_side_was_deleted(self) -> None:
        db = _DB([_agreement(NEW)], [_pair(6, NEW, OTHER)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _ = self._prepare(db, lambda _u: HTML, root)
            body = (root / "in" / f"{NEW}.md").read_text()
            self.assertIn("no agreements row", body)

    def test_a_403_raises_and_writes_no_manifest(self) -> None:
        def refuse(url: str) -> str:
            response = requests.Response()
            response.status_code = 403
            raise requests.HTTPError("403 Client Error: Forbidden", response=response)

        db = _DB([_agreement(NEW)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            with self.assertRaises(FetchRefused) as caught:
                _ = self._prepare(db, refuse, root)
            self.assertIn("403", str(caught.exception))
            self.assertFalse((root / "manifest.json").exists())

    def test_an_empty_document_raises(self) -> None:
        db = _DB([_agreement(NEW)])
        for content in ("", "   ", "<html><body></body></html>"):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FetchRefused):
                _ = self._prepare(db, lambda _u, c=content: c, Path(tmp) / "run")

    def test_default_fetch_is_the_pre_processing_helper(self) -> None:
        calls: list[str] = []
        with patch("etl.domain.b_pre_processing.pull_agreement_content", lambda url: calls.append(url) or "x"):
            self.assertEqual(ValidityContract().fetch(URL), "x")
        self.assertEqual(calls, [URL])


class ValidateTests(unittest.TestCase):
    contract: ValidityContract = ValidityContract(fetch=lambda _u: "")

    def _errors(self, output: Any) -> str:
        with self.assertRaises(ValueError) as caught:
            _ = self.contract.validate_one(NEW, output, MANIFEST)
        return str(caught.exception)

    def test_accepts_a_good_output(self) -> None:
        judgment, notes = self.contract.validate_one(NEW, _output(), MANIFEST)
        self.assertEqual(judgment["verdict"], "valid")
        self.assertEqual(notes, [])

    def test_accepts_a_duplicate_and_a_null_date(self) -> None:
        judgment, _ = self.contract.validate_one(
            NEW,
            _output(verdict="invalid", category="duplicate", duplicate_of=EXISTING.upper(), agreement_date=None,
                    target=None, acquirer=None),
            MANIFEST,
        )
        self.assertEqual(judgment["duplicate_of"], EXISTING)

    def test_notes(self) -> None:
        _, notes = self.contract.validate_one(NEW, _output(confidence="medium", supersedes=OTHER), MANIFEST)
        self.assertTrue(any("second reader" in n for n in notes))
        self.assertTrue(any(OTHER in n for n in notes))

    def test_rules(self) -> None:
        cases: list[tuple[Any, str]] = [
            ([], "one JSON object"),
            ({**_output(), "notes": "x"}, "unknown keys: notes"),
            ({k: v for k, v in _output().items() if k != "reason"}, "missing keys: reason"),
            (_output(verdict="maybe"), "verdict must be one of"),
            (_output(confidence=0.9), "confidence must be one of"),
            (_output(category="loan"), "category must be one of"),
            (_output(category="thin"), "is for invalid verdicts"),
            (_output(verdict="invalid", category="merger"), "is for valid verdicts"),
            (_output(title=""), "title must be a non-empty string"),
            (_output(title=None), "title must be a non-empty string"),
            (_output(target=3), "target must be a string or null"),
            (_output(acquirer=["a"]), "acquirer must be a string or null"),
            (_output(agreement_date="12/01/2026"), "YYYY-MM-DD"),
            (_output(agreement_date="2026-02-30"), "not a real date"),
            (_output(agreement_date=20261201), "YYYY-MM-DD"),
            (_output(duplicate_of="not-a-uuid"), "duplicate_of must be an agreement uuid"),
            (_output(verdict="invalid", category="duplicate", duplicate_of=NEW), "names this agreement itself"),
            (_output(duplicate_of=EXISTING), "duplicate_of needs verdict invalid and category duplicate"),
            (_output(verdict="invalid", category="thin", duplicate_of=EXISTING), "duplicate_of needs"),
            (_output(verdict="invalid", category="duplicate"), "category duplicate needs duplicate_of"),
            (_output(verdict="invalid", category="thin", supersedes=EXISTING), "supersedes needs verdict valid"),
            (_output(supersedes=7), "supersedes must be an agreement uuid"),
            (_output(reason=" "), "reason must be a non-empty string"),
            (_output(reason=None), "reason must be a non-empty string"),
        ]
        for output, expected in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected, self._errors(output))


class ApplyTests(unittest.TestCase):
    def _judgment(self, **values: Any) -> dict[str, Any]:
        judgment, _ = ValidityContract().validate_one(NEW, _output(**values), MANIFEST)
        return judgment

    def _apply(self, db: _DB, judgment: dict[str, Any]) -> str:
        runtime = fake_runtime(db.conn)
        log = ReviewLog(db.sa, "pdx", contract="validity", provider="agent", run_tag="t", source_dir="/r")
        return ValidityContract().apply_one(runtime, db.sa, NEW, judgment, MANIFEST, log)

    def test_sets_verified_and_logs(self) -> None:
        db = _DB([_agreement(NEW)])
        outcome = self._apply(db, self._judgment(supersedes=EXISTING, category="a_and_r"))
        self.assertIn("set status verified", outcome)
        self.assertIn(f"owner: {EXISTING} is superseded", outcome)
        log_sql, log_params = next(e for e in db.conn.executed if "agent_review_log" in e[0])
        self.assertEqual(log_params["target_table"], "agreements")
        self.assertEqual(log_params["target_key"], NEW)
        self.assertEqual(json.loads(log_params["before_json"]), {"status": None})
        self.assertEqual(json.loads(log_params["after_json"]), {"status": "verified"})
        self.assertIn("INSERT", log_sql)
        updates = [e for e in db.conn.executed if e[0].lstrip().startswith("UPDATE")]
        self.assertEqual(len(updates), 1)
        self.assertIn("SET status = :status", updates[0][0])
        self.assertIn("status IS NULL", updates[0][0])
        self.assertEqual(updates[0][1], {"status": "verified", "uuid": NEW})
        self.assertTrue(any("FOR UPDATE" in s for s in db.conn.executed_sql))
        _no_delete(self, db.conn)

    def test_sets_invalid_for_a_duplicate(self) -> None:
        db = _DB([_agreement(NEW), _agreement(EXISTING, status="verified")])
        outcome = self._apply(db, self._judgment(verdict="invalid", category="duplicate", duplicate_of=EXISTING))
        self.assertIn("set status invalid", outcome)
        update = next(e for e in db.conn.executed if e[0].lstrip().startswith("UPDATE"))
        self.assertEqual(update[1]["status"], "invalid")
        _no_delete(self, db.conn)

    def test_skips(self) -> None:
        cases: list[tuple[_DB, dict[str, Any], str]] = [
            (_DB([_agreement(NEW)]), self._judgment(confidence="medium"), "needs a second review"),
            (_DB([_agreement(NEW)]), self._judgment(confidence="low"), "needs a second review"),
            (_DB([]), self._judgment(), "no longer exists"),
            (_DB([_agreement(NEW, status="verified")]), self._judgment(), "already 'verified'"),
            (_DB([_agreement(NEW, status="invalid")]), self._judgment(), "already 'invalid'"),
            (
                _DB([_agreement(NEW)]),
                self._judgment(verdict="invalid", category="duplicate", duplicate_of=EXISTING),
                "does not exist",
            ),
            (
                _DB([_agreement(NEW), _agreement(EXISTING, status="invalid")]),
                self._judgment(verdict="invalid", category="duplicate", duplicate_of=EXISTING),
                "is invalid",
            ),
            (_DB([_agreement(NEW)], rowcount=0), self._judgment(), "changed during apply"),
        ]
        for db, judgment, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(SkipApply) as caught:
                    _ = self._apply(db, judgment)
                self.assertIn(expected, str(caught.exception))
                _no_delete(self, db.conn)

    def test_check_one_writes_nothing(self) -> None:
        db = _DB([_agreement(NEW)])
        runtime = fake_runtime(db.conn)
        outcome = ValidityContract().check_one(runtime, db.sa, NEW, self._judgment(), MANIFEST)
        self.assertEqual(outcome, "would set status verified (merger)")
        self.assertFalse(any(s.lstrip().startswith(("UPDATE", "INSERT")) for s in db.conn.executed_sql))
        self.assertFalse(any("FOR UPDATE" in s for s in db.conn.executed_sql))


class RoundTripTests(unittest.TestCase):
    def test_validate_and_dry_run_apply(self) -> None:
        db = _DB([_agreement(NEW), _agreement(OTHER)])
        contract = ValidityContract(fetch=lambda _u: HTML)
        runtime = fake_runtime(db.conn)
        states = {
            u: AgreementState(u, exists=True, in_pipeline=True, source="edgar", agreement_is_gated=True)
            for u in (NEW, OTHER)
        }
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp) / "run")
            with patch.object(validity, "fetch_states", lambda _c, _s, uuids: {u: states[u] for u in uuids}):
                _ = run_prepare(contract, runtime, None, rdir, dry_run=False, emit=lambda _l: None)
            _ = rdir.output_path(NEW).write_text(json.dumps(_output()))
            _ = rdir.output_path(OTHER).write_text(json.dumps(_output(confidence="low")))
            result, ok = run_validate(contract, rdir, emit=lambda _l: None)
            self.assertTrue(ok)
            self.assertEqual(result["counts"]["accepted"], 2)
            applied, ok = run_apply(contract, runtime, rdir, dry_run=True, run_tag="t", emit=lambda _l: None)
        self.assertTrue(ok)
        self.assertEqual(applied["would_apply"], {NEW: "would set status verified (merger)"})
        self.assertIn("needs a second review", applied["skipped"][OTHER])
        self.assertEqual(applied["next_steps"], ["pre_processing"])
        self.assertFalse(any(s.lstrip().startswith(("UPDATE", "INSERT", "DELETE")) for s in db.conn.executed_sql))


class BriefTests(unittest.TestCase):
    def test_brief_carries_the_owner_rulings(self) -> None:
        for phrase in (
            "ERR ON THE SIDE OF INVALID",
            "Blank dates never make an agreement invalid",
            "version in force at closing",
            "development-stage biotech",
            "UK or Australian",
            "affiliate deals",
        ):
            self.assertIn(phrase, BRIEF)
        self.assertFalse(ValidityContract.has_billed_provider)
        self.assertEqual(ValidityContract.gate, "validity")


if __name__ == "__main__":
    _ = unittest.main()
