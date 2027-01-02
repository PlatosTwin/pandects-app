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
from typing_extensions import override

from etl.agent.review import base, validity
from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply, run_apply, run_prepare, run_validate
from etl.agent.review.validity import BRIEF, FetchRefused, ValidityContract
from etl.utils.sec_utils import SecContactMissing
from etl.agent.state import AgreementState

NEW = "11111111-1111-5111-8111-111111111111"
OTHER = "22222222-2222-5222-8222-222222222222"
EXISTING = "33333333-3333-5333-8333-333333333333"
STRANGER = "55555555-5555-5555-8555-555555555555"
URL = "https://www.sec.gov/Archives/edgar/data/1/000/ex2-1.htm"
HTML = (
    "<html><body><p>AGREEMENT AND PLAN OF MERGER</p><p>among Buyer Inc. and Target Corp.</p>"
    + '<hr style="page-break-after:always"/><p>ARTICLE I THE MERGER</p>'
    + "<p>" + " ".join(["The Company shall merge with and into Merger Sub on the terms set out here."] * 30) + "</p>"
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


class _ApplyingDB(_DB):
    """A `_DB` whose status UPDATE changes the row, and that answers the writer lock and the table check."""

    def __init__(self, agreements: Sequence[dict[str, Any]]) -> None:
        super().__init__(agreements)
        self.updated: list[str] = []

    @override
    def answer(self, sql: str, params: Any) -> FakeResult | None:
        if "GET_LOCK" in sql or "RELEASE_LOCK" in sql or "IS_USED_LOCK" in sql:
            return FakeResult([(1,)])
        if "information_schema.tables" in sql:
            return FakeResult([{"table_name": base.REVIEW_LOG_TABLE}])
        if sql.lstrip().startswith("UPDATE") and "SET status = :status" in sql:
            row = self.agreements[params["uuid"]]
            if row["status"] is not None:
                return FakeResult(rowcount=0)
            row["status"] = params["status"]
            self.updated.append(params["uuid"])
            return FakeResult(rowcount=1)
        return super().answer(sql, params)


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


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} Client Error", response=response)


class PrepareTests(unittest.TestCase):
    def _prepare(
        self, db: _DB, fetch: Callable[[str], str], root: Path, uuids: Sequence[str] = (NEW,)
    ) -> dict[str, Any]:
        contract = ValidityContract(fetch=fetch)
        runtime = fake_runtime(db.conn)
        lines: list[str] = []
        states = {u: AgreementState(u, exists=True, in_pipeline=True, source="edgar", agreement_is_gated=True) for u in uuids}
        with patch.object(validity, "fetch_states", lambda _c, _s, wanted: {u: states[u] for u in wanted}):
            return run_prepare(contract, runtime, list(uuids), ReviewDir(root), dry_run=False, emit=lines.append)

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
            self.assertEqual(manifest["not_fetched"], {})
            self.assertEqual(manifest["review_dir"], str(root))
            item = manifest["items"][NEW]
            self.assertEqual(item["pages"], 3)
            self.assertGreaterEqual(item["words"], validity.MIN_WORDS)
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
            self.assertFalse(list((root / "in").glob("*.tmp")))
            brief = (root / "BRIEF.md").read_text()
            self.assertNotIn("{{", brief)
            self.assertIn("Blank dates never make an agreement", brief)
            self.assertIn("non_us", brief)
        _no_delete(self, db.conn)

    def test_a_hint_whose_other_side_was_deleted_shows_its_url(self) -> None:
        db = _DB([_agreement(NEW)], [{**_pair(6, NEW, OTHER), "existing_url": "https://x/other.htm"}])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            _ = self._prepare(db, lambda _u: HTML, root)
            body = (root / "in" / f"{NEW}.md").read_text()
            self.assertIn("no agreements row", body)
            self.assertIn("- URL (from the dedupe pair): https://x/other.htm", body)

    def test_a_rerun_reuses_existing_input_files(self) -> None:
        db = _DB([_agreement(NEW), _agreement(OTHER)], [_pair(5, NEW, EXISTING)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            calls: list[str] = []

            def fetch_then_refuse(url: str) -> str:
                calls.append(url)
                if len(calls) == 2:
                    raise _http_error(403)
                return HTML

            # OTHER sorts after NEW: the first run writes NEW, then stops on OTHER
            with self.assertRaises(FetchRefused) as caught:
                _ = self._prepare(db, fetch_then_refuse, root, (NEW, OTHER))
            self.assertIn("resumes", str(caught.exception))
            self.assertTrue((root / "in" / f"{NEW}.md").is_file())
            self.assertFalse((root / "manifest.json").exists())
            first = json.loads(json.dumps(validity.item_from_input(root / "in" / f"{NEW}.md")))

            again: list[str] = []
            result = self._prepare(db, lambda u: again.append(u) or HTML, root, (NEW, OTHER))
            self.assertEqual(len(again), 1)  # only OTHER is fetched
            self.assertEqual(result["prepared"], [NEW, OTHER])
            manifest = json.loads((root / "manifest.json").read_text())
            self.assertEqual(manifest["items"][NEW], first)
            self.assertEqual(manifest["items"][NEW]["hints"], [{"review_id": 5, "other_uuid": EXISTING}])

    def test_an_unreadable_input_file_is_fetched_again(self) -> None:
        db = _DB([_agreement(NEW)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            (root / "in").mkdir(parents=True)
            _ = (root / "in" / f"{NEW}.md").write_text("half a file")
            calls: list[str] = []
            _ = self._prepare(db, lambda u: calls.append(u) or HTML, root)
            self.assertEqual(calls, [URL])

    def test_a_404_or_410_is_recorded_and_prepare_goes_on(self) -> None:
        for status in (404, 410):
            with self.subTest(status=status):
                db = _DB([_agreement(NEW), _agreement(OTHER)])

                def fetch(url: str, calls: list[int] = []) -> str:  # noqa: B006 - a counter for one subtest
                    calls.append(1)
                    if len(calls) == 1:
                        raise _http_error(status)
                    return HTML

                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "run"
                    result = self._prepare(db, fetch, root, (NEW, OTHER))
                    manifest = json.loads((root / "manifest.json").read_text())
                    self.assertEqual(result["prepared"], [OTHER])
                    self.assertEqual(list(manifest["not_fetched"]), [NEW])
                    self.assertIn(f"HTTP {status}", manifest["not_fetched"][NEW])
                    self.assertNotIn(NEW, manifest["items"])
                    self.assertFalse((root / "in" / f"{NEW}.md").exists())

    def test_a_refusal_or_server_error_raises_and_writes_no_manifest(self) -> None:
        errors: list[Exception] = [
            _http_error(403),
            _http_error(429),
            _http_error(503),
            requests.ConnectionError("connection reset"),
            requests.Timeout("timed out"),
        ]
        for error in errors:
            with self.subTest(error=str(error)):
                def refuse(url: str, error: Exception = error) -> str:
                    raise error

                db = _DB([_agreement(NEW)])
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "run"
                    with self.assertRaises(FetchRefused) as caught:
                        _ = self._prepare(db, refuse, root)
                    self.assertIn(URL, str(caught.exception))
                    self.assertFalse((root / "manifest.json").exists())
                    self.assertFalse((root / "in" / f"{NEW}.md").exists())

    def test_an_empty_or_short_document_raises(self) -> None:
        db = _DB([_agreement(NEW)])
        short = "<html><body><p>" + "word " * (validity.MIN_WORDS - 1) + "</p></body></html>"
        for content in ("", "   ", "<html><body></body></html>", short):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                with self.assertRaises(FetchRefused) as caught:
                    _ = self._prepare(db, lambda _u, c=content: c, root)
                self.assertIn(URL, str(caught.exception))
                self.assertFalse((root / "in" / f"{NEW}.md").exists())

    def test_an_sec_block_page_raises(self) -> None:
        db = _DB([_agreement(NEW)])
        for phrase in validity.SEC_BLOCK_PHRASES:
            page = HTML.replace("AGREEMENT AND PLAN OF MERGER", phrase.upper())
            with self.subTest(phrase=phrase), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "run"
                with self.assertRaises(FetchRefused) as caught:
                    _ = self._prepare(db, lambda _u, c=page: c, root)
                self.assertIn("block page", str(caught.exception))
                self.assertIn(URL, str(caught.exception))
                self.assertFalse((root / "in" / f"{NEW}.md").exists())

    def test_default_fetch_is_the_pre_processing_helper(self) -> None:
        calls: list[str] = []
        with patch("etl.domain.b_pre_processing.pull_agreement_content", lambda url: calls.append(url) or "x"):
            self.assertEqual(ValidityContract().fetch(URL), "x")
        self.assertEqual(calls, [URL])


    def test_missing_sec_contact_passes_through_unwrapped(self) -> None:
        db = _DB([_agreement(NEW)], [])
        with tempfile.TemporaryDirectory() as tmp:

            def missing_contact(_url: str) -> str:
                raise SecContactMissing("SEC_CONTACT_EMAIL is not set.")

            with self.assertRaises(SecContactMissing) as caught:
                _ = self._prepare(db, missing_contact, Path(tmp) / "run")
            self.assertNotIsInstance(caught.exception, FetchRefused)
            self.assertNotIn("403", str(caught.exception))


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


def _manifest(folder: Path, *uuids: str, hints: Sequence[str] = (EXISTING,)) -> dict[str, Any]:
    items = {u: {"url": URL, "words": 300, "pages": 3, "hints": []} for u in (NEW, *uuids)}
    items[NEW]["hints"] = [{"review_id": 5 + i, "other_uuid": h} for i, h in enumerate(hints)]
    return {"items": items, "not_fetched": {}, "review_dir": str(folder)}


class ApplyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.folder: Path = Path(self._tmp.name)
        self.manifest: dict[str, Any] = _manifest(self.folder, OTHER)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _judgment(self, **values: Any) -> dict[str, Any]:
        judgment, _ = ValidityContract().validate_one(NEW, _output(**values), MANIFEST)
        return judgment

    def _apply(self, db: _DB, judgment: dict[str, Any], uuid: str = NEW) -> str:
        runtime = fake_runtime(db.conn)
        log = ReviewLog(db.sa, "pdx", contract="validity", provider="agent", run_tag="t", source_dir=str(self.folder))
        return ValidityContract().apply_one(runtime, db.sa, uuid, judgment, self.manifest, log)

    def _write_output(self, uuid: str, **values: Any) -> None:
        ReviewDir(self.folder).out_dir.mkdir(parents=True, exist_ok=True)
        _ = ReviewDir(self.folder).output_path(uuid).write_text(json.dumps(_output(**values)))

    def _owner_file(self) -> list[dict[str, Any]]:
        path = self.folder / "owner_actions.json"
        return json.loads(path.read_text()) if path.is_file() else []

    def test_sets_verified_and_logs(self) -> None:
        db = _DB([_agreement(NEW)])
        outcome = self._apply(db, self._judgment(supersedes=EXISTING, category="a_and_r"))
        self.assertIn("set status verified", outcome)
        self.assertIn(f"owner: {EXISTING} is superseded", outcome)
        log_sql, log_params = next(e for e in db.conn.executed if "agent_review_log" in e[0])
        self.assertEqual(log_params["target_table"], "agreements")
        self.assertEqual(log_params["target_key"], NEW)
        self.assertEqual(json.loads(log_params["before_json"]), {"status": None})
        self.assertEqual(
            json.loads(log_params["after_json"]),
            {"status": "verified", "category": "a_and_r", "duplicate_of": None, "supersedes": EXISTING,
             "reason": _output()["reason"]},
        )
        self.assertIn("INSERT", log_sql)
        updates = [e for e in db.conn.executed if e[0].lstrip().startswith("UPDATE")]
        self.assertEqual(len(updates), 1)
        self.assertIn("SET status = :status", updates[0][0])
        self.assertIn("status IS NULL", updates[0][0])
        self.assertEqual(updates[0][1], {"status": "verified", "uuid": NEW})
        self.assertTrue(any("FOR UPDATE" in s for s in db.conn.executed_sql))
        owner = self._owner_file()
        self.assertEqual(len(owner), 1)
        self.assertEqual(owner[0]["contract"], "validity")
        self.assertEqual(owner[0]["agreement_uuid"], NEW)
        self.assertIn(f"{EXISTING} is superseded by {NEW}", owner[0]["action"])
        # a retried transaction does not write the line again
        _ = self._apply(_DB([_agreement(NEW)]), self._judgment(supersedes=EXISTING, category="a_and_r"))
        self.assertEqual(len(self._owner_file()), 1)
        _no_delete(self, db.conn)

    def test_no_owner_file_without_owner_lines(self) -> None:
        _ = self._apply(_DB([_agreement(NEW)]), self._judgment())
        self.assertFalse((self.folder / "owner_actions.json").exists())

    def test_sets_invalid_for_a_duplicate_of_a_verified_hint(self) -> None:
        db = _DB([_agreement(NEW), _agreement(EXISTING, status="verified")])
        outcome = self._apply(db, self._judgment(verdict="invalid", category="duplicate", duplicate_of=EXISTING))
        self.assertIn("set status invalid", outcome)
        update = next(e for e in db.conn.executed if e[0].lstrip().startswith("UPDATE"))
        self.assertEqual(update[1]["status"], "invalid")
        log_params = next(e[1] for e in db.conn.executed if "agent_review_log" in e[0])
        self.assertEqual(json.loads(log_params["after_json"])["duplicate_of"], EXISTING)
        _no_delete(self, db.conn)

    def test_a_judgment_in_the_folder_does_not_stand_in_for_a_verified_copy(self) -> None:
        # OTHER is judged valid in the folder but not applied: NEW must not go invalid yet.
        self._write_output(OTHER)
        db = _DB([_agreement(NEW), _agreement(OTHER)])
        with self.assertRaisesRegex(SkipApply, "is not verified: apply that filing first"):
            _ = self._apply(db, self._judgment(verdict="invalid", category="duplicate", duplicate_of=OTHER))
        self.assertFalse(any(s.lstrip().startswith("UPDATE") for s in db.conn.executed_sql))

    def test_duplicates_are_applied_after_the_filings_they_point_to(self) -> None:
        accepted = {"a": {"duplicate_of": "z"}, "m": {"duplicate_of": None}, "z": {"duplicate_of": None}}
        self.assertEqual(ValidityContract().apply_order(["a", "m", "z"], accepted), ["m", "z", "a"])

    def test_run_apply_verifies_the_kept_copy_before_its_duplicate(self) -> None:
        # NEW (the duplicate) sorts before OTHER (the copy it keeps). Only `apply_order`
        # puts OTHER first, so that NEW finds it verified and goes invalid in the same run.
        self.assertLess(NEW, OTHER)
        db = _ApplyingDB([_agreement(NEW), _agreement(OTHER)])
        rdir = ReviewDir(self.folder)
        base.write_json(rdir.manifest_path, {**self.manifest, "contract": "validity"})
        self._write_output(NEW, verdict="invalid", category="duplicate", duplicate_of=OTHER)
        self._write_output(OTHER)
        result, ok = run_apply(ValidityContract(), fake_runtime(db.conn), rdir, dry_run=False, run_tag="t",
                               emit=lambda _l: None)
        self.assertTrue(ok)
        self.assertEqual(result["skipped"], {})
        self.assertEqual(
            result["applied"],
            {OTHER: "set status verified (merger)", NEW: f"set status invalid (duplicate); duplicate of {OTHER}"},
        )
        self.assertEqual(db.updated, [OTHER, NEW])
        self.assertEqual((db.agreements[OTHER]["status"], db.agreements[NEW]["status"]), ("verified", "invalid"))

    def test_two_filings_that_name_each_other_are_both_skipped(self) -> None:
        self._write_output(OTHER, verdict="invalid", category="duplicate", duplicate_of=NEW)
        self._write_output(NEW, verdict="invalid", category="duplicate", duplicate_of=OTHER)
        db = _DB([_agreement(NEW), _agreement(OTHER)])
        for uuid, other in ((NEW, OTHER), (OTHER, NEW)):
            judgment, _ = ValidityContract().validate_one(
                uuid, _output(verdict="invalid", category="duplicate", duplicate_of=other), self.manifest
            )
            with self.assertRaises(SkipApply) as caught:
                _ = self._apply(db, judgment, uuid=uuid)
            self.assertIn("apply that filing first", str(caught.exception))
        self.assertFalse(any(s.lstrip().startswith("UPDATE") for s in db.conn.executed_sql))

    def test_skips(self) -> None:
        dup = {"verdict": "invalid", "category": "duplicate"}
        cases: list[tuple[_DB, dict[str, Any], str, Callable[[], None]]] = [
            (_DB([_agreement(NEW)]), self._judgment(confidence="medium"), "needs a second review", lambda: None),
            (_DB([_agreement(NEW)]), self._judgment(confidence="low"), "needs a second review", lambda: None),
            (_DB([]), self._judgment(), "no longer exists", lambda: None),
            (_DB([_agreement(NEW, status="verified")]), self._judgment(), "already 'verified'", lambda: None),
            (_DB([_agreement(NEW, status="invalid")]), self._judgment(), "already 'invalid'", lambda: None),
            (_DB([_agreement(NEW)]), self._judgment(**dup, duplicate_of=EXISTING), "does not exist", lambda: None),
            (
                _DB([_agreement(NEW), _agreement(EXISTING, status="invalid")]),
                self._judgment(**dup, duplicate_of=EXISTING),
                "is invalid",
                lambda: None,
            ),
            (
                _DB([_agreement(NEW), _agreement(STRANGER, status="verified")]),
                self._judgment(**dup, duplicate_of=STRANGER),
                "neither a duplicate hint of this filing nor a filing of this review folder",
                lambda: None,
            ),
            (
                _DB([_agreement(NEW), _agreement(EXISTING)]),
                self._judgment(**dup, duplicate_of=EXISTING),
                "is not verified",
                lambda: None,
            ),
            (
                _DB([_agreement(NEW), _agreement(OTHER)]),
                self._judgment(**dup, duplicate_of=OTHER),
                "apply that filing first",
                lambda: None,  # no output file for OTHER
            ),
            (
                _DB([_agreement(NEW), _agreement(OTHER)]),
                self._judgment(**dup, duplicate_of=OTHER),
                "apply that filing first",
                lambda: self._write_output(OTHER, confidence="medium"),
            ),
            (
                _DB([_agreement(NEW), _agreement(OTHER)]),
                self._judgment(**dup, duplicate_of=OTHER),
                "apply that filing first",
                lambda: self._write_output(OTHER, verdict="maybe"),
            ),
            (_DB([_agreement(NEW)], rowcount=0), self._judgment(), "changed during apply", lambda: None),
        ]
        for db, judgment, expected, setup in cases:
            with self.subTest(expected=expected):
                setup()
                with self.assertRaises(SkipApply) as caught:
                    _ = self._apply(db, judgment)
                self.assertIn(expected, str(caught.exception))
                _no_delete(self, db.conn)
        self.assertEqual(self._owner_file(), [])

    def test_check_one_writes_nothing(self) -> None:
        db = _DB([_agreement(NEW)])
        runtime = fake_runtime(db.conn)
        outcome = ValidityContract().check_one(
            runtime, db.sa, NEW, self._judgment(supersedes=EXISTING, category="a_and_r"), self.manifest
        )
        self.assertEqual(outcome, f"would set status verified (a_and_r); owner: {EXISTING} is superseded by this agreement")
        self.assertFalse(any(s.lstrip().startswith(("UPDATE", "INSERT")) for s in db.conn.executed_sql))
        self.assertFalse(any("FOR UPDATE" in s for s in db.conn.executed_sql))
        self.assertFalse((self.folder / "owner_actions.json").exists())

    def test_check_one_reads_the_folder_from_the_manifest(self) -> None:
        self._write_output(OTHER)
        db = _DB([_agreement(NEW), _agreement(OTHER)])
        judgment = self._judgment(verdict="invalid", category="duplicate", duplicate_of=OTHER)
        outcome = ValidityContract().check_one(fake_runtime(db.conn), db.sa, NEW, judgment, self.manifest)
        self.assertEqual(
            outcome, f"would set status invalid (duplicate); duplicate of {OTHER}, only if {OTHER} is applied first"
        )

    def test_the_dry_run_counts_a_kept_copy_in_the_folder_only_when_the_run_applies_it_first(self) -> None:
        self._write_output(OTHER)
        db = _DB([_agreement(NEW), _agreement(OTHER)])
        judgment = self._judgment(verdict="invalid", category="duplicate", duplicate_of=OTHER)
        contract = ValidityContract()
        outcome = contract.check_in_run(fake_runtime(db.conn), db.sa, NEW, judgment, self.manifest, [OTHER, NEW])
        self.assertTrue(outcome.endswith(f", only if {OTHER} is applied first"), outcome)
        for run_order in ([NEW], [NEW, OTHER]):
            with self.subTest(run_order=run_order):
                with self.assertRaisesRegex(SkipApply, f"{OTHER}, is not verified: apply that filing first"):
                    _ = contract.check_in_run(fake_runtime(db.conn), db.sa, NEW, judgment, self.manifest, run_order)
        # A kept copy verified in the database needs no condition.
        db = _DB([_agreement(NEW), _agreement(OTHER, status="verified")])
        outcome = contract.check_in_run(fake_runtime(db.conn), db.sa, NEW, judgment, self.manifest, [NEW])
        self.assertEqual(outcome, f"would set status invalid (duplicate); duplicate of {OTHER}")

    def test_the_dry_run_reports_the_skip_when_the_run_would_skip_the_kept_copy(self) -> None:
        # OTHER is judged valid at high confidence and comes first, but its own check skips it:
        # its status is already set. The real apply would leave NEW waiting, so the dry run says so.
        self._write_output(OTHER)
        db = _DB([_agreement(NEW), _agreement(OTHER, status="needs_review")])
        judgment = self._judgment(verdict="invalid", category="duplicate", duplicate_of=OTHER)
        with self.assertRaises(SkipApply) as caught:
            _ = ValidityContract().check_in_run(
                fake_runtime(db.conn), db.sa, NEW, judgment, self.manifest, [OTHER, NEW]
            )
        self.assertEqual(
            str(caught.exception),
            f"the agreement it duplicates, {OTHER}, is not verified, and this run would skip it (status is already "
            + "'needs_review'): apply that filing first, or give it a second review",
        )

    def test_apply_locks_the_kept_copy_it_reads(self) -> None:
        db = _DB([_agreement(NEW), _agreement(EXISTING, status="verified")])
        _ = self._apply(db, self._judgment(verdict="invalid", category="duplicate", duplicate_of=EXISTING))
        kept = [sql for sql, params in db.conn.executed if "SELECT status FROM" in sql and params["uuid"] == EXISTING]
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0].endswith(" FOR UPDATE"), kept[0])
        dry = _DB([_agreement(NEW), _agreement(EXISTING, status="verified")])
        _ = ValidityContract().check_one(
            fake_runtime(dry.conn), dry.sa, NEW,
            self._judgment(verdict="invalid", category="duplicate", duplicate_of=EXISTING), self.manifest,
        )
        self.assertFalse(any("FOR UPDATE" in sql for sql in dry.conn.executed_sql))


class RoundTripTests(unittest.TestCase):
    def test_validate_and_dry_run_apply(self) -> None:
        db = _DB([_agreement(NEW), _agreement(OTHER), _agreement(STRANGER)])
        contract = ValidityContract(fetch=lambda _u: HTML)
        runtime = fake_runtime(db.conn)
        states = {
            u: AgreementState(u, exists=True, in_pipeline=True, source="edgar", agreement_is_gated=True)
            for u in (NEW, OTHER, STRANGER)
        }
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp) / "run")
            with patch.object(validity, "fetch_states", lambda _c, _s, uuids: {u: states[u] for u in uuids}):
                _ = run_prepare(contract, runtime, None, rdir, dry_run=False, emit=lambda _l: None)
            _ = rdir.output_path(NEW).write_text(
                json.dumps(_output(verdict="invalid", category="duplicate", duplicate_of=STRANGER))
            )
            _ = rdir.output_path(OTHER).write_text(json.dumps(_output(confidence="low")))
            _ = rdir.output_path(STRANGER).write_text(json.dumps(_output(supersedes=EXISTING, category="a_and_r")))
            result, ok = run_validate(contract, rdir, emit=lambda _l: None)
            self.assertTrue(ok)
            self.assertEqual(result["counts"]["accepted"], 3)
            applied, ok = run_apply(contract, runtime, rdir, dry_run=True, run_tag="t", emit=lambda _l: None)
            self.assertFalse((rdir.root / "owner_actions.json").exists())
        self.assertTrue(ok)
        self.assertEqual(
            applied["would_apply"],
            {
                NEW: f"would set status invalid (duplicate); duplicate of {STRANGER}, only if {STRANGER} is applied first",
                STRANGER: f"would set status verified (a_and_r); owner: {EXISTING} is superseded by this agreement",
            },
        )
        self.assertIn("needs a second review", applied["skipped"][OTHER])
        self.assertEqual(applied["next_steps"], ["pre_processing"])
        self.assertFalse(any(s.lstrip().startswith(("UPDATE", "INSERT", "DELETE")) for s in db.conn.executed_sql))

    def test_a_dry_run_with_only_the_duplicate_reports_the_skip_the_apply_gives(self) -> None:
        # STRANGER, the copy NEW keeps, is judged valid in the folder but is not in this run.
        db = _DB([_agreement(NEW), _agreement(STRANGER)])
        contract = ValidityContract()
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            base.write_json(rdir.manifest_path, {**_manifest(rdir.root, STRANGER), "contract": "validity"})
            rdir.out_dir.mkdir()
            _ = rdir.output_path(NEW).write_text(
                json.dumps(_output(verdict="invalid", category="duplicate", duplicate_of=STRANGER))
            )
            _ = rdir.output_path(STRANGER).write_text(json.dumps(_output()))
            result, ok = run_apply(
                contract, fake_runtime(db.conn), rdir, dry_run=True, run_tag="t", only=[NEW], emit=lambda _l: None
            )
        self.assertTrue(ok)
        self.assertEqual(result["would_apply"], {})
        self.assertEqual(
            result["skipped"],
            {NEW: f"the agreement it duplicates, {STRANGER}, is not verified: apply that filing first, "
             + "or give it a second review"},
        )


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
