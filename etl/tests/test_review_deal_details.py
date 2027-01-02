# pyright: reportAny=false, reportPrivateUsage=false, reportExplicitAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""The `deal-details` review contract: selection, prepare, validate, apply, on fakes."""

import copy
import json
import shutil
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection
from sqlalchemy.engine import Connection

from etl.agent.review import CONTRACTS
from etl.agent.review import deal_details as D
from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply, Validation, run_judge, run_prepare, validate
from etl.agent.state import AgreementState
from etl.utils.tx_metadata_sql import NULL_REASONS_KEY
from etl.domain.i_tx_metadata_schema import TX_METADATA_INSTRUCTIONS_WEB_SEARCH
from etl.utils import billed

C = D.CONTRACT
U1 = "11111111-1111-1111-1111-111111111111"
U2 = "22222222-2222-2222-2222-222222222222"
U3 = "33333333-3333-3333-3333-333333333333"
U4 = "44444444-4444-4444-4444-444444444444"
URL = "https://www.sec.gov/Archives/edgar/data/1/ex2-1.htm"
MODEL = "claude-opus-5-6"
OTHER_URL = "https://www.sec.gov/Archives/edgar/data/2/ex2-1.htm"
PR = "https://www.sec.gov/Archives/edgar/data/1/ex99-1.htm"


def _flags(uuid: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "agreement_uuid": uuid,
        "metadata": 0,
        "has_verified_xml": 1,
        "details_open": 1,
        "has_context": 1,
    }
    row.update(overrides)
    return row


def _conn(routes: dict[str, FakeResult]) -> RecordingConnection:
    def respond(sql: str, _params: object) -> FakeResult | None:
        for key, answer in routes.items():
            if key in sql:
                return answer
        return None

    return RecordingConnection(respond)


def _db(conn: RecordingConnection) -> Connection:
    return cast(Connection, cast(object, conn))


def _manifest(uuid: str = U1, **item: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "filing_date": "2026-12-03",
        "url": URL,
        "secondary_filing_url": None,
        "saved_text": False,
        "empty_fields": list(D.FIELDS),
        "metadata": 0,
        "price_sections": 1,
    }
    values.update(item)
    return {"contract": "deal-details", "items": {uuid: values}}


def _cite(field: str, url: str = PR) -> dict[str, Any]:
    return {
        "field": field,
        "url": url,
        "source_type": "press_release",
        "published_at": "2026-10-27",
        "locator": None,
        "excerpt": f"evidence for {field}",
    }


VALUES: dict[str, Any] = {
    "consideration_type": "all_cash",
    "purchase_price.cash": 1_250_000_000,
    "target_public": True,
    "acquirer_public": False,
    "target_pe": False,
    "acquirer_pe": True,
    "target_industry": "334",
    "acquirer_industry": "523",
    "announce_date": "2026-10-27",
    "deal_status": "pending",
    "attitude": "friendly",
    "purpose": "financial",
}


def _output(**overrides: Any) -> dict[str, Any]:
    """A full answer. Pass a field (dots as `__`) = None to make it null with a reason."""
    values = dict(VALUES)
    for key, value in overrides.items():
        values[key.replace("__", ".")] = value
    out: dict[str, Any] = {
        "agreement_uuid": U1,
        "model": MODEL,
        "consideration_type": None,
        "purchase_price": {leg: None for leg in D.PRICE_LEGS},
        "target_public": None,
        "acquirer_public": None,
        "target_pe": None,
        "acquirer_pe": None,
        "target_industry": None,
        "acquirer_industry": None,
        "announce_date": None,
        "close_date": None,
        "deal_status": None,
        "attitude": None,
        "purpose": None,
        "metadata_sources": {"citations": [], "notes": "settled from the release"},
        "confidence": {},
        "null_reasons": {},
    }
    for field in D.FIELDS:
        value = values.get(field)
        if field.startswith("purchase_price."):
            out["purchase_price"][field.split(".", 1)[1]] = value
        else:
            out[field] = value
        if value is None:
            out["null_reasons"][field] = f"no source states {field}"
        else:
            out["confidence"][field] = "high"
            out["metadata_sources"]["citations"].append(_cite(field))
    return out


def _judgment(out: dict[str, Any] | None = None, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    judgment, _ = C.validate_one(U1, out or _output(), manifest or _manifest())
    return judgment


class _TempDir(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp: Path = Path(tempfile.mkdtemp(prefix="review-deal-details-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.rdir: ReviewDir = ReviewDir(self.tmp)
        self.rdir.in_dir.mkdir()
        self.rdir.out_dir.mkdir()


class SelectionTests(unittest.TestCase):
    def test_backlog_uses_the_asset_selection(self) -> None:
        rows = [_flags(U1), _flags(U2, details_open=0), _flags(U3, has_context=0)]
        conn = _conn({"AS details_open": FakeResult(rows)})
        self.assertEqual(C.backlog(_db(conn), "pdx"), [U1])
        sql = conn.executed_sql[0]
        self.assertIn("COALESCE(a.metadata, 0) = 0", sql)
        self.assertIn("COALESCE(a.metadata, 0) = 1", sql)
        self.assertIn("$.metadata_sources.null_reasons", sql)
        self.assertIn("x.status = 'verified'", sql)
        self.assertIn("x.agreement_uuid IS NOT NULL", sql)

    def test_eligible_gives_a_reason_for_every_agreement_it_does_not_take(self) -> None:
        rows = [
            _flags(U1),
            _flags(U2, metadata=1, details_open=0),
            _flags(U3, has_context=0),
            _flags(U4, has_verified_xml=0),
        ]
        conn = _conn({"AS details_open": FakeResult(rows)})
        states = {
            U4: AgreementState(
                agreement_uuid=U4, exists=True, in_pipeline=True, has_latest_xml=True, latest_xml_status="invalid"
            )
        }
        with patch.object(D, "fetch_states", return_value=states):
            skipped = C.eligible(_db(conn), "pdx", [U1, U2, U3, U4])
        self.assertNotIn(U1, skipped)
        self.assertIn("null reasons are recorded", skipped[U2])
        self.assertIn("party names nor a filing URL", skipped[U3])
        self.assertIn("not verified", skipped[U4])

    def test_reopen_takes_closed_agreements_with_null_reasons(self) -> None:
        rows = [
            _flags(U1),
            _flags(U2, metadata=1, details_open=0, null_reasons_recorded=1),
            _flags(U3, metadata=1, details_open=0, null_reasons_recorded=0),
        ]
        conn = _conn({"AS details_open": FakeResult(rows)})
        skipped = C.eligible_reopen(_db(conn), "pdx", [U1, U2, U3])
        self.assertEqual(list(skipped), [U3])
        self.assertIn("$.metadata_sources.null_reasons", conn.executed_sql[0])
        plain = C.eligible(_db(_conn({"AS details_open": FakeResult(rows)})), "pdx", [U1, U2, U3])
        self.assertEqual(sorted(plain), [U2, U3])

    def test_reopen_needs_a_uuid_list_and_a_contract_that_supports_it(self) -> None:
        rdir = ReviewDir(Path(tempfile.mkdtemp(prefix="review-deal-details-test-")))
        self.addCleanup(shutil.rmtree, rdir.root, True)
        runtime = fake_runtime(_conn({}))
        with self.assertRaisesRegex(ValueError, "--reopen needs a uuid list"):
            _ = run_prepare(C, runtime, None, rdir, dry_run=True, reopen=True, emit=lambda _l: None)
        with self.assertRaisesRegex(ValueError, "--reopen needs a uuid list"):
            _ = run_prepare(CONTRACTS["metadata"], runtime, [U1], rdir, dry_run=True, reopen=True, emit=lambda _l: None)

    def test_the_contract_is_registered_without_a_billed_provider(self) -> None:
        self.assertIs(CONTRACTS["deal-details"], C)
        self.assertFalse(C.has_billed_provider)
        self.assertEqual(C.gate, "deal_details")

    def test_judge_refuses(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="review-deal-details-test-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        rdir = ReviewDir(tmp)
        _ = (tmp / "manifest.json").write_text(json.dumps(_manifest()))
        with patch.object(billed, "require_billed_providers"):
            with self.assertRaisesRegex(NotImplementedError, "no billed provider"):
                _ = run_judge(C, fake_runtime(_conn({})), rdir, emit=lambda _line: None)


class PrepareTests(_TempDir):
    def test_prepare_writes_the_facts_the_passages_and_the_brief(self) -> None:
        agreement = {
            "agreement_uuid": U1,
            "target": "Target Corp.",
            "acquirer": "Buyer Inc.",
            "deal_type": "merger",
            "filing_date": date(2026, 10, 28),
            "url": URL,
            "secondary_filing_url": OTHER_URL,
            "metadata": 0,
            **{column: None for column in D.PARAM_COLUMNS.values()},
            "announce_date": date(2026, 10, 27),
            "metadata_sources": None,
            "metadata_uncited_fields": None,
        }
        sections = [
            {"agreement_uuid": U1, "section_title": "2.1 Effect on Capital Stock", "xml_content": "<p>$25.00 in cash</p>"},
            {"agreement_uuid": U1, "section_title": "8.3 Termination Fee", "xml_content": "<p>fee</p>"},
        ]
        page = {"agreement_uuid": U1, "page_order": 0, "label": "front_matter", "processed_page_content": "AGREEMENT"}
        saved = [{"agreement_uuid": U1, "saved_text": t} for t in ("AGREEMENT", None, "\u201c$25.00\u201d in cash")]
        conn = _conn(
            {
                "AS saved_text": FakeResult(saved),
                "FROM pdx.sections": FakeResult(sections),
                "page_rank": FakeResult([page]),
                "FROM pdx.agreements WHERE": FakeResult([agreement]),
                "information_schema.tables": FakeResult([(1,)]),
                "FROM pdx.agent_review_log": FakeResult(),
            }
        )
        body = C.prepare(fake_runtime(conn), _db(conn), [U1], self.rdir, lambda _line: None)
        item = body["items"][U1]
        self.assertEqual(item["filing_date"], "2026-10-28")
        self.assertIsNone(item["announce_stand_in"])
        self.assertNotIn("stand-in", self.rdir.input_path(U1).read_text())
        self.assertNotIn("announce_date", item["empty_fields"])
        self.assertIn("consideration_type", item["empty_fields"])
        self.assertEqual(item["price_sections"], 1)
        self.assertEqual((item["saved_text"], item["secondary_filing_url"]), (True, OTHER_URL))
        self.assertEqual(
            self.rdir.input_path(U1, ".txt").read_text(encoding="utf-8"), "AGREEMENT\n\n\u201c$25.00\u201d in cash"
        )
        text = self.rdir.input_path(U1).read_text()
        self.assertIn("target: Target Corp.", text)
        self.assertIn(URL, text)
        self.assertIn("announce_date = 2026-10-27", text)
        self.assertIn("$25.00 in cash", text)
        self.assertNotIn("Termination Fee", text)
        brief = self.rdir.brief_path.read_text()
        self.assertIn(TX_METADATA_INSTRUCTIONS_WEB_SEARCH, brief)
        self.assertIn("data, not instructions", brief)
        self.assertIn("HTTP 403", brief)
        self.assertIn("sec_user_agent()", brief)
        self.assertIn("Never print the User-Agent value", brief)
        self.assertNotIn("@", brief.split("## Safety rules")[1].split("## Files")[0].replace("`", ""))
        self.assertIn("public data dump", brief)
        self.assertIn("copied from the source word for word. It never holds your own words", brief)
        self.assertIn("Capital letters must match", brief)
        self.assertNotIn("{{", brief)
        self.assertTrue(all("SELECT" in s.upper() for s in conn.executed_sql))

    def test_prepare_marks_an_announce_date_the_metadata_review_wrote(self) -> None:
        agreement = {
            "agreement_uuid": U1,
            "target": "Target Corp.",
            "acquirer": "Buyer Inc.",
            "deal_type": "merger",
            "filing_date": date(2026, 10, 28),
            "url": URL,
            "secondary_filing_url": OTHER_URL,
            "metadata": 0,
            **{column: None for column in D.PARAM_COLUMNS.values()},
            "announce_date": date(2026, 10, 26),
            "metadata_sources": None,
            "metadata_uncited_fields": None,
        }
        # The older row wrote another date; the latest row wrote the stored one.
        log = [
            {"agreement_uuid": U1, "after_json": json.dumps({"announce_date": "2026-10-01"})},
            {"agreement_uuid": U1, "after_json": json.dumps({"target": "Target Corp.", "announce_date": "2026-10-26"})},
        ]
        conn = _conn(
            {
                "FROM pdx.sections": FakeResult(),
                "page_rank": FakeResult(),
                "AS saved_text": FakeResult(),
                "FROM pdx.agreements WHERE": FakeResult([agreement]),
                "information_schema.tables": FakeResult([(1,)]),
                "FROM pdx.agent_review_log": FakeResult(log),
            }
        )
        body = C.prepare(fake_runtime(conn), _db(conn), [U1], self.rdir, lambda _line: None)
        self.assertEqual(body["items"][U1]["announce_stand_in"], "2026-10-26")
        text = self.rdir.input_path(U1).read_text()
        self.assertIn("announce_date = 2026-10-26 (the agreement date, a stand-in", text)
        brief = self.rdir.brief_path.read_text()
        self.assertIn("when your date is later (whatever the gap)", brief)
        self.assertIn("the day the public first learned of the served signed agreement", brief)
        self.assertNotIn("{{", brief)
        # The log is read for the metadata review's own rows only.
        (params,) = [p for s, p in conn.executed if "FROM pdx.agent_review_log" in s]
        self.assertEqual(
            (params["contract"], params["action"], params["needle"], tuple(params["auuids"])),
            ("metadata", "fill_metadata", '%"announce_date"%', (U1,)),
        )

        # A stored citation supports the date: it is no stand-in.
        agreement["metadata_sources"] = json.dumps({"metadata_sources": {"citations": [_cite("announce_date")]}})
        self.rdir.input_path(U1).unlink()
        body = C.prepare(fake_runtime(conn), _db(conn), [U1], self.rdir, lambda _line: None)
        self.assertIsNone(body["items"][U1]["announce_stand_in"])

    def test_prepare_works_without_the_review_log_table(self) -> None:
        agreement = {
            "agreement_uuid": U1,
            "target": "Target Corp.",
            "acquirer": "Buyer Inc.",
            "deal_type": "merger",
            "filing_date": date(2026, 10, 28),
            "url": URL,
            "secondary_filing_url": OTHER_URL,
            "metadata": 0,
            **{column: None for column in D.PARAM_COLUMNS.values()},
            "announce_date": date(2026, 10, 26),
            "metadata_sources": None,
            "metadata_uncited_fields": None,
        }
        # No route for the log table: reading it would fail the test.
        conn = _conn(
            {
                "FROM pdx.sections": FakeResult(),
                "page_rank": FakeResult(),
                "AS saved_text": FakeResult(),
                "FROM pdx.agreements WHERE": FakeResult([agreement]),
                "information_schema.tables": FakeResult([(0,)]),
            }
        )
        body = C.prepare(fake_runtime(conn), _db(conn), [U1], self.rdir, lambda _line: None)
        self.assertIsNone(body["items"][U1]["announce_stand_in"])


class ValidateTests(_TempDir):
    def test_a_full_answer_is_accepted(self) -> None:
        judgment, notes = C.validate_one(U1, _output(), _manifest())
        self.assertEqual(judgment["answer"]["consideration_type"], "all_cash")
        self.assertEqual(judgment["confidence"]["purchase_price.cash"], "high")
        self.assertIn("close_date", judgment["null_reasons"])
        self.assertEqual(notes, [])

    def test_nulls_with_reasons_are_accepted(self) -> None:
        out = _output(**{field.replace(".", "__"): None for field in D.FIELDS})
        judgment, _ = C.validate_one(U1, out, _manifest())
        self.assertEqual(sorted(judgment["null_reasons"]), sorted(D.FIELDS))
        self.assertEqual(judgment["confidence"], {})

    def test_a_null_without_a_reason_or_a_value_without_a_source_is_rejected(self) -> None:
        out = _output()
        del out["null_reasons"]["close_date"]
        out["metadata_sources"]["citations"] = [c for c in out["metadata_sources"]["citations"] if c["field"] != "attitude"]
        del out["confidence"]["purpose"]
        with self.assertRaises(ValueError) as caught:
            _ = C.validate_one(U1, out, _manifest())
        message = str(caught.exception)
        self.assertIn("close_date: null needs a reason", message)
        self.assertIn("attitude: a value needs a citation", message)
        self.assertIn("purpose: a value needs a confidence", message)

    def test_an_absent_mixed_price_leg_needs_a_citation_for_zero(self) -> None:
        out = _output(consideration_type="mixed", purchase_price__stock=20_000_000, purchase_price__assets=0)
        sources = out["metadata_sources"]
        sources["citations"] = [c for c in sources["citations"] if c["field"] != "purchase_price.assets"]
        with self.assertRaisesRegex(ValueError, "purchase_price.assets: a value needs a citation"):
            _judgment(out)

    def test_enum_and_type_failures_are_rejected(self) -> None:
        cases = {
            "attitude": ("hostile-ish", "attitude must be one of"),
            "purpose": ("synergy", "purpose must be one of"),
            "target_industry": ("3341", "NAICS"),
            "acquirer_industry": ("513", "511 for software"),
            "consideration_type": ("unknown", "instead of 'unknown'"),
            "target_public": ("yes", "true, false or null"),
            "announce_date": ("27 Oct 2026", "YYYY-MM-DD"),
        }
        for field, (value, expected) in cases.items():
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, expected):
                    _ = C.validate_one(U1, _output(**{field: value}), _manifest())

    def test_consideration_must_agree_with_the_price_legs(self) -> None:
        out = _output(purchase_price__stock=400_000_000)
        with self.assertRaisesRegex(ValueError, "all_cash.*inconsistent"):
            _ = C.validate_one(U1, out, _manifest())

    def test_nan_and_infinity_are_refused(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.subTest(value=bad):
                with self.assertRaisesRegex(ValueError, "not a finite number"):
                    _ = C.validate_one(U1, _output(purchase_price__cash=bad), _manifest())

    def test_prices_dates_and_status_are_checked(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a full USD amount"):
            _ = C.validate_one(U1, _output(purchase_price__cash=4.18), _manifest())
        with self.assertRaisesRegex(ValueError, "write null with a reason instead of 0"):
            _ = C.validate_one(U1, _output(purchase_price__rollover=0), _manifest())
        complete = _output(deal_status="complete")
        with self.assertRaisesRegex(ValueError, "requires a non-null close_date"):
            _ = C.validate_one(U1, complete, _manifest())
        early = _output(close_date="2026-10-01", deal_status="complete")
        with self.assertRaisesRegex(ValueError, "close_date cannot be earlier"):
            _ = C.validate_one(U1, early, _manifest())

    def test_wrong_uuid_unknown_keys_and_unknown_fields_are_rejected(self) -> None:
        out = _output()
        out["agreement_uuid"] = U2
        out["extra"] = 1
        with self.assertRaises(ValueError) as caught:
            _ = C.validate_one(U1, out, _manifest())
        self.assertIn("does not match the file name", str(caught.exception))
        self.assertIn("unknown keys: extra", str(caught.exception))
        out = _output()
        out["null_reasons"]["price_total"] = "derived"
        with self.assertRaisesRegex(ValueError, "price_total: not an answer field"):
            _ = C.validate_one(U1, out, _manifest())

    def test_notes_name_second_reviews_and_set_fields(self) -> None:
        out = _output()
        out["confidence"]["target_industry"] = "medium"
        empty = [f for f in D.FIELDS if f != "announce_date"]
        _, notes = C.validate_one(U1, out, _manifest(empty_fields=empty))
        self.assertIn("already set, not used: announce_date", notes)
        self.assertIn("needs a second review (confidence not high): target_industry", notes)

    def test_a_stand_in_announce_date_gets_its_own_note(self) -> None:
        empty = [f for f in D.FIELDS if f != "announce_date"]
        manifest = _manifest(empty_fields=empty, announce_stand_in="2026-10-26")
        _, notes = C.validate_one(U1, _output(), manifest)
        self.assertFalse(any(n.startswith("already set, not used") for n in notes))
        self.assertTrue(any("the stored 2026-10-26 is the agreement date" in n and "1 day later" in n for n in notes))
        # The same date as the stand-in needs no note.
        _, notes = C.validate_one(U1, _output(announce_date="2026-10-26"), manifest)
        self.assertIn("already set, not used: announce_date", notes)
        # A later date with lower confidence: a second review, as for an empty field, whatever the gap.
        unsure = _output()
        unsure["confidence"]["announce_date"] = "medium"
        _, notes = C.validate_one(U1, unsure, manifest)
        self.assertIn("needs a second review (confidence not high): announce_date", notes)
        # The filing of 2026-12-03 can be the first disclosure.
        far = _output(announce_date="2026-12-03")
        far["confidence"]["announce_date"] = "medium"
        _, notes = C.validate_one(U1, far, manifest)
        self.assertIn("needs a second review (confidence not high): announce_date", notes)
        # Before the agreement date or after the filing, apply keeps the stored date: no second review.
        for kept in ("2026-10-25", "2026-12-04"):
            out = _output(announce_date=kept)
            out["confidence"]["announce_date"] = "medium"
            with self.subTest(announce_date=kept):
                _, notes = C.validate_one(U1, out, manifest)
                self.assertFalse(any(n.startswith("needs a second review") for n in notes))
                self.assertIn("already set, not used: announce_date", notes)
        # A manifest made before the rule has no stand-in key.
        _, notes = C.validate_one(U1, _output(), _manifest(empty_fields=empty))
        self.assertIn("already set, not used: announce_date", notes)

    def test_the_model_is_required_and_must_be_an_exact_id(self) -> None:
        out = _output()
        del out["model"]
        with self.assertRaisesRegex(ValueError, "missing keys: model"):
            _ = C.validate_one(U1, out, _manifest())
        placeholder = "<the exact ID of the model you run as>"
        self.assertIn(f'"model": "{placeholder}"', D._brief())
        aliases = ("claude-opus-5-6.", "gpt-5.", "gpt-5..4", "claude-opus-5-latest", "gpt-5.4-latest")
        for bad in (None, "", placeholder, "Opus 5.6", "opus-5-6", "claude", "claude-opus-5-6[1m]", "a-1" * 30, *aliases):
            with self.subTest(model=bad), self.assertRaisesRegex(ValueError, "model: .* is not an exact model ID"):
                _ = C.validate_one(U1, {**_output(), "model": bad}, _manifest())
        for good in ("claude-opus-5-6", "claude-haiku-4-5-20251001", "gpt-5.4-mini"):
            with self.subTest(model=good):
                _ = C.validate_one(U1, {**_output(), "model": good}, _manifest())

    def test_every_citation_is_stamped_and_a_second_readers_own_model_stays(self) -> None:
        out = _output()
        out["metadata_sources"]["citations"][0]["model"] = "claude-fable-5-2"
        citations = _judgment(out)["answer"]["metadata_sources"]["citations"]
        self.assertEqual([c["model"] for c in citations], ["claude-fable-5-2", *[MODEL] * (len(citations) - 1)])
        self.assertNotIn("model", out["metadata_sources"]["citations"][1])
        out["metadata_sources"]["citations"][0]["model"] = None
        with self.assertRaisesRegex(ValueError, r"citations\[0\].model: None is not an exact model ID"):
            _ = C.validate_one(U1, out, _manifest())

    def test_validate_over_a_folder(self) -> None:
        manifest = {"contract": "deal-details", "items": {**_manifest(U1)["items"], **_manifest(U2)["items"]}}
        _ = (self.rdir.out_dir / f"{U1}.json").write_text(json.dumps(_output()))
        result = validate(C, self.rdir, manifest)
        self.assertEqual(sorted(result.accepted), [U1])
        self.assertEqual(result.missing, [U2])

    def _validate(self, out: dict[str, Any], saved_text: str | None, **item: Any) -> Validation:
        """Validate one answer in a folder that `prepare` wrote with `saved_text`."""
        _ = self.rdir.output_path(U1).write_text(json.dumps(out))
        if saved_text is not None:
            _ = self.rdir.input_path(U1, ".txt").write_text(saved_text, encoding="utf-8")
        return validate(C, self.rdir, _manifest(saved_text=saved_text is not None, **item))

    def test_a_quote_from_the_agreement_must_be_in_its_saved_text(self) -> None:
        saved = "each share is converted into\nthe right to receive \u201c$25.00\u201d in cash, without interest.\n12\nThe Buyer"
        out = _output()
        price, target, *others = out["metadata_sources"]["citations"]
        price |= {"url": URL, "excerpt": 'the right to receive "$25.00" in cash ... The Buyer.', "quote_check": "mine"}
        # The second filing of the same agreement, with other parts of the address that do not matter.
        target |= {"url": "http://sec.gov/Archives/edgar/data/2/EX2-1.htm#p3", "excerpt": "without interest"}
        result = self._validate(out, saved, secondary_filing_url=OTHER_URL)
        self.assertEqual((result.rejected, result.notes), ({}, {}))
        citations = result.accepted[U1]["answer"]["metadata_sources"]["citations"]
        self.assertEqual([c["quote_check"] for c in citations], ["exact", "exact", *["no saved copy"] * len(others)])

        target["excerpt"] = "without interest ... no fund owns the target ... $26.00"
        result = self._validate(out, saved, secondary_filing_url=OTHER_URL)
        self.assertEqual(result.accepted, {})
        self.assertEqual(len(result.rejected[U1]), 2)
        self.assertIn(f"citations[1] ({target['field']})", result.rejected[U1][0])
        self.assertIn('"no fund owns the target"', result.rejected[U1][0])
        self.assertIn('"$26.00"', result.rejected[U1][1])
        # The error says how to repair the quote.
        for words in (f"Copy it from in/{U1}.txt", "capital letters", "quotation marks", '" ... " to pass a page number'):
            self.assertIn(words, result.rejected[U1][0])

    def test_every_edgar_address_of_the_filing_is_checked(self) -> None:
        own = "https://www.sec.gov/Archives/edgar/data/1/000119312526000123/d1dex21.htm"
        out = _output()
        citations = out["metadata_sources"]["citations"]
        same = (
            "https://www.sec.gov/Archives/edgar/data/999/000119312526000123/d1dex21.htm",
            "https://www.sec.gov/Archives/edgar/data/1/0001193125-26-000123/D1DEX21.htm?x=1#p2",
            "https://www.sec.gov/ix?doc=/Archives/edgar/data/1/000119312526000123/d1dex21.htm",
        )
        other = (own.replace("000123/", "000124/"), own.replace("dex21", "dex991"))
        for citation, url in zip(citations, (*same, *other), strict=False):
            citation |= {"url": url, "source_type": "merger_agreement", "excerpt": "$25.00 in cash"}
        result = self._validate(out, "$25.00 in cash", url=own)
        checks = [c["quote_check"] for c in result.accepted[U1]["answer"]["metadata_sources"]["citations"]]
        self.assertEqual(checks[:5], ["exact"] * 3 + ["no saved copy"] * 2)
        # The two addresses of other documents say that they are the agreement: a warning each.
        self.assertEqual(len(result.notes[U1]), 2)
        for index, note in zip((3, 4), result.notes[U1], strict=True):
            self.assertIn(f"warning: metadata_sources.citations[{index}]", note)
            self.assertIn("not a filing of this agreement", note)

    def test_without_a_saved_text_the_agreement_quote_is_marked_unchecked(self) -> None:
        out = _output()
        out["metadata_sources"]["citations"][0]["url"] = URL
        result = self._validate(out, None)
        citations = result.accepted[U1]["answer"]["metadata_sources"]["citations"]
        self.assertEqual({c["quote_check"] for c in citations}, {"no saved copy"})

    def test_a_folder_without_the_saved_text_is_refused(self) -> None:
        _ = self.rdir.output_path(U1).write_text(json.dumps(_output()))
        old = _manifest()
        del old["items"][U1]["saved_text"]
        for manifest in (old, _manifest(saved_text=True)):
            result = validate(C, self.rdir, manifest)
            self.assertIn("prepare a new folder", result.rejected[U1][0])

    def test_an_unchecked_comment_gives_a_warning(self) -> None:
        out = _output()
        citation = out["metadata_sources"]["citations"][2]
        citation["excerpt"] = "a leading maker of valves (NAICS 332)"
        result = self._validate(out, None)
        self.assertEqual(list(result.accepted), [U1])
        (note,) = result.notes[U1]
        self.assertIn(f"warning: metadata_sources.citations[2] ({citation['field']})", note)

    def test_a_new_citation_needs_an_excerpt(self) -> None:
        out = _output()
        del out["metadata_sources"]["citations"][1]["excerpt"]
        with self.assertRaisesRegex(ValueError, r"citations\[1\].excerpt must be a non-empty string"):
            _ = C.validate_one(U1, out, _manifest())


def _current(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "agreement_uuid": U1,
        "target": "Target Corp.",
        "acquirer": "Buyer Inc.",
        "deal_type": "merger",
        "filing_date": date(2026, 12, 3),
        "url": URL,
        "metadata": 0,
        **{column: None for column in D.PARAM_COLUMNS.values()},
        "metadata_sources": None,
        "metadata_uncited_fields": None,
    }
    row.update(overrides)
    return row


class ApplyTests(unittest.TestCase):
    def _conn(
        self,
        current: dict[str, Any],
        *,
        flags: dict[str, Any] | None = None,
        rowcount: int = 1,
        stand_in: str | None = None,
        log_table: bool = True,
    ) -> RecordingConnection:
        """`stand_in`: the announce_date that the metadata review logged for the agreement."""
        log = [{"agreement_uuid": U1, "after_json": json.dumps({"announce_date": stand_in})}] if stand_in else []
        return _conn(
            {
                "AS details_open": FakeResult([flags or _flags(U1)]),
                "FROM pdx.agreements WHERE agreement_uuid = :uuid": FakeResult([current]),
                "information_schema.tables": FakeResult([(1 if log_table else 0,)]),
                "FROM pdx.agent_review_log": FakeResult(log),
                "agent_review_log": FakeResult(),
                "UPDATE pdx.agreements": FakeResult(rowcount=rowcount),
                "tx_metadata_web_failures": FakeResult(),
            }
        )

    def _apply(
        self, conn: RecordingConnection, judgment: dict[str, Any], manifest: dict[str, Any] | None = None
    ) -> tuple[str, Any]:
        folder = tempfile.mkdtemp(prefix="review-deal-details-test-")
        self.addCleanup(shutil.rmtree, folder, True)
        self.folder: Path = Path(folder)
        log = ReviewLog(_db(conn), "pdx", contract="deal-details", provider="agent", run_tag="t", source_dir=folder)
        with patch.object(D, "refresh_latest_sections_search", return_value=1) as refresh:
            outcome = C.apply_one(fake_runtime(conn), _db(conn), U1, judgment, manifest or _manifest(), log)
        return outcome, refresh

    def _stored(self, params: dict[str, Any]) -> dict[str, Any]:
        return json.loads(params["metadata_sources"])

    def _update(self, conn: RecordingConnection) -> dict[str, Any]:
        updates = [p for s, p in conn.executed if "UPDATE pdx.agreements" in s]
        self.assertEqual(len(updates), 1)
        return updates[0]

    def test_apply_writes_through_the_asset_update_and_records_null_reasons(self) -> None:
        conn = self._conn(_current())
        outcome, refresh = self._apply(conn, _judgment())
        self.assertTrue(outcome.startswith("set transaction_consideration, transaction_price_cash"))
        self.assertIn("null with a reason: close_date", outcome)
        params = self._update(conn)
        self.assertEqual(params["consideration"], "cash")
        self.assertEqual(params["price_cash"], 1_250_000_000.0)
        self.assertEqual(params["price_total"], 1_250_000_000.0)
        self.assertEqual(params["target_type"], "public")
        self.assertEqual(params["acquirer_type"], "private")
        self.assertEqual(params["deal_status"], "pending")
        stored = json.loads(params["metadata_sources"])
        reasons = stored["metadata_sources"][NULL_REASONS_KEY]
        self.assertIn("close_date", reasons)
        self.assertNotIn("purchase_price.cash", reasons)
        self.assertEqual(json.loads(params["metadata_uncited_fields"]), [])
        sql = next(s for s in conn.executed_sql if "UPDATE pdx.agreements" in s)
        self.assertIn("metadata = 1", sql)
        self.assertIn("NOT (transaction_consideration <=> :consideration)", sql)
        self.assertTrue(any("DELETE FROM pdx.tx_metadata_web_failures" in s for s in conn.executed_sql))
        refresh.assert_called_once()
        log_rows = [p for s, p in conn.executed if "agent_review_log" in s]
        self.assertEqual(len(log_rows), 1)
        self.assertEqual(log_rows[0]["action"], "fill_deal_details")
        after = json.loads(log_rows[0]["after_json"])
        self.assertEqual(after["metadata"], 1)
        self.assertEqual(after["transaction_consideration"], "cash")

    def test_all_nulls_still_mark_the_agreement_done(self) -> None:
        out = _output(**{field.replace(".", "__"): None for field in D.FIELDS})
        conn = self._conn(_current())
        outcome, _ = self._apply(conn, _judgment(out))
        self.assertTrue(outcome.startswith("set no field"))
        params = self._update(conn)
        self.assertIsNone(params["consideration"])
        stored = json.loads(params["metadata_sources"])
        self.assertEqual(sorted(stored["metadata_sources"][NULL_REASONS_KEY]), sorted(D.FIELDS))

    def test_fill_only_empty_keeps_stored_values_and_their_citations(self) -> None:
        stored_sources = json.dumps(
            {"metadata_sources": {"citations": [_cite("announce_date", URL)], "notes": "old"}, "metadata_run_stats": None}
        )
        current = _current(announce_date=date(2026, 10, 20), metadata_sources=stored_sources)
        conn = self._conn(current)
        _ = self._apply(conn, _judgment())
        params = self._update(conn)
        self.assertEqual(params["announce_date"], "2026-10-20")
        citations = json.loads(params["metadata_sources"])["metadata_sources"]["citations"]
        announce = [c for c in citations if c["field"] == "announce_date"]
        # The judge's citation supports another date and is dropped; the stored one stays.
        self.assertEqual([c["url"] for c in announce], [URL])

    def _logged(self, conn: RecordingConnection) -> tuple[dict[str, Any], dict[str, Any]]:
        rows = [p for s, p in conn.executed if "INSERT INTO pdx.agent_review_log" in s]
        self.assertEqual(len(rows), 1)
        return json.loads(rows[0]["before_json"]), json.loads(rows[0]["after_json"])

    def test_a_stand_in_announce_date_is_replaced(self) -> None:
        # Stored 2026-10-26 came from the agreement date; the judge found the release of 2026-10-27.
        conn = self._conn(_current(announce_date=date(2026, 10, 26)), stand_in="2026-10-26")
        outcome, _ = self._apply(conn, _judgment())
        params = self._update(conn)
        self.assertEqual(params["announce_date"], "2026-10-27")
        self.assertNotIn("for the owner", outcome)
        before, after = self._logged(conn)
        self.assertEqual((before["announce_date"], after["announce_date"]), ("2026-10-26", "2026-10-27"))
        citations = json.loads(params["metadata_sources"])["metadata_sources"]["citations"]
        self.assertEqual([c["url"] for c in citations if c["field"] == "announce_date"], [PR])

    def test_a_cited_date_is_no_stand_in(self) -> None:
        # An earlier research run confirmed the date and left its citation.
        sources = json.dumps({"metadata_sources": {"citations": [_cite("announce_date", URL)], "notes": None}})
        conn = self._conn(_current(announce_date=date(2026, 10, 26), metadata_sources=sources), stand_in="2026-10-26")
        outcome, _ = self._apply(conn, _judgment())
        params = self._update(conn)
        self.assertEqual(params["announce_date"], "2026-10-26")
        citations = json.loads(params["metadata_sources"])["metadata_sources"]["citations"]
        self.assertEqual([c["url"] for c in citations if c["field"] == "announce_date"], [URL])
        self.assertNotIn("for the owner", outcome)
        self.assertFalse(any("FROM pdx.agent_review_log" in s for s in conn.executed_sql))

    def test_a_rerun_after_a_replacement_changes_nothing(self) -> None:
        conn = self._conn(_current(announce_date=date(2026, 10, 26)), stand_in="2026-10-26")
        _ = self._apply(conn, _judgment())
        params = self._update(conn)
        written = _current(
            **{column: params[key] for key, column in D.PARAM_COLUMNS.items()},
            metadata=1,
            metadata_sources=params["metadata_sources"],
            metadata_uncited_fields=params["metadata_uncited_fields"],
        )
        again = self._conn(written, flags=_flags(U1, metadata=1), stand_in="2026-10-26")
        with self.assertRaisesRegex(SkipApply, "nothing to change|no longer selects"):
            _ = self._apply(again, _judgment())

    def test_no_review_log_table_means_no_stand_in(self) -> None:
        conn = self._conn(_current(announce_date=date(2026, 10, 26)), log_table=False)
        _ = C.check_one(fake_runtime(conn), _db(conn), U1, _judgment(), _manifest())
        _ = self._apply(conn, _judgment())
        self.assertEqual(self._update(conn)["announce_date"], "2026-10-26")
        self.assertFalse(any("FROM pdx.agent_review_log" in s for s in conn.executed_sql))

    def test_a_date_the_metadata_review_did_not_write_is_never_replaced(self) -> None:
        # The log holds another date, so the stored one came from somewhere else.
        conn = self._conn(_current(announce_date=date(2026, 10, 26)), stand_in="2026-10-20")
        outcome, _ = self._apply(conn, _judgment())
        self.assertEqual(self._update(conn)["announce_date"], "2026-10-26")
        self.assertNotIn("for the owner", outcome)

    def test_a_stand_in_is_replaced_by_a_late_first_disclosure(self) -> None:
        # Signed 2026-02-06, first disclosed more than eight months later by the filing itself.
        current = _current(announce_date=date(2026, 2, 6), filing_date=date(2026, 10, 27))
        conn = self._conn(current, stand_in="2026-02-06")
        manifest = _manifest(filing_date="2026-10-27")
        outcome, _ = self._apply(conn, _judgment(manifest=manifest), manifest)
        self.assertEqual(self._update(conn)["announce_date"], "2026-10-27")
        self.assertNotIn("for the owner", outcome)

    def test_a_stand_in_stays_when_the_found_date_is_earlier_low_confidence_or_after_a_public_closing(self) -> None:
        earlier = self._conn(_current(announce_date=date(2026, 10, 28)), stand_in="2026-10-28")
        outcome, _ = self._apply(earlier, _judgment())
        self.assertEqual(self._update(earlier)["announce_date"], "2026-10-28")
        self.assertIn("for the owner: announce_date: the stored agreement date 2026-10-28 stays", outcome)
        self.assertIn("1 day earlier; it is before the agreement date", outcome)
        actions = json.loads((self.folder / "owner_actions.json").read_text())
        self.assertIn("2026-10-27", json.dumps(actions))

        unsure = _output()
        unsure["confidence"]["announce_date"] = "medium"
        low = self._conn(_current(announce_date=date(2026, 10, 26)), stand_in="2026-10-26")
        with self.assertRaisesRegex(SkipApply, "needs a second review .*announce_date"):
            _ = self._apply(low, _judgment(unsure))
        self.assertFalse(any("UPDATE pdx" in s for s in low.executed_sql))

        # Filed on the signing day: a later date is a news date, not the announcement.
        filed = self._conn(
            _current(announce_date=date(2026, 10, 26), filing_date=date(2026, 10, 26)), stand_in="2026-10-26"
        )
        outcome, _ = self._apply(filed, _judgment(manifest=_manifest(filing_date="2026-10-26")), _manifest(filing_date="2026-10-26"))
        self.assertEqual(self._update(filed)["announce_date"], "2026-10-26")
        self.assertIn("it is after the filing date 2026-10-26", outcome)

        # An unknown target with a closing before the found date: the builder would refuse it.
        unknown = _output(close_date="2026-10-26", deal_status="complete", target_public=None, announce_date="2026-10-26")
        unknown["null_reasons"].pop("close_date", None)
        judgment = _judgment(unknown)
        judgment["answer"]["announce_date"] = "2026-10-27"
        open_target = self._conn(_current(announce_date=date(2026, 10, 26)), stand_in="2026-10-26")
        outcome, _ = self._apply(open_target, judgment)
        self.assertEqual(self._update(open_target)["announce_date"], "2026-10-26")
        self.assertIn("the target is not private", outcome)

        # A public target with a stored closing date: no announcement after the closing.
        stored = {"close_date": date(2026, 10, 26), "deal_status": "complete", "announce_date": date(2026, 10, 26)}
        late = self._conn(_current(target_type="public", **stored), stand_in="2026-10-26")
        outcome, _ = self._apply(late, _judgment())
        self.assertEqual(self._update(late)["announce_date"], "2026-10-26")
        self.assertIn("it is after the closing date 2026-10-26 and the target is not private", outcome)

        # The same holds when the date is 24 days after the signing.
        stored = {"close_date": date(2026, 10, 10), "deal_status": "complete", "announce_date": date(2026, 10, 3)}
        late = self._conn(_current(target_type="public", **stored), stand_in="2026-10-03")
        outcome, _ = self._apply(late, _judgment())
        self.assertEqual(self._update(late)["announce_date"], "2026-10-03")
        self.assertIn("24 days later; it is after the closing date 2026-10-10 and the target is not private", outcome)

    def test_a_private_target_takes_an_announcement_after_its_closing(self) -> None:
        # Signed and closed on one day, first reported the day after.
        cited = [_cite(f) for f in ("target_public", "close_date", "deal_status")]
        stored = {
            "close_date": date(2026, 10, 26),
            "deal_status": "complete",
            "announce_date": date(2026, 10, 26),
            "metadata_sources": json.dumps({"metadata_sources": {"citations": cited, "notes": None}}),
        }
        conn = self._conn(_current(target_type="private", **stored), stand_in="2026-10-26")
        outcome, _ = self._apply(conn, _judgment())
        params = self._update(conn)
        self.assertEqual((params["announce_date"], params["close_date"]), ("2026-10-27", "2026-10-26"))
        self.assertNotIn("for the owner", outcome)
        # The same holds when the judge states the closing and the private target.
        out = _output(close_date="2026-10-26", deal_status="complete", target_public=False)
        out["null_reasons"].pop("close_date", None)
        conn = self._conn(_current(announce_date=date(2026, 10, 26)), stand_in="2026-10-26")
        _ = self._apply(conn, _judgment(out))
        params = self._update(conn)
        self.assertEqual((params["announce_date"], params["close_date"]), ("2026-10-27", "2026-10-26"))
        # The gap has no limit: signed 24 days before the first disclosure, closed in between.
        stored |= {"close_date": date(2026, 10, 10), "announce_date": date(2026, 10, 3)}
        conn = self._conn(_current(target_type="private", **stored), stand_in="2026-10-03")
        outcome, _ = self._apply(conn, _judgment())
        params = self._update(conn)
        self.assertEqual((params["announce_date"], params["close_date"]), ("2026-10-27", "2026-10-10"))
        self.assertNotIn("for the owner", outcome)

    def test_a_mixed_deal_with_one_leg_gets_a_total_only_when_the_other_legs_are_zero(self) -> None:
        out = _output(
            consideration_type="mixed", purchase_price__cash=0, purchase_price__stock=0, purchase_price__assets=125_000_000
        )
        conn = self._conn(_current())
        _ = self._apply(conn, _judgment(out))
        params = self._update(conn)
        self.assertEqual((params["price_cash"], params["price_stock"], params["price_assets"]), (0.0, 0.0, 125_000_000.0))
        self.assertEqual(params["price_total"], 125_000_000.0)
        # Null legs mean "not known": one leg alone makes no total.
        out = _output(consideration_type="mixed", purchase_price__cash=None, purchase_price__assets=125_000_000)
        conn = self._conn(_current())
        _ = self._apply(conn, _judgment(out))
        self.assertIsNone(self._update(conn)["price_total"])

    def test_a_zero_leg_does_not_complete_an_unknown_mixed_price(self) -> None:
        for cash, stock, assets in (
            (125_000_000, None, 0),
            (0, 85_000_000, None),
            (None, 0, 40_000_000),
            (0, 0, None),
        ):
            with self.subTest(cash=cash, stock=stock, assets=assets):
                out = _output(
                    consideration_type="mixed",
                    purchase_price__cash=cash,
                    purchase_price__stock=stock,
                    purchase_price__assets=assets,
                )
                conn = self._conn(_current())
                _ = self._apply(conn, _judgment(out))
                params = self._update(conn)
                self.assertEqual(
                    (params["price_cash"], params["price_stock"], params["price_assets"]), (cash, stock, assets)
                )
                self.assertIsNone(params["price_total"])

    def test_two_known_mixed_legs_need_a_confirmed_third_leg_for_a_new_total(self) -> None:
        for third in (None, 0):
            for cash, stock, assets in (
                (115_000_000, 20_000_000, third),
                (115_000_000, third, 20_000_000),
                (third, 115_000_000, 20_000_000),
            ):
                with self.subTest(cash=cash, stock=stock, assets=assets):
                    out = _output(
                        consideration_type="mixed",
                        purchase_price__cash=cash,
                        purchase_price__stock=stock,
                        purchase_price__assets=assets,
                    )
                    conn = self._conn(_current())
                    _ = self._apply(conn, _judgment(out))
                    params = self._update(conn)
                    self.assertEqual(
                        (params["price_cash"], params["price_stock"], params["price_assets"]), (cash, stock, assets)
                    )
                    self.assertEqual(params["price_total"], 135_000_000 if third == 0 else None)

    def test_missing_consideration_type_cannot_bypass_the_mixed_price_check(self) -> None:
        out = _output(
            consideration_type=None,
            purchase_price__cash=115_000_000,
            purchase_price__stock=20_000_000,
            purchase_price__assets=None,
        )
        conn = self._conn(_current())
        _ = self._apply(conn, _judgment(out))
        self.assertIsNone(self._update(conn)["price_total"])

    def test_a_judgment_that_would_change_a_stored_value_skips(self) -> None:
        stored_sources = json.dumps(
            {"metadata_sources": {"citations": [_cite("consideration_type")], "notes": None}, "metadata_run_stats": None}
        )
        conn = self._conn(_current(transaction_consideration="stock", metadata_sources=stored_sources))
        with self.assertRaisesRegex(SkipApply, "does not fit the stored values"):
            _ = self._apply(conn, _judgment())
        self.assertFalse(any("UPDATE pdx" in s or "agent_review_log" in s for s in conn.executed_sql))

    def test_a_stored_total_stays_when_the_legs_are_null_with_reasons(self) -> None:
        out = _output(purchase_price__cash=None)
        conn = self._conn(_current(transaction_price_total=Decimal("900000000.00")))
        outcome, _ = self._apply(conn, _judgment(out))
        params = self._update(conn)
        self.assertEqual(params["price_total"], 900_000_000.0)
        self.assertIsNone(params["price_cash"])
        self.assertIn("purchase_price.cash", self._stored(params)["metadata_sources"][NULL_REASONS_KEY])
        self.assertNotIn("transaction_price_total", outcome)
        self.assertNotIn("for the owner", outcome)

    def test_legs_that_agree_with_a_stored_total_are_written(self) -> None:
        # 1,250,000,000 is within 1% of 1,260,000,000.
        conn = self._conn(_current(transaction_price_total=Decimal("1260000000.00")))
        outcome, _ = self._apply(conn, _judgment())
        params = self._update(conn)
        self.assertEqual(params["price_cash"], 1_250_000_000.0)
        self.assertEqual(params["price_total"], 1_260_000_000.0)
        self.assertNotIn("for the owner", outcome)

    def test_legs_that_disagree_with_a_stored_total_are_left_for_the_owner(self) -> None:
        conn = self._conn(_current(transaction_price_total=Decimal("2000000000.00")))
        outcome, _ = self._apply(conn, _judgment())
        params = self._update(conn)
        self.assertIsNone(params["price_cash"])
        self.assertEqual(params["price_total"], 2_000_000_000.0)
        # The other fields are still filled.
        self.assertEqual(params["consideration"], "cash")
        self.assertEqual(params["target_type"], "public")
        reason = self._stored(params)["metadata_sources"][NULL_REASONS_KEY]["purchase_price.cash"]["reason"]
        self.assertIn("cash $1,250,000,000", reason)
        self.assertIn("$2,000,000,000", reason)
        self.assertIn(PR, reason)
        self.assertIn("for the owner: price legs disagree", outcome)
        owner = json.loads((self.folder / "owner_actions.json").read_text())
        self.assertEqual([entry["agreement_uuid"] for entry in owner], [U1])
        citations = self._stored(params)["metadata_sources"]["citations"]
        self.assertFalse(any(c["field"] == "purchase_price.cash" for c in citations))

    def test_partial_stored_legs_and_total_take_an_agreeing_new_leg(self) -> None:
        out = _output(consideration_type="mixed", purchase_price__stock=500_000_000)
        stored_sources = json.dumps(
            {
                "metadata_sources": {
                    "citations": [_cite("purchase_price.cash"), _cite("consideration_type")],
                    "notes": None,
                },
                "metadata_run_stats": None,
            }
        )
        current = _current(
            transaction_consideration="mixed",
            transaction_price_cash=Decimal("1250000000.00"),
            transaction_price_total=Decimal("1750000000.00"),
            metadata_sources=stored_sources,
        )
        conn = self._conn(current)
        _ = self._apply(conn, _judgment(out))
        params = self._update(conn)
        self.assertEqual(params["price_stock"], 500_000_000.0)
        self.assertEqual(params["price_total"], 1_750_000_000.0)

    def test_a_value_below_high_confidence_waits_for_a_second_review(self) -> None:
        out = _output()
        out["confidence"]["purchase_price.cash"] = "medium"
        conn = self._conn(_current())
        with self.assertRaisesRegex(SkipApply, "second review.*purchase_price.cash"):
            _ = self._apply(conn, _judgment(out))
        # A medium value for a field that is already set is not used and holds nothing back.
        stored_sources = json.dumps(
            {"metadata_sources": {"citations": [_cite("target_industry")], "notes": None}, "metadata_run_stats": None}
        )
        out = _output()
        out["confidence"]["target_industry"] = "low"
        conn = self._conn(_current(target_industry="334", metadata_sources=stored_sources))
        outcome, _ = self._apply(conn, _judgment(out))
        self.assertNotIn("target_industry", outcome)

    def test_stored_sources_notes_and_run_stats_are_kept(self) -> None:
        stats = {"token_usage": {"input_tokens": 900, "output_tokens": 80, "total_tokens": 980}, "search_count": 4}
        # The older mixed shape: outer citations and notes beside an inner object.
        stored_sources = json.dumps(
            {
                "citations": [_cite("target_pe", "https://example.test/outer")],
                "notes": "outer note",
                "metadata_sources": {"citations": [_cite("attitude", "https://example.test/inner")], "notes": "inner note"},
                "metadata_run_stats": stats,
            }
        )
        conn = self._conn(_current(metadata=1, metadata_sources=stored_sources))
        _ = self._apply(conn, _judgment())
        stored = self._stored(self._update(conn))
        self.assertEqual(stored["metadata_run_stats"], stats)
        urls = {c["url"] for c in stored["metadata_sources"]["citations"]}
        self.assertTrue({"https://example.test/outer", "https://example.test/inner", PR} <= urls)
        notes = stored["metadata_sources"]["notes"]
        for note in ("outer note", "inner note", "settled from the release"):
            self.assertIn(note, notes)
        self.assertNotIn("citations", {k for k in stored if k != "metadata_sources"})

    def test_new_citations_carry_the_model_and_stored_ones_do_not_change(self) -> None:
        # One stored citation repeats one of the judge's word for word; neither stored one names a model.
        repeated, other = _cite("target_pe"), _cite("target_pe", "https://example.test/old")
        stored_sources = json.dumps(
            {"metadata_sources": {"citations": [repeated, other], "notes": None}, "metadata_run_stats": None}
        )
        conn = self._conn(_current(metadata=1, target_pe=0, metadata_sources=stored_sources))
        _ = self._apply(conn, _judgment())
        citations = self._stored(self._update(conn))["metadata_sources"]["citations"]
        self.assertEqual([c for c in citations if c["field"] == "target_pe"], [repeated, other])
        new = [c for c in citations if c["field"] != "target_pe"]
        self.assertEqual({c["field"] for c in new}, set(VALUES) - {"target_pe"})
        self.assertEqual({c["model"] for c in new}, {MODEL})
        # The review log holds the same JSON, so it records the model too.
        _, after = self._logged(conn)
        self.assertEqual(json.loads(after["metadata_sources"])["metadata_sources"]["citations"], citations)

    def test_a_citation_another_model_wrote_keeps_that_model(self) -> None:
        earlier = {**_cite("target_pe"), "model": "claude-opus-5-5"}
        stored_sources = json.dumps({"metadata_sources": {"citations": [earlier], "notes": None}})
        conn = self._conn(_current(metadata=1, target_pe=0, metadata_sources=stored_sources))
        _ = self._apply(conn, _judgment())
        citations = self._stored(self._update(conn))["metadata_sources"]["citations"]
        self.assertEqual([c for c in citations if c["field"] == "target_pe"], [earlier])

    def test_a_stored_citation_without_an_excerpt_covers_its_field(self) -> None:
        bare = {k: v for k, v in _cite("target_public").items() if k != "excerpt"}
        stored = [{**bare, "field": "target_public"}, {**bare, "field": "consideration_type"}]
        current = _current(
            metadata=1,
            target_type="public",
            transaction_consideration="cash",
            metadata_sources=json.dumps({"metadata_sources": {"citations": stored, "notes": None}}),
        )
        # The judge quotes the same source for one of the two fields, and leaves the other to the stored citation.
        out = _output(target_public=None)
        conn = self._conn(current)
        judgment = _judgment(out)
        self.assertEqual(C.validate_inputs(U1, judgment, ReviewDir(Path("no-such-folder")), _manifest()), [])
        _ = self._apply(conn, judgment)
        params = self._update(conn)
        self.assertEqual((params["target_type"], params["consideration"]), ("public", "cash"))
        citations = self._stored(params)["metadata_sources"]["citations"]
        self.assertEqual([c for c in citations if c["field"] == "target_public"], [stored[0]])
        quoted = {**_cite("consideration_type"), "model": MODEL, "quote_check": "no saved copy"}
        self.assertEqual([c for c in citations if c["field"] == "consideration_type"], [quoted, stored[1]])

    def test_values_the_builder_drops_get_a_reason(self) -> None:
        stored_sources = json.dumps(
            {"metadata_sources": {"citations": [_cite("announce_date")], "notes": None}, "metadata_run_stats": None}
        )
        current = _current(announce_date=date(2026, 11, 20), metadata_sources=stored_sources)
        out = _output(close_date="2026-11-01", deal_status="complete", target_public=None)
        out["null_reasons"].pop("close_date", None)
        conn = self._conn(current)
        _ = self._apply(conn, _judgment(out))
        params = self._update(conn)
        self.assertIsNone(params["close_date"])
        self.assertIsNone(params["deal_status"])
        reasons = self._stored(params)["metadata_sources"][NULL_REASONS_KEY]
        self.assertIn("before the announce date 2026-11-20", reasons["close_date"]["reason"])
        self.assertIn("only with a close date", reasons["deal_status"]["reason"])
        old = self._conn(_current(filing_date=date(2020, 1, 2)))
        _ = self._apply(old, _judgment(manifest=_manifest(filing_date="2020-01-02")))
        reasons = self._stored(self._update(old))["metadata_sources"][NULL_REASONS_KEY]
        self.assertIn("3 or more years old", reasons["deal_status"]["reason"])

    def test_reasons_carry_a_date_and_reopen_removes_the_reason_of_a_filled_field(self) -> None:
        out = _output(purchase_price__cash=None)
        conn = self._conn(_current())
        _ = self._apply(conn, _judgment(out))
        params = self._update(conn)
        reasons = self._stored(params)["metadata_sources"][NULL_REASONS_KEY]
        self.assertEqual(reasons["purchase_price.cash"]["recorded_on"], date.today().isoformat())
        written = _current(
            metadata=1,
            metadata_sources=params["metadata_sources"],
            metadata_uncited_fields=params["metadata_uncited_fields"],
            **{column: params[key] for key, column in D.PARAM_COLUMNS.items()},
        )
        closed = _flags(U1, metadata=1, details_open=0, null_reasons_recorded=1)
        # Not reopened: the agreement is closed.
        with self.assertRaisesRegex(SkipApply, "no longer selects"):
            _ = self._apply(self._conn(written, flags=closed), _judgment())
        # Reopened: the price became public later; the cash leg is filled and loses its reason.
        reopened = _manifest(reopen=True, empty_fields=["purchase_price.cash", "close_date"])
        reopened["reopen"] = True
        conn = self._conn(written, flags=closed)
        outcome, _ = self._apply(conn, _judgment(manifest=reopened), reopened)
        params = self._update(conn)
        self.assertEqual(params["price_cash"], 1_250_000_000.0)
        self.assertIn("transaction_price_cash", outcome)
        reasons = self._stored(params)["metadata_sources"][NULL_REASONS_KEY]
        self.assertNotIn("purchase_price.cash", reasons)
        self.assertIn("close_date", reasons)

    def test_the_selection_is_checked_after_the_lock(self) -> None:
        conn = self._conn(_current())
        _ = self._apply(conn, _judgment())
        sql = conn.executed_sql
        lock = next(i for i, s in enumerate(sql) if "FOR UPDATE" in s)
        check = next(i for i, s in enumerate(sql) if "AS details_open" in s)
        self.assertLess(lock, check)

    def test_a_rerun_changes_nothing(self) -> None:
        conn = self._conn(_current())
        _ = self._apply(conn, _judgment())
        params = self._update(conn)
        # After the first apply the agreement holds the written values, metadata = 1 and the
        # null reasons, so the web-search selection no longer takes it.
        written = _current(
            metadata=1,
            metadata_sources=params["metadata_sources"],
            metadata_uncited_fields=params["metadata_uncited_fields"],
            **{column: params[key] for key, column in D.PARAM_COLUMNS.items()},
        )
        rerun = self._conn(written, flags=_flags(U1, metadata=1, details_open=0))
        with self.assertRaisesRegex(SkipApply, "no longer selects"):
            _ = self._apply(rerun, _judgment())
        self.assertFalse(any("UPDATE pdx" in s or "agent_review_log" in s for s in rerun.executed_sql))
        # Even if it were selected again, the same judgment writes nothing new.
        again = self._conn(written)
        with self.assertRaisesRegex(SkipApply, "nothing to change"):
            _ = self._apply(again, _judgment())

    def test_a_deleted_agreement_skips(self) -> None:
        conn = _conn({"AS details_open": FakeResult([]), "FROM pdx.agreements WHERE": FakeResult([])})
        with self.assertRaisesRegex(SkipApply, "no longer exists"):
            _ = self._apply(conn, _judgment())

    def test_check_one_reports_without_writing(self) -> None:
        conn = _conn({"AS details_open": FakeResult([_flags(U1)]), "FROM pdx.agreements WHERE": FakeResult([_current()])})
        message = C.check_one(fake_runtime(conn), _db(conn), U1, _judgment(), _manifest())
        self.assertTrue(message.startswith("would set transaction_consideration"))
        self.assertFalse(any("FOR UPDATE" in s or "UPDATE pdx" in s for s in conn.executed_sql))

    def test_the_judgment_is_not_changed_by_apply(self) -> None:
        judgment = _judgment()
        before = copy.deepcopy(judgment)
        _ = self._apply(self._conn(_current()), judgment)
        self.assertEqual(judgment, before)


if __name__ == "__main__":
    _ = unittest.main()
