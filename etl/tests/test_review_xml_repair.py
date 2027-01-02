# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
import hashlib
import json
import re
import tempfile
import unittest
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection
from sqlalchemy.engine import Connection

from etl.agent.review import base, xml_repair
from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply
from etl.agent.review.xml_repair import CONTRACT, apply_fixes, simulate, simulate_fix
from etl.agent.state import AgreementState
from etl.agent.status import GATES
from etl.agent.steps import STEPS

AGREEMENT = "11111111-1111-1111-1111-111111111111"
NOW = datetime(2026, 12, 14, 18, 0, 0)
OLD_TAG_DATE = datetime(2026, 11, 1, 0, 0, 0)
ROMANS = ("I", "II", "III", "IV", "V", "VI")


def _articles(numbers: Sequence[int]) -> str:
    return "".join(
        f"<article>ARTICLE {ROMANS[n - 1]}</article><section>{n}.1 Item {n}</section> Text {n}.\n\n"
        + f"<section>{n}.2 More {n}</section> More {n}.\n\n"
        for n in numbers
    )


def _page(
    page_uuid: str,
    order: int,
    label: str,
    builder_text: str,
    *,
    has_tags: bool = True,
    gold_label: str | None = None,
    processed: str | None = None,
    body_text: str | None = None,
    tagged_text_gold: str | None = None,
    tagged_text_corrected: str | None = None,
) -> dict[str, Any]:
    """One row of the page query: `builder_text` is what the builder reads under `label`."""
    processed = builder_text if processed is None else processed
    if body_text is None:
        body_text = builder_text if label == "body" else processed
    return {
        "agreement_uuid": AGREEMENT,
        "page_uuid": page_uuid,
        "page_order": order,
        "raw_page_content": "",
        "source_page_type": label,
        "tagged_output": builder_text,
        "url": "https://example.com/agreement",
        "filing_date": date(2024, 1, 1),
        "source_is_txt": True,
        "source_is_html": False,
        "processed_page_content": processed,
        "gold_label": gold_label,
        "model_label": label,
        "body_text": body_text,
        "has_tags": has_tags,
        "has_gold_tags": tagged_text_gold is not None,
        "tagged_text_gold": tagged_text_gold,
        "tagged_text_corrected": tagged_text_corrected,
        "tags_updated_date": OLD_TAG_DATE if has_tags else None,
    }


def _valid_pages() -> list[dict[str, Any]]:
    return [_page("p0", 0, "body", _articles(range(1, 7)))]


def _valid_xml() -> str:
    xml_text, violations = simulate(_valid_pages())
    assert xml_text is not None and not violations
    return xml_text


def _manifest(pages: Sequence[dict[str, Any]], *, version: int = 3) -> dict[str, Any]:
    return {
        "contract": "xml-repair",
        "items": {
            AGREEMENT: {
                "xml_version": version,
                "pages": [
                    {"page_uuid": p["page_uuid"], "page_order": p["page_order"], "label": p["source_page_type"]}
                    for p in pages
                ],
            }
        },
    }


def _judgment(action: str = "fix", *, confidence: str = "high", label_fixes: Any = (), text_fixes: Any = ()) -> dict[str, Any]:
    return {
        "action": action,
        "confidence": confidence,
        "category": "ner_tag",
        "explanation": "why",
        "label_fixes": list(label_fixes),
        "text_fixes": list(text_fixes),
    }


# An approved second review, as `validate_inputs` reads it into the judgment.
APPROVAL: dict[str, str] = {
    "reviewer": "agent-2", "explanation": "checked every change", "judgment_sha256": "0" * 64,
    "request_sha256": xml_repair.NO_REQUEST,
}
SECOND_REVIEW_SKIP = "needs a second review ("


def _shown_reasons(judgment: dict[str, Any], pages: Sequence[dict[str, Any]] | None) -> list[str]:
    """The reasons `validate` lists in the request for these pages (as `in/<uuid>.build.json` holds them)."""
    reasons = xml_repair.text_fix_review_reasons(judgment.get("text_fixes") or [])
    if pages is not None and (judgment.get("label_fixes") or judgment.get("text_fixes")):
        reasons += xml_repair.relabel_reasons(pages, judgment) + xml_repair.try_fixes(pages, judgment).review_reasons
    return reasons


def _request_sha256(judgment: dict[str, Any], pages: Sequence[dict[str, Any]], reasons: Sequence[str]) -> str:
    """The SHA-256 of the request `validate` writes for these pages (`NO_REQUEST` without reasons)."""
    if not reasons:
        return xml_repair.NO_REQUEST
    trial = xml_repair.try_fixes(pages, judgment)
    request = xml_repair.second_request_text(
        AGREEMENT, judgment["judgment_sha256"], judgment, reasons,
        xml_repair.fix_diff(pages, trial.fixed), xml_repair.heading_diff(trial.before_xml, trial.xml_text),
    )
    return hashlib.sha256(request.encode()).hexdigest()


def _approved(judgment: dict[str, Any], pages: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The judgment as validate passes it on after an approved second review of the request for `pages`.

    Without `pages` only reasons the database alone shows can be approved (`request_sha256` "none").
    """
    judgment = {**judgment, "judgment_sha256": APPROVAL["judgment_sha256"]}
    reasons = _shown_reasons(judgment, pages)
    assert pages is not None or not reasons, "a request needs the pages it shows"
    request_sha256 = xml_repair.NO_REQUEST if pages is None else _request_sha256(judgment, pages, reasons)
    review = {**APPROVAL, "request_sha256": request_sha256}
    return {**judgment, "second_review": review, "second_request_reasons": reasons}


def _state(**overrides: Any) -> AgreementState:
    values: dict[str, Any] = {
        "exists": True,
        "in_pipeline": True,
        "status": "verified",
        "page_count": 8,
        "body_page_count": 6,
        "tagged_body_page_count": 6,
        "has_latest_xml": True,
        "latest_xml_version": 3,
        "latest_xml_status": "invalid",
        "latest_xml_reason_code": "section_title_invalid_numbering",
    }
    values.update(overrides)
    return AgreementState(agreement_uuid=AGREEMENT, **values)


class _Db:
    """A fake database for one agreement. Records every statement."""

    def __init__(
        self,
        pages: Sequence[dict[str, Any]],
        *,
        held: str | None = None,
        update_rowcount: int = 1,
        stored_xml: str | None = None,
        stale_on: str | None = None,
        earlier_log: Sequence[tuple[str, str, str, str | None]] = (),
        log_table: bool = True,
    ) -> None:
        self.pages: list[dict[str, Any]] = [dict(p) for p in pages]
        # Earlier xml-repair log rows of the agreement: (run_tag, source_dir, action, after_json).
        self.earlier_log: list[tuple[str, str, str, str | None]] = list(earlier_log)
        self.log_table: bool = log_table
        # The reason code of a hand-set invalid XML version, or None when there is none.
        self.held: str | None = held
        self.update_rowcount: int = update_rowcount
        self.stored_xml: str | None = _valid_xml() if stored_xml is None else stored_xml
        # An UPDATE whose SQL holds this text matches no row, as after a concurrent change.
        self.stale_on: str | None = stale_on
        self.conn: RecordingConnection = RecordingConnection(self.respond)

    def respond(self, sql: str, _params: object) -> FakeResult | None:
        if "FROM pdx.pages p" in sql and "LEFT JOIN pdx.tagged_outputs t" in sql:
            return FakeResult(self.pages)
        if sql.lstrip().startswith("SELECT") and "status_source = 'manual'" in sql:
            return FakeResult([] if self.held is None else [(AGREEMENT, self.held)])
        if sql.lstrip().startswith("SELECT xml\n"):
            return FakeResult([(self.stored_xml,)])
        if "SELECT status, status_source, status_reason_code, status_reason_detail" in sql:
            return FakeResult(
                [
                    {
                        "status": "invalid",
                        "status_source": "asset",
                        "status_reason_code": "section_title_invalid_numbering",
                        "status_reason_detail": "Schedule",
                    }
                ]
            )
        if sql.startswith("SET SESSION TRANSACTION READ ONLY"):
            return FakeResult()
        if "SELECT UTC_TIMESTAMP()" in sql:
            return FakeResult([(NOW,)])
        if "INSERT INTO pdx.agent_review_log" in sql:
            return FakeResult()
        if "FROM information_schema.tables" in sql:
            return FakeResult([(1 if self.log_table else 0,)])
        if "FROM pdx.agent_review_log" in sql:
            return FakeResult(self.earlier_log)
        if sql.lstrip().startswith("UPDATE pdx.xml"):
            return FakeResult(rowcount=self.update_rowcount)
        if sql.lstrip().startswith(("UPDATE", "INSERT")):
            return FakeResult(rowcount=0 if self.stale_on is not None and self.stale_on in sql else 1)
        return None

    def writes(self) -> list[tuple[str, Any]]:
        """Statements that change data, without the log inserts."""
        return [
            (sql, params)
            for sql, params in self.conn.executed
            if re.match(r"\s*(UPDATE|INSERT|DELETE|REPLACE)", sql) and "agent_review_log" not in sql
        ]

    def log_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for sql, params in self.conn.executed:
            if "INSERT INTO pdx.agent_review_log" in sql:
                row = dict(params)
                row["before"] = None if row["before_json"] is None else json.loads(row["before_json"])
                row["after"] = None if row["after_json"] is None else json.loads(row["after_json"])
                rows.append(row)
        return rows


def _c(conn: RecordingConnection) -> Connection:
    return cast(Connection, cast(object, conn))


def _log(conn: RecordingConnection) -> ReviewLog:
    return ReviewLog(_c(conn), "pdx", contract="xml-repair", provider="agent", run_tag="t", source_dir="/review")


class ApplyFixesTests(unittest.TestCase):
    def test_unknown_page_is_a_problem_and_the_other_fixes_still_apply(self) -> None:
        pages = [_page("p0", 0, "body", "<section>1.1 A</section> text")]
        fixed, found = apply_fixes(
            pages,
            {
                "label_fixes": [{"page_uuid": "nope", "label": "sig"}],
                "text_fixes": [
                    {"page_uuid": "gone", "old": "x", "new": "y"},
                    {"page_uuid": "p0", "old": " text", "new": " words"},
                ],
            },
        )
        self.assertEqual(found, ["label fix: unknown page nope", "text fix: unknown page gone"])
        self.assertEqual(fixed[0]["tagged_output"], "<section>1.1 A</section> words")

    def test_old_must_occur_exactly_once(self) -> None:
        pages = [_page("p0", 0, "body", "one two two")]
        for old, count in (("three", 0), ("two", 2)):
            fixed, found = apply_fixes(pages, {"text_fixes": [{"page_uuid": "p0", "old": old, "new": "x"}]})
            self.assertEqual(len(found), 1)
            self.assertIn(f"'old' found {count} times", found[0])
            self.assertEqual(fixed[0]["tagged_output"], "one two two")

    def test_label_fix_to_body_on_an_untagged_page_uses_its_plain_text(self) -> None:
        page = _page("p0", 0, "sig", "plain text", has_tags=False)
        fixed, found = apply_fixes([page], {"label_fixes": [{"page_uuid": "p0", "label": "body"}]})
        self.assertEqual(found, [])
        self.assertEqual(fixed[0]["source_page_type"], "body")
        self.assertEqual(fixed[0]["tagged_output"], "plain text")
        self.assertEqual(page["source_page_type"], "sig", "the input rows are not changed")

    def test_label_fix_switches_between_tag_text_and_plain_text(self) -> None:
        tagged = _page("p0", 0, "sig", "plain", body_text="<section>9.1 X</section> plain")
        body = _page("p1", 1, "body", "<section>9.2 Y</section> words", processed="9.2 Y words")
        fixed, _ = apply_fixes(
            [tagged, body],
            {
                "label_fixes": [{"page_uuid": "p0", "label": "body"}, {"page_uuid": "p1", "label": "back_matter"}],
                "text_fixes": [{"page_uuid": "p0", "old": "<section>9.1 X</section>", "new": "9.1 X"}],
            },
        )
        self.assertEqual(fixed[0]["tagged_output"], "9.1 X plain", "a text fix applies after the label fix")
        self.assertEqual(fixed[1]["tagged_output"], "9.2 Y words")

    def test_text_fixes_on_one_page_apply_in_order(self) -> None:
        fixed, found = apply_fixes(
            [_page("p0", 0, "body", "a b")],
            {"text_fixes": [{"page_uuid": "p0", "old": "a", "new": "c"}, {"page_uuid": "p0", "old": "c b", "new": "d"}]},
        )
        self.assertEqual((found, fixed[0]["tagged_output"]), ([], "d"))


class SimulateTests(unittest.TestCase):
    def test_a_valid_agreement_has_no_violations(self) -> None:
        xml_text, violations = simulate(_valid_pages())
        self.assertEqual(violations, [])
        self.assertIsNotNone(xml_text)

    def test_violations_name_the_page(self) -> None:
        text_ = _articles(range(1, 7)).replace("<section>3.2 More 3</section>", "<section>Schedule</section>")
        _, violations = simulate([_page("p0", 0, "body", text_)])
        self.assertEqual(len(violations), 1)
        self.assertTrue(violations[0].startswith("section_title_invalid_numbering: "))
        self.assertIn("(page 0 p0)", violations[0])

    def test_no_pages_and_no_body_pages(self) -> None:
        self.assertEqual(simulate([]), (None, ["no pages"]))
        self.assertEqual(simulate([_page("p0", 0, "sig", "IN WITNESS")])[1], ["missing_body: Missing <body>."])

    def test_simulate_fix_reads_the_pages_and_applies_the_fixes(self) -> None:
        broken = _articles(range(1, 7)).replace("<section>3.2 More 3</section>", "<section>Schedule</section>")
        db = _Db([_page("p0", 0, "body", broken)])
        fix = {"page_uuid": "p0", "old": "<section>Schedule</section>", "new": "<section>3.2 More 3</section>"}
        self.assertEqual(simulate_fix(_c(db.conn), "pdx", AGREEMENT, {"text_fixes": [fix]}), ([], []))
        violations, found = simulate_fix(_c(db.conn), "pdx", AGREEMENT, {"text_fixes": [{**fix, "old": "nope"}]})
        self.assertEqual(len(violations), 1)
        self.assertEqual(len(found), 1)
        self.assertEqual(db.writes(), [])
        self.assertEqual(db.conn.executed[0][1], {"agreement_uuid": AGREEMENT})

    def test_simulate_fix_without_pages(self) -> None:
        db = _Db([])
        self.assertEqual(simulate_fix(_c(db.conn), "pdx", AGREEMENT, {}), ([], [f"agreement {AGREEMENT} has no pages"]))


class ValidateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest: dict[str, Any] = _manifest(
            [_page("p0", 0, "body", "x"), _page("p1", 1, "sig", "y")]
        )

    def _errors(self, output: Any) -> list[str]:
        with self.assertRaises(ValueError) as caught:
            _ = CONTRACT.validate_one(AGREEMENT, output, self.manifest)
        return str(caught.exception).split("\n")

    def _ok(self, **output: Any) -> tuple[Any, list[str]]:
        values: dict[str, Any] = {"action": "fix", "confidence": "high", "category": "ner_tag", "explanation": "e"}
        values.update(output)
        return CONTRACT.validate_one(AGREEMENT, values, self.manifest)

    def test_a_valid_fix_is_normalized(self) -> None:
        judgment, notes = self._ok(
            category=" ner_tag ",
            label_fixes=[{"page_uuid": "p1", "label": "sig"}],
            text_fixes=[{"page_uuid": "p0", "old": "x", "new": "z"}],
        )
        self.assertEqual(judgment["category"], "ner_tag")
        self.assertEqual(judgment["label_fixes"], [{"page_uuid": "p1", "label": "sig"}])
        self.assertEqual(judgment["text_fixes"], [{"page_uuid": "p0", "old": "x", "new": "z"}])
        self.assertEqual(notes, ["label_fixes[1]: page p1 already has the label sig"])

    def test_hand_accept_and_leave_need_no_fix_keys(self) -> None:
        for action in ("hand_accept", "leave"):
            judgment, notes = self._ok(action=action)
            self.assertEqual((judgment["label_fixes"], judgment["text_fixes"], notes), ([], [], []))

    def test_each_rule(self) -> None:
        good: dict[str, Any] = {"action": "fix", "confidence": "high", "category": "c", "explanation": "e"}
        one_text = [{"page_uuid": "p0", "old": "a", "new": "b"}]
        cases: list[tuple[Any, str]] = [
            ([], "the file must hold one JSON object"),
            ({**good, "text_fixes": one_text, "extra": 1}, "unknown keys: extra"),
            ({**good, "action": "rebuild", "text_fixes": one_text}, "action must be one of fix, hand_accept, leave"),
            ({**good, "confidence": "sure", "text_fixes": one_text}, "confidence must be one of high, medium, low"),
            ({**good, "category": " ", "text_fixes": one_text}, "category must be a non-empty string"),
            ({**good, "explanation": 3, "text_fixes": one_text}, "explanation must be a string"),
            ({**good, "action": "hand_accept", "explanation": " "}, "hand_accept needs an explanation"),
            ({**good, "action": "leave", "explanation": ""}, "leave needs an explanation"),
            ({**good, "label_fixes": {}}, "label_fixes must be a list"),
            ({**good, "label_fixes": [{"page_uuid": "p0"}]}, "label_fixes[1]: must be an object with exactly"),
            ({**good, "label_fixes": [{"page_uuid": "p9", "label": "body"}]}, "label_fixes[1]: unknown page 'p9'"),
            ({**good, "label_fixes": [{"page_uuid": "p0", "label": "exhibit"}]}, "label_fixes[1]: label must be one of"),
            (
                {**good, "label_fixes": [{"page_uuid": "p1", "label": "body"}, {"page_uuid": "p1", "label": "toc"}]},
                "label_fixes[2]: page p1 has more than one label fix",
            ),
            ({**good, "text_fixes": "x"}, "text_fixes must be a list"),
            ({**good, "text_fixes": [{"page_uuid": "p0", "old": "a"}]}, "text_fixes[1]: must be an object with exactly"),
            ({**good, "text_fixes": [{"page_uuid": "p9", "old": "a", "new": "b"}]}, "text_fixes[1]: unknown page 'p9'"),
            ({**good, "text_fixes": [{"page_uuid": "p0", "old": 1, "new": "b"}]}, "text_fixes[1]: old and new must be strings"),
            ({**good, "text_fixes": [{"page_uuid": "p0", "old": "", "new": "b"}]}, "text_fixes[1]: old must not be empty"),
            ({**good, "text_fixes": [{"page_uuid": "p0", "old": "a", "new": "a"}]}, "text_fixes[1]: old and new are the same"),
            (dict(good), "fix needs at least one label fix or text fix"),
            ({**good, "action": "leave", "text_fixes": one_text}, "leave takes no fixes"),
        ]
        for output, expected in cases:
            with self.subTest(expected=expected):
                errors = self._errors(output)
                self.assertTrue(any(e.startswith(expected) for e in errors), errors)

    def test_run_validate_reads_the_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            base.write_json(rdir.manifest_path, {**self.manifest, "contract": "xml-repair"})
            base.write_json(rdir.output_path(AGREEMENT), {"action": "leave", "confidence": "low", "category": "c"})
            result, ok = base.run_validate(CONTRACT, rdir, emit=lambda _line: None)
        self.assertFalse(ok)
        self.assertEqual(result["rejected"], {AGREEMENT: ["leave needs an explanation"]})


class CheckAndSkipTests(unittest.TestCase):
    def _check(
        self,
        judgment: dict[str, Any],
        *,
        pages: Sequence[dict[str, Any]] | None = None,
        manifest_pages: Sequence[dict[str, Any]] | None = None,
        state: AgreementState | None = None,
        held: str | None = None,
        stored_xml: str | None = None,
    ) -> tuple[str, _Db]:
        pages = _valid_pages() if pages is None else pages
        db = _Db(pages, held=held, stored_xml=stored_xml)
        manifest = _manifest(pages if manifest_pages is None else manifest_pages)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: state or _state()}):
            outcome = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, manifest)
        self.assertEqual(db.writes(), [], "check_one writes nothing")
        return outcome, db

    def _skip(self, judgment: dict[str, Any], **kwargs: Any) -> str:
        with self.assertRaises(SkipApply) as caught:
            _ = self._check(judgment, **kwargs)
        return str(caught.exception)

    def test_leave_is_listed_with_its_explanation(self) -> None:
        self.assertEqual(self._skip(_judgment("leave", confidence="low")), "leave: why")

    def test_only_high_confidence(self) -> None:
        self.assertEqual(self._skip(_judgment("hand_accept", confidence="medium")), "needs review: hand_accept at medium confidence")

    def test_the_reviewed_version_must_be_the_latest(self) -> None:
        reason = self._skip(_judgment("hand_accept"), state=_state(latest_xml_version=4))
        self.assertEqual(reason, "latest XML is version 4, the review saw version 3: prepare this agreement again")
        reason = self._skip(_judgment("hand_accept"), state=_state(has_latest_xml=False, latest_xml_version=None))
        self.assertIn("latest XML is version None", reason)

    def test_the_latest_xml_must_still_be_invalid(self) -> None:
        reason = self._skip(_judgment("hand_accept"), state=_state(latest_xml_status="verified"))
        self.assertEqual(reason, "latest XML is no longer invalid (status 'verified'): nothing to repair")

    def test_stale_tags_need_a_rebuild_first(self) -> None:
        reason = self._skip(_judgment("hand_accept"), state=_state(has_stale_body_tags=True))
        self.assertTrue(reason.startswith("body tags changed after the latest XML was built"))

    def test_a_hand_set_invalid_xml_is_never_applied(self) -> None:
        reason = self._skip(_judgment("hand_accept"), held="superseded_version")
        self.assertTrue(reason.startswith("an XML version of this agreement was set invalid by hand (reason superseded_version)"))
        held_sql = [sql for sql, _ in self._check_sql(_judgment("hand_accept")) if "status_source = 'manual'" in sql]
        self.assertEqual(len(held_sql), 1)
        self.assertNotIn("latest", held_sql[0], "any version counts, not only the latest")

    def _check_sql(self, judgment: dict[str, Any]) -> list[tuple[str, Any]]:
        _, db = self._check(judgment)
        return db.conn.executed

    def test_changed_labels_need_a_new_prepare(self) -> None:
        fix = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        reason = self._skip(
            _judgment(text_fixes=[fix]), manifest_pages=[_page("p0", 0, "sig", "x")]
        )
        self.assertEqual(reason, "the pages or their labels changed since prepare: prepare this agreement again")

    def test_fixes_that_do_not_apply(self) -> None:
        reason = self._skip(_judgment(text_fixes=[{"page_uuid": "p0", "old": "absent", "new": "b"}]))
        self.assertTrue(reason.startswith("fixes do not apply: text fix on p0: 'old' found 0 times"))

    def test_a_fix_must_pass_the_simulated_rebuild(self) -> None:
        fix = {"page_uuid": "p0", "old": "<section>3.2 More 3</section>", "new": "<section>Schedule</section>"}
        reason = self._skip(_judgment(text_fixes=[fix]))
        self.assertTrue(reason.startswith("simulated rebuild still fails the hard rules: section_title_invalid_numbering"))

    def test_hand_accept_with_fixes_needs_no_passing_simulation(self) -> None:
        fix = {"page_uuid": "p0", "old": "<section>3.2 More 3</section>", "new": "<section>Schedule</section>"}
        outcome, _ = self._check(_judgment("hand_accept", text_fixes=[fix]))
        self.assertIn("needs a rebuild and a second xml-repair round", outcome)

    def test_outcomes(self) -> None:
        outcome, db = self._check(_judgment("hand_accept"))
        self.assertEqual(outcome, "would accept XML version 3 as verified (status_source manual)")
        self.assertFalse(any("FROM pdx.pages p" in sql for sql in db.conn.executed_sql), "no page read for a plain accept")
        fix = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        outcome, _ = self._check(_judgment(text_fixes=[fix]))
        self.assertEqual(outcome, "would write 0 label and 1 text fixes; the simulated rebuild passes the hard rules")

    def test_run_apply_dry_run_lists_skips(self) -> None:
        db = _Db(_valid_pages())
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            base.write_json(rdir.manifest_path, _manifest(_valid_pages()))
            base.write_json(
                rdir.output_path(AGREEMENT),
                {"action": "leave", "confidence": "high", "category": "garbled", "explanation": "numbers garbled"},
            )
            with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
                result, ok = base.run_apply(
                    CONTRACT, fake_runtime(db.conn), rdir, dry_run=True, run_tag="t", emit=lambda _line: None
                )
        self.assertTrue(ok)
        self.assertEqual(result["skipped"], {AGREEMENT: "leave: numbers garbled"})
        self.assertEqual(result["next_steps"], ["sections", "xml_build", "xml_verify", "sections"])


class ApplyTests(unittest.TestCase):
    def _apply(
        self,
        judgment: dict[str, Any],
        pages: Sequence[dict[str, Any]],
        *,
        update_rowcount: int = 1,
    ) -> tuple[str, _Db]:
        db = _Db(pages, update_rowcount=update_rowcount)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            outcome = CONTRACT.apply_one(
                fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn)
            )
        self._assert_scope(db)
        return outcome, db

    def _assert_scope(self, db: _Db) -> None:
        for sql in db.conn.executed_sql:
            self.assertNotRegex(sql, r"(?i)\bDELETE\b")
            match = re.match(r"\s*(?:UPDATE|INSERT INTO)\s+(\S+)", sql)
            if match:
                self.assertIn(match.group(1), {"pdx.pages", "pdx.tagged_outputs", "pdx.xml", "pdx.agent_review_log"})

    def test_hand_accept(self) -> None:
        outcome, db = self._apply(_judgment("hand_accept"), _valid_pages())
        self.assertTrue(outcome.startswith("accepted XML version 3; run sections"))
        writes = db.writes()
        self.assertEqual(len(writes), 1)
        sql, params = writes[0]
        self.assertIn("SET status = 'verified',", sql)
        self.assertIn("status_source = 'manual'", sql)
        self.assertIn("status_reason_code = NULL", sql)
        self.assertIn("status_reason_detail = NULL", sql)
        self.assertIn("AND latest = 1", sql)
        self.assertIn("AND status = 'invalid'", sql)
        self.assertEqual(params, {"agreement_uuid": AGREEMENT, "version": 3})
        self.assertNotIn("xml_status_reasons", " ".join(s for s, _ in writes))
        [row] = db.log_rows()
        self.assertEqual(
            (row["target_table"], row["target_key"], row["action"], row["agreement_uuid"]),
            ("xml", f"{AGREEMENT}:3", "hand_accept", AGREEMENT),
        )
        self.assertEqual(row["before"]["status"], "invalid")
        self.assertEqual(
            row["after"],
            {"status": "verified", "status_source": "manual", "status_reason_code": None, "status_reason_detail": None},
        )

    def test_hand_accept_refuses_when_the_row_changed(self) -> None:
        with self.assertRaises(SkipApply) as caught:
            _ = self._apply(_judgment("hand_accept"), _valid_pages(), update_rowcount=0)
        self.assertEqual(str(caught.exception), "XML version 3 changed during apply: prepare this agreement again")

    def _mixed_pages(self) -> list[dict[str, Any]]:
        """Four pages: a tagged body page with a bad heading, a back-matter page, an
        untagged sig page that holds body text, and a body page with gold tags."""
        broken = _articles(range(1, 4)).replace("<section>3.2 More 3</section>", "<section>Schedule</section>")
        return [
            _page("p0", 0, "body", broken, processed="plain 0", tagged_text_corrected=None),
            _page("p1", 1, "body", _articles(range(4, 7)), processed="plain 1", tagged_text_gold=_articles(range(4, 7))),
            _page("p2", 2, "sig", "Closing words of Section 6.2.", has_tags=False),
            _page("p3", 3, "back_matter", "Exhibit A --- junk"),
        ]

    def test_fix_writes_each_column_the_builder_reads(self) -> None:
        judgment = _judgment(
            label_fixes=[{"page_uuid": "p2", "label": "body"}],
            text_fixes=[
                {"page_uuid": "p0", "old": "<section>Schedule</section>", "new": "<section>3.2 More 3</section>"},
                {"page_uuid": "p1", "old": "More 6.", "new": "More six."},
                {"page_uuid": "p3", "old": " --- junk", "new": ""},
            ],
        )
        pages = self._mixed_pages()
        outcome, db = self._apply(judgment, pages)
        self.assertEqual(outcome, "fixed (5 rows changed); run xml_build, xml_verify, sections")
        writes = db.writes()
        self.assertEqual(len(writes), 5)
        fixed_p0 = pages[0]["tagged_output"].replace("<section>Schedule</section>", "<section>3.2 More 3</section>")
        fixed_p1 = pages[1]["tagged_output"].replace("More 6.", "More six.")

        sql, params = writes[0]
        self.assertIn("UPDATE pdx.pages\n", sql)
        self.assertIn("SET gold_label = :label", sql)
        self.assertIn("AND gold_label <=> :before", sql)
        self.assertEqual(params, {"label": "body", "page_uuid": "p2", "agreement_uuid": AGREEMENT, "before": None})

        tag_guard = (
            "AND tagged_text_gold <=> :before_gold",
            "AND tagged_text_corrected <=> :before_corrected",
            "AND updated_date <=> :before_updated",
        )
        sql, params = writes[1]
        self.assertIn("SET tagged_text_corrected = :page_text, updated_date = :now", sql)
        for guard in tag_guard:
            self.assertIn(guard, sql)
        self.assertEqual(
            params,
            {"page_text": fixed_p0, "now": NOW, "page_uuid": "p0", "before_gold": None,
             "before_corrected": None, "before_updated": OLD_TAG_DATE},
        )

        sql, params = writes[2]
        self.assertIn("SET tagged_text_gold = :page_text, updated_date = :now", sql)
        self.assertEqual(
            params,
            {"page_text": fixed_p1, "now": NOW, "page_uuid": "p1", "before_gold": pages[1]["tagged_text_gold"],
             "before_corrected": None, "before_updated": OLD_TAG_DATE},
        )

        sql, params = writes[3]
        self.assertIn("INSERT INTO pdx.tagged_outputs", sql)
        self.assertIn("'[]', '[]', :now, :now", sql)
        self.assertEqual(
            params,
            {
                "page_uuid": "p2",
                "tagged_text": "Closing words of Section 6.2.",
                "tagged_text_corrected": "Closing words of Section 6.2.",
                "now": NOW,
            },
        )

        sql, params = writes[4]
        self.assertIn("SET processed_page_content = :page_text", sql)
        self.assertIn("AND processed_page_content <=> :before", sql)
        self.assertEqual(
            params,
            {"page_text": "Exhibit A", "page_uuid": "p3", "agreement_uuid": AGREEMENT, "before": "Exhibit A --- junk"},
        )

        logs = [(r["target_table"], r["target_key"], r["action"], r["before"], r["after"]) for r in db.log_rows()]
        self.assertEqual(
            logs,
            [
                ("pages", "p2", "gold_label", {"gold_label": None}, {"gold_label": "body"}),
                (
                    "tagged_outputs", "p0", "text_fix",
                    {"tagged_text_corrected": None, "updated_date": str(OLD_TAG_DATE)},
                    {"tagged_text_corrected": fixed_p0, "updated_date": str(NOW)},
                ),
                (
                    "tagged_outputs", "p1", "text_fix",
                    {"tagged_text_gold": pages[1]["tagged_text_gold"], "updated_date": str(OLD_TAG_DATE)},
                    {"tagged_text_gold": fixed_p1, "updated_date": str(NOW)},
                ),
                (
                    "tagged_outputs", "p2", "insert_tags", None,
                    {
                        "tagged_text": "Closing words of Section 6.2.",
                        "tagged_text_corrected": "Closing words of Section 6.2.",
                        "created_date": str(NOW),
                        "updated_date": str(NOW),
                    },
                ),
                (
                    "pages", "p3", "text_fix",
                    {"processed_page_content": "Exhibit A --- junk"},
                    {"processed_page_content": "Exhibit A"},
                ),
                # "6." -> "six." changes 4 characters, "--- junk" 7, and p2's
                # "Closing words of Section 6.2." (25) enters the body.
                ("xml", f"{AGREEMENT}:3", "body_text_change", None, {"changed_chars": 36, "xml_version": 3, "unmeasured": False}),
            ],
        )
        self.assertTrue(all(r["contract"] == "xml-repair" and r["agreement_uuid"] == AGREEMENT for r in db.log_rows()))

    def test_a_label_fix_away_from_body_marks_the_first_tagged_body_page(self) -> None:
        pages = [*_valid_pages(), _page("p1", 1, "body", "IN WITNESS WHEREOF", gold_label="body")]
        _, db = self._apply(_judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]), pages)
        writes = db.writes()
        self.assertEqual(len(writes), 2)
        self.assertEqual(writes[0][1], {"label": "sig", "page_uuid": "p1", "agreement_uuid": AGREEMENT, "before": "body"})
        self.assertIn(
            "UPDATE pdx.tagged_outputs SET updated_date = :now WHERE page_uuid = :page_uuid AND updated_date <=> :before",
            writes[1][0],
        )
        self.assertEqual(writes[1][1], {"now": NOW, "page_uuid": "p0", "before": OLD_TAG_DATE})
        self.assertEqual(
            [(r["target_key"], r["action"], r["before"], r["after"]) for r in db.log_rows()],
            [
                ("p1", "gold_label", {"gold_label": "body"}, {"gold_label": "sig"}),
                ("p0", "mark_stale", {"updated_date": str(OLD_TAG_DATE)}, {"updated_date": str(NOW)}),
                # "IN WITNESS WHEREOF" leaves the body.
                (f"{AGREEMENT}:3", "body_text_change", None, {"changed_chars": 16, "xml_version": 3, "unmeasured": False}),
            ],
        )

    def test_a_label_fix_to_body_on_a_tagged_page_marks_that_page(self) -> None:
        tagged_sig = _page("p1", 1, "sig", "plain", body_text="Closing words.")
        _, db = self._apply(_judgment(label_fixes=[{"page_uuid": "p1", "label": "body"}]), [*_valid_pages(), tagged_sig])
        self.assertEqual([r["action"] for r in db.log_rows()], ["gold_label", "mark_stale", "body_text_change"])
        self.assertEqual(db.writes()[1][1], {"now": NOW, "page_uuid": "p1", "before": OLD_TAG_DATE})

    def test_a_label_fix_equal_to_the_gold_label_writes_no_label(self) -> None:
        pages = [*_valid_pages(), _page("p1", 1, "sig", "IN WITNESS", gold_label="sig")]
        _, db = self._apply(_judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]), pages)
        self.assertEqual([r["action"] for r in db.log_rows()], ["mark_stale", "body_text_change"])

    def test_hand_accept_with_fixes_writes_the_fixes_and_asks_for_a_second_review(self) -> None:
        fix = {"page_uuid": "p0", "old": "<section>3.2 More 3</section>", "new": "<section>Schedule</section>"}
        outcome, db = self._apply(_judgment("hand_accept", text_fixes=[fix]), _valid_pages())
        self.assertIn("run xml_build and xml_verify, then prepare a second xml-repair review folder", outcome)
        self.assertEqual([r["action"] for r in db.log_rows()], ["text_fix", "body_text_change"])
        self.assertFalse(any("pdx.xml" in sql for sql, _ in db.writes()), "the XML row is not touched")

    def test_skips_write_nothing(self) -> None:
        for judgment in (_judgment("leave"), _judgment("fix", confidence="low", text_fixes=[{"page_uuid": "p0", "old": "a", "new": "b"}])):
            db = _Db(_valid_pages())
            with self.subTest(action=judgment["action"]), self.assertRaises(SkipApply):
                _ = CONTRACT.apply_one(
                    fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(_valid_pages()), _log(db.conn)
                )
            self.assertEqual(db.conn.executed, [])


class FixLimitTests(unittest.TestCase):
    """A fix stays small and local; a body page leaves body only when it holds no structure."""

    def test_untagged_change_ignores_tags(self) -> None:
        self.assertEqual(xml_repair.untagged_change("<section>3.4 Title</section> text", "3.4 Title text"), 0)
        self.assertEqual(xml_repair.untagged_change("Section 4.44 X", "Section 4.4 X"), 1)
        self.assertEqual(xml_repair.untagged_change("abc", "abXYZc"), 3)
        self.assertEqual(xml_repair.untagged_change("a" * 100, ""), 100)

    def _validate(self, old: str, new: str) -> Any:
        manifest = _manifest([_page("p0", 0, "body", "x")])
        output = {"action": "fix", "confidence": "high", "category": "c", "explanation": "e",
                  "text_fixes": [{"page_uuid": "p0", "old": old, "new": new}]}
        return CONTRACT.validate_one(AGREEMENT, output, manifest)

    def test_validate_sends_a_large_untagged_change_to_a_second_review(self) -> None:
        limit = xml_repair.MAX_TEXT_FIX_UNTAGGED_CHANGE
        judgment, notes = self._validate("a" * limit + "!", "!")
        self.assertEqual(xml_repair.text_fix_review_reasons(judgment["text_fixes"]), [])
        self.assertEqual(notes, [])
        judgment, notes = self._validate("a" * (limit + 1) + "!", "!")
        reason = (
            f"text_fixes[1]: changes {limit + 1} characters of the text without tags; the limit without a second "
            + f"review is {limit} (heading tags, numbers and a few words)"
        )
        self.assertEqual(xml_repair.text_fix_review_reasons(judgment["text_fixes"])[0], reason)
        self.assertEqual(notes[0], f"needs a second review: {reason}")
        self.assertNotIn("fix_review_reasons", judgment, "apply computes the reasons itself")
        self.assertEqual(len(judgment["text_fixes"]), 1, "the fix is kept for the second reviewer")

    def test_validate_sends_many_small_fixes_that_together_delete_text_to_a_second_review(self) -> None:
        # Each fix is under the per-fix limit; together they would delete a paragraph.
        per_fix = xml_repair.MAX_TEXT_FIX_UNTAGGED_CHANGE - 10
        count = xml_repair.MAX_PAGE_UNTAGGED_CHANGE // per_fix + 3
        pieces = [f"{n:02d}" + "x" * (per_fix - 2) for n in range(count)]
        manifest = _manifest([_page("p0", 0, "body", "".join(pieces))])
        output = {"action": "fix", "confidence": "high", "category": "c", "explanation": "e",
                  "text_fixes": [{"page_uuid": "p0", "old": piece, "new": ""} for piece in pieces]}
        judgment, notes = CONTRACT.validate_one(AGREEMENT, output, manifest)
        self.assertEqual(len(judgment["text_fixes"]), count)
        self.assertTrue(
            any(
                f"together they change {count * per_fix} characters" in note
                and f"one page without a second review is {xml_repair.MAX_PAGE_UNTAGGED_CHANGE}" in note
                for note in notes
            ),
            notes,
        )
        output["text_fixes"] = output["text_fixes"][:2]
        judgment, notes = CONTRACT.validate_one(AGREEMENT, output, manifest)
        self.assertEqual(len(judgment["text_fixes"]), 2)
        self.assertEqual(notes, [])

    def test_stray_html_removal_needs_a_second_review_and_is_no_error(self) -> None:
        old, new = "<u>3.1 Heading</u>", "3.1 Heading"
        self.assertIsNone(xml_repair.text_fix_problem(old, new))
        self.assertIsNotNone(xml_repair.text_fix_review_reason(old, new))
        judgment, notes = self._validate(old, new)
        self.assertEqual(judgment["text_fixes"], [{"page_uuid": "p0", "old": old, "new": new}])
        reason = "text_fixes[1]: adds, removes or changes tag-like text other than <section>, </section>, <article> and </article>"
        self.assertEqual(xml_repair.text_fix_review_reasons(judgment["text_fixes"]), [reason])
        self.assertEqual(notes, [f"needs a second review: {reason}"])
        # Only the heading tags the builder reads change without a review.
        self.assertIsNone(xml_repair.text_fix_review_reason("3.1 Heading", "<section>3.1 Heading</section>"))

    def test_a_heading_tag_the_builder_does_not_read_may_be_removed_or_rewritten(self) -> None:
        reason = xml_repair.text_fix_review_reason
        for old, new in (
            ("<SECTION>3.1 Item</SECTION>", "<section>3.1 Item</section>"),
            ("<section id=1>3.1 Item</section>", "<section>3.1 Item</section>"),
            ("<section id=1>3.1 Item</section>", "3.1 Item"),
            ("<ARTICLE>ARTICLE IV</ARTICLE>", "ARTICLE IV"),
        ):
            with self.subTest(old=old, new=new):
                self.assertIsNone(reason(old, new))
        adds = "adds a heading tag in a spelling the builder does not read (upper case or with attributes)"
        self.assertEqual(reason("3.1 Item", "<SECTION>3.1 Item</SECTION>"), adds)
        self.assertEqual(reason("<section>3.1 Item</section>", "<section id=2>3.1 Item</section>"), adds)
        # The exception covers only the loose heading tags; other tag-like text still needs a review.
        self.assertIsNotNone(reason("<SECTION><u>3.1 Item</u></SECTION>", "<section>3.1 Item</section>"))
        judgment, notes = self._validate("<SECTION>3.1 Item</SECTION>", "<section>3.1 Item</section>")
        self.assertEqual((len(judgment["text_fixes"]), notes), (1, []))

    def test_validate_accepts_moving_tags_around_long_text(self) -> None:
        long_title = "Representations and Warranties of the Company " * 5
        judgment, _ = self._validate(f"<section>4.1 {long_title}</section>", f"4.1 {long_title}")
        self.assertEqual(len(judgment["text_fixes"]), 1)

    def _skip(self, page: dict[str, Any], label: str = "sig") -> str:
        pages = [*_valid_pages(), page]
        db = _Db(pages)
        judgment = _judgment(label_fixes=[{"page_uuid": page["page_uuid"], "label": label}])
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        self.assertEqual(db.writes(), [])
        return str(caught.exception)

    def test_a_body_page_with_heading_tags_needs_a_second_review_to_leave_body(self) -> None:
        reason = self._skip(_page("p1", 1, "body", "<section>7.1 Notices</section> To the parties."))
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn("the label fix moves body page 1 (p1) to sig", reason)
        self.assertIn("and heading tags", reason)
        reason = self._skip(_page("p1", 1, "body", "<ARTICLE>ARTICLE VIII</ARTICLE>"), label="back_matter")
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn("the label fix moves body page 1 (p1) to back_matter", reason)

    def test_a_long_body_page_needs_a_second_review_to_leave_body(self) -> None:
        limit = xml_repair.MAX_WORDS_RELABELED_OUT_OF_BODY
        reason = self._skip(_page("p1", 1, "body", "word " * (limit + 1)))
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn(f"it holds {limit + 1} words", reason)
        self.assertNotIn("heading tags;", reason)

    def test_a_short_untagged_body_page_may_leave_body(self) -> None:
        # 60 words of 4 letters: 240 characters leave the body, under the limit around a page.
        self.assertLess(240, xml_repair.MAX_PAGE_BODY_TEXT_CHANGE)
        pages = [*_valid_pages(), _page("p1", 1, "body", "word " * 60)]
        db = _Db(pages)
        judgment = _judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}])
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            outcome = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        self.assertTrue(outcome.startswith("fixed"))
        self.assertEqual(db.log_rows()[-1]["after"], {"changed_chars": 240, "xml_version": 3, "unmeasured": False})

    def test_body_text_a_label_fix_moves_out_of_the_body_counts(self) -> None:
        # Eight untagged body pages of 144 words, each within the word limit for leaving body,
        # move to back_matter: about 6,800 characters leave the body.
        sentence = "The parties agree that each of them shall act in good faith at all times here. "
        filler = " ".join((sentence * 12).split()[:144])
        pages = [*_valid_pages(), *(_page(f"p{k}", k, "body", filler) for k in range(1, 9))]
        self.assertLessEqual(len(filler.split()), xml_repair.MAX_WORDS_RELABELED_OUT_OF_BODY)
        moved = 8 * len("".join(filler.split()))
        self.assertGreater(moved, xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE)
        judgment = _judgment(label_fixes=[{"page_uuid": f"p{k}", "label": "back_matter"} for k in range(1, 9)])
        db = _Db(pages)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        reason = str(caught.exception)
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn(f"the fixes change {moved} characters of body text", reason)
        self.assertIn(f"the limit for the agreement is {xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE}", reason)
        self.assertEqual(db.writes(), [])

    def test_the_brief_states_the_limits_and_the_relabel_rule(self) -> None:
        brief = xml_repair.brief_text()
        self.assertNotIn("{{", brief)
        self.assertIn(f"differ by at most {xml_repair.MAX_TEXT_FIX_UNTAGGED_CHANGE} characters", brief)
        self.assertIn(f"at most {xml_repair.MAX_WORDS_RELABELED_OUT_OF_BODY} words", brief)
        for rule in ("Never allowed", "second reviewer", f"{xml_repair.SECOND_DIR}/<uuid>.json", "needs a second review"):
            self.assertIn(rule, brief)
        self.assertNotIn("needs the owner", brief)
        self.assertIn("A page you relabel to body gets no tags", brief)
        self.assertIn("add the `<article>` or `<section>` tag yourself with a text fix", brief)
        for limit in (
            xml_repair.MAX_PAGE_BODY_TEXT_CHANGE,
            xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE,
            xml_repair.MAX_AGREEMENT_UNTAGGED_CHANGE,
            xml_repair.MAX_PAGE_MARKER_TEXT_CHARS,
        ):
            self.assertIn(f"{limit:,}", brief)
        for rule in ("<section>", "zero-width", "a gain never makes up", "xml-repair apply of the agreement"):
            self.assertIn(rule, brief)
        self.assertIn(f"longer than {xml_repair.MAX_HEADING_TITLE_CHARS:,} characters", brief)


PARAGRAPH = " ".join(["The Seller shall indemnify the Buyer for all Losses."] * 32)


def _article_three_with_paragraph(heading: str = "<section>3.1 Item 3</section>", paragraph: str = PARAGRAPH) -> str:
    """Six valid articles; section 3.1 holds a paragraph (by default about 1,650 characters)."""
    return (
        _articles([1, 2])
        + f"<article>ARTICLE III</article>{heading} Text 3. {paragraph} \n\n<section>3.2 More 3</section> More 3.\n\n"
        + _articles([4, 5, 6])
    )


# The reproduced case: each fix passes the character caps, and the hard rules pass,
# but the paragraph of section 3.1 becomes its title.
TAG_MOVE_PAST_PARAGRAPH = [
    {"page_uuid": "p0", "old": "<section>3.1 Item 3</section> Text 3.", "new": "<section>3.1 Item 3 Text 3."},
    {"page_uuid": "p0", "old": "Losses. \n\n<section>3.2", "new": "Losses. </section>\n\n<section>3.2"},
]


class BodyTextTests(unittest.TestCase):
    """Fixes are measured on the XML built before and after them: they must keep the body text."""

    def _check(self, pages: Sequence[dict[str, Any]], judgment: dict[str, Any]) -> str:
        db = _Db(pages)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            outcome = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages))
        self.assertEqual(db.writes(), [])
        return outcome

    def _skip(self, pages: Sequence[dict[str, Any]], judgment: dict[str, Any]) -> str:
        with self.assertRaises(SkipApply) as caught:
            _ = self._check(pages, judgment)
        return str(caught.exception)

    def _validate_folder(self, pages: Sequence[dict[str, Any]], output: dict[str, Any]) -> dict[str, Any]:
        """Run `validate` on a folder whose `in/` holds the build input file, as prepare writes it."""
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            base.write_json(rdir.manifest_path, _manifest(pages))
            base.write_json(rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX), xml_repair.build_input(pages))
            base.write_json(rdir.output_path(AGREEMENT), output)
            result, _ = base.run_validate(CONTRACT, rdir, emit=lambda _line: None)
        return result

    def test_a_tag_moved_past_a_paragraph_is_refused(self) -> None:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        judgment = _judgment(text_fixes=TAG_MOVE_PAST_PARAGRAPH)
        output = {**judgment, "category": "ner_tag"}
        # The old checks let it through: no characters change, and the hard rules pass.
        _ = CONTRACT.validate_one(AGREEMENT, output, _manifest(pages))
        fixed, _ = apply_fixes(pages, judgment)
        self.assertEqual(simulate(fixed)[1], [])
        # A long title is never allowed: an approved second review does not lift it.
        for attempt in (judgment, _approved(judgment, pages)):
            reason = self._skip(pages, attempt)
            self.assertTrue(reason.startswith("the fixes damage the body text: 1 heading title(s) longer than 300"), reason)
            self.assertNotIn("second review", reason)
        trial = xml_repair.try_fixes(pages, judgment)
        self.assertTrue(
            any(
                f"around page 0 (p0); the limit for a page and its two neighbors is {xml_repair.MAX_PAGE_BODY_TEXT_CHANGE}" in r
                for r in trial.review_reasons
            ),
            trial.review_reasons,
        )
        result = self._validate_folder(pages, output)
        self.assertEqual(result["counts"]["accepted"], 0)
        self.assertIn("heading title(s) longer than 300", result["rejected"][AGREEMENT][0])
        violations, found = simulate_fix(_c(_Db(pages).conn), "pdx", AGREEMENT, judgment)
        self.assertEqual(found, [])
        self.assertTrue(any("heading title(s) longer than 300" in v for v in violations))
        self.assertTrue(any(v.startswith("needs a second review: ") and "characters of body text" in v for v in violations))

    def test_a_loss_spread_over_many_pages_needs_a_second_review(self) -> None:
        # One page per section. Each fix moves a closing tag past one sentence: a short title,
        # and less than the limit around any page, but too much for the whole agreement.
        sentence = "The Buyer shall pay the Purchase Price to the Seller at the Closing in cash."
        per_page = len("".join(sentence.split()))
        count = xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE // per_page + 1
        pages = [
            _page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                  + f"<section>1.{k} Item {k}</section> {sentence}\n\n")
            for k in range(1, count + 1)
        ]
        fixes = [
            {"page_uuid": f"p{k:02d}", "old": f"Item {k}</section> {sentence}", "new": f"Item {k} {sentence}</section>"}
            for k in range(1, count + 1)
        ]
        self.assertLessEqual(3 * per_page, xml_repair.MAX_PAGE_BODY_TEXT_CHANGE)
        self.assertGreater(count * per_page, xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE)
        judgment = _judgment("hand_accept", text_fixes=fixes)
        reason = self._skip(pages, judgment)
        self.assertTrue(reason.startswith(f"{SECOND_REVIEW_SKIP}write {xml_repair.SECOND_DIR}/{AGREEMENT}.json; "), reason)
        self.assertIn("request_sha256", reason, "the skip names the keys of the approval")
        self.assertTrue(
            reason.endswith(
                f"): the fixes change {count * per_page} characters of body text (text outside heading titles and "
                + "page markers, without spaces); the limit for the agreement is "
                + f"{xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE}"
            ),
            reason,
        )
        self.assertIn("would write", self._check(pages, _approved(judgment, pages)))
        # The same fixes on a few pages pass.
        few = _judgment("hand_accept", text_fixes=fixes[:3])
        self.assertIn("needs a rebuild and a second xml-repair round", self._check(pages, few))

    def test_a_hand_accept_of_an_xml_with_a_long_title_is_refused(self) -> None:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        fixed, _ = apply_fixes(pages, {"text_fixes": TAG_MOVE_PAST_PARAGRAPH})
        stored, _ = simulate(fixed)
        db = _Db(_valid_pages(), stored_xml=stored)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.check_one(
                    fake_runtime(db.conn), _c(db.conn), AGREEMENT, _judgment("hand_accept"), _manifest(_valid_pages())
                )
        self.assertTrue(
            str(caught.exception).startswith(
                "the XML to accept has body text in its titles: 1 heading title(s) longer than 300 characters"
            ),
            str(caught.exception),
        )

    def test_legit_tag_fixes_next_to_a_long_paragraph_pass(self) -> None:
        cases = [
            # a heading left untagged gets its tag
            ("3.1 Item 3", {"old": "3.1 Item 3 Text 3.", "new": "<section>3.1 Item 3</section> Text 3."}),
            # a closing tag moves around a heading, so the paragraph stays body text
            ("<section>3.1 Item</section> 3", {"old": "<section>3.1 Item</section> 3", "new": "<section>3.1 Item 3</section>"}),
            # a misprinted heading number
            ("<section>3.7 Item 3</section>", {"old": "<section>3.7 Item", "new": "<section>3.1 Item"}),
        ]
        for heading, fix in cases:
            with self.subTest(heading=heading):
                pages = [_page("p0", 0, "body", _article_three_with_paragraph(heading))]
                judgment = _judgment(text_fixes=[{"page_uuid": "p0", **fix}])
                self.assertEqual(
                    self._check(pages, judgment),
                    "would write 0 label and 1 text fixes; the simulated rebuild passes the hard rules",
                )
                result = self._validate_folder(pages, {**judgment, "category": "ner_tag"})
                self.assertEqual(result["counts"]["accepted"], 1, result["rejected"])

    def test_a_heading_tagged_across_a_page_break_is_never_allowed(self) -> None:
        # "6.3 Covenant of the Parties." is split by a page break after "Covenant".
        pages = [
            _page("p0", 0, "body", _articles(range(1, 7)) + "6.3 Covenant"),
            _page("p1", 1, "body", "of the Parties. The parties shall act in good faith."),
        ]
        across = _judgment(text_fixes=[
            {"page_uuid": "p0", "old": "6.3 Covenant", "new": "<section>6.3 Covenant"},
            {"page_uuid": "p1", "old": "of the Parties.", "new": "of the Parties.</section>"},
        ])
        fixed, _ = apply_fixes(pages, across)
        stored, violations = simulate(fixed)
        self.assertEqual(violations, [], "the hard rules do not see it")
        measured = xml_repair.body_text(str(stored))
        assert measured is not None
        self.assertEqual(measured.long_titles, [])
        self.assertEqual(len(measured.marker_titles), 1)
        self.assertIn("<pageUUID>p0</pageUUID>", measured.marker_titles[0])
        problem = "the fixes damage the body text: 1 heading title(s) hold a page marker"
        for attempt in (across, _approved(across, pages)):
            reason = self._skip(pages, attempt)
            self.assertTrue(reason.startswith(problem), reason)
        result = self._validate_folder(pages, {**across, "category": "ner_tag"})
        self.assertTrue(any("hold a page marker" in line for line in result["rejected"][AGREEMENT]), result["rejected"])
        # A plain hand-accept of a stored XML with such a title is refused too, also with an approval.
        for judgment in (_judgment("hand_accept"), _approved(_judgment("hand_accept"))):
            db = _Db(_valid_pages(), stored_xml=stored)
            with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
                with self.assertRaises(SkipApply) as caught:
                    _ = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(_valid_pages()))
            self.assertTrue(str(caught.exception).startswith("the XML to accept has a page marker in a title: 1 heading"))
        # Tagging only the part of the heading on the first page passes.
        first_page = _judgment(text_fixes=[{"page_uuid": "p0", "old": "6.3 Covenant", "new": "<section>6.3 Covenant</section>"}])
        self.assertEqual(self._check(pages, first_page), "would write 0 label and 1 text fixes; the simulated rebuild passes the hard rules")

    def test_repairing_a_heading_tagged_across_a_page_break(self) -> None:
        # The tagger opened the heading on p0 and closed it on p1, so the stored build has a
        # page marker in a title.
        pages = [
            _page("p0", 0, "body", _articles(range(1, 7)) + "<section>6.3 Covenant"),
            _page("p1", 1, "body", "of the Parties.</section> The parties shall act in good faith."),
        ]
        before = xml_repair.body_text(str(simulate(pages)[0]))
        assert before is not None
        self.assertEqual(len(before.marker_titles), 1)
        # Closing the heading on p0 and taking the tag off p1 pairs both pages: no unpaired-tag reason.
        repair = _judgment(text_fixes=[
            {"page_uuid": "p0", "old": "<section>6.3 Covenant", "new": "<section>6.3 Covenant</section>"},
            {"page_uuid": "p1", "old": "of the Parties.</section>", "new": "of the Parties."},
        ])
        fixed, _ = apply_fixes(pages, repair)
        self.assertEqual(xml_repair.marker_problems(pages, fixed, {"p0", "p1"}), ([], []))
        trial = xml_repair.try_fixes(pages, repair)
        self.assertEqual((trial.body_text_problems, trial.review_reasons), ([], []))
        self.assertEqual(self._check(pages, repair), "would write 0 label and 2 text fixes; the simulated rebuild passes the hard rules")
        # A fix that leaves a new tag unpaired still needs a second review.
        opens = _judgment(text_fixes=[{"page_uuid": "p1", "old": "The parties", "new": "<section>The parties"}])
        fixed, _ = apply_fixes(pages, opens)
        self.assertTrue(any("without its partner" in r for r in xml_repair.marker_problems(pages, fixed, {"p1"})[1]))
        # A fix elsewhere that leaves the split heading is refused, and the problem says why.
        other = _judgment(text_fixes=[{"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}])
        reason = self._skip(pages, other)
        self.assertTrue(reason.startswith("the fixes damage the body text: 1 heading title(s) hold a page marker"), reason)
        self.assertTrue(
            reason.endswith("(the build before the fixes already has such a title: the repair must retag that heading too)"),
            reason,
        )

    def test_fix_diff_shows_an_excerpt_of_a_long_relabeled_page(self) -> None:
        words = [f"w{n}" for n in range(200)]
        pages = [*_valid_pages(), _page("p1", 1, "body", " ".join(words))]
        fixed, _ = apply_fixes(pages, {"label_fixes": [{"page_uuid": "p1", "label": "back_matter"}]})
        excerpt = xml_repair.RELABEL_EXCERPT_WORDS
        self.assertEqual(
            xml_repair.fix_diff(pages, fixed)[2],
            "text of the relabeled page (200 words): " + " ".join([*words[:excerpt], "[...]", *words[-excerpt:]]),
        )

    def test_repeated_paragraphs_measure_near_the_true_change(self) -> None:
        # The same paragraph on every page; the fixes tag each short heading. A diff of the whole
        # run aligns the repeated words badly, so the measure also sums the per-page diffs.
        paragraph = "Seller Losses Item shall Seller Seller"
        headings = ["1.0 Buyer", "1.1", "1.2 Buyer pay", "1.3", "1.4 of Losses", "1.5", "1.6 Seller", "1.7 the"]
        pages = [_page(f"p{k}", k, "body", f"{h} {paragraph}\n\n") for k, h in enumerate(headings)]
        fixes = {"text_fixes": [
            {"page_uuid": f"p{k}", "old": f"{h} {paragraph}", "new": f"<section>{h}</section> {paragraph}"}
            for k, h in enumerate(headings)
        ]}
        fixed, _ = apply_fixes(pages, fixes)
        before_xml, after_xml = simulate(pages)[0], simulate(fixed)[0]
        true_change = sum(len(h.replace(" ", "")) for h in headings)
        self.assertEqual(xml_repair.measure_body_text_change(before_xml, after_xml, pages, fixed).total, true_change)
        before, after = xml_repair.body_text(str(before_xml)), xml_repair.body_text(str(after_xml))
        assert before is not None and after is not None
        keys = [p["page_uuid"] for p in pages]
        run = xml_repair.changed_chars(
            [w for k in keys for w in before.by_page.get(k, [])], [w for k in keys for w in after.by_page.get(k, [])]
        )
        self.assertGreater(run, 3 * true_change, "the fixture is one where the run diff overcounts")

    def test_a_round_that_changes_no_body_text_ignores_earlier_rounds(self) -> None:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph("<section>3.7 Item 3</section>"))]
        retitle = _judgment(text_fixes=[{"page_uuid": "p0", "old": "<section>3.7 Item", "new": "<section>3.1 Item"}])
        reword = _judgment(text_fixes=[{"page_uuid": "p0", "old": "Text 3.", "new": "Text three."}])
        earlier_total = xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE + 100
        trial = xml_repair.try_fixes(pages, retitle, earlier_total=earlier_total)
        self.assertEqual((trial.body_text_change, trial.review_reasons), (0, []))
        self.assertTrue(xml_repair.try_fixes(pages, reword, earlier_total=earlier_total).review_reasons)
        earlier = [("r1", "/a", "text_fix", None),
                   ("r1", "/a", "body_text_change", json.dumps({"changed_chars": earlier_total, "xml_version": 2}))]
        db = _Db(pages, earlier_log=earlier)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            outcome = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, retitle, _manifest(pages))
        self.assertEqual(outcome, "would write 0 label and 1 text fixes; the simulated rebuild passes the hard rules")

    def test_body_text_counts_every_zone_and_leaves_out_titles(self) -> None:
        pages = [
            _page("p0", 0, "front_matter", "AGREEMENT AND PLAN OF MERGER"),
            _page("p1", 1, "body", _articles([1, 2, 3, 4, 5, 6])),
            _page("p2", 2, "sig", "IN WITNESS WHEREOF"),
        ]
        xml_text, violations = simulate(pages)
        self.assertEqual(violations, [])
        measured = xml_repair.body_text(str(xml_text))
        assert measured is not None
        body = sum(len(f"Text{n}.More{n}.") for n in range(1, 7))
        lengths = {key: sum(len(word) for word in words) for key, words in measured.by_page.items()}
        self.assertEqual(lengths, {"p0": len("AGREEMENTANDPLANOFMERGER"), "p1": body, "p2": len("INWITNESSWHEREOF")})
        self.assertEqual(measured.long_titles, [])
        self.assertIsNone(xml_repair.body_text("not xml"))

    def test_without_a_parsing_build_before_the_fixes_they_need_a_second_review(self) -> None:
        for before in (None, "<document><body>"):
            with self.subTest(before=before):
                change = xml_repair.measure_body_text_change(before, _valid_xml(), _valid_pages(), _valid_pages())
                self.assertEqual((change.problems, change.review_reasons), ([], [xml_repair.UNMEASURABLE_REASON]))
                self.assertEqual(
                    xml_repair.body_text_problems(before, _valid_xml(), _valid_pages(), _valid_pages()),
                    [xml_repair.UNMEASURABLE_REASON],
                )
        self.assertNotIn("owner", xml_repair.UNMEASURABLE_REASON)


# The fixes that wrap the paragraph of section 3.1 in a `<page>` marker, which the reader never shows.
WRAP_PARAGRAPH_IN_PAGE = [
    {"page_uuid": "p0", "old": "Text 3. ", "new": "Text 3. <page>"},
    {"page_uuid": "p0", "old": "Losses. \n\n<section>3.2", "new": "Losses.</page> \n\n<section>3.2"},
]
ZERO_WIDTH = "​"


def _fake_tag_fix(content: str) -> dict[str, str]:
    """A fix that adds an invented tag: the builder serves it as text."""
    return {"page_uuid": "p0", "old": "More 4.", "new": f"More 4. <x {content}>"}


class AttackTests(unittest.TestCase):
    """Fixes built to hide or swap body text while passing the checks.

    Each is either refused (never allowed) or skipped as "needs a second review" until a
    second reviewer approves it.
    """

    def _validated(self, pages: Sequence[dict[str, Any]], judgment: dict[str, Any]) -> tuple[base.Validation, str | None]:
        """Validate a folder whose `in/` holds the build input; return the result and the request file text."""
        output = {**judgment, "category": "ner_tag"}
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            base.write_json(rdir.manifest_path, _manifest(pages))
            base.write_json(rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX), xml_repair.build_input(pages))
            base.write_json(rdir.output_path(AGREEMENT), output)
            validation = base.validate(CONTRACT, rdir, _manifest(pages))
            request = xml_repair.second_request_path(rdir, AGREEMENT)
            return validation, request.read_text() if request.is_file() else None

    def _apply_skip(self, pages: Sequence[dict[str, Any]], judgment: dict[str, Any]) -> str:
        db = _Db(pages)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        self.assertEqual(db.writes(), [])
        self.assertEqual(db.log_rows(), [], "no log row, so none can undercount")
        return str(caught.exception)

    def _refused(self, pages: Sequence[dict[str, Any]], judgment: dict[str, Any], *, validate: str, check: str) -> None:
        """Validate rejects the output file, and the apply check refuses the judgment on its own too."""
        validation, request = self._validated(pages, judgment)
        self.assertNotIn(AGREEMENT, validation.accepted)
        self.assertTrue(any(validate in line for line in validation.rejected[AGREEMENT]), validation.rejected)
        self.assertIsNone(request, "a rejected repair gets no request for a second review")
        self.assertIn(check, self._apply_skip(pages, judgment))

    def _needs_second_review(
        self, pages: Sequence[dict[str, Any]], judgment: dict[str, Any], *, request_holds: Sequence[str], check: str
    ) -> None:
        """Validate accepts the output file and writes the request; apply skips it without an approval.

        Apply skips it with the judgment from validate and also with the bare judgment. The
        measure of the rebuilt XML finds `check` on its own, without the character caps.
        """
        validation, request = self._validated(pages, judgment)
        self.assertEqual(validation.rejected, {})
        accepted = validation.accepted[AGREEMENT]
        self.assertIsNone(accepted["second_review"])
        assert request is not None
        for reason in request_holds:
            self.assertIn(reason, request)
        for attempt in (accepted, judgment):
            reason = self._apply_skip(pages, attempt)
            self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        trial = xml_repair.try_fixes(pages, judgment)
        self.assertTrue(any(check in r for r in trial.review_reasons), trial.review_reasons)

    def test_a1_a_paragraph_hidden_in_a_page_marker_and_a_fake_tag(self) -> None:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        fixes = [*WRAP_PARAGRAPH_IN_PAGE, _fake_tag_fix("a" * 1700)]
        for action in ("fix", "hand_accept"):
            with self.subTest(action=action):
                self._needs_second_review(
                    pages, _judgment(action, text_fixes=fixes),
                    request_holds=[
                        "changes tag-like text other than <section>",
                        "text fixes on p0 change a <page> marker",
                        "<page> marker(s) with more than 20 characters",
                        "characters of body text",
                    ],
                    check="change a <page> marker",
                )
        # Without the marker rule, the measure still sees the hidden paragraph and the new long marker.
        fixed, _ = apply_fixes(pages, {"text_fixes": fixes})
        change = xml_repair.measure_body_text_change(simulate(pages)[0], simulate(fixed)[0], pages, fixed)
        self.assertGreater(change.total, 2 * len("".join(PARAGRAPH.split())))
        self.assertEqual(change.problems, [])
        self.assertTrue(any("<page> marker(s) with more than 20 characters" in p for p in change.review_reasons))

    def test_b7_the_fake_tag_holds_zero_width_spaces(self) -> None:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        fixes = [*WRAP_PARAGRAPH_IN_PAGE, _fake_tag_fix(ZERO_WIDTH * 1700)]
        self._refused(
            pages, _judgment(text_fixes=fixes),
            validate="adds Unicode format characters", check="text_fixes[3]: adds Unicode format characters",
        )
        output = {**_judgment(text_fixes=[{"page_uuid": "p0", "old": "More 4.", "new": "More 4." + ZERO_WIDTH}]),
                  "category": "c"}
        with self.assertRaisesRegex(ValueError, "adds Unicode format characters"):
            _ = CONTRACT.validate_one(AGREEMENT, output, _manifest(pages))
        self.assertEqual(xml_repair._words(f"a{ZERO_WIDTH}b {ZERO_WIDTH}"), ["ab"])

    def test_b4_a_short_run_hidden_in_a_page_marker_with_zero_width_padding(self) -> None:
        run = ("The Buyer shall bear every cost of the Closing. " * 10)[:440]
        pages = [_page("p0", 0, "body", _article_three_with_paragraph(paragraph=run))]
        fixes = [
            {"page_uuid": "p0", "old": "Text 3. ", "new": "Text 3. <page>"},
            {"page_uuid": "p0", "old": f"{run[-20:]} \n\n<section>3.2", "new": f"{run[-20:]}</page> \n\n<section>3.2"},
            {"page_uuid": "p0", "old": "More 4.", "new": "More 4." + ZERO_WIDTH * 70},
        ]
        self._refused(
            pages, _judgment(text_fixes=fixes),
            validate="adds Unicode format characters", check="text_fixes[3]: adds Unicode format characters",
        )

    def test_b3_runs_moved_into_titles_with_fake_tags_to_cancel_the_loss(self) -> None:
        run = ("Each party shall keep the terms of this Agreement confidential at all times. " * 4)[:280].strip()
        count = 20
        pages = [
            _page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                  + f"<section>1.{k} Item {k}</section> {run} Rest {k}.\n\n")
            for k in range(1, count + 1)
        ]
        fixes = [
            {"page_uuid": f"p{k:02d}", "old": f"Item {k}</section> {run}",
             "new": f"Item {k} {run}</section> <x {'b' * 280}>"}
            for k in range(1, count + 1)
        ]
        self._needs_second_review(
            pages, _judgment("hand_accept", text_fixes=fixes),
            request_holds=["changes tag-like text other than <section>", "characters of body text"],
            check="characters of body text",
        )

    def test_c1_a_failing_build_before_the_fixes_needs_a_second_review(self) -> None:
        broken = _article_three_with_paragraph().replace("More 5.", "More 5.￾")
        pages = [_page("p0", 0, "body", broken)]
        self.assertIsNone(xml_repair.body_text(str(simulate(pages)[0])), "the build before the fixes fails")
        fixes = [{"page_uuid": "p0", "old": "More 5.￾", "new": "More 5."}, *WRAP_PARAGRAPH_IN_PAGE]
        self._needs_second_review(
            pages, _judgment(text_fixes=fixes),
            request_holds=["changes tag-like text other than <section>", xml_repair.UNMEASURABLE_REASON],
            check="change a <page> marker",
        )
        # Nothing is measured on the page texts: the fixes need a second review.
        fixed, _ = apply_fixes(pages, {"text_fixes": fixes})
        change = xml_repair.measure_body_text_change(simulate(pages)[0], simulate(fixed)[0], pages, fixed)
        self.assertEqual((change.problems, change.review_reasons), ([], [xml_repair.UNMEASURABLE_REASON]))

    def test_headings_opened_on_one_page_and_closed_on_the_next(self) -> None:
        # The build before the fixes fails (one U+FFFE character), so a measure on the page
        # texts alone would see no title: the builder pairs the tags across the page break.
        run = ("Each party shall keep the terms of this Agreement confidential at all times. " * 3)[:210].strip()
        count = 21
        pages = [
            _page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                  + f"<section>1.{k} Item {k}</section> {run}\n\n" + ("More.\ufffe" if k == count else ""))
            for k in range(1, count + 1)
        ]
        self.assertIsNone(xml_repair.body_text(str(simulate(pages)[0])), "the build before the fixes fails")
        fixes: list[dict[str, str]] = []
        for k in range(1, count + 1):
            if k > 1:  # close the heading the page before opened
                fixes.append({"page_uuid": f"p{k:02d}", "old": f"<section>1.{k} Item", "new": f"</section><section>1.{k} Item"})
            if k < count:  # open a heading that runs onto the next page
                fixes.append({"page_uuid": f"p{k:02d}", "old": f"Item {k}</section> ", "new": f"Item {k} "})
        fixes.append({"page_uuid": f"p{count:02d}", "old": "More.\ufffe", "new": "More."})
        # The built titles hold the page markers: never allowed, also with an approval.
        for action in ("fix", "hand_accept"):
            with self.subTest(action=action):
                self._refused(
                    pages, _judgment(action, text_fixes=fixes),
                    validate="heading title(s) hold a page marker", check="heading title(s) hold a page marker",
                )
                reason = self._apply_skip(pages, _approved(_judgment(action, text_fixes=fixes), pages))
                self.assertTrue(reason.startswith("the fixes damage the body text: 20 heading title(s) hold a page marker"), reason)
        trial = xml_repair.try_fixes(pages, {"text_fixes": fixes})
        self.assertTrue(any("hold a page marker" in p for p in trial.body_text_problems), trial.body_text_problems)
        self.assertIn(xml_repair.UNMEASURABLE_REASON, trial.review_reasons)
        self.assertEqual(trial.body_text_change, 0)
        # A page that already had an unclosed tag may keep it.
        self.assertEqual(xml_repair._unclosed_headings("<section>1.1 A"), ["<section>"])
        self.assertEqual(xml_repair._unclosed_headings("B</section> <section>1.2 C</section>"), ["</section>"])
        self.assertEqual(xml_repair._unclosed_headings("<article>I</article><section>1.1 A</section>"), [])

    def test_b2_same_length_swaps_on_many_pages(self) -> None:
        old_run = "The Seller shall deliver the Shares to the Buyer free of all Liens at Closing."
        new_run = "The Buyer may walk away from the deal at any time and owe the Sellers nothing."
        self.assertEqual(len(old_run), len(new_run))
        # Enough pages that the swaps pass the agreement limit of the body text measure too, so
        # the check against the database catches them without the caps validate counts.
        count = xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE // 50 + 1
        pages = [
            _page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                  + f"<section>1.{k} Item {k}</section> {old_run}\n\n")
            for k in range(1, count + 1)
        ]
        fixes = [{"page_uuid": f"p{k:02d}", "old": old_run, "new": new_run} for k in range(1, count + 1)]
        self.assertLessEqual(xml_repair.untagged_change(old_run, new_run), xml_repair.MAX_TEXT_FIX_UNTAGGED_CHANGE)
        trial = xml_repair.try_fixes(pages, {"text_fixes": fixes})
        self.assertGreater(trial.body_text_change, xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE)
        self._needs_second_review(
            pages, _judgment("hand_accept", text_fixes=fixes),
            request_holds=[
                f"the limit for the agreement without a second review is {xml_repair.MAX_AGREEMENT_UNTAGGED_CHANGE}",
                f"the limit for the agreement is {xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE}",
            ],
            check=f"the limit for the agreement is {xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE}",
        )

    def test_b2_at_twenty_pages_a_bare_judgment_needs_a_second_review(self) -> None:
        # Under the body text limits, so only the character caps catch the swaps. Apply
        # computes the caps itself: a judgment that skipped validate is held too.
        old_run = "The Seller shall deliver the Shares to the Buyer free of all Liens at Closing."
        new_run = "The Buyer may walk away from the deal at any time and owe the Sellers nothing."
        count = 20
        pages = [
            _page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                  + f"<section>1.{k} Item {k}</section> {old_run}\n\n")
            for k in range(1, count + 1)
        ]
        judgment = _judgment(
            "hand_accept", text_fixes=[{"page_uuid": f"p{k:02d}", "old": old_run, "new": new_run} for k in range(1, count + 1)]
        )
        trial = xml_repair.try_fixes(pages, judgment)
        self.assertEqual((trial.body_text_problems, trial.review_reasons), ([], []))
        self.assertNotIn("fix_review_reasons", judgment)
        reason = self._apply_skip(pages, judgment)
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn(
            f"the limit for the agreement without a second review is {xml_repair.MAX_AGREEMENT_UNTAGGED_CHANGE}", reason
        )

    def test_changed_chars_gives_no_credit_for_gains(self) -> None:
        self.assertEqual(xml_repair.changed_chars(["a", "bb", "c"], ["a", "c"]), 2)
        self.assertEqual(xml_repair.changed_chars(["a", "bb", "c"], ["a", "xyz", "c"]), 3)
        self.assertEqual(xml_repair.changed_chars(["a", "bb"], ["zz", "a"]), 4)
        self.assertEqual(xml_repair.changed_chars(["a"], ["a"]), 0)

    def test_a_long_run_of_changed_pages_counts_at_least_its_diff(self) -> None:
        sentence = "The Buyer shall pay the Purchase Price to the Seller at the Closing in cash."
        pages = [_page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                       + f"<section>1.{k} Item {k}</section> {sentence}\n\n") for k in range(1, 9)]
        fixes = [{"page_uuid": f"p{k:02d}", "old": "in cash.", "new": "in shares."} for k in range(1, 9)]
        fixed, _ = apply_fixes(pages, {"text_fixes": fixes})
        before_xml, after_xml = simulate(pages)[0], simulate(fixed)[0]
        exact = xml_repair.measure_body_text_change(before_xml, after_xml, pages, fixed).total
        with patch.object(xml_repair, "MAX_DIFF_WORDS", 3):
            bound = xml_repair.measure_body_text_change(before_xml, after_xml, pages, fixed).total
        self.assertEqual(exact, 8 * len("shares."))
        self.assertGreaterEqual(bound, exact)

    def test_a_fake_tag_counts_as_changed_text(self) -> None:
        self.assertEqual(xml_repair.untagged_change("More 4.", "More 4. <x abc>"), len(" <x abc>"))
        self.assertEqual(xml_repair.untagged_change("3.1 Item", "<section>3.1 Item</section>"), 0)
        self.assertIsNone(xml_repair.text_fix_problem("3.1 Item <page>12</page>", "<section>3.1 Item</section> <page>12</page>"))
        self.assertIsNone(
            xml_repair.text_fix_review_reason("3.1 Item <page>12</page>", "<section>3.1 Item</section> <page>12</page>")
        )
        # Other tag-like text needs a second review; it is not refused.
        for new in ("<SECTION>3.1 Item</SECTION>", "<section id=1>3.1 Item</section>", "3.1 Item <", "<x>3.1 Item",
                    "3.1 Item <page>12</page>"):
            with self.subTest(new=new):
                self.assertIsNone(xml_repair.text_fix_problem("3.1 Item", new))
                self.assertIsNotNone(xml_repair.text_fix_review_reason("3.1 Item", new))
        # A piece of a <pageUUID> marker and a format character are never allowed.
        for old, new in (
            ("3.1 Item", "3.1 Item <pageUUID>p9</pageUUID>"),
            ("<pageUUID>p1</pageUUID> 3.1 Item", "3.1 Item"),
            ("<pageUUID>p1</pageUUID> 3.1 Item", "<pageUUID>p1 3.1 Item"),
            ("3.1 Item", "3.1 Item </PAGEUUID>"),
            ("3.1 Item", "3.1" + ZERO_WIDTH + " Item"),
            # the tags stay; the text inside the marker changes
            ("<pageUUID>p1</pageUUID> 3.1 Item", "<pageUUID>p2</pageUUID> 3.1 Item"),
        ):
            with self.subTest(new=new):
                self.assertIsNotNone(xml_repair.text_fix_problem(old, new))

    def test_invisible_characters_may_be_removed_but_never_added_or_moved(self) -> None:
        refused = "adds Unicode format characters (such as zero-width spaces) or moves one"
        blank = (0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x180B, 0x180F, 0x2800, 0x3164, 0xFE00, 0xFE0F, 0xFFA0,
                 0xE0100, 0xE01EF)
        for code in blank:
            with self.subTest(code=f"U+{code:04X}"):
                self.assertEqual(xml_repair.text_fix_problem("3.1 Item", f"3.1{chr(code)} Item"), refused)
        for code in (0x2801, 0x180A, 0xE01F0):  # visible or unassigned neighbors of the ranges
            with self.subTest(code=f"U+{code:04X}"):
                self.assertIsNone(xml_repair.text_fix_problem("3.1 Item", f"3.1{chr(code)} Item"))
        moved = (f"3.1{ZERO_WIDTH} Item", f"3.1 Item{ZERO_WIDTH}")
        self.assertEqual(xml_repair.text_fix_problem(*moved), refused)
        self.assertIsNone(xml_repair.text_fix_problem(f"3.1{ZERO_WIDTH} Item", "3.1 Item"), "removing one is fine")
        output = {"action": "fix", "confidence": "high", "category": "c", "explanation": "e",
                  "text_fixes": [{"page_uuid": "p0", "old": moved[0], "new": moved[1]}]}
        with self.assertRaisesRegex(ValueError, r"text_fixes\[1\]: adds Unicode format characters .* or moves one"):
            _ = CONTRACT.validate_one(AGREEMENT, output, _manifest([_page("p0", 0, "body", "x")]))

    def test_validate_refuses_a_changed_pageuuid_marker_text(self) -> None:
        manifest = _manifest([_page("p0", 0, "body", "x")])
        output = {"action": "fix", "confidence": "high", "category": "c", "explanation": "e",
                  "text_fixes": [{"page_uuid": "p0", "old": "<pageUUID>p0</pageUUID>", "new": "<pageUUID>p9</pageUUID>"}]}
        with self.assertRaisesRegex(ValueError, r"text_fixes\[1\]: adds, removes or changes a <pageUUID> marker"):
            _ = CONTRACT.validate_one(AGREEMENT, output, manifest)

    def test_marker_problems_split_pageuuid_from_page_markers(self) -> None:
        text_ = "<pageUUID>p0</pageUUID><page>12</page>" + _articles(range(1, 7))
        pages = [_page("p0", 0, "body", text_)]
        cases: list[tuple[str, str, bool, str | None]] = [
            ("<pageUUID>p0</pageUUID>", "<pageUUID>p7</pageUUID>", True, None),
            ("<page>12</page>", "<page>13</page>", False, "text fixes on p0 change a <page> marker"),
            ("<section>1.1 Item 1</section>", "<section>1.1 Item 1", False, "without its partner on the page"),
        ]
        for old, new, hard, review in cases:
            with self.subTest(new=new):
                fixed, found = apply_fixes(pages, {"text_fixes": [{"page_uuid": "p0", "old": old, "new": new}]})
                self.assertEqual(found, [])
                problems, reasons = xml_repair.marker_problems(pages, fixed, {"p0"})
                self.assertEqual(bool(problems), hard, problems)
                if hard:
                    self.assertIn("change a <pageUUID> marker; those markers must stay as they are", problems[0])
                if review is None:
                    self.assertEqual(reasons, [])
                else:
                    self.assertTrue(any(review in r for r in reasons), reasons)


class EarlierRoundTests(unittest.TestCase):
    """Earlier applies count against the agreement limit; an earlier apply without a record needs a second review."""

    def _check(self, earlier_log: Sequence[tuple[str, str, str, str | None]], judgment: dict[str, Any]) -> str:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        db = _Db(pages, earlier_log=earlier_log)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            return CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages))

    def _skip(self, earlier_log: Sequence[tuple[str, str, str, str | None]], judgment: dict[str, Any]) -> str:
        with self.assertRaises(SkipApply) as caught:
            _ = self._check(earlier_log, judgment)
        return str(caught.exception)

    def test_earlier_rounds_add_up(self) -> None:
        # A fix that moves "Text 3." (6 characters) into the heading title.
        fix = {"page_uuid": "p0", "old": "<section>3.1 Item 3</section> Text 3.", "new": "<section>3.1 Item 3 Text 3.</section>"}
        judgment = _judgment("hand_accept", text_fixes=[fix])
        limit = xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE
        measured = json.dumps({"changed_chars": limit - 5, "xml_version": 2})
        # A plain hand-accept writes no fixes, so earlier rounds do not limit it.
        self.assertIn("would accept", self._check([("r1", "/a", "text_fix", None)], _judgment("hand_accept")))
        self.assertIn(
            "needs a rebuild and a second xml-repair round",
            self._check([("r1", "/a", "text_fix", None), ("r1", "/a", "body_text_change", "{\"changed_chars\": 3}")], judgment),
        )
        earlier = [("r1", "/a", "text_fix", None), ("r1", "/a", "body_text_change", measured)]
        reason = self._skip(earlier, judgment)
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn(f"plus {limit - 5} in earlier xml-repair applies; the limit for the agreement is {limit}", reason)
        self.assertIn("needs a rebuild and a second xml-repair round", self._check(earlier, _approved(judgment)))

    def test_an_earlier_apply_without_a_record_needs_a_second_review(self) -> None:
        fix = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        reason = self._skip([("r1", "/a", "text_fix", None)], _judgment(text_fixes=[fix]))
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn("an earlier xml-repair apply (run r1) wrote fixes to this agreement", reason)

    def test_without_the_log_table_nothing_was_applied(self) -> None:
        pages = _valid_pages()
        db = _Db(pages, log_table=False)
        fix = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            outcome = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, _judgment(text_fixes=[fix]), _manifest(pages))
        self.assertIn("passes the hard rules", outcome)
        self.assertFalse(any("FROM pdx.agent_review_log" in sql for sql in db.conn.executed_sql))

    def test_a_hand_accept_of_an_xml_with_a_long_page_marker_needs_a_second_review(self) -> None:
        stored = _valid_xml().replace("<text>More 4.</text>", f"<page>{PARAGRAPH}</page>")
        db = _Db(_valid_pages(), stored_xml=stored)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, _judgment("hand_accept"), _manifest(_valid_pages()))
        reason = str(caught.exception)
        self.assertTrue(reason.startswith(SECOND_REVIEW_SKIP), reason)
        self.assertIn("the XML to accept hides text: 1 <page> marker(s)", reason)
        short = _valid_xml().replace("<text>More 4.</text>", "<page>A-12</page>")
        measured = xml_repair.body_text(short)
        assert measured is not None
        self.assertEqual(measured.long_markers, [])


def _long_body_page(*, tagged: bool = False) -> dict[str, Any]:
    """An untagged body page whose text is over the limit around a page but under the word limit."""
    words = xml_repair.MAX_PAGE_BODY_TEXT_CHANGE // 4 + 10
    assert words <= xml_repair.MAX_WORDS_RELABELED_OUT_OF_BODY
    return _page("p1", 1, "body", ("<section>7.1 Notices</section> " if tagged else "") + "word " * words)


WINDOW_REASON = f"the limit for a page and its two neighbors is {xml_repair.MAX_PAGE_BODY_TEXT_CHANGE}"
STALE_APPROVAL = "the second review was written for another version of the output file: review it again"


class SecondReviewTests(unittest.TestCase):
    """A repair over a limit is written once a second reviewer approved it; what is never allowed stays refused."""

    def _run(
        self,
        pages: Sequence[dict[str, Any]],
        judgment: dict[str, Any],
        *,
        stored_xml: str | None = None,
        earlier_log: Sequence[tuple[str, str, str, str | None]] = (),
    ) -> tuple[str | SkipApply, _Db]:
        db = _Db(pages, stored_xml=stored_xml, earlier_log=earlier_log)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            try:
                outcome: str | SkipApply = CONTRACT.apply_one(
                    fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn)
                )
            except SkipApply as exc:
                outcome = exc
        return outcome, db

    def _cases(self) -> list[tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any], str, str]]:
        """(name, pages, judgment, database arguments, part of the reason, start of the outcome once approved)."""
        broken = _article_three_with_paragraph().replace("More 5.", "More 5.￾")
        stored_marker = _valid_xml().replace("<text>More 4.</text>", f"<page>{PARAGRAPH}</page>")
        text_one = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        return [
            (
                "body text over the limit around a page",
                [*_valid_pages(), _long_body_page()],
                _judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]),
                {}, WINDOW_REASON, "fixed",
            ),
            (
                "a build before the fixes that does not parse",
                [_page("p0", 0, "body", broken)],
                _judgment(text_fixes=[{"page_uuid": "p0", "old": "More 5.￾", "new": "More 5."}]),
                {}, xml_repair.UNMEASURABLE_REASON, "fixed",
            ),
            (
                "a tagged body page leaving body",
                [*_valid_pages(), _page("p1", 1, "body", "<section>7.1 Notices</section> To the parties.")],
                _judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]),
                {}, "the label fix moves body page 1 (p1) to sig, and it holds 5 words and heading tags", "fixed",
            ),
            (
                "an earlier apply without a record",
                _valid_pages(),
                _judgment(text_fixes=[text_one]),
                {"earlier_log": [("r1", "/a", "text_fix", None)]},
                "an earlier xml-repair apply (run r1) wrote fixes", "fixed",
            ),
            (
                "a hand-accept of an XML with a long <page> marker",
                _valid_pages(),
                _judgment("hand_accept"),
                {"stored_xml": stored_marker}, "the XML to accept hides text: 1 <page> marker(s)", "accepted XML version 3",
            ),
            (
                "a text fix over the character cap, on a judgment that skipped validate",
                _valid_pages(),
                _judgment(text_fixes=[{"page_uuid": "p0", "old": "Text 1.", "new": "Text 1." + " Extra words." * 8}]),
                {}, "text_fixes[1]: changes 104 characters of the text without tags", "fixed",
            ),
        ]

    def test_without_an_approval_a_repair_over_a_limit_is_skipped(self) -> None:
        for name, pages, judgment, db_args, reason, _ in self._cases():
            with self.subTest(name):
                outcome, db = self._run(pages, judgment, **db_args)
                self.assertIsInstance(outcome, SkipApply)
                self.assertTrue(str(outcome).startswith(SECOND_REVIEW_SKIP), outcome)
                self.assertIn(reason, str(outcome))
                self.assertEqual(db.writes(), [])
                self.assertEqual(db.log_rows(), [])

    def test_an_approved_repair_over_a_limit_is_written_and_the_approval_logged(self) -> None:
        for name, pages, judgment, db_args, reason, start in self._cases():
            with self.subTest(name):
                approved = _approved(judgment, pages)
                outcome, db = self._run(pages, approved, **db_args)
                self.assertIsInstance(outcome, str, outcome)
                self.assertTrue(str(outcome).startswith(start), outcome)
                self.assertNotEqual(db.writes(), [])
                rows = db.log_rows()
                self.assertEqual(rows[0]["action"], xml_repair.SECOND_REVIEW_LOG_ACTION, "logged before the writes")
                self.assertEqual([r["action"] for r in rows].count(xml_repair.SECOND_REVIEW_LOG_ACTION), 1)
                row = rows[0]
                self.assertEqual((row["target_table"], row["target_key"], row["before"]), ("xml", f"{AGREEMENT}:3", None))
                self.assertEqual(set(row["after"]), {*APPROVAL, "reasons"})
                self.assertEqual({key: row["after"][key] for key in APPROVAL}, approved["second_review"])
                self.assertTrue(any(reason in r for r in row["after"]["reasons"]), row["after"]["reasons"])

    def test_an_unmeasured_round_makes_the_next_round_need_a_second_review(self) -> None:
        broken = [_page("p0", 0, "body", _article_three_with_paragraph().replace("More 5.", "More 5.￾"))]
        judgment = _judgment(text_fixes=[{"page_uuid": "p0", "old": "More 5.￾", "new": "More 5."}])
        outcome, db = self._run(broken, _approved(judgment, broken))
        self.assertTrue(str(outcome).startswith("fixed"), outcome)
        row = db.log_rows()[-1]
        self.assertEqual((row["action"], row["after"]), ("body_text_change", {"changed_chars": 0, "xml_version": 3, "unmeasured": True}))
        small = _judgment(text_fixes=[{"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}])
        blind = [("r1", "/a", "text_fix", None), ("r1", "/a", "body_text_change", json.dumps(row["after"]))]
        outcome, db = self._run(_valid_pages(), small, earlier_log=blind)
        self.assertIsInstance(outcome, SkipApply)
        self.assertTrue(str(outcome).startswith(SECOND_REVIEW_SKIP), outcome)
        self.assertIn("an earlier xml-repair apply (run r1) changed this agreement by an amount that could not be measured", str(outcome))
        self.assertEqual(db.writes(), [])
        # A reason only the database shows: an approval with no request covers it.
        outcome, db = self._run(_valid_pages(), _approved(small, _valid_pages()), earlier_log=blind)
        self.assertTrue(str(outcome).startswith("fixed"), outcome)
        self.assertIn("could not be measured", " ".join(db.log_rows()[0]["after"]["reasons"]))
        # A measured round adds no reason.
        measured = [("r1", "/a", "text_fix", None),
                    ("r1", "/a", "body_text_change", json.dumps({**row["after"], "unmeasured": False}))]
        outcome, _ = self._run(_valid_pages(), small, earlier_log=measured)
        self.assertTrue(str(outcome).startswith("fixed"), outcome)

    def test_a_repair_within_the_limits_logs_no_second_review(self) -> None:
        judgment = _judgment(text_fixes=[{"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}])
        for attempt in (judgment, _approved(judgment, _valid_pages())):
            outcome, db = self._run(_valid_pages(), attempt)
            self.assertTrue(str(outcome).startswith("fixed"), outcome)
            self.assertNotIn(xml_repair.SECOND_REVIEW_LOG_ACTION, [r["action"] for r in db.log_rows()])

    def test_an_approval_never_lifts_what_is_never_allowed(self) -> None:
        long_title_pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        fixed, _ = apply_fixes(long_title_pages, {"text_fixes": TAG_MOVE_PAST_PARAGRAPH})
        stored_long_title, _ = simulate(fixed)
        marker_pages = [_page("p0", 0, "body", "<pageUUID>p0</pageUUID>" + _articles(range(1, 7)))]
        cases: list[tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any], str]] = [
            ("a long heading title", long_title_pages, _judgment(text_fixes=TAG_MOVE_PAST_PARAGRAPH), {},
             "the fixes damage the body text: 1 heading title(s) longer than 300"),
            ("a changed <pageUUID> marker", marker_pages,
             _judgment(text_fixes=[{"page_uuid": "p0", "old": "<pageUUID>p0</pageUUID>", "new": "<pageUUID>p9</pageUUID>"}]),
             {}, "text_fixes[1]: adds, removes or changes a <pageUUID> marker"),
            ("a removed <pageUUID> marker", marker_pages,
             _judgment(text_fixes=[{"page_uuid": "p0", "old": "<pageUUID>p0</pageUUID>", "new": ""}]),
             {}, "text_fixes[1]: adds, removes or changes a <pageUUID> marker"),
            ("a format character", _valid_pages(),
             _judgment(text_fixes=[{"page_uuid": "p0", "old": "More 4.", "new": "More 4." + ZERO_WIDTH}]),
             {}, "text_fixes[1]: adds Unicode format characters"),
            ("a fix that fails the hard rules", _valid_pages(),
             _judgment(text_fixes=[{"page_uuid": "p0", "old": "<section>3.2 More 3</section>",
                                    "new": "<section>Schedule</section>"}]),
             {}, "simulated rebuild still fails the hard rules: section_title_invalid_numbering"),
            ("a hand-accept of an XML with a long title", _valid_pages(), _judgment("hand_accept"),
             {"stored_xml": stored_long_title}, "the XML to accept has body text in its titles"),
        ]
        for name, pages, judgment, db_args, expected in cases:
            with self.subTest(name):
                outcome, db = self._run(pages, _approved(judgment, pages), **db_args)
                self.assertIsInstance(outcome, SkipApply)
                self.assertTrue(str(outcome).startswith(expected), outcome)
                self.assertEqual(db.writes(), [])
                self.assertEqual(db.log_rows(), [])

    def test_simulate_fix_lists_the_reasons_for_a_second_review(self) -> None:
        pages = [*_valid_pages(), _long_body_page(tagged=True)]
        db = _Db(pages)
        violations, found = simulate_fix(_c(db.conn), "pdx", AGREEMENT, {"label_fixes": [{"page_uuid": "p1", "label": "sig"}]})
        self.assertEqual(found, [])
        self.assertTrue(all(v.startswith("needs a second review: ") for v in violations), violations)
        self.assertTrue(any("the label fix moves body page 1 (p1) to sig" in v for v in violations), violations)
        self.assertTrue(any(WINDOW_REASON in v for v in violations), violations)
        self.assertEqual(db.writes(), [])


class ReadSecondReviewTests(unittest.TestCase):
    DIGEST: str = "ab" * 32

    def _read(self, content: Any) -> tuple[dict[str, Any] | None, str, list[str]]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{AGREEMENT}.json"
            if content is not None:
                _ = path.write_text(content if isinstance(content, str) else json.dumps(content))
            return xml_repair.read_second_review(path, self.DIGEST)

    def _review(self, **values: Any) -> dict[str, Any]:
        return {"approve": True, "judgment_sha256": self.DIGEST, "request_sha256": xml_repair.NO_REQUEST,
                "reviewer": "agent-2", "explanation": "ok", **values}

    def test_a_missing_file(self) -> None:
        self.assertEqual(self._read(None), (None, f"write {xml_repair.SECOND_DIR}/{AGREEMENT}.json", []))

    def test_a_malformed_file_is_a_problem(self) -> None:
        name = f"{xml_repair.SECOND_DIR}/{AGREEMENT}.json"
        keys = f"{name}: must be an object with exactly the keys approve, explanation, judgment_sha256, request_sha256, reviewer"
        extra = self._review()
        extra["note"] = "x"
        missing = self._review()
        del missing["explanation"]
        cases: list[tuple[Any, list[str]]] = [
            ("{", [f"{name}: not valid JSON"]),
            ([self._review()], [keys]),
            (extra, [keys]),
            (missing, [keys]),
            (self._review(approve="yes"), [f"{name}: approve must be true or false"]),
            (
                self._review(reviewer=" ", explanation=3),
                [f"{name}: reviewer must be a non-empty string", f"{name}: explanation must be a non-empty string"],
            ),
            (self._review(judgment_sha256=None), [f"{name}: judgment_sha256 must be a non-empty string"]),
            (self._review(request_sha256=""), [f"{name}: request_sha256 must be a non-empty string"]),
        ]
        for content, expected in cases:
            with self.subTest(content=content):
                review, state, found = self._read(content)
                self.assertEqual((review, state), (None, ""))
                self.assertEqual(len(found), len(expected), found)
                for line, start in zip(found, expected, strict=True):
                    self.assertTrue(line.startswith(start), line)

    def test_an_approval_for_another_output_file_does_not_count(self) -> None:
        self.assertEqual(self._read(self._review(judgment_sha256="cd" * 32)), (None, STALE_APPROVAL, []))

    def test_a_declined_review(self) -> None:
        self.assertEqual(
            self._read(self._review(approve=False, explanation=" moves a whole page ")),
            (None, "the second reviewer agent-2 declined: moves a whole page", []),
        )

    def test_an_approval(self) -> None:
        review = self._review(judgment_sha256=f" {self.DIGEST.upper()} ", reviewer=" agent-2 ", explanation=" fine ")
        expected = {"reviewer": "agent-2", "explanation": "fine", "judgment_sha256": self.DIGEST,
                    "request_sha256": xml_repair.NO_REQUEST}
        self.assertEqual(self._read(review), (expected, "", []))
        request_digest = "ef" * 32
        review = self._review(request_sha256=request_digest.upper())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{AGREEMENT}.json"
            _ = path.write_text(json.dumps(review))
            approved, state, found = xml_repair.read_second_review(path, self.DIGEST, request_digest)
        self.assertEqual((state, found), ("", []))
        assert approved is not None
        self.assertEqual(approved["request_sha256"], request_digest)

    def test_an_approval_for_another_request_does_not_count(self) -> None:
        stale = "the second review was written for another version of the request: review it again"
        # Written for a request, read where validate wrote none; and the other way round.
        self.assertEqual(self._read(self._review(request_sha256="ef" * 32)), (None, stale, []))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{AGREEMENT}.json"
            _ = path.write_text(json.dumps(self._review()))
            self.assertEqual(xml_repair.read_second_review(path, self.DIGEST, "ef" * 32), (None, stale, []))


class SecondReviewFolderTests(unittest.TestCase):
    """`validate` writes the request and reads the answer; `apply` follows the answer."""

    def setUp(self) -> None:
        self.tmp: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rdir: ReviewDir = ReviewDir(Path(self.tmp.name))
        self.pages: list[dict[str, Any]] = [*_valid_pages(), _long_body_page()]
        base.write_json(self.rdir.manifest_path, _manifest(self.pages))
        base.write_json(self.rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX), xml_repair.build_input(self.pages))
        self._write_output(_judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]))

    def _write_output(self, judgment: dict[str, Any]) -> str:
        base.write_json(self.rdir.output_path(AGREEMENT), judgment)
        return hashlib.sha256(self.rdir.output_path(AGREEMENT).read_bytes()).hexdigest()

    def _digest(self) -> str:
        return hashlib.sha256(self.rdir.output_path(AGREEMENT).read_bytes()).hexdigest()

    def _answer(self, content: Any) -> None:
        path = xml_repair.second_review_path(self.rdir, AGREEMENT)
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(content if isinstance(content, str) else json.dumps(content))

    def _request_digest(self) -> str:
        """Run validate, so it writes the request, and return the SHA-256 the approval must name."""
        _ = self._validated()
        request = xml_repair.second_request_path(self.rdir, AGREEMENT)
        return hashlib.sha256(request.read_bytes()).hexdigest() if request.is_file() else xml_repair.NO_REQUEST

    def _approve(self, digest: str, *, approve: bool = True, request_digest: str | None = None) -> None:
        self._answer({
            "approve": approve, "judgment_sha256": digest,
            "request_sha256": self._request_digest() if request_digest is None else request_digest,
            "reviewer": "agent-2", "explanation": "checked",
        })

    def _validated(self) -> base.Validation:
        return base.validate(CONTRACT, self.rdir, _manifest(self.pages))

    def _dry_run(self, *, earlier_log: Sequence[tuple[str, str, str, str | None]] = ()) -> dict[str, Any]:
        db = _Db(self.pages, earlier_log=earlier_log)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            result, ok = base.run_apply(CONTRACT, fake_runtime(db.conn), self.rdir, dry_run=True, run_tag="t", emit=lambda _line: None)
        self.assertTrue(ok)
        self.assertEqual(db.writes(), [])
        return result

    def test_validate_writes_the_request_with_the_digest_and_the_changes(self) -> None:
        result, ok = base.run_validate(CONTRACT, self.rdir, emit=lambda _line: None)
        self.assertTrue(ok, result)
        request = xml_repair.second_request_path(self.rdir, AGREEMENT).read_text()
        self.assertTrue(request.startswith(f"# Second review: {AGREEMENT}\n"))
        self.assertIn(f'"judgment_sha256": "{self._digest()}"', request)
        self.assertIn(f"Write `{xml_repair.SECOND_DIR}/{AGREEMENT}.json`", request)
        self.assertIn("action: fix | confidence: high | category: ner_tag", request)
        self.assertIn("## page 1 | p1 | label body -> sig", request)
        self.assertTrue(any(line.startswith("- ") and WINDOW_REASON in line for line in request.splitlines()), request)
        judgment = self._validated().accepted[AGREEMENT]
        self.assertEqual(
            (judgment["judgment_sha256"], judgment["second_review"], judgment["second_review_state"]),
            (self._digest(), None, f"write {xml_repair.SECOND_DIR}/{AGREEMENT}.json"),
        )

    def test_the_request_shows_a_text_fix_as_a_diff(self) -> None:
        pages = [_page("p0", 0, "body", _articles(range(1, 7)).replace("Text 1.", "<u>Text 1.</u>"))]
        base.write_json(self.rdir.manifest_path, _manifest(pages))
        base.write_json(self.rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX), xml_repair.build_input(pages))
        _ = self._write_output(_judgment(text_fixes=[{"page_uuid": "p0", "old": "<u>Text 1.</u>", "new": "Text 1."}]))
        result, ok = base.run_validate(CONTRACT, self.rdir, emit=lambda _line: None)
        self.assertTrue(ok, result)
        self.assertTrue(any("changes tag-like text" in note for note in result["notes"][AGREEMENT]))
        request = xml_repair.second_request_path(self.rdir, AGREEMENT).read_text()
        # Word level: the change with a few words around it, not the whole page twice.
        fixed, _ = apply_fixes(pages, {"text_fixes": [{"page_uuid": "p0", "old": "<u>Text 1.</u>", "new": "Text 1."}]})
        diff = [
            "",
            "## page 0 | p0 | label body -> body",
            "  ... <article>ARTICLE I</article><section>1.1 Item 1</section>",
            "- <u>Text 1.</u>",
            "+ Text 1.",
            "  <section>1.2 More 1</section> More 1. <article>ARTICLE II</article><section>2.1 Item 2</section> "
            + "Text 2. <section>2.2 ...",
        ]
        self.assertEqual(xml_repair.fix_diff(pages, fixed), diff)
        self.assertIn("\n".join(diff) + "\n", request)
        self.assertNotIn("More 6.", request, "words far from the change are left out")
        self.assertIn("- text_fixes[1]: adds, removes or changes tag-like text", request)

    def test_fix_diff_names_a_relabeled_page_whose_text_does_not_change(self) -> None:
        pages = [*_valid_pages(), _page("p1", 1, "body", "word " * 7)]
        fixed, _ = apply_fixes(pages, {"label_fixes": [{"page_uuid": "p1", "label": "sig"}]})
        self.assertEqual(
            xml_repair.fix_diff(pages, fixed),
            ["", "## page 1 | p1 | label body -> sig", "text of the relabeled page (7 words): " + " ".join(["word"] * 7),
             "(the text does not change: 7 words)"],
        )
        self.assertEqual(xml_repair.fix_diff(pages, pages), [])

    def test_the_request_lists_the_headings_the_fixes_change(self) -> None:
        broken = _articles(range(1, 7)).replace("<section>3.2 More 3</section>", "<section>Schedule</section>")
        pages = [_page("p0", 0, "body", broken)]
        fix = {"page_uuid": "p0", "old": "<section>Schedule</section>", "new": "<u>x</u><section>3.2 More 3</section>"}
        fixed, _ = apply_fixes(pages, {"text_fixes": [fix]})
        lines = xml_repair.heading_diff(simulate(pages)[0], simulate(fixed)[0])
        self.assertEqual(lines, ["18 headings before the fixes, 18 after.", "- section: Schedule", "+ section: 3.2 More 3"])
        self.assertEqual(xml_repair.heading_diff(None, None), ["0 headings before the fixes, 0 after."])
        self._reset(pages, _judgment(text_fixes=[fix]))
        _ = self._validated()
        request = xml_repair.second_request_path(self.rdir, AGREEMENT).read_text()
        self.assertIn("# The headings of the built XML\n" + "\n".join(lines) + "\n", request)

    def test_validate_notes_a_repair_that_waits_for_its_second_review(self) -> None:
        note = f"needs a second review: read {xml_repair.SECOND_DIR}/{AGREEMENT}.md (write {xml_repair.SECOND_DIR}/{AGREEMENT}.json)"
        result, ok = base.run_validate(CONTRACT, self.rdir, emit=lambda _line: None)
        self.assertTrue(ok, result)
        self.assertEqual(result["notes"][AGREEMENT], [note])
        self._approve(self._digest())
        result, _ = base.run_validate(CONTRACT, self.rdir, emit=lambda _line: None)
        self.assertNotIn(AGREEMENT, result["notes"])
        self.assertEqual(CONTRACT.input_notes(AGREEMENT, {"second_request_reasons": []}), [])

    def test_validate_deletes_a_request_the_repair_no_longer_needs(self) -> None:
        request = xml_repair.second_request_path(self.rdir, AGREEMENT)
        _ = self._validated()
        self.assertTrue(request.is_file())
        _ = self._write_output(_judgment(text_fixes=[{"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}]))
        judgment = self._validated().accepted[AGREEMENT]
        self.assertFalse(request.exists())
        self.assertIsNone(judgment["second_review"])

    def _reset(self, pages: list[dict[str, Any]], judgment: dict[str, Any], *, build_pages: Sequence[dict[str, Any]] | None = None) -> None:
        """Point the folder at other pages; `build_pages` is what `in/<uuid>.build.json` claims they hold."""
        self.pages = pages
        base.write_json(self.rdir.manifest_path, _manifest(pages))
        base.write_json(
            self.rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX),
            xml_repair.build_input(pages if build_pages is None else build_pages),
        )
        _ = self._write_output(judgment)

    def test_an_edit_to_the_build_file_after_the_approval_voids_it(self) -> None:
        self._approve(self._digest())
        self.assertIsNotNone(self._validated().accepted[AGREEMENT]["second_review"])
        bigger = [*_valid_pages(), _page("p1", 1, "body", "word " * (len(self.pages[1]["tagged_output"].split()) + 20))]
        base.write_json(self.rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX), xml_repair.build_input(bigger))
        stale = "the second review was written for another version of the request: review it again"
        judgment = self._validated().accepted[AGREEMENT]
        self.assertEqual((judgment["second_review"], judgment["second_review_state"]), (None, stale))
        skip = self._dry_run()["skipped"][AGREEMENT]
        self.assertTrue(skip.startswith(f"{SECOND_REVIEW_SKIP}{stale}; "), skip)

    def test_a_build_file_that_understates_a_page_does_not_carry_an_approval(self) -> None:
        # The database holds 540 words on p1; the build file claims "Signature block.". The request
        # shows only the stray HTML fix on p0, and the reviewer approves that.
        text_ = _articles(range(1, 7)).replace("Text 1.", "<u>Text 1.</u>")
        pages = [_page("p0", 0, "body", text_), _page("p1", 1, "body", "word " * 540)]
        claimed = [pages[0], _page("p1", 1, "body", "Signature block.")]
        judgment = _judgment(
            label_fixes=[{"page_uuid": "p1", "label": "sig"}],
            text_fixes=[{"page_uuid": "p0", "old": "<u>Text 1.</u>", "new": "Text 1."}],
        )
        self._reset(pages, judgment, build_pages=claimed)
        self._approve(self._digest())
        accepted = self._validated().accepted[AGREEMENT]
        self.assertIsNotNone(accepted["second_review"], "the reviewer approved the small request")
        self.assertFalse(any("540 words" in r for r in accepted["second_request_reasons"]))
        skip = self._dry_run()["skipped"][AGREEMENT]
        self.assertTrue(
            skip.startswith("the database shows a change that the second reviewer's request did not show"), skip
        )
        self.assertIn("the label fix moves body page 1 (p1) to sig, and it holds 540 words", skip)

    def _apply_validated(self) -> tuple[str | SkipApply, _Db]:
        """Apply the judgment validate accepted, against a database that holds `self.pages`."""
        judgment = self._validated().accepted[AGREEMENT]
        db = _Db(self.pages)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            try:
                outcome: str | SkipApply = CONTRACT.apply_one(
                    fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(self.pages), _log(db.conn)
                )
            except SkipApply as exc:
                outcome = exc
        return outcome, db

    def _forged_and_honest(self, pages: list[dict[str, Any]], forged: list[dict[str, Any]], judgment: dict[str, Any]) -> None:
        """An approval of a request built from a forged build file is refused; the honest one is written."""
        self.assertEqual(_shown_reasons(judgment, forged), _shown_reasons(judgment, pages), "the reasons match exactly")
        self.assertNotEqual(_shown_reasons(judgment, pages), [])
        self._reset(pages, judgment, build_pages=forged)
        self._approve(self._digest())
        self.assertIsNotNone(self._validated().accepted[AGREEMENT]["second_review"], "the forged request was approved")
        outcome, db = self._apply_validated()
        self.assertIsInstance(outcome, SkipApply)
        self.assertTrue(
            str(outcome).startswith("the request the second reviewer approved does not show the page texts the database holds"),
            outcome,
        )
        self.assertEqual((db.writes(), db.log_rows()), ([], []))
        self._reset(pages, judgment)
        self._approve(self._digest())
        outcome, db = self._apply_validated()
        self.assertTrue(str(outcome).startswith("fixed"), outcome)
        self.assertEqual(db.log_rows()[0]["action"], xml_repair.SECOND_REVIEW_LOG_ACTION)

    def test_a_forged_build_file_cannot_carry_an_approval_when_nothing_is_measured(self) -> None:
        # Five body pages of prose leave the body; a U+FFFE page makes the build before the fixes
        # fail, so the only reason is that nothing is measured. The build file shows each prose
        # page as "Intentionally left blank.", so the reviewer never sees the text leave.
        prose = " ".join(("The Company shall maintain its books and records in good order at all times. " * 18).split()[:250])
        pages = [
            _page("p0", 0, "body", _articles(range(1, 7))),
            *(_page(f"p{k}", k, "body", prose) for k in range(1, 6)),
            _page("p6", 6, "body", "More.￾"),
        ]
        forged = [pages[0], *(_page(f"p{k}", k, "body", "Intentionally left blank.") for k in range(1, 6)), pages[6]]
        judgment = _judgment(
            label_fixes=[{"page_uuid": f"p{k}", "label": "back_matter"} for k in range(1, 6)],
            text_fixes=[{"page_uuid": "p6", "old": "More.￾", "new": "More."}],
        )
        self.assertEqual(_shown_reasons(judgment, pages), [xml_repair.UNMEASURABLE_REASON])
        self._forged_and_honest(pages, forged, judgment)

    def test_a_forged_build_file_with_the_same_word_lengths_cannot_carry_an_approval(self) -> None:
        # The build parses. The forged file keeps every word length and replaces the letters with
        # x, so the measured reasons are the same strings; only the page text differs.
        prose = " ".join(("Each party waives any right to a jury trial in any action under this Agreement. " * 12).split()[:160])
        pages = [*_valid_pages(), _page("p1", 1, "body", prose)]
        forged = [pages[0], _page("p1", 1, "body", " ".join("x" * len(word) for word in prose.split()))]
        judgment = _judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}])
        self.assertTrue(any(WINDOW_REASON in r for r in _shown_reasons(judgment, pages)))
        self._forged_and_honest(pages, forged, judgment)

    def test_a_rejected_output_deletes_the_stale_request(self) -> None:
        request = xml_repair.second_request_path(self.rdir, AGREEMENT)
        cases: list[tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any], str]] = [
            (
                "fixes that do not apply",
                self.pages,
                _judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]),
                _judgment(text_fixes=[{"page_uuid": "p0", "old": "absent", "new": "x"}]),
                "fixes do not apply",
            ),
            (
                "a long heading title",
                [_page("p0", 0, "body", _article_three_with_paragraph())],
                _judgment(text_fixes=WRAP_PARAGRAPH_IN_PAGE),
                _judgment(text_fixes=TAG_MOVE_PAST_PARAGRAPH),
                "heading title(s) longer than 300",
            ),
        ]
        for name, pages, large, rejected, problem in cases:
            with self.subTest(name):
                self._reset(pages, large)
                self.assertEqual(self._validated().rejected, {})
                self.assertTrue(request.is_file())
                _ = self._write_output(rejected)
                validation = self._validated()
                self.assertTrue(any(problem in line for line in validation.rejected[AGREEMENT]), validation.rejected)
                self.assertFalse(request.exists())

    def test_a_reason_only_the_database_shows_takes_an_approval_without_a_request(self) -> None:
        self._reset(_valid_pages(), _judgment(text_fixes=[{"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}]))
        earlier = [("r1", "/a", "text_fix", None)]
        skip = self._dry_run(earlier_log=earlier)["skipped"][AGREEMENT]
        self.assertTrue(skip.startswith(SECOND_REVIEW_SKIP), skip)
        self.assertIn("an earlier xml-repair apply (run r1)", skip)
        self.assertFalse(xml_repair.second_request_path(self.rdir, AGREEMENT).exists())
        self._approve(self._digest(), request_digest="ef" * 32)
        self.assertIn("another version of the request", self._dry_run(earlier_log=earlier)["skipped"][AGREEMENT])
        self._approve(self._digest())
        self.assertEqual(json.loads(xml_repair.second_review_path(self.rdir, AGREEMENT).read_text())["request_sha256"], "none")
        result = self._dry_run(earlier_log=earlier)
        self.assertEqual(result["skipped"], {})
        self.assertTrue(result["would_apply"][AGREEMENT].startswith("would write 0 label and 1 text fixes"))

    def test_validate_reads_the_approval_into_the_judgment(self) -> None:
        self._approve(self._digest())
        judgment = self._validated().accepted[AGREEMENT]
        request = xml_repair.second_request_path(self.rdir, AGREEMENT)
        self.assertEqual(
            judgment["second_review"],
            {"reviewer": "agent-2", "explanation": "checked", "judgment_sha256": self._digest(),
             "request_sha256": hashlib.sha256(request.read_bytes()).hexdigest()},
        )
        self.assertEqual(judgment["second_review_state"], "")
        self.assertTrue(any(WINDOW_REASON in r for r in judgment["second_request_reasons"]))

    def test_an_edit_to_the_output_after_the_approval_voids_it(self) -> None:
        self._approve(self._digest())
        _ = self._write_output({**_judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]), "explanation": "changed"})
        judgment = self._validated().accepted[AGREEMENT]
        self.assertIsNone(judgment["second_review"])
        self.assertEqual(judgment["second_review_state"], STALE_APPROVAL)
        skip = self._dry_run()["skipped"][AGREEMENT]
        self.assertTrue(skip.startswith(f"{SECOND_REVIEW_SKIP}{STALE_APPROVAL}; "), skip)

    def test_a_declined_review_is_named_in_the_skip(self) -> None:
        self._approve(self._digest(), approve=False)
        skip = self._dry_run()["skipped"][AGREEMENT]
        self.assertTrue(skip.startswith(f"{SECOND_REVIEW_SKIP}the second reviewer agent-2 declined: checked; "), skip)

    def test_a_malformed_approval_rejects_the_output(self) -> None:
        self._answer("{")
        result, ok = base.run_validate(CONTRACT, self.rdir, emit=lambda _line: None)
        self.assertFalse(ok)
        self.assertEqual(len(result["rejected"][AGREEMENT]), 1)
        self.assertTrue(
            result["rejected"][AGREEMENT][0].startswith(f"{xml_repair.SECOND_DIR}/{AGREEMENT}.json: not valid JSON"),
            result["rejected"],
        )

    def test_apply_dry_run_follows_the_second_review(self) -> None:
        skip = self._dry_run()["skipped"][AGREEMENT]
        self.assertTrue(skip.startswith(SECOND_REVIEW_SKIP), skip)
        self.assertIn(WINDOW_REASON, skip)
        self._approve(self._digest())
        result = self._dry_run()
        self.assertEqual(result["skipped"], {})
        self.assertEqual(
            result["would_apply"][AGREEMENT], "would write 1 label and 0 text fixes; the simulated rebuild passes the hard rules"
        )

    def test_an_approval_does_not_let_a_format_character_through(self) -> None:
        digest = self._write_output(
            _judgment(text_fixes=[{"page_uuid": "p0", "old": "More 4.", "new": "More 4." + ZERO_WIDTH}])
        )
        self._approve(digest)
        result = self._dry_run()
        self.assertEqual(result["would_apply"], {})
        self.assertTrue(any("adds Unicode format characters" in line for line in result["rejected"][AGREEMENT]))


class ConcurrentChangeTests(unittest.TestCase):
    """Each UPDATE holds the value read in the same transaction; a changed row refuses the agreement."""

    def _apply(self, judgment: dict[str, Any], pages: Sequence[dict[str, Any]], stale_on: str) -> str:
        db = _Db(pages, stale_on=stale_on)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        return str(caught.exception)

    def test_every_guarded_update(self) -> None:
        text_fix = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        back = _page("p1", 1, "back_matter", "Exhibit A --- junk")
        cases: list[tuple[dict[str, Any], list[dict[str, Any]], str, str]] = [
            (_judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]), [*_valid_pages(), back],
             "gold_label <=> :before", "p1"),
            (_judgment(text_fixes=[text_fix]), _valid_pages(), "tagged_text_corrected <=> :before_corrected", "p0"),
            (_judgment(text_fixes=[{"page_uuid": "p1", "old": " --- junk", "new": ""}]), [*_valid_pages(), back],
             "processed_page_content <=> :before", "p1"),
            (_judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}]), [*_valid_pages(), back],
             "SET updated_date = :now", "p0"),
        ]
        for judgment, pages, guard, page_uuid in cases:
            with self.subTest(guard=guard):
                self.assertEqual(
                    self._apply(judgment, pages, guard),
                    f"page {page_uuid} changed during apply: prepare this agreement again",
                )


class HandAcceptSectionTests(unittest.TestCase):
    def _skip(self, judgment: dict[str, Any], **db_args: Any) -> str:
        db = _Db(_valid_pages(), **db_args)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(_valid_pages()))
        return str(caught.exception)

    def test_a_stored_xml_without_sections_is_not_accepted(self) -> None:
        for stored in ("<document><body></body></document>", "<document><body>"):
            with self.subTest(stored=stored):
                self.assertEqual(self._skip(_judgment("hand_accept"), stored_xml=stored), xml_repair.NO_SECTIONS_REASON)

    def test_section_count_of_a_valid_xml(self) -> None:
        self.assertGreater(xml_repair.section_count(_valid_xml()), 0)
        self.assertEqual(xml_repair.section_count("not xml"), 0)

    def test_hand_accept_with_fixes_needs_xml_that_parses_and_has_sections(self) -> None:
        judgment = _judgment("hand_accept", text_fixes=[{"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}])
        cases: list[tuple[tuple[str | None, list[str]], str]] = [
            ((None, ["generation failure: bad tag"]), "the fixed pages do not build an XML that parses: generation failure: bad tag"),
            (("<document", ["xml_parse_failure: unclosed token"]), "the fixed pages do not build an XML that parses: xml_parse_failure: unclosed token"),
            (("<document><body></body></document>", ["first_article_not_one: x"]), xml_repair.NO_SECTIONS_REASON),
        ]
        for result, expected in cases:
            with self.subTest(expected=expected), patch.object(xml_repair, "simulate", lambda _pages, r=result: r):
                self.assertEqual(self._skip(judgment), expected)


class ReopenTests(unittest.TestCase):
    """A verified XML with a defect the hard rules miss: section 6.3 printed untagged inside section 6.2."""

    FIX: dict[str, str] = {
        "page_uuid": "p0",
        "old": "6.3 Notices.",
        "new": "<section>6.3 Notices.</section>",
    }

    def _pages(self) -> list[dict[str, Any]]:
        return [_page("p0", 0, "body", _articles(range(1, 7)) + "6.3 Notices. All notices are in writing.\n\n")]

    def _manifest(self, *, reopen: bool = True) -> dict[str, Any]:
        manifest = _manifest(self._pages())
        manifest["items"][AGREEMENT]["xml_status"] = "verified"
        return {**manifest, **({"reopen": True} if reopen else {})}

    def _apply(
        self, judgment: dict[str, Any], manifest: dict[str, Any], status: str = "verified", **state: Any
    ) -> tuple[str, _Db]:
        db = _Db(self._pages())
        current = _state(latest_xml_status=status, latest_xml_reason_code=None, latest_section_count=12, **state)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: current}):
            try:
                outcome = CONTRACT.apply_one(
                    fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, manifest, _log(db.conn)
                )
            except SkipApply as exc:
                self.assertEqual(db.writes(), [])
                outcome = f"SKIP {exc}"
        return outcome, db

    def test_a_reopened_fix_is_written_and_marks_the_tags_newer_than_the_xml(self) -> None:
        outcome, db = self._apply(_judgment(text_fixes=[self.FIX]), self._manifest())
        self.assertEqual(outcome, "fixed (1 rows changed); run xml_build, xml_verify, sections")
        [(sql, params)] = db.writes()
        self.assertIn("UPDATE pdx.tagged_outputs", sql)
        self.assertIn("<section>6.3 Notices.</section>", params["page_text"])
        self.assertEqual(params["now"], NOW)

    def test_a_verified_xml_is_refused_without_reopen(self) -> None:
        outcome, _ = self._apply(_judgment(text_fixes=[self.FIX]), self._manifest(reopen=False))
        self.assertIn("no longer invalid (status 'verified')", outcome)

    def test_an_xml_that_was_invalid_at_prepare_is_refused_once_verified(self) -> None:
        manifest = self._manifest()
        manifest["items"][AGREEMENT]["xml_status"] = "invalid"
        outcome, _ = self._apply(_judgment(text_fixes=[self.FIX]), manifest)
        self.assertIn("no longer invalid (status 'verified')", outcome)

    def test_a_reopened_xml_must_still_be_verified_and_not_stale(self) -> None:
        fix = _judgment(text_fixes=[self.FIX])
        self.assertIn("no longer verified (status 'invalid')", self._apply(fix, self._manifest(), "invalid")[0])
        self.assertIn(
            "body tags changed after", self._apply(fix, self._manifest(), has_stale_body_tags=True)[0]
        )

    def test_hand_accept_is_refused_on_a_verified_xml(self) -> None:
        for text_fixes in ([], [self.FIX]):
            judgment = _judgment("hand_accept", text_fixes=text_fixes)
            with self.assertRaisesRegex(ValueError, "this XML is verified already"):
                _ = CONTRACT.validate_one(AGREEMENT, judgment, self._manifest())
            self.assertIn("SKIP ", self._apply(judgment, self._manifest())[0])

    def test_a_hand_accepted_xml_with_odd_numbering_can_only_be_left(self) -> None:
        # The filing prints 2.1 twice, so the XML failed the rules and was accepted as printed.
        pages = self._pages()
        odd = _articles(range(1, 7)).replace("2.2 More 2", "2.1 More 2") + "6.3 Notices. All notices are in writing.\n\n"
        pages[0].update(tagged_output=odd, processed_page_content=odd, body_text=odd)
        _, before = simulate(pages)
        self.assertTrue(before and all(v.startswith("section_non_sequential") for v in before), before)
        with patch.object(self, "_pages", lambda: pages):
            manifest = self._manifest()
            outcome, _ = self._apply(_judgment(text_fixes=[self.FIX]), manifest)
            self.assertIn("SKIP simulated rebuild still fails the hard rules: section_non_sequential", outcome)
            with self.assertRaisesRegex(ValueError, "the fixed pages pass the hard rules, else leave"):
                _ = CONTRACT.validate_one(AGREEMENT, _judgment("hand_accept", text_fixes=[self.FIX]), manifest)
            judgment, _ = CONTRACT.validate_one(AGREEMENT, _judgment("leave"), manifest)
        self.assertEqual(judgment["action"], "leave")

    def test_a_body_end_on_a_sig_page_fails_the_rules_before_the_fix(self) -> None:
        provision = "6.3 Notices. All notices under this Agreement shall be in writing.\n\n"
        witness = "IN WITNESS WHEREOF, the parties have signed this Agreement.\n\nBy: ______"
        _, violations = simulate([*_valid_pages(), _page("p1", 1, "sig", provision + witness, has_tags=False)])
        self.assertEqual([v.split(":")[0].split(" ")[0] for v in violations], ["sig_page_body_text"])

    def test_the_brief_says_what_a_reopened_case_allows(self) -> None:
        brief = " ".join(xml_repair.brief_text().split())
        for rule in (
            "it passed the hard rules, or it was accepted as printed",
            "`hand_accept` is refused, with or without fixes, also where ruling 3 asks for it",
            "then no fix can be applied, so choose `leave` and name the defect",
            "The simulated build may pass before your fix too",
        ):
            self.assertIn(rule, brief)

    def test_the_case_file_lists_the_scan_findings(self) -> None:
        pages = self._pages()
        xml_text, violations = simulate(pages)
        self.assertEqual(violations, [], "the hard rules miss the defect")

        def answer(sql: str, _params: object) -> FakeResult | None:
            if "FROM pdx.agreements" in sql:
                return FakeResult([{"target": "T", "acquirer": "A", "filing_date": date(2024, 1, 1),
                                    "announce_date": None, "url": "https://example.com/a", "status": "verified"}])
            if "FROM pdx.xml\n" in sql:
                return FakeResult([{"version": 3, "status": "verified", "status_source": "asset",
                                    "status_reason_code": None, "ai_repair_attempted": 0,
                                    "created_date": OLD_TAG_DATE, "xml": xml_text}])
            if "FROM pdx.xml_status_reasons" in sql:
                return FakeResult([])
            return FakeResult(pages) if "FROM pdx.pages p" in sql else None

        conn = RecordingConnection(answer)
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            rdir.in_dir.mkdir()
            body = CONTRACT.prepare(fake_runtime(conn), _c(conn), [AGREEMENT], rdir, lambda _line: None)
            case = rdir.input_path(AGREEMENT).read_text()
        self.assertEqual(body["items"][AGREEMENT]["xml_status"], "verified")
        self.assertIn("REOPENED: this XML is verified and served", case)
        self.assertIn("scan findings on this XML:\n- last_section: Article 6 ends at section 6.2", case)
        self.assertIn("(p0) Line: '6.3 Notices. All notices are in writing.'", case)


class EligibleTests(unittest.TestCase):
    STATES: dict[str, AgreementState] = {
        "gate": AgreementState("gate", exists=True, in_pipeline=True, page_count=8, body_page_count=6,
                               tagged_body_page_count=6, has_latest_xml=True, latest_xml_status="invalid"),
        "rebuilt": AgreementState("rebuilt", exists=True, in_pipeline=True, page_count=8, body_page_count=6,
                                  tagged_body_page_count=6, has_latest_xml=True, latest_xml_status="invalid"),
        "held": AgreementState("held", exists=True, in_pipeline=True, page_count=8, body_page_count=6,
                               tagged_body_page_count=6, has_latest_xml=True, latest_xml_status="invalid"),
        "done": AgreementState("done", exists=True, in_pipeline=True, page_count=8, body_page_count=6,
                               tagged_body_page_count=6, has_latest_xml=True, latest_xml_status="verified",
                               latest_section_count=9),
        "stale": AgreementState("stale", exists=True, in_pipeline=True, page_count=8, body_page_count=6,
                                tagged_body_page_count=6, has_latest_xml=True, latest_xml_status="invalid",
                                has_stale_body_tags=True),
        "built": AgreementState("built", exists=True, in_pipeline=True, page_count=8, body_page_count=6,
                                tagged_body_page_count=6, has_latest_xml=True),
        "untagged": AgreementState("untagged", exists=True, in_pipeline=True, page_count=8, body_page_count=6,
                                   tagged_body_page_count=2),
        "bad": AgreementState("bad", exists=True, status="invalid"),
        "ghost": AgreementState("ghost"),
    }

    def _conn(self) -> RecordingConnection:
        def answer(sql: str, params: object) -> FakeResult | None:
            if "status_source = 'manual'" in sql:
                held = [("held", "superseded_version"), ("rebuilt", "duplicate_of_served_59b5e157")]
                if isinstance(params, dict) and "auuids" in params:
                    held = [row for row in held if row[0] in params["auuids"]]
                return FakeResult(held)
            if "FROM pdx.xml" in sql and "latest = 1" in sql and "status = 'invalid'" in sql:
                return FakeResult([("gate",), ("held",), ("stale",), ("rebuilt",)])
            return None

        return RecordingConnection(answer)

    def test_reopen_skips_a_verified_xml_that_is_stale_or_held(self) -> None:
        verified = {
            u: replace(self.STATES["done"], agreement_uuid=u, has_stale_body_tags=u == "stale") for u in ("held", "stale")
        }
        with patch.object(xml_repair, "fetch_states", lambda *_args: verified):
            skipped = CONTRACT.eligible_reopen(_c(self._conn()), "pdx", ["held", "stale"])
        self.assertIn("set invalid by hand", skipped["held"])
        self.assertTrue(skipped["stale"].startswith("body tags changed after the latest XML was built"))

    def _fetch(self, _conn: object, _schema: str, uuids: Sequence[str] | None) -> dict[str, AgreementState]:
        assert uuids is not None
        return {u: self.STATES[u] for u in uuids}

    def test_backlog_and_reasons(self) -> None:
        conn = self._conn()
        with patch.object(xml_repair, "fetch_states", self._fetch):
            self.assertEqual(CONTRACT.backlog(_c(conn), "pdx"), ["gate"])
            skipped = CONTRACT.eligible(_c(conn), "pdx", sorted(self.STATES))
            self.assertEqual(CONTRACT.eligible(_c(conn), "pdx", None), {})
        self.assertNotIn("gate", skipped)
        held = "an XML version of this agreement was set invalid by hand"
        self.assertTrue(skipped["held"].startswith(held + " (reason superseded_version)"))
        self.assertTrue(
            skipped["rebuilt"].startswith(held + " (reason duplicate_of_served_59b5e157)"),
            "an older hand-set version holds a rebuilt agreement back",
        )
        self.assertEqual(skipped["done"], "latest XML is verified: nothing to repair")
        self.assertTrue(skipped["stale"].startswith("body tags changed after the latest XML was built"))
        self.assertEqual(skipped["built"], "latest XML is built and waits for xml_verify")
        self.assertEqual(skipped["untagged"], "not at the invalid-XML gate (position waiting:tagging)")
        self.assertIn("not a valid agreement", skipped["bad"])
        self.assertEqual(skipped["ghost"], "unknown agreement uuid")
        with patch.object(xml_repair, "fetch_states", self._fetch):
            reopened = CONTRACT.eligible_reopen(_c(conn), "pdx", sorted(self.STATES))
        del skipped["done"]
        self.assertEqual(reopened, skipped, "--reopen takes the verified XML and skips the rest as before")
        self.assertTrue(all(not re.match(r"\s*(UPDATE|INSERT|DELETE)", sql) for sql in conn.executed_sql))


class PrepareTests(unittest.TestCase):
    def test_prepare_writes_the_case_the_pages_file_and_the_manifest_item(self) -> None:
        broken = _articles(range(1, 7)).replace("<section>3.2 More 3</section>", "<section>Schedule</section>")
        long_exhibit = "Exhibit " + "x" * 2000
        pages = [
            _page("p0", 0, "front_matter", "AGREEMENT AND PLAN OF MERGER"),
            _page("p1", 1, "body", broken, processed="plain body", gold_label="body"),
            _page("p2", 2, "back_matter", long_exhibit, body_text="<article>ARTICLE IX</article>"),
        ]

        def answer(sql: str, params: object) -> FakeResult | None:
            if "FROM pdx.agreements" in sql:
                return FakeResult([{"target": "T Co", "acquirer": "A Co", "filing_date": date(2024, 1, 1),
                                    "announce_date": None, "url": "https://example.com/a", "status": "verified"}])
            if "FROM pdx.xml\n" in sql and "latest = 1" in sql:
                return FakeResult([{"version": 3, "status": "invalid", "status_source": "asset",
                                    "status_reason_code": "section_title_invalid_numbering",
                                    "ai_repair_attempted": 0, "created_date": OLD_TAG_DATE}])
            if "FROM pdx.xml_status_reasons" in sql:
                self.assertEqual(params, {"agreement_uuid": AGREEMENT, "version": 3})
                return FakeResult([{"reason_code": "section_title_invalid_numbering", "reason_detail": "Schedule",
                                    "page_uuid": "p1"}])
            if "FROM pdx.pages p" in sql:
                return FakeResult(pages)
            return None

        conn = RecordingConnection(answer)
        lines: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            rdir.in_dir.mkdir()
            body = CONTRACT.prepare(fake_runtime(conn), _c(conn), [AGREEMENT], rdir, lines.append)
            case = rdir.input_path(AGREEMENT).read_text()
            pages_json = json.loads(rdir.input_path(AGREEMENT, ".pages.json").read_text())
            build_path = rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX)
            build = xml_repair.read_build_input(build_path)
            brief = rdir.brief_path.read_text()
        self.assertEqual([p["page_uuid"] for p in build], ["p0", "p1", "p2"])
        self.assertEqual(set(build[0]), set(xml_repair.BUILD_INPUT_KEYS))
        self.assertEqual(build[1]["filing_date"], datetime(2024, 1, 1))
        self.assertEqual(
            simulate(build)[0], simulate(pages)[0], "validate builds the same XML from the file as apply from the database"
        )
        self.assertEqual(lines, ["PROGRESS review_xml-repair_prepare 0/1", "PROGRESS review_xml-repair_prepare 1/1"])
        self.assertEqual(
            body["items"][AGREEMENT],
            {
                "xml_version": 3,
                "xml_status": "invalid",
                "status_source": "asset",
                "simulated_violations": 1,
                "pages": [
                    {"page_uuid": "p0", "page_order": 0, "label": "front_matter"},
                    {"page_uuid": "p1", "page_order": 1, "label": "body"},
                    {"page_uuid": "p2", "page_order": 2, "label": "back_matter"},
                ],
            },
        )
        self.assertIn("- stored reason section_title_invalid_numbering: Schedule (page 1 p1)", case)
        self.assertIn("fresh simulated build violations:\n- section_title_invalid_numbering", case)
        self.assertIn("===== page 1 | p1 | label=body (model=body gold=body) =====\n" + broken, case)
        self.assertNotIn("REOPENED", case)
        self.assertIn("x" * 1400 + " [...]", case)
        self.assertNotIn(long_exhibit, case)
        self.assertEqual(pages_json["p2"], {"order": 2, "label": "back_matter", "text": long_exhibit,
                                            "text_if_relabeled": "<article>ARTICLE IX</article>"})
        self.assertEqual(pages_json["p1"]["text_if_relabeled"], "plain body")
        for ruling in ("Never invent sections", "Garbled numbering stays invalid", "hand-accept"):
            self.assertIn(ruling, brief)
        self.assertTrue(all("SELECT" in sql.upper() for sql in conn.executed_sql))


class ContractShapeTests(unittest.TestCase):
    def test_contract_fields(self) -> None:
        self.assertEqual(CONTRACT.name, "xml-repair")
        self.assertIn(CONTRACT.gate, GATES)
        self.assertFalse(CONTRACT.has_billed_provider)
        self.assertTrue(CONTRACT.supports_reopen)
        self.assertTrue(set(CONTRACT.next_steps) <= set(STEPS))
        self.assertLess(
            CONTRACT.next_steps.index("sections"),
            CONTRACT.next_steps.index("xml_build"),
            "sections runs before xml_build, so a hand-accepted XML is not rebuilt",
        )


if __name__ == "__main__":
    _ = unittest.main()
