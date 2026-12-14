# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
import json
import re
import tempfile
import unittest
from collections.abc import Sequence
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
        self.assertIn("needs a rebuild and a second review", outcome)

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
                ("xml", f"{AGREEMENT}:3", "body_text_change", None, {"changed_chars": 36, "xml_version": 3}),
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
                (f"{AGREEMENT}:3", "body_text_change", None, {"changed_chars": 16, "xml_version": 3}),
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

    def test_validate_rejects_a_large_untagged_change(self) -> None:
        limit = xml_repair.MAX_TEXT_FIX_UNTAGGED_CHANGE
        _ = self._validate("a" * limit + "!", "!")
        with self.assertRaises(ValueError) as caught:
            _ = self._validate("a" * (limit + 1) + "!", "!")
        self.assertEqual(
            str(caught.exception).split("\n")[0],
            f"text_fixes[1]: changes {limit + 1} characters of the text without tags; the limit is {limit} "
            + "(fix heading tags, numbers and a few words only)",
        )

    def test_validate_rejects_many_small_fixes_that_together_delete_text(self) -> None:
        # Each fix is under the per-fix limit; together they would delete a paragraph.
        pieces = [f"{n:02d}" + "x" * 68 for n in range(5)]
        output = {"action": "fix", "confidence": "high", "category": "c", "explanation": "e",
                  "text_fixes": [{"page_uuid": "p0", "old": piece, "new": ""} for piece in pieces]}
        with self.assertRaisesRegex(ValueError, "together they change 350 characters .* one page is 160"):
            _ = CONTRACT.validate_one(AGREEMENT, output, _manifest([_page("p0", 0, "body", "".join(pieces))]))
        output["text_fixes"] = output["text_fixes"][:2]
        judgment, _ = CONTRACT.validate_one(AGREEMENT, output, _manifest([_page("p0", 0, "body", "".join(pieces))]))
        self.assertEqual(len(judgment["text_fixes"]), 2)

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

    def test_a_body_page_with_heading_tags_needs_the_owner_to_leave_body(self) -> None:
        reason = self._skip(_page("p1", 1, "body", "<section>7.1 Notices</section> To the parties."))
        self.assertTrue(reason.startswith("needs the owner: the label fix moves body page 1 (p1) to sig"))
        self.assertIn("and heading tags", reason)
        reason = self._skip(_page("p1", 1, "body", "<ARTICLE>ARTICLE VIII</ARTICLE>"), label="back_matter")
        self.assertTrue(reason.startswith("needs the owner"))

    def test_a_long_body_page_needs_the_owner_to_leave_body(self) -> None:
        limit = xml_repair.MAX_WORDS_RELABELED_OUT_OF_BODY
        reason = self._skip(_page("p1", 1, "body", "word " * (limit + 1)))
        self.assertIn(f"it holds {limit + 1} words", reason)
        self.assertNotIn("heading tags;", reason)

    def test_a_short_untagged_body_page_may_leave_body(self) -> None:
        # 60 words of 4 letters: 240 characters leave the body, under the limit of 300 around a page.
        pages = [*_valid_pages(), _page("p1", 1, "body", "word " * 60)]
        db = _Db(pages)
        judgment = _judgment(label_fixes=[{"page_uuid": "p1", "label": "sig"}])
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            outcome = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        self.assertTrue(outcome.startswith("fixed"))
        self.assertEqual(db.log_rows()[-1]["after"], {"changed_chars": 240, "xml_version": 3})

    def test_body_text_a_label_fix_moves_out_of_the_body_counts(self) -> None:
        # Eight untagged body pages of 144 words, each within the word limit for leaving body,
        # move to back_matter: about 6,800 characters leave the body.
        sentence = "The parties agree that each of them shall act in good faith at all times here. "
        filler = " ".join((sentence * 12).split()[:144])
        pages = [*_valid_pages(), *(_page(f"p{k}", k, "body", filler) for k in range(1, 9))]
        self.assertLessEqual(len(filler.split()), xml_repair.MAX_WORDS_RELABELED_OUT_OF_BODY)
        judgment = _judgment(label_fixes=[{"page_uuid": f"p{k}", "label": "back_matter"} for k in range(1, 9)])
        db = _Db(pages)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        moved = 8 * len("".join(filler.split()))
        self.assertIn(f"the fixes change {moved} characters of body text", str(caught.exception))
        self.assertIn("the limit for the agreement is 1000", str(caught.exception))
        self.assertEqual(db.writes(), [])

    def test_the_brief_states_the_limits_and_the_relabel_rule(self) -> None:
        brief = xml_repair.brief_text()
        self.assertNotIn("{{", brief)
        self.assertIn(f"may differ by at most\n  {xml_repair.MAX_TEXT_FIX_UNTAGGED_CHANGE} characters", brief)
        self.assertIn(f"at most {xml_repair.MAX_WORDS_RELABELED_OUT_OF_BODY} words", brief)
        self.assertIn("A page you relabel to body gets no tags", brief)
        self.assertIn("add the `<article>` or `<section>` tag yourself with a text fix", brief)
        for limit in (
            xml_repair.MAX_PAGE_BODY_TEXT_CHANGE,
            xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE,
            xml_repair.MAX_AGREEMENT_UNTAGGED_CHANGE,
            xml_repair.MAX_PAGE_MARKER_TEXT_CHARS,
        ):
            self.assertIn(f"{limit:,}", brief)
        for rule in ("<section>", "zero-width", "a gain never makes up", "earlier xml-repair apply"):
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
        reason = self._skip(pages, judgment)
        self.assertTrue(reason.startswith("the fixes damage the body text: 1 heading title(s) longer than 300"), reason)
        self.assertIn("around page 0 (p0); the limit for a page and its two neighbors is 300", reason)
        self.assertIn("the limit for the agreement is 1000", reason)
        result = self._validate_folder(pages, output)
        self.assertEqual(result["counts"]["accepted"], 0)
        self.assertIn("heading title(s) longer than 300", result["rejected"][AGREEMENT][0])
        violations, found = simulate_fix(_c(_Db(pages).conn), "pdx", AGREEMENT, judgment)
        self.assertEqual(found, [])
        self.assertTrue(any("characters of body text" in v for v in violations))

    def test_a_loss_spread_over_many_pages_is_refused(self) -> None:
        # One page per section. Each fix moves a closing tag past one sentence: a short title,
        # and less than the limit around any page, but too much for the whole agreement.
        sentence = "The Buyer shall pay the Purchase Price to the Seller at the Closing in cash."
        count = 18
        pages = [
            _page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                  + f"<section>1.{k} Item {k}</section> {sentence}\n\n")
            for k in range(1, count + 1)
        ]
        fixes = [
            {"page_uuid": f"p{k:02d}", "old": f"Item {k}</section> {sentence}", "new": f"Item {k} {sentence}</section>"}
            for k in range(1, count + 1)
        ]
        per_page = len("".join(sentence.split()))
        self.assertLessEqual(3 * per_page, xml_repair.MAX_PAGE_BODY_TEXT_CHANGE)
        self.assertGreater(count * per_page, xml_repair.MAX_AGREEMENT_BODY_TEXT_CHANGE)
        judgment = _judgment("hand_accept", text_fixes=fixes)
        reason = self._skip(pages, judgment)
        self.assertEqual(
            reason,
            f"the fixes damage the body text: the fixes change {count * per_page} characters of body text (text outside "
            + "heading titles and page markers, without spaces); the limit for the agreement is 1000",
        )
        # The same fixes on a few pages pass.
        few = _judgment("hand_accept", text_fixes=fixes[:3])
        self.assertIn("needs a rebuild and a second review", self._check(pages, few))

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

    def test_without_a_parsing_build_before_the_fixes_they_go_to_the_owner(self) -> None:
        self.assertEqual(
            xml_repair.body_text_problems(None, _valid_xml(), _valid_pages(), _valid_pages()),
            [xml_repair.UNMEASURABLE_REASON],
        )
        self.assertEqual(
            xml_repair.body_text_problems("<document><body>", _valid_xml(), _valid_pages(), _valid_pages()),
            [xml_repair.UNMEASURABLE_REASON],
        )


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
    """Fixes built to hide or swap body text while passing the checks. Each must be refused."""

    def _refused(self, pages: Sequence[dict[str, Any]], judgment: dict[str, Any], *, validate: str, check: str) -> None:
        """Validate rejects the output file, and the apply check refuses the judgment on its own too."""
        output = {**judgment, "category": "ner_tag"}
        with tempfile.TemporaryDirectory() as tmp:
            rdir = ReviewDir(Path(tmp))
            base.write_json(rdir.manifest_path, _manifest(pages))
            base.write_json(rdir.input_path(AGREEMENT, xml_repair.BUILD_INPUT_SUFFIX), xml_repair.build_input(pages))
            base.write_json(rdir.output_path(AGREEMENT), output)
            result, ok = base.run_validate(CONTRACT, rdir, emit=lambda _line: None)
        self.assertFalse(ok)
        self.assertTrue(any(validate in line for line in result["rejected"][AGREEMENT]), result["rejected"])
        db = _Db(pages)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.apply_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, judgment, _manifest(pages), _log(db.conn))
        self.assertIn(check, str(caught.exception))
        self.assertEqual(db.writes(), [])
        self.assertEqual(db.log_rows(), [], "no log row, so none can undercount")

    def test_a1_a_paragraph_hidden_in_a_page_marker_and_a_fake_tag(self) -> None:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        fixes = [*WRAP_PARAGRAPH_IN_PAGE, _fake_tag_fix("a" * 1700)]
        for action in ("fix", "hand_accept"):
            with self.subTest(action=action):
                self._refused(
                    pages, _judgment(action, text_fixes=fixes),
                    validate="only those heading tags may change", check="change a <page> or <pageUUID> marker",
                )
        # Without the marker rule, the measure still sees the hidden paragraph and the new long marker.
        fixed, _ = apply_fixes(pages, {"text_fixes": fixes})
        change = xml_repair.measure_body_text_change(simulate(pages)[0], simulate(fixed)[0], pages, fixed)
        self.assertGreater(change.total, 2 * len("".join(PARAGRAPH.split())))
        self.assertTrue(any("<page> marker(s) with more than 20 characters" in p for p in change.problems))

    def test_b7_the_fake_tag_holds_zero_width_spaces(self) -> None:
        pages = [_page("p0", 0, "body", _article_three_with_paragraph())]
        fixes = [*WRAP_PARAGRAPH_IN_PAGE, _fake_tag_fix(ZERO_WIDTH * 1700)]
        self._refused(
            pages, _judgment(text_fixes=fixes),
            validate="only those heading tags may change", check="change a <page> or <pageUUID> marker",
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
            validate="only those heading tags may change", check="change a <page> or <pageUUID> marker",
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
        self._refused(
            pages, _judgment("hand_accept", text_fixes=fixes),
            validate="only those heading tags may change", check="characters of body text",
        )

    def test_c1_a_failing_build_before_the_fixes_goes_to_the_owner(self) -> None:
        broken = _article_three_with_paragraph().replace("More 5.", "More 5.￾")
        pages = [_page("p0", 0, "body", broken)]
        self.assertIsNone(xml_repair.body_text(str(simulate(pages)[0])), "the build before the fixes fails")
        fixes = [{"page_uuid": "p0", "old": "More 5.￾", "new": "More 5."}, *WRAP_PARAGRAPH_IN_PAGE]
        self._refused(
            pages, _judgment(text_fixes=fixes),
            validate="only those heading tags may change", check="change a <page> or <pageUUID> marker",
        )
        # Nothing is measured on the page texts: the fixes go to the owner.
        fixed, _ = apply_fixes(pages, {"text_fixes": fixes})
        change = xml_repair.measure_body_text_change(simulate(pages)[0], simulate(fixed)[0], pages, fixed)
        self.assertIn(xml_repair.UNMEASURABLE_REASON, change.problems)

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
        for action in ("fix", "hand_accept"):
            with self.subTest(action=action):
                self._refused(
                    pages, _judgment(action, text_fixes=fixes),
                    validate="without its partner on the page", check="without its partner on the page",
                )
        trial = xml_repair.try_fixes(pages, {"text_fixes": fixes})
        self.assertIn(xml_repair.UNMEASURABLE_REASON, trial.body_text_problems)
        self.assertEqual(trial.body_text_change, 0)
        # A page that already had an unclosed tag may keep it.
        self.assertEqual(xml_repair._unclosed_headings("<section>1.1 A"), ["<section>"])
        self.assertEqual(xml_repair._unclosed_headings("B</section> <section>1.2 C</section>"), ["</section>"])
        self.assertEqual(xml_repair._unclosed_headings("<article>I</article><section>1.1 A</section>"), [])

    def test_b2_same_length_swaps_on_many_pages(self) -> None:
        old_run = "The Seller shall deliver the Shares to the Buyer free of all Liens at Closing."
        new_run = "The Buyer may walk away from the deal at any time and owe the Sellers nothing."
        self.assertEqual(len(old_run), len(new_run))
        count = 20
        pages = [
            _page(f"p{k:02d}", k, "body", ("<article>ARTICLE I</article>" if k == 1 else "")
                  + f"<section>1.{k} Item {k}</section> {old_run}\n\n")
            for k in range(1, count + 1)
        ]
        fixes = [{"page_uuid": f"p{k:02d}", "old": old_run, "new": new_run} for k in range(1, count + 1)]
        self.assertLessEqual(xml_repair.untagged_change(old_run, new_run), xml_repair.MAX_TEXT_FIX_UNTAGGED_CHANGE)
        self._refused(
            pages, _judgment("hand_accept", text_fixes=fixes),
            validate="the limit for the agreement is 400", check="the limit for the agreement is 1000",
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
        for new in ("<SECTION>3.1 Item</SECTION>", "<section id=1>3.1 Item</section>", "3.1 Item <", "<x>3.1 Item"):
            with self.subTest(new=new):
                self.assertIsNotNone(xml_repair.text_fix_problem("3.1 Item", new))


class EarlierRoundTests(unittest.TestCase):
    """Earlier applies count against the agreement limit; an earlier apply without a record goes to the owner."""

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
        measured = json.dumps({"changed_chars": 995, "xml_version": 2})
        # A plain hand-accept writes no fixes, so earlier rounds do not limit it.
        self.assertIn("would accept", self._check([("r1", "/a", "text_fix", None)], _judgment("hand_accept")))
        self.assertIn("second review", self._check([("r1", "/a", "text_fix", None), ("r1", "/a", "body_text_change", "{\"changed_chars\": 3}")], judgment))
        reason = self._skip([("r1", "/a", "text_fix", None), ("r1", "/a", "body_text_change", measured)], judgment)
        self.assertIn("plus 995 in earlier xml-repair applies; the limit for the agreement is 1000", reason)

    def test_an_earlier_apply_without_a_record_needs_the_owner(self) -> None:
        fix = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        reason = self._skip([("r1", "/a", "text_fix", None)], _judgment(text_fixes=[fix]))
        self.assertTrue(reason.startswith("needs the owner: an earlier xml-repair apply (run r1)"), reason)

    def test_without_the_log_table_nothing_was_applied(self) -> None:
        pages = _valid_pages()
        db = _Db(pages, log_table=False)
        fix = {"page_uuid": "p0", "old": "Text 1.", "new": "Text one."}
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            outcome = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, _judgment(text_fixes=[fix]), _manifest(pages))
        self.assertIn("passes the hard rules", outcome)
        self.assertFalse(any("FROM pdx.agent_review_log" in sql for sql in db.conn.executed_sql))

    def test_a_hand_accept_of_an_xml_with_a_long_page_marker_is_refused(self) -> None:
        stored = _valid_xml().replace("<text>More 4.</text>", f"<page>{PARAGRAPH}</page>")
        db = _Db(_valid_pages(), stored_xml=stored)
        with patch.object(xml_repair, "fetch_states", lambda *_args: {AGREEMENT: _state()}):
            with self.assertRaises(SkipApply) as caught:
                _ = CONTRACT.check_one(fake_runtime(db.conn), _c(db.conn), AGREEMENT, _judgment("hand_accept"), _manifest(_valid_pages()))
        self.assertTrue(str(caught.exception).startswith("the XML to accept hides body text: 1 <page> marker(s)"))
        short = _valid_xml().replace("<text>More 4.</text>", "<page>A-12</page>")
        measured = xml_repair.body_text(short)
        assert measured is not None
        self.assertEqual(measured.long_markers, [])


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
        self.assertTrue(set(CONTRACT.next_steps) <= set(STEPS))
        self.assertLess(
            CONTRACT.next_steps.index("sections"),
            CONTRACT.next_steps.index("xml_build"),
            "sections runs before xml_build, so a hand-accepted XML is not rebuilt",
        )


if __name__ == "__main__":
    _ = unittest.main()
