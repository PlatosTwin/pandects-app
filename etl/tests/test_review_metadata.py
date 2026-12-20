# pyright: reportAny=false, reportPrivateUsage=false, reportExplicitAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""The `metadata` review contract: selection, prepare, validate, apply and the billed judge, on fakes."""

import json
import os
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection
from sqlalchemy.engine import Connection

from etl.agent.review import metadata as M
from etl.agent.review.base import ReviewDir, ReviewLog, SkipApply
from etl.agent.state import AgreementState
from etl.domain.i_tx_metadata_schema import DEAL_TYPE_ALLOWED
from etl.utils import billed
from etl.utils.billed import BilledProvidersDisabled

C = M.CONTRACT
U1 = "11111111-1111-1111-1111-111111111111"
U2 = "22222222-2222-2222-2222-222222222222"
U3 = "33333333-3333-3333-3333-333333333333"
U4 = "44444444-4444-4444-4444-444444444444"
U5 = "55555555-5555-5555-5555-555555555555"
U6 = "66666666-6666-6666-6666-666666666666"
U7 = "77777777-7777-7777-7777-777777777777"


def _flags(uuid: str, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "agreement_uuid": uuid,
        "filing_date": date(2026, 12, 3),
        "has_verified_xml": 1,
        "metadata_missing": 0,
        "metadata_gate_ok": 1,
        "has_page_text": 1,
        "counsel_missing": 0,
        "has_counsel_section": 1,
        "has_stale_tags": 0,
    }
    row.update(overrides)
    return row


def _conn(routes: dict[str, FakeResult]) -> RecordingConnection:
    """Answer each statement by the first route key found in its SQL."""

    def respond(sql: str, _params: object) -> FakeResult | None:
        for key, answer in routes.items():
            if key in sql:
                return answer
        if "information_schema.TABLES" in sql:
            return FakeResult([(0,)])  # the taxonomy label tables do not exist yet
        return None

    return RecordingConnection(respond)


def _manifest(uuid: str = U1, **item: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "filing_date": "2026-12-03",
        "empty_fields": list(M.FIELDS),
        "announce_date_empty": True,
        "needs_metadata": True,
        "needs_counsel": True,
        "notice_sections": 1,
    }
    values.update(item)
    return {"contract": "metadata", "items": {uuid: values}}


def _output(**overrides: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "target": "Main Street Financial Services Corp.",
        "acquirer": "First Community Bankshares, Inc.",
        "deal_type": "merger",
        "target_counsel": "Dinsmore & Shohl LLP",
        "acquirer_counsel": "Bowles Rice LLP",
        "agreement_date": "2026-10-27",
        "notes": "",
    }
    out.update(overrides)
    return out


class _TempDir(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp: Path = Path(tempfile.mkdtemp(prefix="review-metadata-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.rdir: ReviewDir = ReviewDir(self.tmp)
        self.rdir.in_dir.mkdir()
        self.rdir.out_dir.mkdir()


class SelectionTests(unittest.TestCase):
    def test_backlog_takes_agreements_the_offline_asset_would_select(self) -> None:
        rows = [
            _flags(U1, metadata_missing=1),
            _flags(U2, counsel_missing=1),
            _flags(U3, counsel_missing=1, has_counsel_section=0),
            _flags(U4, metadata_missing=1, metadata_gate_ok=0),
        ]
        conn = _conn({"AS has_stale_tags": FakeResult(rows)})
        self.assertEqual(C.backlog(cast(Connection, cast(object, conn)), "pdx"), [U1, U2])
        sql = conn.executed_sql[1]  # [0] is the taxonomy table check
        self.assertIn("x.agreement_uuid IS NOT NULL", sql)
        self.assertIn("a.target_counsel IS NULL", sql)
        self.assertIn("d75eeddb4839a607", sql)

    def test_eligible_gives_a_reason_for_every_agreement_it_does_not_take(self) -> None:
        rows = [
            _flags(U1, counsel_missing=1),  # taken
            _flags(U2),  # all set
            _flags(U3, metadata_missing=1, metadata_gate_ok=0),
            _flags(U4, metadata_missing=1, has_page_text=0),
            _flags(U5, counsel_missing=1, has_counsel_section=0),
            _flags(U6, counsel_missing=1, has_stale_tags=1),
            _flags(U7, has_verified_xml=0, metadata_missing=1),
        ]
        unknown = "abcdef88-8888-8888-8888-88888888888a"
        conn = _conn({"AS has_stale_tags": FakeResult(rows)})
        states = {
            U7: AgreementState(
                agreement_uuid=U7, exists=True, in_pipeline=True, has_latest_xml=True, latest_xml_status="invalid"
            ),
            unknown: AgreementState(agreement_uuid=unknown),
        }
        with patch.object(M, "fetch_states", return_value=states) as fetched:
            skipped = C.eligible(
                cast(Connection, cast(object, conn)), "pdx", [U1, U2, U3, U4, U5, U6, U7, unknown.upper()]
            )
        fetched.assert_called_once()
        self.assertEqual(sorted(fetched.call_args.args[2]), [U7, unknown.upper()])
        self.assertNotIn(U1, skipped)
        self.assertIn("already set", skipped[U2])
        self.assertIn("gated or not paginated", skipped[U3])
        self.assertIn("no front_matter or body page has text", skipped[U4])
        self.assertIn("no notices (counsel) section", skipped[U5])
        self.assertIn("re-tagged after the latest XML", skipped[U6])
        self.assertIn("not verified", skipped[U7])
        self.assertEqual(skipped[unknown.upper()], "unknown agreement uuid")
        self.assertNotIn(unknown, skipped)
        self.assertIn("a.agreement_uuid IN", conn.executed_sql[1])

    def test_eligible_keys_reasons_by_the_uuid_as_given(self) -> None:
        lower = "abcdef11-1111-1111-1111-11111111111a"
        conn = _conn({"AS has_stale_tags": FakeResult([_flags(lower)])})
        skipped = C.eligible(cast(Connection, cast(object, conn)), "pdx", [lower.upper()])
        self.assertEqual(list(skipped), [lower.upper()])
        self.assertIn("already set", skipped[lower.upper()])


class PrepareTests(_TempDir):
    def test_prepare_writes_the_brief_the_inputs_and_the_manifest(self) -> None:
        agreements = [
            {
                "agreement_uuid": U1,
                "url": "https://example.test/ex2-1.htm",
                "filing_date": date(2026, 10, 28),
                "announce_date": None,
                "target": None,
                "acquirer": "First Community Bankshares, Inc.",
                "deal_type": None,
                "target_counsel": None,
                "acquirer_counsel": "Bowles Rice LLP",
            }
        ]
        pages = [
            {"agreement_uuid": U1, "page_order": 0, "label": "front_matter", "processed_page_content": "AGREEMENT AND PLAN OF MERGER"},
            {"agreement_uuid": U1, "page_order": 3, "label": "body", "processed_page_content": "x" * (M.PAGE_CHARS + 50)},
            {"agreement_uuid": U1, "page_order": 4, "label": "body", "processed_page_content": "page four"},
        ]
        # The query returns candidates with their source flags; the first source that
        # found a section wins (etl.utils.notices_sections). No legacy label here, so
        # the two sections with a notices title are used.
        notices = [
            {"agreement_uuid": U1, "section_uuid": "s2", "section_title": "<b>8.7 Notices.</b>",
             "xml_content": "<p>with a copy to:</p> <p>Dinsmore &amp; Shohl LLP</p>",
             "article_order": 8, "section_order": 7, "is_taxonomy": 0, "is_legacy": 0, "is_title": 1},
            {"agreement_uuid": U1, "section_uuid": "s3", "section_title": "Communications",
             "xml_content": "<p>Bowles Rice LLP</p>",
             "article_order": 8, "section_order": 8, "is_taxonomy": 0, "is_legacy": 0, "is_title": 1},
        ]
        conn = _conn(
            {
                "AS has_stale_tags": FakeResult([_flags(U1, metadata_missing=1, counsel_missing=1)]),
                "first_order": FakeResult(pages),
                "AS is_title": FakeResult(notices),
                "SELECT agreement_uuid, url": FakeResult(agreements),
            }
        )
        runtime = fake_runtime(conn)
        lines: list[str] = []
        body = C.prepare(runtime, cast(Connection, cast(object, conn)), [U1], self.rdir, lines.append)

        item = body["items"][U1]
        self.assertEqual(item["filing_date"], "2026-10-28")
        self.assertEqual(item["empty_fields"], ["target", "deal_type", "target_counsel"])
        self.assertTrue(item["announce_date_empty"])
        self.assertTrue(item["needs_metadata"])
        self.assertTrue(item["needs_counsel"])
        self.assertEqual(item["notice_sections"], 2)
        self.assertEqual(lines[-1], "PROGRESS review_metadata_prepare 1/1")

        text = self.rdir.input_path(U1).read_text()
        self.assertIn(f"# {U1}", text)
        self.assertIn("filed 2026-10-28 | https://example.test/ex2-1.htm", text)
        self.assertIn("empty now: target, deal_type, target_counsel; announce_date", text)
        self.assertIn("## page 0 (front_matter)", text)
        self.assertIn("## page 4 (body)", text)
        self.assertNotIn("x" * (M.PAGE_CHARS + 1), text)
        self.assertIn("## section: 8.7 Notices.", text)
        self.assertIn("Dinsmore & Shohl LLP", text)
        self.assertIn("## section: Communications", text)

        brief = self.rdir.brief_path.read_text()
        for deal_type in DEAL_TYPE_ALLOWED:
            self.assertIn(f'"{deal_type}"', brief)
        self.assertNotIn("{{", brief)
        self.assertIn("the acquirer is the SPAC itself", brief)
        self.assertIn("Names at signing", brief)
        self.assertIn("with a copy to", brief)

    def test_an_agreement_without_a_notices_section_says_so(self) -> None:
        agreement = {
            "agreement_uuid": U1, "url": None, "filing_date": None, "announce_date": date(2026, 1, 1),
            "target": None, "acquirer": None, "deal_type": None, "target_counsel": "A LLP", "acquirer_counsel": "B LLP",
        }
        conn = _conn(
            {
                "AS has_stale_tags": FakeResult([_flags(U1, metadata_missing=1)]),
                "first_order": FakeResult([]),
                "AS is_title": FakeResult([]),
                "SELECT agreement_uuid, url": FakeResult([agreement]),
            }
        )
        body = C.prepare(fake_runtime(conn), cast(Connection, cast(object, conn)), [U1], self.rdir, lambda _s: None)
        self.assertIsNone(body["items"][U1]["filing_date"])
        self.assertFalse(body["items"][U1]["announce_date_empty"])
        self.assertFalse(body["items"][U1]["needs_counsel"])
        text = self.rdir.input_path(U1).read_text()
        self.assertIn("filed unknown | no URL", text)
        self.assertIn("(no notices section found)", text)


class ValidateTests(unittest.TestCase):
    def _ok(self, output: Any, manifest: dict[str, Any] | None = None) -> tuple[Any, list[str]]:
        return C.validate_one(U1, output, manifest or _manifest())

    def _bad(self, output: Any, manifest: dict[str, Any] | None = None) -> str:
        with self.assertRaises(ValueError) as caught:
            _ = C.validate_one(U1, output, manifest or _manifest())
        return str(caught.exception)

    def test_a_good_output_becomes_the_pipeline_params(self) -> None:
        judgment, notes = self._ok(_output())
        self.assertEqual(
            judgment,
            {
                "metadata": {
                    "target": "Main Street Financial Services Corp.",
                    "acquirer": "First Community Bankshares, Inc.",
                    "deal_type": "merger",
                },
                "counsel": {"target_counsel": "Dinsmore & Shohl LLP", "acquirer_counsel": "Bowles Rice LLP"},
                "agreement_date": "2026-10-27",
            },
        )
        self.assertEqual(notes, [])

    def test_notes_key_is_optional_and_nulls_are_fine(self) -> None:
        output = {k: None for k in M.OUTPUT_KEYS}
        judgment, _ = self._ok(output)
        self.assertEqual(judgment["metadata"], {"target": None, "acquirer": None, "deal_type": None})
        self.assertIsNone(judgment["agreement_date"])

    def test_not_an_object(self) -> None:
        self.assertIn("one JSON object", self._bad(["target"]))

    def test_missing_and_unknown_keys(self) -> None:
        output = _output(evidence="quote")
        del output["acquirer_counsel"]
        message = self._bad(output)
        self.assertIn("missing keys: acquirer_counsel", message)
        self.assertIn("unknown keys: evidence", message)

    def test_values_must_be_strings_or_null(self) -> None:
        message = self._bad(_output(target=["A"], agreement_date=20261027, notes=1))
        self.assertIn("target: must be a string or null, not list", message)
        self.assertIn("agreement_date: must be a string or null, not int", message)
        self.assertIn("notes: must be a string or null", message)

    def test_deal_type_outside_the_pipeline_set_is_rejected(self) -> None:
        self.assertIn("deal_type must be one of", self._bad(_output(deal_type="Merger")))
        self.assertIn("deal_type must be one of", self._bad(_output(deal_type="reverse_triangular_merger")))

    def test_every_allowed_deal_type_passes(self) -> None:
        for deal_type in DEAL_TYPE_ALLOWED:
            judgment, _ = self._ok(_output(deal_type=deal_type))
            self.assertEqual(judgment["metadata"]["deal_type"], deal_type)

    def test_agreement_date_must_parse(self) -> None:
        for bad in ("2026-13-01", "October 27, 2026", "2026-10-27T00:00:00", "26-10-27"):
            with self.subTest(bad=bad):
                self.assertIn("agreement_date", self._bad(_output(agreement_date=bad)))

    def test_agreement_date_outside_the_window_is_noted_not_rejected(self) -> None:
        _, notes = self._ok(_output(agreement_date="2024-01-02"))
        self.assertTrue(any("outside 0 to 400" in n for n in notes))
        _, notes = self._ok(_output(agreement_date="2026-12-04"))
        self.assertTrue(any("-1 days before" in n for n in notes))
        _, notes = self._ok(_output(agreement_date="2025-10-29"))  # 400 days before 2026-12-03
        self.assertEqual(notes, [])
        _, notes = self._ok(_output(), _manifest(filing_date=None))
        self.assertTrue(any("no filing date" in n for n in notes))

    def test_blank_strings_become_null_and_spaces_are_trimmed(self) -> None:
        judgment, notes = self._ok(_output(target="  Main Street Corp. ", acquirer_counsel="   "))
        self.assertEqual(judgment["metadata"]["target"], "Main Street Corp.")
        self.assertIsNone(judgment["counsel"]["acquirer_counsel"])
        self.assertTrue(any("removed spaces" in n for n in notes))

    def test_a_name_longer_than_the_column_is_rejected(self) -> None:
        self.assertIn("the column holds 2048", self._bad(_output(acquirer="A" * 2049)))

    def test_values_for_fields_already_set_are_noted(self) -> None:
        _, notes = self._ok(_output(), _manifest(empty_fields=["acquirer_counsel"]))
        self.assertIn("already set, not used: target, acquirer, deal_type, target_counsel", notes)

    def test_placeholders_are_rejected_in_every_field(self) -> None:
        for key in M.OUTPUT_KEYS:
            for junk in ("N/A", "none", "Unknown", "not stated", "In-House", "-", "TBD", "null"):
                with self.subTest(key=key, junk=junk):
                    self.assertIn("placeholder", self._bad(_output(**{key: junk})))
        _, notes = self._ok(_output(notes="none"))
        self.assertEqual(notes, [])

    def test_counsel_firm_count_and_length_are_capped(self) -> None:
        nine = "; ".join(f"Firm {i} LLP" for i in range(9))
        self.assertIn("9 firms, the limit is 8", self._bad(_output(target_counsel=nine)))
        eight = "; ".join(f"Firm {i} LLP" for i in range(8))
        judgment, _ = self._ok(_output(target_counsel=eight))
        self.assertEqual(judgment["counsel"]["target_counsel"], eight)
        long_firm = "A" * 513 + " LLP"
        self.assertIn("the limit is 512", self._bad(_output(acquirer_counsel=long_firm)))
        self.assertIn("placeholder", self._bad(_output(acquirer_counsel="Wachtell LLP; N/A")))

    def test_agreement_uuid_key_must_match_the_file(self) -> None:
        judgment, _ = self._ok(_output(agreement_uuid=U1.upper()))
        self.assertNotIn("agreement_uuid", judgment)
        self.assertIn("does not match the file name", self._bad(_output(agreement_uuid=U2)))
        self.assertIn("agreement_uuid: must be a string", self._bad(_output(agreement_uuid=1)))

    def test_values_for_a_request_the_agreement_was_not_selected_for_are_noted(self) -> None:
        _, notes = self._ok(_output(), _manifest(needs_metadata=False))
        self.assertIn(
            "not used: target, acquirer, deal_type (the agreement was not selected for the metadata request)", notes
        )
        _, notes = self._ok(_output(), _manifest(needs_counsel=False))
        self.assertTrue(any("not selected for the counsel request" in n for n in notes))

    def test_whatever_the_pipeline_builders_reject_is_rejected(self) -> None:
        with patch.object(M, "build_offline_update_params", side_effect=TypeError("target must be a string or null.")):
            self.assertIn("metadata: target must be a string", self._bad(_output()))
        with patch.object(M, "build_offline_counsel_update_params", side_effect=ValueError("bad counsel")):
            self.assertIn("counsel: bad counsel", self._bad(_output()))


def _current(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "agreement_uuid": U1,
        "filing_date": date(2026, 12, 3),
        "announce_date": None,
        "target": None,
        "acquirer": "First Community Bankshares, Inc.",
        "deal_type": None,
        "target_counsel": None,
        "acquirer_counsel": "Bowles Rice LLP",
    }
    row.update(overrides)
    return row


def _judgment(**overrides: Any) -> dict[str, Any]:
    judgment, _ = C.validate_one(U1, _output(**overrides), _manifest())
    return judgment


class ApplyTests(unittest.TestCase):
    def _apply_conn(
        self, current: dict[str, Any], *, rowcount: int = 1, flags: dict[str, Any] | None = None
    ) -> RecordingConnection:
        return _conn(
            {
                "AS has_stale_tags": FakeResult([flags or _flags(U1, metadata_missing=1, counsel_missing=1)]),
                "FOR UPDATE": FakeResult([current]),
                "agent_review_log": FakeResult(),
                "target = COALESCE(target, :target)": FakeResult(rowcount=rowcount),
                "target_counsel = COALESCE(target_counsel, :target_counsel)": FakeResult(rowcount=rowcount),
                "SET announce_date = :announce_date": FakeResult(rowcount=1),
            }
        )

    def _run(
        self, conn: RecordingConnection, judgment: dict[str, Any]
    ) -> tuple[str, ReviewLog, MagicMock, MagicMock]:
        runtime = fake_runtime(conn)
        log = ReviewLog(
            cast(Connection, cast(object, conn)), "pdx", contract="metadata", provider="agent", run_tag="t", source_dir="/r"
        )
        with patch.object(M, "refresh_latest_sections_search", return_value=1) as refresh, patch(
            "etl.defs.i_tx_metadata_asset._sync_counsel_mappings"
        ) as sync:
            outcome = C.apply_one(runtime, cast(Connection, cast(object, conn)), U1, judgment, _manifest(), log)
        return outcome, log, refresh, sync

    def test_apply_runs_the_pipeline_sql_logs_and_syncs_counsel(self) -> None:
        conn = self._apply_conn(_current())
        outcome, log, refresh, sync = self._run(conn, _judgment())
        self.assertEqual(outcome, "set target, deal_type, target_counsel, announce_date")

        log_rows = [p for s, p in conn.executed if "agent_review_log" in s]
        self.assertEqual(len(log_rows), 1)
        self.assertEqual(log.rows_written, 1)
        self.assertEqual(log_rows[0]["target_table"], "agreements")
        self.assertEqual(log_rows[0]["target_key"], U1)
        self.assertEqual(
            json.loads(log_rows[0]["before_json"]),
            {"target": None, "deal_type": None, "target_counsel": None, "announce_date": None},
        )
        self.assertEqual(
            json.loads(log_rows[0]["after_json"]),
            {
                "target": "Main Street Financial Services Corp.",
                "deal_type": "merger",
                "target_counsel": "Dinsmore & Shohl LLP",
                "announce_date": "2026-10-27",
            },
        )

        meta = [(s, p) for s, p in conn.executed if "target = COALESCE(target, :target)" in s]
        self.assertEqual(len(meta), 1)
        self.assertIn("UPDATE pdx.agreements", meta[0][0])
        self.assertEqual(
            meta[0][1],
            {
                "uuid": U1,
                "target": "Main Street Financial Services Corp.",
                "acquirer": "First Community Bankshares, Inc.",
                "deal_type": "merger",
            },
        )
        counsel = [p for s, p in conn.executed if "target_counsel = COALESCE" in s]
        self.assertEqual(
            counsel, [{"uuid": U1, "target_counsel": "Dinsmore & Shohl LLP", "acquirer_counsel": "Bowles Rice LLP"}]
        )
        announce = [(s, p) for s, p in conn.executed if "SET announce_date" in s]
        self.assertIn("announce_date IS NULL", announce[0][0])
        self.assertEqual(announce[0][1], {"uuid": U1, "announce_date": "2026-10-27"})
        refresh.assert_called_once()
        self.assertEqual(refresh.call_args.args[1:], ("pdx", [U1]))

        sync.assert_called_once()
        kwargs = sync.call_args.kwargs
        self.assertEqual(kwargs["agreement_uuids"], [U1])
        self.assertEqual(kwargs["agreements_table"], "pdx.agreements")
        with kwargs["engine"].begin() as inner:
            self.assertIs(inner, conn)

    def test_announce_date_is_set_at_400_days_and_not_at_401(self) -> None:
        conn = self._apply_conn(_current())
        outcome, _, _, _ = self._run(conn, _judgment(agreement_date="2025-10-29"))
        self.assertIn("announce_date", outcome)
        conn = self._apply_conn(_current())
        outcome, _, _, _ = self._run(conn, _judgment(agreement_date="2025-10-28"))
        self.assertNotIn("announce_date", outcome)
        self.assertFalse(any("SET announce_date" in s for s in conn.executed_sql))

    def test_announce_date_is_not_set_after_filing_or_over_a_stored_date(self) -> None:
        conn = self._apply_conn(_current())
        outcome, _, _, _ = self._run(conn, _judgment(agreement_date="2026-12-04"))
        self.assertNotIn("announce_date", outcome)
        conn = self._apply_conn(_current(announce_date=date(2026, 10, 1)))
        outcome, _, _, _ = self._run(conn, _judgment())
        self.assertNotIn("announce_date", outcome)
        conn = self._apply_conn(_current(filing_date=None))
        outcome, _, _, _ = self._run(conn, _judgment())
        self.assertNotIn("announce_date", outcome)

    def test_no_counsel_change_means_no_counsel_sync(self) -> None:
        conn = self._apply_conn(_current(target_counsel="Kept LLP"))
        outcome, _, _, sync = self._run(conn, _judgment())
        self.assertNotIn("counsel", outcome)
        sync.assert_not_called()

    def test_nothing_to_change_skips(self) -> None:
        full = _current(
            target="T", deal_type="merger", target_counsel="A LLP", announce_date=date(2026, 10, 27)
        )
        conn = self._apply_conn(full)
        with self.assertRaisesRegex(SkipApply, "^all fields already set$"):
            _ = self._run(conn, _judgment())
        self.assertFalse(any("agent_review_log" in s or "UPDATE pdx" in s for s in conn.executed_sql))
        conn = self._apply_conn(_current(announce_date=date(2026, 1, 1)))
        nulls = _judgment(target=None, deal_type=None, target_counsel=None)
        with self.assertRaisesRegex(SkipApply, "left null by the judgment"):
            _ = self._run(conn, nulls)

    def test_a_deleted_agreement_skips(self) -> None:
        conn = _conn({"AS has_stale_tags": FakeResult([]), "FOR UPDATE": FakeResult([])})
        with self.assertRaisesRegex(SkipApply, "no longer exists"):
            _ = self._run(conn, _judgment())

    def test_the_real_counsel_sync_runs_on_the_same_connection(self) -> None:
        current = _current()
        synced = {"target_counsel": "Dinsmore & Shohl LLP", "acquirer_counsel": "Bowles Rice LLP"}
        conn = _conn(
            {
                "AS has_stale_tags": FakeResult([_flags(U1, metadata_missing=1, counsel_missing=1)]),
                "FOR UPDATE": FakeResult([current]),
                "agent_review_log": FakeResult(),
                "target = COALESCE(target, :target)": FakeResult(rowcount=1),
                "target_counsel = COALESCE(target_counsel, :target_counsel)": FakeResult(rowcount=1),
                "SET announce_date": FakeResult(rowcount=1),
                "information_schema.tables": FakeResult([("counsel",), ("agreement_counsel",)]),
                "(target_counsel IS NOT NULL AND TRIM(target_counsel) <> '')": FakeResult(
                    [{"agreement_uuid": U1, **synced}]
                ),
                "SELECT counsel_id, canonical_name, canonical_name_normalized": FakeResult([]),
                "DELETE FROM pdx.agreement_counsel": FakeResult(),
                "INSERT INTO pdx.counsel": FakeResult(lastrowid=7),
                "INSERT INTO pdx.agreement_counsel": FakeResult(),
            }
        )
        runtime = fake_runtime(conn)
        log = ReviewLog(
            cast(Connection, cast(object, conn)), "pdx", contract="metadata", provider="agent", run_tag="t", source_dir="/r"
        )
        with patch.object(M, "refresh_latest_sections_search", return_value=1):
            _ = C.apply_one(runtime, cast(Connection, cast(object, conn)), U1, _judgment(), _manifest(), log)
        mappings = [p for s, p in conn.executed if "INSERT INTO pdx.agreement_counsel" in s]
        self.assertEqual(len(mappings), 1)
        self.assertEqual({row["side"] for row in mappings[0]}, {"target", "acquirer"})

    def test_check_one_reports_without_writing(self) -> None:
        flags = FakeResult([_flags(U1, metadata_missing=1, counsel_missing=1)])
        conn = _conn({"AS has_stale_tags": flags, "FROM pdx.agreements": FakeResult([_current()])})
        message = C.check_one(fake_runtime(conn), cast(Connection, cast(object, conn)), U1, _judgment(), _manifest())
        self.assertEqual(message, "would set target, deal_type, target_counsel, announce_date")
        self.assertEqual(len(conn.executed_sql), 3)  # table check, flags, current row
        self.assertFalse(any("FOR UPDATE" in s or "UPDATE pdx" in s for s in conn.executed_sql))
        full = _current(target="T", deal_type="merger", target_counsel="A", announce_date=date(2026, 1, 1))
        conn = _conn({"AS has_stale_tags": flags, "FROM pdx.agreements": FakeResult([full])})
        with self.assertRaises(SkipApply):
            _ = C.check_one(fake_runtime(conn), cast(Connection, cast(object, conn)), U1, _judgment(), _manifest())


class ApplyRecheckTests(ApplyTests):
    """Apply writes only the field groups the agreement qualifies for now."""

    def test_counsel_only_agreement_never_gets_metadata_or_announce_date(self) -> None:
        flags = _flags(U1, metadata_missing=1, metadata_gate_ok=0, counsel_missing=1)
        conn = self._apply_conn(_current(), flags=flags)
        outcome, log, _, sync = self._run(conn, _judgment())
        self.assertEqual(outcome, "set target_counsel")
        self.assertFalse(any("target = COALESCE(target, :target)" in s for s in conn.executed_sql))
        self.assertFalse(any("SET announce_date" in s for s in conn.executed_sql))
        self.assertTrue(any("target_counsel = COALESCE" in s for s in conn.executed_sql))
        logged = [p for s, p in conn.executed if "agent_review_log" in s]
        self.assertEqual(json.loads(logged[0]["after_json"]), {"target_counsel": "Dinsmore & Shohl LLP"})
        self.assertEqual(log.rows_written, 1)
        sync.assert_called_once()

    def test_metadata_only_agreement_never_gets_counsel(self) -> None:
        flags = _flags(U1, metadata_missing=1, counsel_missing=1, has_stale_tags=1)
        conn = self._apply_conn(_current(), flags=flags)
        outcome, _, _, sync = self._run(conn, _judgment())
        self.assertEqual(outcome, "set target, deal_type, announce_date")
        self.assertFalse(any("target_counsel = COALESCE" in s for s in conn.executed_sql))
        sync.assert_not_called()

    def test_an_agreement_that_no_longer_qualifies_skips(self) -> None:
        flags = _flags(U1, metadata_missing=1, metadata_gate_ok=0, counsel_missing=1, has_counsel_section=0)
        conn = self._apply_conn(_current(), flags=flags)
        with self.assertRaisesRegex(SkipApply, "no longer qualifies"):
            _ = self._run(conn, _judgment())
        self.assertFalse(any("agent_review_log" in s or "UPDATE pdx" in s for s in conn.executed_sql))


class _FakeResponses:
    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        self.answers: dict[str, dict[str, Any]] = answers
        self.bodies: list[dict[str, Any]] = []

    def create(self, **body: Any) -> SimpleNamespace:
        self.bodies.append(body)
        kind = body["text"]["format"]["name"]
        return SimpleNamespace(output_text=json.dumps(self.answers[kind]))


class JudgeBilledTests(_TempDir):
    def _judge_conn(self) -> RecordingConnection:
        return _conn(
            {
                "candidate_pages": FakeResult(
                    [
                        {"agreement_uuid": U1, "page_order": 0, "page_text": "AGREEMENT AND PLAN OF MERGER"},
                        {"agreement_uuid": U1, "page_order": 3, "page_text": "by and between ..."},
                    ]
                ),
                "SELECT agreement_uuid, target, acquirer FROM": FakeResult(
                    [
                        {"agreement_uuid": U1, "target": None, "acquirer": None},
                        {"agreement_uuid": U2, "target": "T Corp.", "acquirer": "A Corp."},
                    ]
                ),
                "AS is_title": FakeResult(
                    [
                        {"agreement_uuid": U1, "section_uuid": "s1", "xml_content": "<p>with a copy to Firm A LLP</p>",
                         "section_title": "Notices", "article_order": 9, "section_order": 1,
                         "is_taxonomy": 0, "is_legacy": 1, "is_title": 1},
                        {"agreement_uuid": U2, "section_uuid": "s2", "xml_content": "<p>Firm C LLP</p>",
                         "section_title": "Notices", "article_order": 9, "section_order": 1,
                         "is_taxonomy": 0, "is_legacy": 1, "is_title": 1},
                    ]
                ),
            }
        )

    def test_judge_writes_the_same_format_and_skips_existing_outputs(self) -> None:
        manifest = {
            "contract": "metadata",
            "items": {
                U1: {"needs_metadata": True, "needs_counsel": True},
                U2: {"needs_metadata": False, "needs_counsel": True},
                U3: {"needs_metadata": True, "needs_counsel": False},
            },
        }
        existing = {"already": "here"}
        _ = self.rdir.output_path(U3).write_text(json.dumps(existing))
        responses = _FakeResponses(
            {
                "offline_tx_metadata": {"target": "Target Inc.", "acquirer": "Buyer Corp.", "deal_type": "merger"},
                "offline_tx_counsel": {"target_counsel": " Firm A LLP ", "acquirer_counsel": None},
            }
        )
        client = SimpleNamespace(responses=responses)
        conn = self._judge_conn()
        with patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=client):
            provider = C.judge_billed(fake_runtime(conn), self.rdir, manifest, lambda _s: None)

        self.assertEqual(provider, "billed:gpt-5.4-mini")
        self.assertEqual(provider, C.billed_label(fake_runtime(RecordingConnection())))
        self.assertEqual(json.loads(self.rdir.output_path(U3).read_text()), existing)
        out1 = json.loads(self.rdir.output_path(U1).read_text())
        self.assertEqual(
            {k: out1[k] for k in M.OUTPUT_KEYS},
            {
                "target": "Target Inc.",
                "acquirer": "Buyer Corp.",
                "deal_type": "merger",
                "target_counsel": "Firm A LLP",
                "acquirer_counsel": None,
                "agreement_date": None,
            },
        )
        self.assertIn("billed:gpt-5.4-mini", out1["notes"])
        self.assertEqual(out1["agreement_uuid"], U1)
        # The output passes this contract's own validation.
        _ = C.validate_one(U1, out1, _manifest())
        out2 = json.loads(self.rdir.output_path(U2).read_text())
        self.assertIsNone(out2["target"])
        self.assertEqual(out2["target_counsel"], "Firm A LLP")

        kinds = [b["text"]["format"]["name"] for b in responses.bodies]
        self.assertEqual(kinds, ["offline_tx_metadata", "offline_tx_counsel", "offline_tx_counsel"])
        self.assertTrue(all(b["model"] == "gpt-5.4-mini" for b in responses.bodies))
        # The counsel prompt for U1 uses the names the metadata request just gave.
        self.assertIn("Target name: Target Inc.", responses.bodies[1]["input"][0]["content"])
        self.assertIn("Acquirer name: A Corp.", responses.bodies[2]["input"][0]["content"])
        pages_sql = [p for s, p in conn.executed if "candidate_pages" in s]
        self.assertEqual(pages_sql[0]["agreement_uuids"], (U1, U2))

    def test_billed_label_builds_no_client_and_reads_nothing(self) -> None:
        conn = RecordingConnection()
        with patch("etl.defs.i_tx_metadata_asset._oai_client") as client:
            self.assertEqual(C.billed_label(fake_runtime(conn)), "billed:gpt-5.4-mini")
        client.assert_not_called()
        self.assertEqual(conn.executed, [])

    def test_judge_refuses_while_billed_providers_are_off(self) -> None:
        billed.reset()
        self.addCleanup(billed.reset)
        clean = {
            k: v for k, v in os.environ.items() if k not in ("PANDECTS_ALLOW_BILLED_PROVIDERS", "OPENAI_API_KEY")
        }
        conn = self._judge_conn()
        manifest = {"contract": "metadata", "items": {U1: {"needs_metadata": True, "needs_counsel": True}}}
        with patch.dict(os.environ, {**clean, "OPENAI_API_KEY": "k"}, clear=True):
            with self.assertRaises(BilledProvidersDisabled):
                _ = C.judge_billed(fake_runtime(conn), self.rdir, manifest, lambda _s: None)
        self.assertEqual(conn.executed, [])
        self.assertFalse(self.rdir.output_path(U1).exists())


class ContractShapeTests(unittest.TestCase):
    def test_contract_attributes(self) -> None:
        self.assertEqual(C.name, "metadata")
        self.assertTrue(C.has_billed_provider)
        self.assertEqual(C.next_steps, ())
        self.assertIsNone(C.gate)


if __name__ == "__main__":
    _ = unittest.main()
