# pyright: reportAny=false
import dataclasses
import io
import json
import unittest
from contextlib import redirect_stdout
from typing import Any
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection

from etl.agent import cli
from etl.agent.state import AgreementState
from etl.agent.status import GATES, POSITION_ORDER, build_status, position_of, status_lines


def _state(uuid: str = "a", **values: Any) -> AgreementState:
    base: dict[str, Any] = {"agreement_uuid": uuid, "exists": True, "in_pipeline": True, "paginated": True}
    base.update(values)
    return AgreementState(**base)


_PAGES: dict[str, Any] = {"page_count": 40, "body_page_count": 30}
_TAGGED: dict[str, Any] = {**_PAGES, "tagged_body_page_count": 30}
_XML: dict[str, Any] = {**_TAGGED, "has_latest_xml": True}

_CASES: dict[str, AgreementState] = {
    "invalid_agreement": _state(in_pipeline=False, status="invalid"),
    "gate:validity": _state(agreement_is_gated=True),
    "gate:pagination": _state(paginated=False, agreement_is_gated=True),
    "waiting:pre_processing": _state(),
    "gate:page_review": _state(**_PAGES, page_is_gated=True, review_flagged_pages=40, pages_without_gold_label=40),
    "waiting:tagging": _state(**_PAGES, tagged_body_page_count=12),
    "waiting:xml_build": _state(**_TAGGED),
    "waiting:xml_verify": _state(**_XML),
    "waiting:post_repair_verify": _state(**_XML, latest_xml_ai_repair_attempted=True),
    "retired_xml": _state(
        **_XML, latest_xml_status="invalid", latest_xml_reason_code="superseded_version", xml_is_retired=True
    ),
    "gate:invalid_xml": _state(**_XML, latest_xml_status="invalid", latest_xml_reason_code="section_non_sequential"),
    "waiting:sections": _state(**_XML, latest_xml_status="verified"),
    "processed": _state(**_XML, latest_xml_status="verified", latest_section_count=90),
}


class PositionTests(unittest.TestCase):
    def test_every_position_has_a_case(self) -> None:
        self.assertEqual(set(_CASES), set(POSITION_ORDER))
        for expected, state in _CASES.items():
            with self.subTest(position=expected):
                self.assertEqual(position_of(state), expected)

    def test_stale_tags_send_a_verified_agreement_back_to_xml_build(self) -> None:
        state = _state(**_XML, latest_xml_status="verified", latest_section_count=90, has_stale_body_tags=True)
        self.assertEqual(position_of(state), "waiting:xml_build")

    def test_stale_tags_do_not_send_a_retired_xml_back_to_xml_build(self) -> None:
        state = dataclasses.replace(_CASES["retired_xml"], has_stale_body_tags=True)
        self.assertEqual(position_of(state), "retired_xml")

    def test_a_page_gate_on_a_fully_tagged_agreement_holds_nothing(self) -> None:
        # The gate matters only while body pages are untagged.
        state = _state(**_XML, latest_xml_status="verified", latest_section_count=90, page_is_gated=True)
        self.assertEqual(position_of(state), "processed")

    def test_an_unknown_uuid_is_not_counted_as_work(self) -> None:
        self.assertEqual(position_of(AgreementState("ghost")), "invalid_agreement")


def _conn() -> RecordingConnection:
    def respond(sql: str, _params: object) -> FakeResult:
        if "xml_status_reasons" in sql:
            return FakeResult(
                [
                    {"agreement_uuid": "gate:invalid_xml", "reason_code": "section_non_sequential", "n": 1},
                    {"agreement_uuid": "gate:invalid_xml", "reason_code": "section_title_invalid_numbering", "n": 3},
                ]
            )
        if "agreement_dedupe_review" in sql:
            return FakeResult(
                [
                    {"review_id": 1, "new_agreement_uuid": "processed", "existing_agreement_uuid": "elsewhere", "reason": "cover conflict", "new_exists": 1, "existing_exists": 1, "new_status": "verified", "existing_status": "verified"},
                    {"review_id": 2, "new_agreement_uuid": "x", "existing_agreement_uuid": "y", "reason": "other", "new_exists": 1, "existing_exists": 1, "new_status": None, "existing_status": "verified"},
                    {"review_id": 3, "new_agreement_uuid": "processed", "existing_agreement_uuid": "gone", "reason": "other", "new_exists": 1, "existing_exists": 0, "new_status": "verified", "existing_status": None},
                    {"review_id": 4, "new_agreement_uuid": "processed", "existing_agreement_uuid": "bad", "reason": "other", "new_exists": 1, "existing_exists": 1, "new_status": "invalid", "existing_status": "invalid"},
                ]
            )
        if "AS details_open" in sql:
            return FakeResult(
                [
                    {"agreement_uuid": "processed", "metadata": 0, "has_verified_xml": 1, "details_open": 1, "has_context": 1},
                    {"agreement_uuid": "elsewhere", "metadata": 0, "has_verified_xml": 1, "details_open": 1, "has_context": 1},
                ]
            )
        if "pipeline_runs" in sql:
            return FakeResult([{"run_id": 9, "status": "SUCCEEDED", "last_pulled_to": "2026-12-11"}])
        if "information_schema.TABLES" in sql:
            return FakeResult([])  # the taxonomy tables do not exist yet
        raise AssertionError(f"unexpected SQL: {sql}")

    return RecordingConnection(respond)


def _build(uuids: list[str] | None) -> tuple[dict[str, Any], RecordingConnection]:
    states = {name: dataclasses.replace(state, agreement_uuid=name) for name, state in _CASES.items()}
    conn = _conn()
    with patch("etl.agent.status.fetch_states", return_value=states):
        status = build_status(conn, "pdx", uuids)  # pyright: ignore[reportArgumentType]
    return status, conn


class BuildStatusTests(unittest.TestCase):
    def test_positions_add_up_and_each_gate_gives_reasons(self) -> None:
        status, _ = _build(sorted(_CASES))
        counts = status["counts"]
        self.assertEqual(sum(counts["positions"].values()), counts["agreements"])
        self.assertEqual(counts["gates"], {"validity": 1, "pagination": 1, "page_review": 1, "few_body_pages": 0, "invalid_xml": 1, "deal_details": 1, "duplicates": 1})
        gates = status["gates"]
        self.assertEqual(set(gates), set(GATES))
        self.assertIn("status is NULL", gates["validity"]["items"]["gate:validity"])
        self.assertIn("pagination gate", gates["pagination"]["items"]["gate:pagination"])
        self.assertIn("40 of 40 pages have no gold label", gates["page_review"]["items"]["gate:page_review"])
        # Most frequent reason code first.
        self.assertEqual(
            gates["invalid_xml"]["items"]["gate:invalid_xml"],
            "section_title_invalid_numbering x3, section_non_sequential x1",
        )
        self.assertIn("never researched", gates["deal_details"]["items"]["processed"])
        for gate in gates.values():
            self.assertTrue(gate["what"] and gate["next"])

    def test_deal_details_reads_the_scope_or_the_whole_backlog(self) -> None:
        _, scoped = _build(sorted(_CASES))
        sql = next(s for s in scoped.executed_sql if "AS details_open" in s)
        self.assertIn("a.agreement_uuid IN", sql)
        everything, conn = _build(None)
        sql = next(s for s in conn.executed_sql if "AS details_open" in s)
        self.assertNotIn("a.agreement_uuid IN", sql)
        self.assertIn("x.agreement_uuid IS NOT NULL", sql)
        # Only processed agreements of the scope are listed, never one outside it.
        self.assertEqual(list(everything["gates"]["deal_details"]["items"]), ["processed"])

    def test_duplicate_pairs_are_limited_to_the_scope(self) -> None:
        scoped, _ = _build(sorted(_CASES))
        self.assertEqual([pair["review_id"] for pair in scoped["gates"]["duplicates"]["pairs"]], [1, 3, 4])
        everything, _ = _build(None)
        self.assertEqual([pair["review_id"] for pair in everything["gates"]["duplicates"]["pairs"]], [1, 2, 3, 4])

    def test_moot_duplicate_pairs_are_flagged_and_not_counted(self) -> None:
        status, _ = _build(None)
        gate = status["gates"]["duplicates"]
        self.assertEqual((gate["count"], gate["moot"]), (2, 2))
        self.assertEqual(
            {pair["review_id"]: pair["moot"] for pair in gate["pairs"]},
            {1: None, 2: None, 3: "one side no longer exists", 4: "both sides are invalid agreements"},
        )

    def test_a_hand_retired_xml_is_not_sent_to_repair(self) -> None:
        status, _ = _build(sorted(_CASES))
        self.assertNotIn("retired_xml", status["gates"]["invalid_xml"]["items"])
        self.assertEqual(status["retired_xml"], {"retired_xml": "superseded_version"})

    def test_too_few_body_pages_is_its_own_gate(self) -> None:
        few = _state("few", page_count=6, body_page_count=2, page_is_gated=True, review_flagged_pages=6)
        with patch("etl.agent.status.fetch_states", return_value={"few": few}):
            status = build_status(_conn(), "pdx", ["few"])  # pyright: ignore[reportArgumentType]
        self.assertEqual(status["counts"]["positions"]["gate:page_review"], 1)
        self.assertEqual(status["gates"]["page_review"]["items"], {})
        self.assertIn("only 2 body pages", status["gates"]["few_body_pages"]["items"]["few"])

    def test_progress_lines_are_emitted(self) -> None:
        lines: list[str] = []
        with patch("etl.agent.status.fetch_states", return_value={}):
            _ = build_status(_conn(), "pdx", [], lines.append)  # pyright: ignore[reportArgumentType]
        self.assertEqual(lines, [f"PROGRESS status {n}/3" for n in range(4)])

    def test_only_selects_are_issued(self) -> None:
        _, conn = _build(sorted(_CASES))
        self.assertTrue(conn.executed_sql)
        for sql in conn.executed_sql:
            self.assertTrue(sql.lstrip().upper().startswith("SELECT"), sql)

    def test_text_lines_name_the_next_step_only_for_a_gate_that_holds_something(self) -> None:
        status, _ = _build(sorted(_CASES))
        status["counts"]["gates"]["validity"] = 0
        lines = status_lines(status)
        self.assertIn("STATUS gate validity 0", lines)
        self.assertTrue(any(line.startswith("STATUS gate page_review 1 | next: review contract `page-labels`") for line in lines))
        self.assertIn("STATUS staging last_pulled_to 2026-12-11 (SUCCEEDED)", lines)


class TaxonomyCoverageTests(unittest.TestCase):
    def test_without_the_tables_every_processed_agreement_is_owed(self) -> None:
        status, _ = _build(sorted(_CASES))
        self.assertEqual(status["counts"]["taxonomy_owed"], 1)
        self.assertIn("processed", status["taxonomy"]["owed"])
        self.assertIn("20261216_taxonomy_labels.sql", status["taxonomy"]["message"])
        self.assertTrue(any(line.startswith("STATUS taxonomy owed 1 (out of scope 0) | next:") for line in status_lines(status)))

    def test_out_of_scope_agreements_are_listed_apart(self) -> None:
        states = {name: dataclasses.replace(state, agreement_uuid=name) for name, state in _CASES.items()}
        with patch("etl.agent.status.fetch_states", return_value=states):
            status = build_status(_conn(), "pdx", sorted(_CASES), out_of_scope={"PROCESSED"})  # pyright: ignore[reportArgumentType]
        self.assertEqual(status["counts"]["taxonomy_owed"], 0)
        self.assertEqual(status["taxonomy"]["out_of_scope"], ["processed"])

    def test_labels_count_only_while_the_served_sections_are_unchanged(self) -> None:
        from etl.agent.taxonomy import taxonomy_coverage
        from etl.domain.taxonomy_labels import sections_sha256

        def respond(sql: str, _params: object) -> FakeResult:
            if "information_schema.TABLES" in sql:
                return FakeResult([(t,) for t in ("taxonomy_nodes", "section_taxonomy_labels", "taxonomy_labeled_agreements")])
            if "taxonomy_labeled_agreements" in sql:
                return FakeResult(
                    [
                        {"agreement_uuid": "same", "sections_sha256": sections_sha256(["s1", "s2"])},
                        {"agreement_uuid": "moved", "sections_sha256": sections_sha256(["s1"])},
                    ]
                )
            if "FROM pdx.sections" in sql:
                return FakeResult(
                    [
                        {"agreement_uuid": "same", "section_uuid": "s1", "version": 2},
                        {"agreement_uuid": "same", "section_uuid": "s2", "version": 2},
                        {"agreement_uuid": "moved", "section_uuid": "s9", "version": 3},
                    ]
                )
            raise AssertionError(sql)

        coverage = taxonomy_coverage(RecordingConnection(respond), "pdx", ["same", "moved", "new"], set())  # pyright: ignore[reportArgumentType]
        self.assertEqual(
            coverage["owed"],
            {"moved": "the served sections changed after the labels were loaded", "new": "no taxonomy labels"},
        )
        self.assertEqual(coverage["labeled"], 1)


class StatusCommandTests(unittest.TestCase):
    def test_the_session_is_read_only_and_the_result_is_json(self) -> None:
        conn = RecordingConnection(lambda sql, _params: FakeResult() if "READ ONLY" in sql else None)
        canned = {"command": "status", "counts": {"agreements": 0, "positions": {}, "gates": {}}}
        out = io.StringIO()
        with (
            patch.object(cli, "build_runtime", return_value=fake_runtime(conn)),
            patch("etl.agent.status.build_status", return_value=canned) as build,
            redirect_stdout(out),
        ):
            code = cli.main(["status", "--uuids", "b,a"])
        self.assertEqual(code, cli.EXIT_OK)
        self.assertEqual(conn.executed_sql, ["SET SESSION TRANSACTION READ ONLY"])
        self.assertEqual(build.call_args.args[2], ["a", "b"])
        self.assertEqual(json.loads(out.getvalue().split("RESULT ", 1)[1])["command"], "status")

    def test_all_reads_every_agreement(self) -> None:
        conn = RecordingConnection(lambda _sql, _params: FakeResult())
        canned = {"command": "status", "counts": {"agreements": 0, "positions": {}, "gates": {}}}
        with (
            patch.object(cli, "build_runtime", return_value=fake_runtime(conn)),
            patch("etl.agent.status.build_status", return_value=canned) as build,
            redirect_stdout(io.StringIO()),
        ):
            _ = cli.main(["status", "--all"])
        self.assertIsNone(build.call_args.args[2])


if __name__ == "__main__":
    _ = unittest.main()
