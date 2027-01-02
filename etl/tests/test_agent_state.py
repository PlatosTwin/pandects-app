# pyright: reportAny=false
import unittest
from typing import Any

from fakes import FakeResult, RecordingConnection

from etl.agent.state import (
    PAGINATION_GATE_REASON,
    WHOLE_CORPUS_READ_FROM,
    AgreementState,
    fetch_states,
    not_in_pipeline_reason,
    page_gate_reason,
    pre_processing_reason,
    sections_reason,
    tagging_reason,
    xml_build_reason,
    xml_verify_reason,
)


def _state(**values: Any) -> AgreementState:
    base: dict[str, Any] = {"agreement_uuid": "a-1", "exists": True, "in_pipeline": True, "paginated": True}
    base.update(values)
    return AgreementState(**base)


class FetchStatesTests(unittest.TestCase):
    def test_merges_the_three_reads_and_marks_missing_agreements(self) -> None:
        def respond(sql: str, _params: object) -> FakeResult:
            if "state_components" in sql:
                return FakeResult(
                    [
                        {
                            "agreement_uuid": "a-1",
                            "agreement_is_gated": 0,
                            "page_is_gated": 1,
                            "page_count": 40,
                            "body_page_count": 30,
                            "tagged_body_page_count": 0,
                            "has_latest_xml": 0,
                            "latest_xml_version": None,
                            "latest_xml_status": None,
                            "latest_xml_is_retired": 1,
                            "latest_xml_reason_code": None,
                            "latest_xml_ai_repair_attempted": None,
                            "latest_section_count": 0,
                            "has_stale_body_tags": 0,
                        }
                    ]
                )
            if "review_flagged_pages" in sql:
                return FakeResult([{"agreement_uuid": "A-1", "review_flagged_pages": 40, "pages_without_gold_label": 40}])
            return FakeResult(
                [
                    {"agreement_uuid": "a-1", "status": "verified", "source": "edgar", "paginated": 1},
                    {"agreement_uuid": "a-2", "status": "invalid", "source": "edgar", "paginated": None},
                ]
            )

        conn = RecordingConnection(respond)
        # Upper case in the request and in a row: the database compares uuids without case.
        states = fetch_states(conn, "pdx", ["a-2", "A-1", "a-3", "a-1"])  # pyright: ignore[reportArgumentType]

        self.assertEqual(sorted(states), ["a-1", "a-2", "a-3"])
        self.assertTrue(states["a-1"].page_review_pending)
        self.assertEqual(states["a-1"].page_count, 40)
        self.assertFalse(states["a-2"].in_pipeline)
        self.assertFalse(states["a-3"].exists)
        self.assertTrue(states["a-1"].xml_is_retired)
        self.assertEqual(len(conn.executed), 3)
        self.assertTrue(all(params == {"auuids": ("a-1", "a-2", "a-3")} for _, params in conn.executed))
        # Read-only: nothing but SELECTs.
        self.assertTrue(all(sql.lstrip().upper().startswith(("SELECT", "WITH")) for sql in conn.executed_sql))


class FetchAllStatesTests(unittest.TestCase):
    def test_none_reads_the_whole_table_without_an_in_list(self) -> None:
        def respond(sql: str, params: object) -> FakeResult:
            self.assertEqual(params, {})
            self.assertNotIn(":auuids", sql)
            if "state_components" in sql or "review_flagged_pages" in sql:
                return FakeResult()
            return FakeResult([{"agreement_uuid": "a-9", "status": None, "source": "dma", "paginated": None}])

        states = fetch_states(RecordingConnection(respond), "pdx", None)  # pyright: ignore[reportArgumentType]
        self.assertEqual(list(states), ["a-9"])
        self.assertTrue(states["a-9"].exists)
        self.assertIsNone(states["a-9"].paginated)


    def test_a_large_scope_reads_the_corpus_once_and_filters(self) -> None:
        def respond(sql: str, params: object) -> FakeResult:
            self.assertEqual(params, {})
            if "state_components" in sql or "review_flagged_pages" in sql:
                return FakeResult()
            return FakeResult([{"agreement_uuid": u, "status": None, "source": "edgar", "paginated": 1} for u in ("u-1", "other")])

        conn = RecordingConnection(respond)
        wanted = [f"u-{n}" for n in range(WHOLE_CORPUS_READ_FROM + 1)]
        states = fetch_states(conn, "pdx", wanted)  # pyright: ignore[reportArgumentType]

        self.assertEqual(len(conn.executed), 3)
        self.assertEqual(len(states), len(wanted))
        self.assertTrue(states["u-1"].exists)
        self.assertFalse(states["u-2"].exists)
        self.assertNotIn("other", states)


class ReasonTests(unittest.TestCase):
    def test_unknown_and_invalid_agreements(self) -> None:
        self.assertEqual(not_in_pipeline_reason(AgreementState("x")), "unknown agreement uuid")
        self.assertIn("'invalid'", not_in_pipeline_reason(_state(in_pipeline=False, status="invalid")) or "")
        self.assertIsNone(not_in_pipeline_reason(_state()))

    def test_pre_processing_reasons(self) -> None:
        self.assertEqual(pre_processing_reason(_state(paginated=False)), PAGINATION_GATE_REASON)
        self.assertIn("already has 12 pages", pre_processing_reason(_state(page_count=12)))
        self.assertIn("validity gate", pre_processing_reason(_state(agreement_is_gated=True)))

    def test_page_gate_names_review_before_body_count(self) -> None:
        review = _state(page_count=40, body_page_count=2, review_flagged_pages=40, pages_without_gold_label=7)
        self.assertIn("7 of 40 pages have no gold label", page_gate_reason(review) or "")
        few = _state(page_count=40, body_page_count=2, review_flagged_pages=40, pages_without_gold_label=0)
        self.assertIn("only 2 body pages", page_gate_reason(few) or "")
        self.assertIsNone(page_gate_reason(_state(page_count=40, body_page_count=30)))

    def test_tagging_reasons(self) -> None:
        self.assertIn("run pre_processing", tagging_reason(_state()))
        self.assertIn("page review", tagging_reason(_state(page_count=9, body_page_count=6, review_flagged_pages=9, pages_without_gold_label=9)))
        self.assertIn("already tagged", tagging_reason(_state(page_count=9, body_page_count=6, tagged_body_page_count=6)))
        self.assertEqual(tagging_reason(_state(paginated=False)), PAGINATION_GATE_REASON)

    def test_xml_reasons(self) -> None:
        tagged = {"page_count": 9, "body_page_count": 6, "tagged_body_page_count": 6, "has_latest_xml": True}
        self.assertIn("2 of 6 body pages are untagged", xml_build_reason(_state(page_count=9, body_page_count=6, tagged_body_page_count=4)))
        self.assertIn("needs a repair", xml_build_reason(_state(**tagged, latest_xml_status="invalid", latest_xml_reason_code="section_non_sequential")))
        self.assertIn("waits for xml_verify", xml_build_reason(_state(**tagged)))
        retired = _state(**tagged, latest_xml_status="invalid", xml_is_retired=True, has_stale_body_tags=True)
        self.assertIn("it is retired", xml_build_reason(retired))
        self.assertIn("run xml_build", xml_verify_reason(_state()))
        self.assertIn("already has status 'invalid'", xml_verify_reason(_state(has_latest_xml=True, latest_xml_status="invalid")))
        self.assertIn("post-repair", xml_verify_reason(_state(has_latest_xml=True, latest_xml_ai_repair_attempted=True)))

    def test_sections_reasons(self) -> None:
        self.assertIn("run xml_verify", sections_reason(_state(has_latest_xml=True)))
        self.assertIn("no sections are cut", sections_reason(_state(has_latest_xml=True, latest_xml_status="invalid")))
        self.assertIn("run xml_build", sections_reason(_state(has_latest_xml=True, latest_xml_status="verified", has_stale_body_tags=True)))
        self.assertIn("already has 88 sections", sections_reason(_state(has_latest_xml=True, latest_xml_status="verified", latest_section_count=88)))

    def test_the_pagination_gate_is_named_only_when_it_is_the_true_reason(self) -> None:
        processed = {"has_latest_xml": True, "latest_xml_status": "verified", "latest_section_count": 88}
        self.assertIn("already has 88 sections", sections_reason(_state(paginated=False, **processed)))
        self.assertIn("already has status 'verified'", xml_verify_reason(_state(paginated=False, **processed)))
        for reason in (xml_build_reason, xml_verify_reason, sections_reason):
            self.assertEqual(reason(_state(paginated=False)), PAGINATION_GATE_REASON)



if __name__ == "__main__":
    _ = unittest.main()
