# pyright: reportAny=false, reportPrivateUsage=false
import json
import unittest
from collections.abc import Mapping, Sequence
from typing import cast
from sqlalchemy.engine import Connection

from etl.defs.d_ai_repair_asset import (
    _repair_model_for_attempted,
    _repair_model_for_candidate,
    _source_reason_rows_are_bypass_eligible,
)
from etl.defs.d_ai_repair_candidates import build_toc_context_for_page, fetch_candidates, fetch_source_verdict_candidates
from etl.defs.resources import AIRepairAttemptPriority
from etl.domain.d_ai_repair_output import (
    apply_full_page_tag_spans,
    parse_source_text_verdict,
    validate_full_page_tag_spans,
)
from fakes import FakeResult, RecordingConnection, result_spec


class _FakeConn(RecordingConnection):
    def __init__(
        self,
        invalid_rows: Sequence[Mapping[str, object]],
        existing_request_rows: Sequence[Mapping[str, object]],
        completed_request_rows: Sequence[Mapping[str, object]],
        page_rows: Sequence[Mapping[str, object]],
    ) -> None:
        # The old hand-written fake offered only these result methods.
        super().__init__(result_spec=result_spec("mappings", "fetchall", "scalars", scalars=result_spec("all")))
        self._invalid_rows = [dict(row) for row in invalid_rows]
        self._existing_request_rows = [dict(row) for row in existing_request_rows]
        self._completed_request_rows = [dict(row) for row in completed_request_rows]
        self._page_rows = [dict(row) for row in page_rows]

    def respond(self, sql: str, params: object) -> FakeResult | None:
        if "JOIN pdx.xml_status_reasons r" in sql:
            return FakeResult(self._invalid_rows)
        if "FROM pdx.ai_repair_requests" in sql and cast(Mapping[str, object], params)["statuses"] == ["completed"]:
            return FakeResult(self._completed_request_rows)
        if "FROM pdx.ai_repair_requests" in sql and "request_id IN" in sql:
            return FakeResult(self._existing_request_rows)
        if "FROM pdx.pages p" in sql and "p.page_uuid IN" in sql:
            return FakeResult(self._page_rows)
        return None


class AiRepairTargetingTests(unittest.TestCase):
    def test_both_queues_refuse_an_invalid_attempted_flag(self) -> None:
        row = {"agreement_uuid": "agreement-a", "xml_version": 5, "ai_repair_attempted": 2,
               "reason_code": "section_non_sequential", "page_uuid": "page-a1"}
        for fetch in (fetch_candidates, fetch_source_verdict_candidates):
            with self.subTest(fetch=fetch.__name__):
                conn = cast(Connection, cast(object, _FakeConn([row], [], [], [])))
                with self.assertRaisesRegex(ValueError, "Invalid ai_repair_attempted value for agreement agreement-a: 2"):
                    _ = fetch(conn, "pdx", agreement_limit=None)

    def test_repair_model_routing_by_attempt_state(self) -> None:
        self.assertEqual(_repair_model_for_attempted(0), "gpt-5.4-mini")
        self.assertEqual(_repair_model_for_attempted(1), "gpt-5.4-mini")
        with self.assertRaises(ValueError):
            _ = _repair_model_for_attempted(2)
        self.assertEqual(
            _repair_model_for_candidate(1, has_completed_requests=False),
            "gpt-5.4-mini",
        )
        self.assertEqual(
            _repair_model_for_candidate(1, has_completed_requests=True),
            "gpt-5.4",
        )

    def test_fetch_candidates_uses_reason_page_targets_and_agreement_ranking(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-a", "xml_version": 5, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-a1"},
            {"agreement_uuid": "agreement-a", "xml_version": 5, "ai_repair_attempted": 0, "reason_code": "section_article_mismatch", "page_uuid": "page-a2"},
            {"agreement_uuid": "agreement-b", "xml_version": 3, "ai_repair_attempted": 0, "reason_code": "first_article_not_one", "page_uuid": "page-b1"},
            {"agreement_uuid": "agreement-c", "xml_version": 8, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c1"},
            {"agreement_uuid": "agreement-c", "xml_version": 8, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c2"},
            {"agreement_uuid": "agreement-c", "xml_version": 8, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c3"},
        ]
        page_rows = [
            {"page_uuid": "page-a1", "agreement_uuid": "agreement-a", "page_order": 1, "text": "a1"},
            {"page_uuid": "page-a2", "agreement_uuid": "agreement-a", "page_order": 2, "text": "a2"},
            {"page_uuid": "page-b1", "agreement_uuid": "agreement-b", "page_order": 1, "text": "b1"},
            {"page_uuid": "page-c1", "agreement_uuid": "agreement-c", "page_order": 1, "text": "c1"},
            {"page_uuid": "page-c2", "agreement_uuid": "agreement-c", "page_order": 2, "text": "c2"},
            {"page_uuid": "page-c3", "agreement_uuid": "agreement-c", "page_order": 3, "text": "c3"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=[],
            page_rows=page_rows,
        )

        candidates = fetch_candidates(cast(Connection, cast(object, conn)), "pdx", agreement_limit=2)

        self.assertEqual(
            {str(row["agreement_uuid"]) for row in candidates},
            {"agreement-b", "agreement-c"},
        )
        request_ids = {
            f"{row['page_uuid']}::full::{row['xml_version']}" for row in candidates
        }
        self.assertEqual(
            request_ids,
            {
                "page-b1::full::3",
                "page-c1::full::8",
                "page-c2::full::8",
                "page-c3::full::8",
            },
        )

    def test_fetch_candidates_skips_previously_processed_requests(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-z", "xml_version": 4, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-z1"},
            {"agreement_uuid": "agreement-z", "xml_version": 4, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-z2"},
        ]
        existing_request_rows = [{"request_id": "page-z1::full::4"}]
        page_rows = [
            {"page_uuid": "page-z1", "agreement_uuid": "agreement-z", "page_order": 1, "text": "z1"},
            {"page_uuid": "page-z2", "agreement_uuid": "agreement-z", "page_order": 2, "text": "z2"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=existing_request_rows,
            completed_request_rows=[],
            page_rows=page_rows,
        )

        candidates = fetch_candidates(cast(Connection, cast(object, conn)), "pdx", agreement_limit=10)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(str(candidates[0]["page_uuid"]), "page-z2")
        self.assertEqual(int(candidates[0]["xml_version"]), 4)

    def test_fetch_candidates_prioritizes_unattempted_over_attempted(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-new", "xml_version": 10, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-new-1"},
            {"agreement_uuid": "agreement-new", "xml_version": 10, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-new-2"},
            {"agreement_uuid": "agreement-retry", "xml_version": 11, "ai_repair_attempted": 1, "reason_code": "section_non_sequential", "page_uuid": "page-retry-1"},
        ]
        page_rows = [
            {"page_uuid": "page-new-1", "agreement_uuid": "agreement-new", "page_order": 1, "text": "n1"},
            {"page_uuid": "page-new-2", "agreement_uuid": "agreement-new", "page_order": 2, "text": "n2"},
            {"page_uuid": "page-retry-1", "agreement_uuid": "agreement-retry", "page_order": 1, "text": "r1"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=[],
            page_rows=page_rows,
        )

        candidates = fetch_candidates(cast(Connection, cast(object, conn)), "pdx", agreement_limit=1)

        self.assertEqual({str(row["agreement_uuid"]) for row in candidates}, {"agreement-new"})

    def test_fetch_candidates_can_prioritize_attempted_over_unattempted(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-new", "xml_version": 10, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-new-1"},
            {"agreement_uuid": "agreement-new", "xml_version": 10, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-new-2"},
            {"agreement_uuid": "agreement-retry", "xml_version": 11, "ai_repair_attempted": 1, "reason_code": "section_non_sequential", "page_uuid": "page-retry-1"},
        ]
        page_rows = [
            {"page_uuid": "page-new-1", "agreement_uuid": "agreement-new", "page_order": 1, "text": "n1"},
            {"page_uuid": "page-new-2", "agreement_uuid": "agreement-new", "page_order": 2, "text": "n2"},
            {"page_uuid": "page-retry-1", "agreement_uuid": "agreement-retry", "page_order": 1, "text": "r1"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=[],
            page_rows=page_rows,
        )

        candidates = fetch_candidates(
            cast(Connection, cast(object, conn)),
            "pdx",
            agreement_limit=1,
            attempt_priority=AIRepairAttemptPriority.ATTEMPTED_FIRST,
        )

        self.assertEqual({str(row["agreement_uuid"]) for row in candidates}, {"agreement-retry"})

    def test_fetch_candidates_keeps_fewest_pages_first_within_attempt_group(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-a", "xml_version": 10, "ai_repair_attempted": 1, "reason_code": "section_non_sequential", "page_uuid": "page-a-1"},
            {"agreement_uuid": "agreement-a", "xml_version": 10, "ai_repair_attempted": 1, "reason_code": "section_non_sequential", "page_uuid": "page-a-2"},
            {"agreement_uuid": "agreement-b", "xml_version": 11, "ai_repair_attempted": 1, "reason_code": "section_non_sequential", "page_uuid": "page-b-1"},
            {"agreement_uuid": "agreement-c", "xml_version": 12, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c-1"},
            {"agreement_uuid": "agreement-c", "xml_version": 12, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c-2"},
            {"agreement_uuid": "agreement-d", "xml_version": 13, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-d-1"},
        ]
        page_rows = [
            {"page_uuid": "page-a-1", "agreement_uuid": "agreement-a", "page_order": 1, "text": "a1"},
            {"page_uuid": "page-a-2", "agreement_uuid": "agreement-a", "page_order": 2, "text": "a2"},
            {"page_uuid": "page-b-1", "agreement_uuid": "agreement-b", "page_order": 1, "text": "b1"},
            {"page_uuid": "page-c-1", "agreement_uuid": "agreement-c", "page_order": 1, "text": "c1"},
            {"page_uuid": "page-c-2", "agreement_uuid": "agreement-c", "page_order": 2, "text": "c2"},
            {"page_uuid": "page-d-1", "agreement_uuid": "agreement-d", "page_order": 1, "text": "d1"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=[],
            page_rows=page_rows,
        )

        unattempted_first = fetch_candidates(
            cast(Connection, cast(object, conn)),
            "pdx",
            agreement_limit=2,
            attempt_priority=AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
        )
        attempted_first = fetch_candidates(
            cast(Connection, cast(object, conn)),
            "pdx",
            agreement_limit=2,
            attempt_priority=AIRepairAttemptPriority.ATTEMPTED_FIRST,
        )

        self.assertEqual(
            {str(row["agreement_uuid"]) for row in unattempted_first},
            {"agreement-c", "agreement-d"},
        )
        self.assertEqual(
            {str(row["agreement_uuid"]) for row in attempted_first},
            {"agreement-a", "agreement-b"},
        )

    def test_fetch_candidates_prefers_later_filing_date_as_final_agreement_rank(self) -> None:
        invalid_rows = [
            {
                "agreement_uuid": "agreement-a",
                "xml_version": 20,
                "filing_date": "2024-06-01",
                "ai_repair_attempted": 0,
                "reason_code": "section_non_sequential",
                "page_uuid": "page-a-1",
            },
            {
                "agreement_uuid": "agreement-z",
                "xml_version": 21,
                "filing_date": "2026-01-15",
                "ai_repair_attempted": 0,
                "reason_code": "section_non_sequential",
                "page_uuid": "page-z-1",
            },
        ]
        page_rows = [
            {"page_uuid": "page-a-1", "agreement_uuid": "agreement-a", "page_order": 1, "text": "a1"},
            {"page_uuid": "page-z-1", "agreement_uuid": "agreement-z", "page_order": 1, "text": "z1"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=[],
            page_rows=page_rows,
        )

        candidates = fetch_candidates(cast(Connection, cast(object, conn)), "pdx", agreement_limit=1)

        self.assertEqual({str(row["agreement_uuid"]) for row in candidates}, {"agreement-z"})

    def test_fetch_candidates_sets_completed_history_flag(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-retry", "xml_version": 11, "ai_repair_attempted": 1, "reason_code": "section_non_sequential", "page_uuid": "page-retry-1"},
            {"agreement_uuid": "agreement-retry", "xml_version": 11, "ai_repair_attempted": 1, "reason_code": "section_non_sequential", "page_uuid": "page-retry-2"},
        ]
        completed_request_rows = [{"request_id": "page-retry-1::full::11"}]
        page_rows = [
            {"page_uuid": "page-retry-1", "agreement_uuid": "agreement-retry", "page_order": 1, "text": "r1"},
            {"page_uuid": "page-retry-2", "agreement_uuid": "agreement-retry", "page_order": 2, "text": "r2"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=completed_request_rows,
            page_rows=page_rows,
        )

        candidates = fetch_candidates(cast(Connection, cast(object, conn)), "pdx", agreement_limit=10)

        self.assertEqual(len(candidates), 2)
        self.assertTrue(all(int(c["has_completed_requests"]) == 1 for c in candidates))

    def test_build_toc_context_for_page_returns_article_specific_numbering(self) -> None:
        xml_text = """
        <document>
          <tableOfContents>
            <text>5.20 Intellectual Property</text>
            <text>5.21 [Reserved]</text>
            <text>5.22 Customers and Suppliers</text>
            <text>5.23 Accounts Receivable and Payable; Loans</text>
            <text>6.1 Corporate Existence and Power</text>
          </tableOfContents>
          <body>
            <article title="ARTICLE V">
              <section title="Section 5.20 Intellectual Property" pageUUID="page-28" />
              <section title="Section 5.22 Customers and Suppliers" pageUUID="page-29" />
              <section title="Section 5.23 Accounts Receivable and Payable; Loans" pageUUID="page-30" />
            </article>
          </body>
        </document>
        """

        toc_context = build_toc_context_for_page("page-29", xml_text)

        self.assertEqual(
            toc_context,
            "Article 5 TOC section numbering: 5.20, 5.21, 5.22, 5.23",
        )

    def test_build_toc_context_for_page_omits_context_when_page_has_multiple_articles(self) -> None:
        xml_text = """
        <document>
          <tableOfContents>
            <text>5.20 Intellectual Property</text>
            <text>6.1 Corporate Existence and Power</text>
          </tableOfContents>
          <body>
            <article title="ARTICLE V"><section title="Section 5.20 Intellectual Property" pageUUID="page-29" /></article>
            <article title="ARTICLE VI"><section title="Section 6.1 Corporate Existence and Power" pageUUID="page-29" /></article>
          </body>
        </document>
        """

        self.assertIsNone(build_toc_context_for_page("page-29", xml_text))

    def test_fetch_candidates_prioritizes_pure_section_non_sequential_over_mixed_reason_agreements(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-gap-only", "xml_version": 30, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-gap-only-1"},
            {"agreement_uuid": "agreement-mixed", "xml_version": 31, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-mixed-1"},
            {"agreement_uuid": "agreement-mixed", "xml_version": 31, "ai_repair_attempted": 0, "reason_code": "section_article_mismatch", "page_uuid": "page-mixed-2"},
        ]
        page_rows = [
            {"page_uuid": "page-gap-only-1", "agreement_uuid": "agreement-gap-only", "page_order": 1, "text": "g1"},
            {"page_uuid": "page-mixed-1", "agreement_uuid": "agreement-mixed", "page_order": 1, "text": "m1"},
            {"page_uuid": "page-mixed-2", "agreement_uuid": "agreement-mixed", "page_order": 2, "text": "m2"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=[],
            page_rows=page_rows,
        )

        candidates = fetch_candidates(cast(Connection, cast(object, conn)), "pdx", agreement_limit=1)

        self.assertEqual({str(row["agreement_uuid"]) for row in candidates}, {"agreement-gap-only"})

    def test_fetch_candidates_can_cap_selection_by_page_budget(self) -> None:
        invalid_rows = [
            {"agreement_uuid": "agreement-a", "xml_version": 40, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-a-1"},
            {"agreement_uuid": "agreement-b", "xml_version": 41, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-b-1"},
            {"agreement_uuid": "agreement-b", "xml_version": 41, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-b-2"},
            {"agreement_uuid": "agreement-c", "xml_version": 42, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c-1"},
            {"agreement_uuid": "agreement-c", "xml_version": 42, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c-2"},
            {"agreement_uuid": "agreement-c", "xml_version": 42, "ai_repair_attempted": 0, "reason_code": "section_non_sequential", "page_uuid": "page-c-3"},
        ]
        page_rows = [
            {"page_uuid": "page-a-1", "agreement_uuid": "agreement-a", "page_order": 1, "text": "a1"},
            {"page_uuid": "page-b-1", "agreement_uuid": "agreement-b", "page_order": 1, "text": "b1"},
            {"page_uuid": "page-b-2", "agreement_uuid": "agreement-b", "page_order": 2, "text": "b2"},
            {"page_uuid": "page-c-1", "agreement_uuid": "agreement-c", "page_order": 1, "text": "c1"},
            {"page_uuid": "page-c-2", "agreement_uuid": "agreement-c", "page_order": 2, "text": "c2"},
            {"page_uuid": "page-c-3", "agreement_uuid": "agreement-c", "page_order": 3, "text": "c3"},
        ]
        conn = _FakeConn(
            invalid_rows,
            existing_request_rows=[],
            completed_request_rows=[],
            page_rows=page_rows,
        )

        candidates = fetch_candidates(
            cast(Connection, cast(object, conn)),
            "pdx",
            agreement_limit=None,
            page_budget=3,
        )

        self.assertEqual({str(row["agreement_uuid"]) for row in candidates}, {"agreement-a", "agreement-b"})
        self.assertEqual(len(candidates), 3)

    def test_full_page_span_validation_accepts_matching_non_overlapping_spans(self) -> None:
        source = "Section 1.01 text."
        spans = [
            {
                "start_char": 0,
                "end_char": 12,
                "label": "section",
                "selected_text": "Section 1.01",
            }
        ]
        validated = validate_full_page_tag_spans(source, spans)
        self.assertEqual(validated, spans)

    def test_full_page_span_validation_rejects_mismatched_selected_text(self) -> None:
        source = "Section 1.01 text."
        contaminated = [
            {
                "start_char": 0,
                "end_char": 12,
                "label": "section",
                "selected_text": "PAGE_UUID=12",
            }
        ]
        with self.assertRaises(ValueError):
            _ = validate_full_page_tag_spans(source, contaminated)

    def test_full_page_span_validation_realigns_nearby_exact_match(self) -> None:
        source = "\nSection 6.03. Termination."
        shifted = [
            {
                "start_char": 0,
                "end_char": 26,
                "label": "section",
                "selected_text": "Section 6.03. Termination.",
            }
        ]

        validated = validate_full_page_tag_spans(source, shifted)

        self.assertEqual(
            validated,
            [
                {
                    "start_char": 1,
                    "end_char": 27,
                    "label": "section",
                    "selected_text": "Section 6.03. Termination.",
                }
            ],
        )

    def test_full_page_span_validation_realigns_whitespace_normalized_match(self) -> None:
        source = "ARTICLE III \n\nREPRESENTATIONS AND WARRANTIES OF THE SELLER \n\nAND IOS CAPITAL"
        normalized = [
            {
                "start_char": 0,
                "end_char": len(source) - 2,
                "label": "article",
                "selected_text": "ARTICLE III\n\nREPRESENTATIONS AND WARRANTIES OF THE SELLER\n\nAND IOS CAPITAL",
            }
        ]

        validated = validate_full_page_tag_spans(source, normalized)

        self.assertEqual(
            validated,
            [
                {
                    "start_char": 0,
                    "end_char": len(source),
                    "label": "article",
                    "selected_text": source,
                }
            ],
        )

    def test_full_page_span_validation_realigns_out_of_bounds_page_number(self) -> None:
        source = "Body text\n- 32 -"
        shifted = [
            {
                "start_char": len(source) + 2,
                "end_char": len(source) + 8,
                "label": "page",
                "selected_text": "- 32 -",
            }
        ]

        validated = validate_full_page_tag_spans(source, shifted)

        self.assertEqual(
            validated,
            [
                {
                    "start_char": len("Body text\n"),
                    "end_char": len(source),
                    "label": "page",
                    "selected_text": "- 32 -",
                }
            ],
        )

    def test_full_page_span_validation_realigns_far_away_unique_exact_match(self) -> None:
        source = "Intro text. " + ("x" * 200) + "Section 9.12 Financing Sources."
        far_off = [
            {
                "start_char": 10,
                "end_char": 33,
                "label": "section",
                "selected_text": "Section 9.12 Financing Sources.",
            }
        ]

        validated = validate_full_page_tag_spans(source, far_off)
        aligned_start = source.index("Section 9.12 Financing Sources.")

        self.assertEqual(
            validated,
            [
                {
                    "start_char": aligned_start,
                    "end_char": len(source),
                    "label": "section",
                    "selected_text": "Section 9.12 Financing Sources.",
                }
            ],
        )

    def test_full_page_span_validation_rejects_ambiguous_nearby_exact_matches(self) -> None:
        source = "TAG" + ("x" * 17) + "TAG"
        ambiguous = [
            {
                "start_char": 10,
                "end_char": 13,
                "label": "section",
                "selected_text": "TAG",
            }
        ]

        with self.assertRaises(ValueError):
            _ = validate_full_page_tag_spans(source, ambiguous)

    def test_full_page_span_validation_rejects_overlapping_spans(self) -> None:
        source = "ARTICLE I\nSection 1.01"
        spans = [
            {
                "start_char": 0,
                "end_char": 9,
                "label": "article",
                "selected_text": "ARTICLE I",
            },
            {
                "start_char": 8,
                "end_char": 22,
                "label": "section",
                "selected_text": "I\nSection 1.01",
            },
        ]
        with self.assertRaises(ValueError):
            _ = validate_full_page_tag_spans(source, spans)

    def test_apply_full_page_tag_spans_inserts_tags_deterministically(self) -> None:
        source = "ARTICLE I\nSection 1.01 text.\n-56-"
        spans = [
            {
                "start_char": 0,
                "end_char": 9,
                "label": "article",
                "selected_text": "ARTICLE I",
            },
            {
                "start_char": 10,
                "end_char": 22,
                "label": "section",
                "selected_text": "Section 1.01",
            },
            {
                "start_char": 29,
                "end_char": 33,
                "label": "page",
                "selected_text": "-56-",
            },
        ]
        tagged = apply_full_page_tag_spans(source, spans)
        self.assertEqual(
            tagged,
            "<article>ARTICLE I</article>\n<section>Section 1.01</section> text.\n<page>-56-</page>",
        )

    def test_source_reason_rows_are_bypass_eligible_for_page_scoped_source_text_reasons(self) -> None:
        eligible, page_uuids = _source_reason_rows_are_bypass_eligible(
            [
                {
                    "reason_code": "section_non_sequential",
                    "reason_detail": "expected 2, found 3",
                    "page_uuid": "page-1",
                }
            ]
        )
        self.assertTrue(eligible)
        self.assertEqual(page_uuids, {"page-1"})

        article_mismatch, article_mismatch_pages = _source_reason_rows_are_bypass_eligible(
            [
                {
                    "reason_code": "section_article_mismatch",
                    "reason_detail": "Section 7.2 does not match article 6",
                    "page_uuid": "page-2",
                }
            ]
        )
        self.assertTrue(article_mismatch)
        self.assertEqual(article_mismatch_pages, {"page-2"})

        mixed, _ = _source_reason_rows_are_bypass_eligible(
            [
                {
                    "reason_code": "section_non_sequential",
                    "reason_detail": "expected 2, found 3",
                    "page_uuid": "page-1",
                },
                {
                    "reason_code": "section_article_mismatch",
                    "reason_detail": "bad article",
                    "page_uuid": "page-2",
                },
            ]
        )
        self.assertTrue(mixed)

        unsupported, _ = _source_reason_rows_are_bypass_eligible(
            [
                {
                    "reason_code": "section_non_sequential",
                    "reason_detail": "expected 2, found 3",
                    "page_uuid": "page-1",
                },
                {
                    "reason_code": "xml_parse_failure",
                    "reason_detail": "bad xml",
                    "page_uuid": "page-2",
                },
            ]
        )
        self.assertFalse(unsupported)

        unscoped, _ = _source_reason_rows_are_bypass_eligible(
            [
                {
                    "reason_code": "section_non_sequential",
                    "reason_detail": "expected 2, found 3",
                    "page_uuid": None,
                }
            ]
        )
        self.assertFalse(unscoped)

    def test_parse_source_text_verdict_strictly_accepts_schema(self) -> None:
        raw = {
            "custom_id": "agreement-1::source::4",
            "response": {
                "status_code": 200,
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "text": json.dumps(
                                        {
                                            "verdict": "source_text_hard_rule_exception",
                                            "source_text_is_correct": True,
                                            "flagged_pages_are_causal": True,
                                            "saw_full_problem_text": True,
                                            "confidence": 0.94,
                                            "problem_summary": "The source jumps from 4.01 to 4.03.",
                                            "evidence": [
                                                {
                                                    "page_uuid": "page-2",
                                                    "quote": "4.03 Capital Stock.",
                                                    "interpretation": "The next source heading is 4.03.",
                                                }
                                            ],
                                            "missing_or_duplicate_section_numbers": ["4.02"],
                                            "warnings": [],
                                        }
                                    )
                                }
                            ],
                        }
                    ]
                },
            },
        }

        request_id, verdict = parse_source_text_verdict(raw)

        self.assertEqual(request_id, "agreement-1::source::4")
        self.assertEqual(verdict["verdict"], "source_text_hard_rule_exception")
        self.assertEqual(verdict["confidence"], 0.94)


if __name__ == "__main__":
    _ = unittest.main()
