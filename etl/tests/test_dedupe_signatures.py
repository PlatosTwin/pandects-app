# pyright: reportPrivateUsage=false
import itertools
import re
import string
import unittest
from datetime import date, datetime
from pathlib import Path

from etl.domain.dedupe_signatures import (
    CONTAINMENT_DUPLICATE_THRESHOLD,
    JACCARD_DUPLICATE_THRESHOLD,
    CoverIdentity,
    DuplicateAction,
    SurvivorCandidate,
    compute_document_signature,
    cover_party_conflict,
    decide_duplicate,
    extract_ar_reference_dates,
    extract_cover_identity,
    extract_dated_as_of,
    extract_party_tokens,
    normalize_party_name,
    normalized_shingles,
    party_metadata_conflict,
    party_names_conflict,
    pick_survivor,
    same_edgar_accession,
    similarity_scores,
)
from etl.utils.agreement_signature_store import _CREATE_TABLE_DDL

_WORDS = ["".join(letters) for letters in itertools.product(string.ascii_lowercase, repeat=3)]


def _text(start: int, count: int) -> str:
    return " ".join(_WORDS[start : start + count])


def _sig(text: str, page_count: int = 100):
    return compute_document_signature(text, page_count=page_count)


_NO_COVER = CoverIdentity(dated_as_of=None, party_tokens=frozenset(), amends_and_restates=False)


def _cover(
    dated: date | None,
    *,
    amends: bool = False,
    parties: frozenset[str] = frozenset(),
    ar_refs: frozenset[date] = frozenset(),
) -> CoverIdentity:
    return CoverIdentity(
        dated_as_of=dated,
        party_tokens=parties,
        amends_and_restates=amends,
        ar_reference_dates=ar_refs,
    )


class SimilarityTests(unittest.TestCase):
    def test_identical_documents_score_full_similarity(self) -> None:
        text = _text(0, 2000)
        scores = similarity_scores(_sig(text), _sig(text))
        self.assertGreater(scores.jaccard, 0.99)
        self.assertGreater(scores.containment, 0.99)

    def test_document_embedded_in_larger_wrapper_has_high_containment(self) -> None:
        # A true copy embedded in a 4x wrapper: low Jaccard, near-total containment.
        inner = _text(0, 2000)
        wrapper = " ".join([inner, _text(4000, 6000)])
        scores = similarity_scores(_sig(inner), _sig(wrapper))
        self.assertLess(scores.jaccard, 0.5)
        self.assertGreater(scores.containment, 0.9)
        self.assertGreaterEqual(scores.containment, CONTAINMENT_DUPLICATE_THRESHOLD)

    def test_distinct_documents_are_not_duplicates(self) -> None:
        left = _sig(_text(0, 2000))
        right = _sig(_text(3000, 2000))
        scores = similarity_scores(left, right)
        self.assertLess(scores.jaccard, 0.05)
        self.assertLess(scores.containment, 0.1)
        self.assertLess(scores.jaccard, JACCARD_DUPLICATE_THRESHOLD)
        self.assertLess(scores.containment, CONTAINMENT_DUPLICATE_THRESHOLD)

    def test_shingles_ignore_page_numbers_and_punctuation(self) -> None:
        base_words = _text(0, 200)
        with_noise = " 17 ".join(base_words.split(" wor ")) if " wor " in base_words else base_words
        noisy = " ".join(
            word if index % 10 else f"{word} 42 ..." for index, word in enumerate(base_words.split())
        )
        self.assertEqual(normalized_shingles(base_words), normalized_shingles(noisy))
        _ = with_noise

    def test_digit_only_edits_change_the_fingerprint_even_when_shingles_match(self) -> None:
        first = _sig("Buyer will acquire Solar Farm 1, LLC for $46,000,000.")
        second = _sig("Buyer will acquire Solar Farm 2, LLC for $92,000,000.")
        self.assertEqual(similarity_scores(first, second).jaccard, 1.0)
        self.assertNotEqual(first.content_fingerprint, second.content_fingerprint)


class CoverIdentityTests(unittest.TestCase):
    def test_dated_as_of_plain_form(self) -> None:
        text = "AGREEMENT AND PLAN OF MERGER dated as of June 21, 2021 among Alpha Corp."
        self.assertEqual(extract_dated_as_of(text), date(2021, 6, 21))

    def test_dated_as_of_day_of_variant(self) -> None:
        text = "This Agreement, dated as of the 21st day of June, 2021, is entered into"
        self.assertEqual(extract_dated_as_of(text), date(2021, 6, 21))

    def test_dated_colon_form(self) -> None:
        text = "AGREEMENT AND PLAN OF MERGER\n\nDated: June 21, 2021\n\namong the parties"
        self.assertEqual(extract_dated_as_of(text), date(2021, 6, 21))

    def test_entered_into_as_of_form(self) -> None:
        text = "This Agreement is made and entered into as of March 3, 2022 by and among"
        self.assertEqual(extract_dated_as_of(text), date(2022, 3, 3))

    def test_ocr_split_year_artifact(self) -> None:
        text = "AGREEMENT AND PLAN OF MERGER dated as of June 21, 202 1 among the parties"
        self.assertEqual(extract_dated_as_of(text), date(2021, 6, 21))

    def test_ocr_split_day_artifact(self) -> None:
        text = "dated as of the 2 1st day of June, 2021"
        self.assertEqual(extract_dated_as_of(text), date(2021, 6, 21))

    def test_day_month_year_form(self) -> None:
        text = "MERGER AGREEMENT dated as of 21 June 2021 between the parties"
        self.assertEqual(extract_dated_as_of(text), date(2021, 6, 21))

    def test_no_date_returns_none(self) -> None:
        self.assertIsNone(extract_dated_as_of("AGREEMENT AND PLAN OF MERGER among parties"))

    def test_invalid_calendar_date_is_rejected(self) -> None:
        self.assertIsNone(extract_dated_as_of("dated as of February 30, 2021"))

    def test_party_tokens_extracted_and_normalized(self) -> None:
        text = (
            "AGREEMENT AND PLAN OF MERGER by and among Osprey Technology Acquisition Corp., "
            "a Delaware corporation, Osprey Technology Merger Sub, Inc., and "
            "BlackSky Holdings, Inc."
        )
        tokens = extract_party_tokens(text)
        self.assertIn("OSPREY TECHNOLOGY ACQUISITION", tokens)
        self.assertIn("BLACKSKY HOLDINGS", tokens)

    def test_party_tokens_match_across_casing_and_punctuation(self) -> None:
        self.assertEqual(
            normalize_party_name("BlackSky Holdings, Inc."),
            normalize_party_name("BLACKSKY HOLDINGS INC"),
        )

    def test_numeric_party_tokens_survive_in_every_position(self) -> None:
        for name in ("Solar Farm 1", "Apex 2026 Holdings", "101 River Road", "23andMe", "Series 2B"):
            with self.subTest(name=name):
                self.assertEqual(extract_party_tokens(f"between {name}, LLC and Atlas, Inc."), {name.upper(), "ATLAS"})

    def test_cover_date_and_preamble_do_not_duplicate_the_buyer(self) -> None:
        cover = "STOCK PURCHASE AGREEMENT DATED AS OF MAY 4, 2026 BETWEEN ATLAS, INC. AND JOHN SMITH."
        self.assertEqual(extract_party_tokens(cover + " Atlas, Inc. (the Buyer)"), {"ATLAS"})

    def test_legal_descriptions_do_not_create_counterparties(self) -> None:
        for description in ("a Delaware Limited Liability Company", "an Ohio Corporation", "a New York LLC"):
            for name in ("Solar Farm No. 1", "Solar Farm #1"):
                text = f"between Atlas Holdings, LLC, {description}, and {name}, LLC."
                with self.subTest(text=text):
                    self.assertEqual(extract_party_tokens(text), {"ATLAS HOLDINGS", normalize_party_name(name)})

    def test_legal_description_preserves_the_next_company_after_a_comma(self) -> None:
        text = "BETWEEN ALPHA LLC, A DELAWARE CORPORATION, AND BETA LLC, A NEVADA CORPORATION."
        self.assertEqual(extract_party_tokens(text), {"ALPHA", "BETA"})

    def test_amends_and_restates_detected_for_agreement_title(self) -> None:
        text = "AMENDED AND RESTATED AGREEMENT AND PLAN OF MERGER dated as of April 1, 2021"
        self.assertTrue(extract_cover_identity(text).amends_and_restates)

    def test_amends_and_restates_flag_is_title_scoped(self) -> None:
        # Audit regression: a plain agreement whose recitals reference an
        # unrelated A&R document (all 8 sampled wide-window flags were false).
        text = (
            "AGREEMENT AND PLAN OF MERGER dated as of March 31, 2021 among the parties. "
            + ("The parties agree as follows. " * 15)
            + "Pursuant to the Amended and Restated Registration Rights Agreement, "
            "the holders retain their rights."
        )
        self.assertGreater(text.index("Amended and Restated"), 300)
        self.assertFalse(extract_cover_identity(text).amends_and_restates)

    def test_amended_certificate_boilerplate_does_not_trigger(self) -> None:
        text = (
            "AGREEMENT AND PLAN OF MERGER dated as of March 31, 2021. The Amended and "
            "Restated Certificate of Incorporation of the Company shall remain in effect."
        )
        self.assertFalse(extract_cover_identity(text).amends_and_restates)

    def test_ar_reference_dates_capture_superseded_agreement_date(self) -> None:
        text = (
            "AMENDED AND RESTATED AGREEMENT AND PLAN OF MERGER dated as of "
            "February 14, 2024. This Agreement amends and restates in its entirety "
            "the Agreement and Plan of Merger, dated as of October 31, 2022 "
            "(the Original Agreement), by and among the parties."
        )
        refs = extract_ar_reference_dates(text)
        self.assertIn(date(2022, 10, 31), refs)

    def test_ar_reference_dates_empty_without_ar_language(self) -> None:
        text = "AGREEMENT AND PLAN OF MERGER dated as of March 31, 2021 among the parties"
        self.assertEqual(extract_ar_reference_dates(text), frozenset())


class PartyConflictTests(unittest.TestCase):
    def test_equal_names_do_not_conflict(self) -> None:
        self.assertFalse(party_names_conflict("KushCo Holdings, Inc.", "KUSHCO HOLDINGS INC"))

    def test_long_short_variants_do_not_conflict(self) -> None:
        self.assertFalse(
            party_names_conflict(
                "Canadian Pacific Railway Limited", "Canadian Pacific Railway Ltd"
            )
        )

    def test_shared_token_tolerates_merger_sub_variance(self) -> None:
        self.assertFalse(
            party_names_conflict(
                "Osprey Technology Acquisition Corp.", "Osprey Technology Merger Sub, Inc."
            )
        )

    def test_disjoint_names_conflict(self) -> None:
        self.assertTrue(party_names_conflict("BlackSky Holdings, Inc.", "FiscalNote, Inc."))

    def test_shared_words_do_not_identify_a_party(self) -> None:
        for left, right in (
            ("Cayenne Holdings, Inc.", "Monterey Holdings, Inc."),
            ("Atlas West, LLC", "Atlas East, LLC"),
            ("Atlas Fund, LP", "Atlas Fund II, LP"),
            ("Alpha Merger Sub, Inc.", "Beta Merger Sub, Inc."),
        ):
            with self.subTest(left=left, right=right):
                self.assertTrue(party_metadata_conflict(left, "Buyer", right, "Buyer"))
                self.assertTrue(party_metadata_conflict("Target", right, "Target", left))

    def test_missing_side_never_conflicts(self) -> None:
        self.assertFalse(party_names_conflict(None, "FiscalNote, Inc."))
        self.assertFalse(party_names_conflict("BlackSky Holdings, Inc.", None))

    def test_metadata_conflict_requires_disagreement_on_either_role(self) -> None:
        self.assertTrue(
            party_metadata_conflict(
                "23andMe, Inc.", "VG Acquisition Corp.",
                "FiscalNote, Inc.", "VG Acquisition Corp.",
            )
        )
        self.assertFalse(
            party_metadata_conflict(
                "Bridg, Inc.", "Cardlytics, Inc.",
                "BRIDG, INC.", "CARDLYTICS, INC.",
            )
        )


# Cover party tokens as extracted from the real EDGAR exhibits (2026-10-20
# validation review). Enbridge bought three Dominion utilities on 2023-09-05
# under one template; each agreement was also filed twice.
_ENBRIDGE_ELEPHANT = frozenset(
    {"DOMINION ENERGY", "ENBRIDGE ELEPHANT HOLDINGS", "LIABILITY", "STANDING"}
)
_ENBRIDGE_QUAIL = frozenset({"DOMINION ENERGY", "ENBRIDGE QUAIL HOLDINGS"})
_ENBRIDGE_ELEPHANT_OTHER_COPY = frozenset({"DOMINION ENERGY", "ENBRIDGE ELEPHANT HOLDINGS"})
_COTTONWOOD_REIT_I = frozenset(
    {"COTTONWOOD COMMUNITIES O P", "COTTONWOOD MULTIFAMILY REIT I", "COTTONWOOD MULTIFAMILY REIT I O P"}
)
_COTTONWOOD_REIT_II = frozenset(
    {"COTTONWOOD COMMUNITIES O P", "COTTONWOOD MULTIFAMILY REIT II", "COTTONWOOD MULTIFAMILY REIT II O P"}
)
# True copies whose cover renders glued words in one filer's version.
_PERMIAN_GLUED = frozenset(
    {"AGREEMENT PLAN MERGERAMONGPERMIAN RESOURCES", "EARTHSTONE ENERGY", "PERMIAN RESOURCES OPERATING"}
)
_PERMIAN_CLEAN = frozenset(
    {"EARTHSTONE ENERGY", "PERMIAN RESOURCES", "PERMIAN RESOURCES OPERATING"}
)
_GULF_ISLAND_GLUED = frozenset({"HOLDINGS", "LLCANDGULF ISLAND FABRICATION", "CONVERSION"})
_GULF_ISLAND_CLEAN = frozenset(
    {"GULF ISLAND FABRICATION", "IES HOLDINGS", "IES MERGER SUB", "CONVERSION"}
)


class CoverPartyConflictTests(unittest.TestCase):
    def test_sibling_entities_of_one_family_conflict(self) -> None:
        self.assertTrue(
            cover_party_conflict(_cover(None, parties=_ENBRIDGE_ELEPHANT), _cover(None, parties=_ENBRIDGE_QUAIL))
        )
        self.assertTrue(
            cover_party_conflict(_cover(None, parties=_COTTONWOOD_REIT_I), _cover(None, parties=_COTTONWOOD_REIT_II))
        )

    def test_one_sided_extra_party_does_not_conflict(self) -> None:
        # One copy's cover window reached extra tokens; the other did not.
        self.assertFalse(
            cover_party_conflict(
                _cover(None, parties=_ENBRIDGE_ELEPHANT),
                _cover(None, parties=_ENBRIDGE_ELEPHANT_OTHER_COPY),
            )
        )

    def test_glued_rendering_is_the_same_entity(self) -> None:
        self.assertFalse(
            cover_party_conflict(_cover(None, parties=_PERMIAN_GLUED), _cover(None, parties=_PERMIAN_CLEAN))
        )
        self.assertFalse(
            cover_party_conflict(_cover(None, parties=_GULF_ISLAND_GLUED), _cover(None, parties=_GULF_ISLAND_CLEAN))
        )

    def test_distinct_cover_names_conflict_even_with_a_shared_party(self) -> None:
        for left, right in (
            ("CAYENNE", "MONTEREY"),
            ("ALPHA MERGER SUB", "BETA MERGER SUB"),
            ("ATLAS", "NEW ATLAS"),
            ("ATLAS", "NORTHATLAS"),
            ("ATLAS FUND", "ATLAS FUND II"),
            ("ATLAS FUND I", "ATLAS FUND II"),
        ):
            with self.subTest(left=left, right=right):
                first = _cover(None, parties=frozenset({left, "ACME"}))
                second = _cover(None, parties=frozenset({right, "ACME"}))
                self.assertTrue(cover_party_conflict(first, second))
                self.assertTrue(cover_party_conflict(second, first))

    def test_empty_covers_do_not_conflict(self) -> None:
        self.assertFalse(cover_party_conflict(_NO_COVER, _cover(None, parties=_ENBRIDGE_QUAIL)))

    def test_clipped_name_cannot_mask_two_different_full_names(self) -> None:
        first = _cover(None, parties=frozenset({"HOLDINGS", "CAYENNE HOLDINGS"}))
        second = _cover(None, parties=frozenset({"HOLDINGS", "MONTEREY HOLDINGS"}))
        self.assertTrue(cover_party_conflict(first, second))


class SameAccessionTests(unittest.TestCase):
    def test_sibling_exhibits_share_accession(self) -> None:
        self.assertTrue(
            same_edgar_accession(
                "https://www.sec.gov/Archives/edgar/data/1799983/000121390021020720/ea139171ex2-1_riceacq.htm",
                "https://www.sec.gov/Archives/edgar/data/1799983/000121390021020720/ea139171ex2-2_riceacq.htm",
            )
        )

    def test_different_filings_do_not_share_accession(self) -> None:
        self.assertFalse(
            same_edgar_accession(
                "https://www.sec.gov/Archives/edgar/data/1799983/000121390021020720/ea139171ex2-1_riceacq.htm",
                "https://www.sec.gov/Archives/edgar/data/1799983/000121390022067959/ea167651ex2-1_rice.htm",
            )
        )


class DecideDuplicateTests(unittest.TestCase):
    def setUp(self) -> None:
        base = _text(0, 3000)
        near_copy = base + " " + _text(10000, 30)
        moderate_copy = " ".join([_text(0, 2700), _text(10000, 300)])
        self.base_sig = _sig(base)
        self.near_sig = _sig(near_copy)
        self.moderate_sig = _sig(moderate_copy)
        self.dated = date(2021, 6, 21)
        self.newer_dated = date(2021, 9, 15)
        self.parties = frozenset({"BLACKSKY HOLDINGS", "OSPREY TECHNOLOGY ACQUISITION"})

    def test_exact_fingerprint_auto_dedupes(self) -> None:
        decision = decide_duplicate(self.base_sig, _NO_COVER, self.base_sig, _NO_COVER)
        self.assertIs(decision.action, DuplicateAction.AUTO_DEDUPE)
        self.assertEqual(decision.reason, "exact_fingerprint")

    def test_strong_content_with_matching_date_and_parties_auto_dedupes(self) -> None:
        decision = decide_duplicate(
            self.near_sig, _cover(self.dated, parties=self.parties),
            self.base_sig, _cover(self.dated, parties=self.parties),
        )
        self.assertIs(decision.action, DuplicateAction.AUTO_DEDUPE)
        self.assertEqual(decision.reason, "content_and_dated_as_of")

    def test_matching_dates_require_two_distinct_identifiable_parties(self) -> None:
        for shared in (
            frozenset[str](), frozenset({"ATLAS"}), frozenset({"ATLAS", "HOLDINGS"}),
            frozenset({"ATLAS", "AT LAS"}), frozenset({"ATLAS", "2026"}),
            frozenset({"ATLAS", "LLC ATLAS", "BETWEEN ATLAS", "LLCANDATLAS"}),
        ):
            with self.subTest(shared=shared):
                left = _cover(self.dated, parties=shared)
                right = _cover(self.dated, parties=shared | {"CAYENNE"})
                for newer, older in ((left, right), (right, left)):
                    decision = decide_duplicate(self.near_sig, newer, self.base_sig, older)
                    self.assertIs(decision.action, DuplicateAction.REVIEW)
                    self.assertEqual(decision.reason, "insufficient_cover_parties")

    def test_changed_terms_cannot_hide_behind_a_matching_template_and_parties(self) -> None:
        cover = _cover(self.dated, parties=self.parties)
        for change in ("$10", "$1.00", "$1 million", "ten", "$2"):
            with self.subTest(change=change):
                base = _text(0, 3000) + " consideration of "
                decision = decide_duplicate(_sig(base + "$1"), cover, _sig(base + change), cover)
                self.assertIs(decision.action, DuplicateAction.REVIEW)

    def test_ar_reference_and_one_shared_party_are_insufficient(self) -> None:
        parties = frozenset({"ATLAS"})
        for newer_date in (None, self.newer_dated):
            newer = _cover(newer_date, amends=True, parties=parties, ar_refs=frozenset({self.dated}))
            older = _cover(self.dated, parties=parties)
            decision = decide_duplicate(self.near_sig, newer, self.base_sig, older)
            self.assertIs(decision.action, DuplicateAction.REVIEW)

    def test_moderate_content_with_matching_dated_as_of_goes_to_review(self) -> None:
        # The amended-agreement trap: original cover date retained but body
        # differs (measured KushCo/Greenlane at j=0.891) -- must never auto-delete.
        scores = similarity_scores(self.base_sig, self.moderate_sig)
        self.assertGreaterEqual(scores.jaccard, 0.6)
        self.assertLess(scores.jaccard, 0.94)
        decision = decide_duplicate(
            self.moderate_sig, _cover(self.dated), self.base_sig, _cover(self.dated)
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "dated_as_of_match_but_moderate_similarity")

    def test_content_hit_with_dated_mismatch_goes_to_review(self) -> None:
        decision = decide_duplicate(
            self.near_sig, _cover(self.newer_dated), self.base_sig, _cover(self.dated)
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "dated_as_of_mismatch")

    def test_confirmed_ar_supersession_auto_dedupes(self) -> None:
        # All four legs present: strong content, title A&R flag on the newer
        # doc, recital citing the older doc's exact date, party overlap
        # (modeled on the one TRUE A&R in the audit: TV Ammo / Breeze).
        decision = decide_duplicate(
            self.near_sig,
            _cover(
                self.newer_dated,
                amends=True,
                parties=self.parties,
                ar_refs=frozenset({self.dated}),
            ),
            self.base_sig,
            _cover(self.dated, parties=self.parties),
        )
        self.assertIs(decision.action, DuplicateAction.AUTO_DEDUPE)
        self.assertEqual(decision.reason, "amends_and_restates_keep_most_recent")

    def test_ar_flag_without_recital_reference_goes_to_review(self) -> None:
        # Audit regression: 10 of 11 loose-A&R fires paired UNRELATED deals
        # (23andMe/VG Acquisition vs FiscalNote/Duddell etc.). Without the
        # recital citing the older agreement's date, never auto-dedupe.
        decision = decide_duplicate(
            self.near_sig,
            _cover(self.newer_dated, amends=True, parties=self.parties),
            self.base_sig,
            _cover(self.dated, parties=self.parties),
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "dated_as_of_mismatch")

    def test_ar_without_party_overlap_goes_to_review(self) -> None:
        for parties, reason in (
            (frozenset({"FISCALNOTE"}), "cover_party_conflict"),
            (frozenset[str](), "dated_as_of_mismatch"),
        ):
            with self.subTest(parties=parties):
                decision = decide_duplicate(
                    self.near_sig,
                    _cover(
                        self.newer_dated,
                        amends=True,
                        parties=parties,
                        ar_refs=frozenset({self.dated}),
                    ),
                    self.base_sig,
                    _cover(self.dated, parties=self.parties),
                )
                self.assertIs(decision.action, DuplicateAction.REVIEW)
                self.assertEqual(decision.reason, reason)

    def test_shared_party_and_recital_date_cannot_override_conflicting_counterparties(self) -> None:
        decision = decide_duplicate(
            self.near_sig,
            _cover(
                self.newer_dated,
                amends=True,
                parties=frozenset({"ATLAS", "CAYENNE"}),
                ar_refs=frozenset({self.dated}),
            ),
            self.base_sig,
            _cover(self.dated, parties=frozenset({"ATLAS", "MONTEREY"})),
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "cover_party_conflict")

    def test_ar_with_moderate_content_goes_to_review(self) -> None:
        decision = decide_duplicate(
            self.moderate_sig,
            _cover(
                self.newer_dated,
                amends=True,
                parties=self.parties,
                ar_refs=frozenset({self.dated}),
            ),
            self.base_sig,
            _cover(self.dated, parties=self.parties),
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "dated_as_of_mismatch")

    def test_content_hit_without_cover_identity_goes_to_review(self) -> None:
        decision = decide_duplicate(self.near_sig, _NO_COVER, self.base_sig, _NO_COVER)
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "content_match_without_cover_identity")

    def test_party_match_alone_never_dedupes(self) -> None:
        left_sig = _sig(_text(0, 2000))
        right_sig = _sig(_text(3000, 2000))
        decision = decide_duplicate(
            left_sig, _cover(self.dated, parties=self.parties),
            right_sig, _cover(self.dated, parties=self.parties),
            party_match=True,
        )
        self.assertIs(decision.action, DuplicateAction.NONE)
        self.assertEqual(decision.reason, "party_match_without_content_match")

    def test_same_accession_hard_blocks_even_exact_fingerprint(self) -> None:
        decision = decide_duplicate(
            self.base_sig, _cover(self.dated), self.base_sig, _cover(self.dated),
            same_accession=True,
        )
        self.assertIs(decision.action, DuplicateAction.NONE)
        self.assertEqual(decision.reason, "same_accession_siblings")

    def test_sibling_template_deals_without_metadata_go_to_review(self) -> None:
        # Regression: Enbridge Elephant vs Quail (2023-09-05, one template)
        # cleared strong content + matching dated-as-of and auto-deduped,
        # because staging rows carry no curated target/acquirer metadata.
        decision = decide_duplicate(
            self.near_sig,
            _cover(self.dated, parties=_ENBRIDGE_ELEPHANT),
            self.base_sig,
            _cover(self.dated, parties=_ENBRIDGE_QUAIL),
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "cover_party_conflict")

    def test_true_copies_with_noisy_covers_still_auto_dedupe(self) -> None:
        for newer_parties, older_parties in (
            (_ENBRIDGE_ELEPHANT, _ENBRIDGE_ELEPHANT_OTHER_COPY),
            (_PERMIAN_GLUED, _PERMIAN_CLEAN),
        ):
            with self.subTest(newer=sorted(newer_parties)):
                decision = decide_duplicate(
                    self.near_sig,
                    _cover(self.dated, parties=newer_parties),
                    self.base_sig,
                    _cover(self.dated, parties=older_parties),
                )
                self.assertIs(decision.action, DuplicateAction.AUTO_DEDUPE)
                self.assertEqual(decision.reason, "content_and_dated_as_of")

    def test_true_copy_with_only_one_recoverable_name_needs_review(self) -> None:
        # The clipped copy lost the buyer. CONVERSION is a heading.
        decision = decide_duplicate(
            self.near_sig, _cover(self.dated, parties=_GULF_ISLAND_GLUED),
            self.base_sig, _cover(self.dated, parties=_GULF_ISLAND_CLEAN),
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "insufficient_cover_parties")

    def test_party_metadata_conflict_forces_review_on_strong_content_and_date(self) -> None:
        decision = decide_duplicate(
            self.near_sig, _cover(self.dated), self.base_sig, _cover(self.dated),
            party_conflict=True,
        )
        self.assertIs(decision.action, DuplicateAction.REVIEW)
        self.assertEqual(decision.reason, "party_metadata_conflict")


class MigrationDdlSyncTests(unittest.TestCase):
    def test_migration_file_matches_store_ddl(self) -> None:
        migration_path = (
            Path(__file__).resolve().parents[1]
            / "sql"
            / "migrations"
            / "20260805_agreement_signatures.sql"
        )
        raw = migration_path.read_text(encoding="utf-8")
        without_comments = re.sub(r"--[^\n]*", "", raw)
        statements = [
            statement.strip()
            for statement in without_comments.split(";")
            if statement.strip()
        ]

        def normalize(sql: str) -> str:
            return re.sub(r"\s+", " ", sql).strip().lower()

        self.assertEqual(
            [normalize(statement) for statement in statements],
            [normalize(ddl) for ddl in _CREATE_TABLE_DDL],
        )


class SurvivorTests(unittest.TestCase):
    @staticmethod
    def _candidate(
        uuid: str,
        filing: date,
        *,
        ingested: datetime | None = None,
        pages: int | None = 100,
    ) -> SurvivorCandidate:
        return SurvivorCandidate(
            agreement_uuid=uuid,
            url=f"https://example.com/{uuid}.htm",
            filing_date=filing,
            ingested_date=ingested,
            page_count=pages,
        )

    def test_most_recent_filing_survives(self) -> None:
        early = self._candidate("early", date(2021, 4, 1))
        late = self._candidate("late", date(2021, 7, 9))
        survivor, loser = pick_survivor(early, late)
        self.assertEqual(survivor.agreement_uuid, "late")
        self.assertEqual(loser.agreement_uuid, "early")

    def test_ingested_date_breaks_filing_date_tie(self) -> None:
        first = self._candidate("first", date(2021, 4, 1), ingested=datetime(2026, 1, 1, 9, 0))
        second = self._candidate("second", date(2021, 4, 1), ingested=datetime(2026, 1, 1, 10, 0))
        survivor, _ = pick_survivor(first, second)
        self.assertEqual(survivor.agreement_uuid, "second")

    def test_drastically_less_content_never_survives(self) -> None:
        complete = self._candidate("complete", date(2021, 4, 1), pages=120)
        truncated = self._candidate("truncated", date(2021, 7, 9), pages=12)
        survivor, loser = pick_survivor(complete, truncated)
        self.assertEqual(survivor.agreement_uuid, "complete")
        self.assertEqual(loser.agreement_uuid, "truncated")

    def test_comparable_content_keeps_most_recent(self) -> None:
        complete = self._candidate("older", date(2021, 4, 1), pages=120)
        newer = self._candidate("newer", date(2021, 7, 9), pages=80)
        survivor, _ = pick_survivor(complete, newer)
        self.assertEqual(survivor.agreement_uuid, "newer")


if __name__ == "__main__":
    _ = unittest.main()
