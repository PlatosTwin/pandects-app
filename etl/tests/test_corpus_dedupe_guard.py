# pyright: reportPrivateUsage=false
"""Tests for the corpus-wide duplicate reconciliation planner in the staging asset."""
import itertools
import sqlite3
import string
import unittest
from dataclasses import replace
from datetime import date, datetime

from sqlalchemy import create_engine, text as sql

from etl.defs.a_staging_asset import (
    _CorpusAgreement,
    _CorpusItem,
    _plan_corpus_dedupe,
    _select_edgar_agreements,
)
from etl.domain.dedupe_signatures import (
    CoverIdentity,
    compute_document_signature,
    extract_cover_identity,
)
from etl.utils.agreement_signature_store import StoredSignature, select_pending_review_uuids

_WORDS = ["".join(letters) for letters in itertools.product(string.ascii_lowercase, repeat=3)]
_PARTIES = frozenset({"ATLAS", "CAYENNE"})


def _text(start: int, count: int) -> str:
    return " ".join(_WORDS[start : start + count])


def _item(
    uuid: str,
    text: str,
    *,
    filing: date,
    dated_as_of: date | None = None,
    parties: frozenset[str] = frozenset(),
    amends: bool = False,
    ar_refs: frozenset[date] = frozenset(),
    target: str | None = None,
    acquirer: str | None = None,
    page_count: int = 100,
    ingested: datetime | None = None,
    url: str | None = None,
    secondary_filing_url: str | None = None,
    verified_or_processed: bool = False,
) -> _CorpusItem:
    resolved_url = url or f"https://example.com/{uuid}-dir/{uuid}.htm"
    return _CorpusItem(
        agreement=_CorpusAgreement(
            agreement_uuid=uuid,
            url=resolved_url,
            secondary_filing_url=secondary_filing_url,
            verified_or_processed=verified_or_processed,
            filing_date=filing,
            ingested_date=ingested,
            target=target,
            acquirer=acquirer,
        ),
        stored=StoredSignature(
            agreement_uuid=uuid,
            url=resolved_url,
            signature=compute_document_signature(text, page_count=page_count),
            cover=CoverIdentity(
                dated_as_of=dated_as_of,
                party_tokens=parties,
                amends_and_restates=amends,
                ar_reference_dates=ar_refs,
            ),
        ),
    )


class PlanCorpusDedupeTests(unittest.TestCase):
    def test_parallel_purchases_of_numbered_companies_preserve_both_filings(self) -> None:
        filed = date(2026, 5, 5)
        for names in (
            ("Solar Farm 1", "Solar Farm 2"),
            ("Apex 2025 Holdings", "Apex 2026 Holdings"),
            ("Cayenne 1", "Monterey 2"),
        ):
            with self.subTest(names=names):
                items: list[_CorpusItem] = []
                for index, name in enumerate(names, start=1):
                    document = (
                        f"STOCK PURCHASE AGREEMENT dated as of May 4, 2026 between Atlas, Inc. and {name}, LLC. "
                        + f"Buyer shall purchase all equity for ${46 * index},000,000. " + _text(0, 3000)
                    )
                    cover = extract_cover_identity(document)
                    items.append(_item(str(index), document, filing=filed, dated_as_of=cover.dated_as_of,
                                       parties=cover.party_tokens))
                for scope in ({"1"}, {"2"}, {"1", "2"}):
                    resolutions, reviews = _plan_corpus_dedupe(scope, items)
                    self.assertEqual(resolutions, [])
                    self.assertEqual([r.reason for r in reviews], ["cover_party_conflict"])

    def test_missing_counterparty_in_an_older_signature_preserves_both_filings(self) -> None:
        filed = date(2026, 5, 5)
        old = _item("old", _text(0, 3000), filing=filed, dated_as_of=filed, parties=frozenset({"ATLAS"}))
        new = _item("new", _text(0, 3001), filing=filed, dated_as_of=filed,
                    parties=frozenset({"ATLAS", "SOLAR FARM 2"}))
        resolutions, reviews = _plan_corpus_dedupe({"new"}, [old, new])
        self.assertEqual(resolutions, [])
        self.assertEqual([r.reason for r in reviews], ["insufficient_cover_parties"])

    def test_persisted_similarity_cannot_prove_a_copy_when_text_is_unavailable(self) -> None:
        filed = date(2024, 6, 1)
        parties = frozenset({"ATLAS HOLDINGS", "DELAWARE", "LIABILITY"})
        old = _item("old", _text(0, 3000), filing=filed, dated_as_of=filed, parties=parties)
        old = replace(old, stored=replace(old.stored, signature=replace(old.stored.signature, comparison_text=None)))
        new = _item("new", _text(0, 3020), filing=filed, dated_as_of=filed, parties=parties)
        for scope in ({"old"}, {"new"}, {"old", "new"}):
            resolutions, reviews = _plan_corpus_dedupe(scope, [old, new])
            self.assertEqual(resolutions, [])
            self.assertEqual([r.reason for r in reviews], ["unconfirmed_copy"])

        exact = _item("exact", _text(0, 3000), filing=filed, dated_as_of=filed, parties=parties)
        resolutions, reviews = _plan_corpus_dedupe({"exact"}, [old, exact])
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(reviews, [])

    def test_same_day_purchases_with_different_counterparties_reach_review(self) -> None:
        filed = date(2026, 5, 5)
        items: list[_CorpusItem] = []
        for name, price in (("Cayenne", 46), ("Monterey", 92)):
            document = (
                f"STOCK PURCHASE AGREEMENT dated as of May 4, 2026 between Atlas, Inc. and {name}, Inc. "
                + f"Buyer shall purchase all equity for ${price},000,000. " + _text(0, 3000)
            )
            cover = extract_cover_identity(document)
            self.assertEqual(cover.party_tokens, {"ATLAS", name.upper()})
            items.append(
                _item(name, document, filing=filed, dated_as_of=cover.dated_as_of, parties=cover.party_tokens)
            )

        for scope in ({"Cayenne"}, {"Monterey"}, {"Cayenne", "Monterey"}):
            resolutions, reviews = _plan_corpus_dedupe(scope, items)
            self.assertEqual(resolutions, [])
            self.assertEqual([r.reason for r in reviews], ["cover_party_conflict"])

    def test_reconciliation_reads_validity_and_processing_state_even_on_signature_retry(self) -> None:
        engine = create_engine("sqlite://", connect_args={"detect_types": sqlite3.PARSE_DECLTYPES})
        with engine.connect() as conn:
            _ = conn.execute(sql("""
                CREATE TABLE agreements (
                    agreement_uuid TEXT, url TEXT, secondary_filing_url TEXT,
                    filing_date DATE, ingested_date DATETIME, target TEXT, acquirer TEXT,
                    source TEXT, status TEXT, verified INTEGER, paginated INTEGER, metadata INTEGER
                )
            """))
            _ = conn.execute(sql("CREATE TABLE pages (agreement_uuid TEXT)"))
            _ = conn.execute(sql("CREATE TABLE sections (agreement_uuid TEXT)"))
            _ = conn.execute(sql("""
                CREATE TABLE xml (agreement_uuid TEXT, latest INTEGER, status TEXT, status_source TEXT)
            """))
            _ = conn.execute(sql("""
                INSERT INTO agreements (agreement_uuid, status, verified, paginated, metadata) VALUES
                    ('fresh', NULL, NULL, NULL, NULL), ('rejected', 'invalid', 0, NULL, NULL),
                    ('accepted', 'verified', 0, NULL, NULL), ('verified', NULL, 1, NULL, NULL),
                    ('paginated', NULL, 0, 1, NULL), ('metadata', NULL, 0, NULL, 1),
                    ('pages', NULL, NULL, NULL, NULL), ('sections', NULL, NULL, NULL, NULL),
                    ('active', NULL, NULL, NULL, NULL), ('retired', 'verified', 1, 1, 1)
            """))
            _ = conn.execute(sql("""
                UPDATE agreements SET source = 'edgar', filing_date = '2021-01-01',
                    url = 'https://example.com/' || agreement_uuid || '/ex2.htm'
            """))
            _ = conn.execute(sql("INSERT INTO pages VALUES ('pages')"))
            _ = conn.execute(sql("INSERT INTO sections VALUES ('sections')"))
            _ = conn.execute(sql("""
                INSERT INTO xml VALUES ('active', 0, 'invalid', 'manual'),
                    ('active', 1, 'verified', 'asset'), ('retired', 1, 'invalid', 'manual')
            """))
            rows = _select_edgar_agreements(conn, "main")
        self.assertEqual(
            {r.agreement_uuid for r in rows if r.verified_or_processed},
            {"accepted", "verified", "paginated", "metadata", "pages", "sections", "active"},
        )
        self.assertEqual([r.agreement_uuid for r in rows if not r.verified_or_processed], ["fresh"])

    def test_verified_or_processed_copy_cannot_be_deleted_even_in_a_larger_group(self) -> None:
        text = _text(0, 2000)
        old = _item("old", text, filing=date(2021, 1, 1), verified_or_processed=True)
        middle = _item("middle", text, filing=date(2021, 1, 2))
        new = _item("new", text, filing=date(2021, 1, 3))
        for group in ([old, new], [old, middle, new]):
            resolutions, reviews = _plan_corpus_dedupe({"new"}, group)
            self.assertEqual(resolutions, [])
            self.assertEqual(
                {r.existing_agreement_uuid for r in reviews},
                {i.agreement.agreement_uuid for i in group[:-1]},
            )
            self.assertTrue(all(r.reason == "group_conflict:verified_or_processed" for r in reviews))

        # When the verified filing wins, a fresh copy may still be removed.
        older = _item("older", text, filing=date(2020, 12, 1))
        resolutions, reviews = _plan_corpus_dedupe({"older"}, [old, older])
        self.assertEqual([r.loser_uuid for r in resolutions], ["older"])
        self.assertEqual(reviews, [])

    def test_review_cannot_lose_either_document_to_another_automatic_match(self) -> None:
        text = _text(0, 2000)
        first = _item("a", text, filing=date(2021, 1, 1), target="North")
        second = _item("b", text, filing=date(2021, 1, 2), target="South")
        unknown = _item("c", text, filing=date(2021, 1, 3))
        resolutions, reviews = _plan_corpus_dedupe({"a"}, [first, second, unknown])
        self.assertEqual(resolutions, [])
        self.assertEqual(
            [(r.existing_agreement_uuid, r.reason) for r in reviews],
            [("b", "party_metadata_conflict"), ("c", "group_conflict:pending_review")],
        )

    def test_earlier_open_review_protects_both_sides_until_resolved(self) -> None:
        with create_engine("sqlite://").connect() as conn:
            _ = conn.execute(sql(
                "CREATE TABLE agreement_dedupe_review "
                "(new_agreement_uuid TEXT, existing_agreement_uuid TEXT, resolved INTEGER)"
            ))
            _ = conn.execute(sql("INSERT INTO agreement_dedupe_review VALUES ('a','b',0), ('x','y',1)"))
            pending = select_pending_review_uuids(conn, "main")
        self.assertEqual(pending, {"a", "b"})
        text = _text(0, 2000)
        new = _item("c", text, filing=date(2021, 1, 3))
        for uuid in ("a", "b", "x", "y"):
            old = _item(uuid, text, filing=date(2021, 1, 1))
            resolutions, reviews = _plan_corpus_dedupe({"c"}, [old, new], pending_reviews=pending)
            self.assertEqual([r.loser_uuid for r in resolutions], [] if uuid in pending else [uuid])
            self.assertEqual([r.existing_agreement_uuid for r in reviews], [uuid] if uuid in pending else [])

    def test_batch_secondary_urls_protect_siblings_in_corpus(self) -> None:
        text = _text(0, 2000)
        filed = date(2021, 4, 8)
        accession = "https://example.com/filing"
        refiled = _item("c", text, filing=filed, secondary_filing_url=f"{accession}/ex2-1.htm")
        sibling = _item("b", text, filing=filed, url=f"{accession}/ex2-2.htm")
        other_copy = _item("d", text, filing=filed, secondary_filing_url=sibling.agreement.url)
        for other in (sibling, other_copy):
            for new in (refiled, other):
                self.assertEqual(
                    _plan_corpus_dedupe({new.agreement.agreement_uuid}, [refiled, other]),
                    ([], []),
                )

    def test_previous_wrapper_merge_requires_review_in_either_direction(self) -> None:
        dated = date(2021, 4, 8)
        wrapper = _item(
            "wrapper", _text(0, 4000), filing=dated, dated_as_of=dated, page_count=120,
            secondary_filing_url="https://example.com/first/ex2.htm", parties=_PARTIES,
        )
        for day in (7, 9):
            other = _item(
                "other", _text(2000, 2000), filing=date(2021, 4, day), dated_as_of=dated, page_count=60,
                parties=_PARTIES,
            )
            for scope in ({"wrapper"}, {"other"}, {"wrapper", "other"}):
                resolutions, reviews = _plan_corpus_dedupe(scope, [wrapper, other])
                self.assertEqual(resolutions, [])
                self.assertEqual([r.reason for r in reviews], ["unverified_secondary_filing"])

    def test_exact_match_cannot_delete_a_previous_secondary_url(self) -> None:
        text = _text(0, 2000)
        old = _item(
            "old", text, filing=date(2021, 1, 2), secondary_filing_url="https://example.com/first/ex2.htm",
        )
        newer = _item("newer", text, filing=date(2021, 1, 3))
        resolutions, reviews = _plan_corpus_dedupe({"newer"}, [old, newer])
        self.assertEqual(resolutions, [])
        self.assertEqual([r.reason for r in reviews], ["group_conflict:secondary_filing"])

        # A survivor's existing link is retained by the SQL update.
        older = _item("older", text, filing=date(2021, 1, 1))
        resolutions, reviews = _plan_corpus_dedupe({"older"}, [older, old])
        self.assertEqual([r.loser_uuid for r in resolutions], ["older"])
        self.assertEqual(reviews, [])

    def test_three_matching_copies_with_distinct_signatures_require_review(self) -> None:
        dated = date(2021, 4, 8)
        group = [
            _item(uid, _text(0, length), filing=dated, dated_as_of=dated, parties=_PARTIES)
            for uid, length in [("a", 2000), ("b", 2001), ("c", 2002)]
        ]
        for scope in ({"a"}, {"a", "b", "c"}):
            resolutions, reviews = _plan_corpus_dedupe(scope, group)
            self.assertEqual(resolutions, [])
            self.assertEqual(len(reviews), 2 if scope == {"a"} else 3)
            self.assertTrue(all(r.reason == "group_conflict:mixed_fingerprints" for r in reviews))

    def test_refiling_cannot_join_sibling_exhibits_even_when_only_it_is_new(self) -> None:
        text = _text(0, 2000)
        filed = date(2021, 4, 8)
        accession = "https://example.com/filing"
        first = _item("a", text, filing=filed, url=f"{accession}/ex2-1.htm")
        second = _item("b", text, filing=filed, url=f"{accession}/ex2-2.htm")
        refiled = _item("c", text, filing=date(2021, 4, 9))
        for items in itertools.permutations([first, second, refiled]):
            resolutions, reviews = _plan_corpus_dedupe({"c"}, items)
            self.assertEqual(resolutions, [])
            self.assertEqual(
                [(r.new_agreement_uuid, r.existing_agreement_uuid) for r in reviews],
                [("c", "a"), ("c", "b")],
            )
            self.assertTrue(all("same_accession_siblings" in r.reason for r in reviews))

    def test_missing_parties_cannot_bridge_a_metadata_conflict(self) -> None:
        text = _text(0, 2000)
        filed = date(2021, 4, 8)
        first = _item("a", text, filing=filed, target="North")
        second = _item("b", text, filing=filed, target="South")
        unknown = _item("c", text, filing=filed)
        for scope in ({"c"}, {"a", "b", "c"}):
            resolutions, reviews = _plan_corpus_dedupe(scope, [first, second, unknown])
            self.assertEqual(resolutions, [])
            self.assertEqual(len(reviews), 2 if scope == {"c"} else 3)
            self.assertTrue(all("party_metadata_conflict" in r.reason for r in reviews))
            if "a" in scope:
                self.assertEqual(reviews[0].reason, "party_metadata_conflict")

    def test_one_wrapper_containing_two_different_agreements_keeps_both(self) -> None:
        filed = date(2021, 4, 8)
        first = _item("a", _text(0, 2000), filing=filed, dated_as_of=filed, parties=_PARTIES)
        second = _item("b", _text(2000, 2000), filing=filed, dated_as_of=filed, parties=_PARTIES)
        wrapper = _item("c", _text(0, 4000), filing=date(2021, 4, 9), dated_as_of=filed, parties=_PARTIES)
        resolutions, reviews = _plan_corpus_dedupe({"c"}, [first, second, wrapper])
        self.assertEqual(resolutions, [])
        self.assertEqual([r.existing_agreement_uuid for r in reviews], ["a", "b"])
        self.assertTrue(all("below_threshold" in r.reason for r in reviews))

    def test_ambiguous_group_does_not_stop_a_separate_confirmed_group(self) -> None:
        text = _text(0, 2000)
        filed = date(2021, 4, 8)
        first = _item("a", text, filing=filed, parties=frozenset({"ALPHA NORTH"}))
        second = _item("b", text, filing=filed, parties=frozenset({"ALPHA SOUTH"}))
        unknown = _item("c", text, filing=filed)
        copies = [
            _item(uid, _text(4000, 2000), filing=date(2021, 5, day))
            for day, uid in enumerate(("x", "y", "z"), 1)
        ]
        resolutions, reviews = _plan_corpus_dedupe({"c", "z"}, [first, second, unknown, *copies])
        self.assertEqual([(r.survivor_uuid, r.loser_uuid) for r in resolutions], [("z", "x"), ("z", "y")])
        self.assertEqual(len(reviews), 2)
        self.assertTrue(all("cover_party_conflict" in r.reason for r in reviews))

    def test_cross_day_duplicate_far_beyond_thirty_days_is_caught(self) -> None:
        # Re-filed exhibit copies months later were structurally invisible to
        # the old +/-30-day window; the corpus-wide plan must catch them.
        text = _text(0, 3000)
        dated = date(2021, 6, 21)
        old = _item("old-uuid", text, filing=date(2021, 6, 22), dated_as_of=dated, parties=_PARTIES)
        refiled = _item(
            "new-uuid", text + " " + _text(10000, 20),
            filing=date(2022, 3, 1), dated_as_of=dated, parties=_PARTIES,
        )
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [old, refiled])
        self.assertEqual(reviews, [])
        self.assertEqual(len(resolutions), 1)
        # Survivor rule: keep the most recent copy.
        self.assertEqual(resolutions[0].survivor_uuid, "new-uuid")
        self.assertEqual(resolutions[0].loser_uuid, "old-uuid")

    def test_party_match_alone_never_deletes(self) -> None:
        # Same target/acquirer pair, genuinely different agreement content
        # (terminated-then-re-signed deal): the party trigger must force a
        # comparison but never delete.
        old = _item(
            "old-uuid", _text(0, 3000),
            filing=date(2021, 3, 21), dated_as_of=date(2021, 3, 21),
            target="Kansas City Southern", acquirer="Canadian Pacific Railway Limited",
        )
        resigned = _item(
            "new-uuid", _text(5000, 3000),
            filing=date(2021, 9, 15), dated_as_of=date(2021, 9, 15),
            target="Kansas City Southern", acquirer="Canadian Pacific Railway Ltd",
        )
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [old, resigned])
        self.assertEqual(resolutions, [])
        self.assertEqual(reviews, [])

    def test_content_hit_without_cover_identity_is_flagged_for_review(self) -> None:
        text = _text(0, 3000)
        old = _item("old-uuid", text, filing=date(2021, 6, 22))
        near = _item("new-uuid", text + " " + _text(10000, 20), filing=date(2021, 8, 1))
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [old, near])
        self.assertEqual(resolutions, [])
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0].new_agreement_uuid, "new-uuid")
        self.assertEqual(reviews[0].existing_agreement_uuid, "old-uuid")
        self.assertEqual(reviews[0].reason, "content_match_without_cover_identity")

    def test_confirmed_amends_and_restates_dedupes_keeping_most_recent(self) -> None:
        text = _text(0, 3000)
        parties = frozenset({"TV AMMO", "BREEZE HOLDINGS ACQUISITION"})
        original = _item(
            "old-uuid", text,
            filing=date(2022, 11, 1), dated_as_of=date(2022, 10, 31), parties=parties,
        )
        restated = _item(
            "new-uuid", text + " " + _text(10000, 20),
            filing=date(2024, 2, 21), dated_as_of=date(2024, 2, 14),
            amends=True, ar_refs=frozenset({date(2022, 10, 31)}), parties=parties,
        )
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [original, restated])
        self.assertEqual(reviews, [])
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(resolutions[0].survivor_uuid, "new-uuid")

    def test_ar_flag_without_recital_reference_is_review_not_delete(self) -> None:
        # Audit regression: SPAC boilerplate made unrelated deals look like
        # A&R supersessions; without the recital date citation, only review.
        text = _text(0, 3000)
        original = _item(
            "old-uuid", text,
            filing=date(2021, 3, 31), dated_as_of=date(2021, 3, 31),
            parties=frozenset({"VG ACQUISITION"}),
        )
        lookalike = _item(
            "new-uuid", text + " " + _text(10000, 20),
            filing=date(2021, 7, 9), dated_as_of=date(2021, 7, 9), amends=True,
            parties=frozenset({"VG ACQUISITION"}),
        )
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [original, lookalike])
        self.assertEqual(resolutions, [])
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0].reason, "dated_as_of_mismatch")

    def test_same_accession_sibling_exhibits_never_dedupe(self) -> None:
        # ex2-1 and ex2-2 of one filing are different agreements even when the
        # boilerplate is near-identical and the cover dates match.
        text = _text(0, 3000)
        dated = date(2021, 4, 7)
        accession = "https://www.sec.gov/Archives/edgar/data/1799983/000121390021020720"
        first = _item(
            "old-uuid", text, filing=date(2021, 4, 8), dated_as_of=dated,
            url=f"{accession}/ea139171ex2-1_riceacq.htm",
        )
        second = _item(
            "new-uuid", text + " " + _text(10000, 20),
            filing=date(2021, 4, 8), dated_as_of=dated,
            url=f"{accession}/ea139171ex2-2_riceacq.htm",
        )
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [first, second])
        self.assertEqual(resolutions, [])
        self.assertEqual(reviews, [])

    def test_party_metadata_disagreement_forces_review(self) -> None:
        # Same-day sibling template deals: strong content + matching date but
        # disjoint curated targets must reach review, never auto-delete.
        text = _text(0, 3000)
        dated = date(2021, 4, 7)
        first = _item(
            "old-uuid", text, filing=date(2021, 4, 8), dated_as_of=dated,
            target="23andMe, Inc.", acquirer="VG Acquisition Corp.",
        )
        second = _item(
            "new-uuid", text + " " + _text(10000, 20),
            filing=date(2021, 4, 9), dated_as_of=dated,
            target="FiscalNote, Inc.", acquirer="Duddell Street Acquisition Corp.",
        )
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [first, second])
        self.assertEqual(resolutions, [])
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0].reason, "party_metadata_conflict")

    def test_drastically_less_parsed_content_never_survives(self) -> None:
        text = _text(0, 3000)
        dated = date(2021, 6, 21)
        complete = _item(
            "old-uuid", text, filing=date(2021, 6, 22), dated_as_of=dated, page_count=120, parties=_PARTIES,
        )
        truncated = _item(
            "new-uuid", text + " " + _text(10000, 20),
            filing=date(2022, 1, 5), dated_as_of=dated, page_count=15, parties=_PARTIES,
        )
        resolutions, _ = _plan_corpus_dedupe({"new-uuid"}, [complete, truncated])
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(resolutions[0].survivor_uuid, "old-uuid")
        self.assertEqual(resolutions[0].loser_uuid, "new-uuid")

    def test_unrelated_agreements_produce_no_actions(self) -> None:
        left = _item("old-uuid", _text(0, 2000), filing=date(2021, 6, 22))
        right = _item("new-uuid", _text(4000, 2000), filing=date(2021, 8, 1))
        resolutions, reviews = _plan_corpus_dedupe({"new-uuid"}, [left, right])
        self.assertEqual(resolutions, [])
        self.assertEqual(reviews, [])


if __name__ == "__main__":
    _ = unittest.main()
