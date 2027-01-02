from __future__ import annotations

import contextlib
import dataclasses
import os
import re
import unicodedata
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

os.environ.setdefault("SKIP_MAIN_DB_REFLECTION", "1")

from flask import Flask
from marshmallow import ValidationError
from sqlalchemy import Column, MetaData, Table, Text, create_engine, event, select
from sqlalchemy.dialects import mysql
from sqlalchemy.exc import DatabaseError, InternalError, OperationalError
from sqlalchemy.orm import Query, Session

from backend.core.config import bounded_statement, configure_auth_bind, configure_main_db
from backend.core.deps import SectionsServiceDeps
from backend.models.main_db import Agreements, LatestSectionsSearch, SectionTextSearch
from backend.services import text_search_plans
from backend.services.search_counts import build_search_count_cache_key, remember_exact_count, search_count_store
from backend.services.sections_service import run_sections
from backend.services.text_search_plans import (
    FEW_CANDIDATES,
    MANY_CANDIDATES,
    SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE,
    TEXT_PLAN_DATE_SCAN,
    TEXT_PLAN_FULLTEXT,
    TOO_MANY_CANDIDATES,
    _CANDIDATE_LIMIT,
    _TEXT_PLAN_BOUNDED_SCAN_SECONDS,
    _TEXT_PLAN_CACHE_MAX_KEYS,
    _TEXT_PLAN_COLD_RETRY_SECONDS,
    _TEXT_PLAN_SHORT_ATTEMPT_SECONDS,
    _remember_text_plan,
    _text_plan_cache,
    _remembered_text_plan,
    _word_frequencies,
    apply_section_text_join,
    budgeted_exact_count,
    fetch_with_text_plan_race,
    is_fts_result_cache_error,
    is_text_plan_exhausted_error,
    build_section_text_match_expression,
    page_too_slow_message,
    is_statement_timeout_error,
    reset_text_plan_cache,
    text_plan_cache_key,
    text_query_too_expensive_message,
    word_frequency,
)
from backend.schemas.sections import SectionsArgsPayload, SectionsArgsSchema
from backend.core.text_search import (
    MAX_ANY_TEXT_SEARCH_TERMS,
    MAX_TEXT_PREFIX_TERMS,
    MAX_TEXT_QUERY_CHARS,
    MAX_TEXT_SEARCH_TERMS,
    TEXT_SEARCH_MAX_STATEMENT_SECONDS,
    compile_boolean_text_query,
    compile_phrase_text_pattern,
    compile_term_text_patterns,
)



# The fields have no class defaults, so spec=SectionsServiceDeps would not list them.
_SECTIONS_DEPS_FIELDS = [field.name for field in dataclasses.fields(SectionsServiceDeps)]


def _deps_mock() -> MagicMock:
    # spec_set: a test that reads or sets a field the dataclass no longer has fails.
    return MagicMock(name="deps", spec_set=_SECTIONS_DEPS_FIELDS)


def _query_mock() -> MagicMock:
    return MagicMock(name="query", spec=Query)


def _chained_query() -> MagicMock:
    query = _query_mock()
    for method in ("execution_options", "join", "filter", "order_by", "offset", "limit", "with_entities", "add_columns", "select_from", "group_by"):
        getattr(query, method).return_value = query
    query.all.return_value = []
    # The count of candidates up to a limit. Most tests are about common words.
    query.scalar.return_value = _CANDIDATE_LIMIT + 1
    return query


def _service_deps(query: MagicMock, *, text_search_available: bool = True) -> MagicMock:
    deps = _deps_mock()
    deps.db.session.query.return_value = query
    deps.Agreements = Agreements
    deps.LatestSectionsSearch = LatestSectionsSearch
    deps.SectionTextSearch = SectionTextSearch if text_search_available else None
    deps._cached_exact_query_count.return_value = 0
    # The unfiltered count reads TABLE_ROWS from information_schema.
    deps.db.session.execute.return_value.mappings.return_value.first.return_value = {
        "TABLE_ROWS": 0
    }
    return deps


def _parsed_args(**overrides: object) -> SectionsArgsPayload:
    loaded = SectionsArgsSchema().load(overrides)
    return cast(SectionsArgsPayload, cast(object, loaded))


def _plan_key(args: SectionsArgsPayload) -> str:
    return text_plan_cache_key(
        build_search_count_cache_key("sections", args), sort_by=args["sort_by"], sort_direction=args["sort_direction"]
    )


_CTX = SimpleNamespace(is_authenticated=True, tier="test")


def _statement_timeout(statement: str = "SELECT 1") -> OperationalError:
    return OperationalError(
        statement,
        {},
        Exception(1969, "Query execution was interrupted (max_statement_time exceeded)"),
    )


def _fts_out_of_memory(statement: str = "SELECT 1") -> InternalError:
    """What the driver really raises when innodb_ft_result_cache_limit is exceeded.

    Observed in production: pymysql surfaces error 128 as InternalError, which
    SQLAlchemy maps to InternalError -- a sibling of OperationalError, not a
    subclass. Building this as an OperationalError made the handler look correct
    in tests while a real overflow escaped as a 500.
    """
    return InternalError(statement, {}, Exception(128, "Table handler out of memory"))


def _bounded(statement: str = "SELECT 1") -> str:
    """The statement as the driver gets it when the query carries its own limit."""
    bounded, _ = bounded_statement(
        SimpleNamespace(dialect=SimpleNamespace(name="mysql")),
        None,
        statement,
        (),
        SimpleNamespace(execution_options={"max_statement_time": 4}),
        False,
    )
    return bounded


def _fts_interrupted(statement: str | None = None) -> InternalError:
    """What the driver raises when the limit ends a query inside the FULLTEXT engine."""
    return InternalError(
        _bounded() if statement is None else statement,
        {},
        Exception(188, "Operation was interrupted by end user (probably kill command?)"),
    )


def _phrase_found(query: str, normalized_text: str) -> bool:
    """Run the phrase check in Python, with the POSIX classes of MariaDB translated."""
    pattern = compile_phrase_text_pattern(query)
    for posix, python in (("[[:>:]]", r"\b"), ("[:alnum:]", r"\w")):
        pattern = pattern.replace(posix, python)
    return re.search(pattern, normalized_text, re.IGNORECASE) is not None


class CompileBooleanTextQueryTests(unittest.TestCase):
    def test_compiles_each_supported_match_mode(self) -> None:
        self.assertEqual(
            compile_boolean_text_query("material adverse effect", "phrase"),
            "+material +adverse +effect",
        )
        self.assertEqual(
            compile_boolean_text_query("material adverse eff*", "all_terms"),
            "+material +adverse +eff*",
        )
        self.assertEqual(
            compile_boolean_text_query("material adverse eff*", "any_terms"),
            "material adverse eff*",
        )

    def test_normalizes_like_the_etl_and_does_not_forward_boolean_syntax(self) -> None:
        self.assertEqual(
            compile_boolean_text_query(
                '  ＭＡＴＥＲＩＡＬ   +(Adverse) -"EFFECT"  ',
                "all_terms",
            ),
            "+material +adverse +effect",
        )

    def test_keeps_phrase_duplicates_but_deduplicates_term_modes(self) -> None:
        self.assertEqual(
            compile_boolean_text_query("had had effect", "phrase"),
            "+had +effect",
        )
        self.assertEqual(
            compile_boolean_text_query("effect effect", "all_terms"),
            "+effect",
        )

    def test_rejects_blank_and_punctuation_only_queries(self) -> None:
        for query in ("", "   ", '+ - () "'):
            with self.subTest(query=query), self.assertRaises(ValueError):
                compile_boolean_text_query(query, "phrase")

    def test_rejects_invalid_or_overly_broad_prefixes(self) -> None:
        invalid_queries = (
            "*sandbag",
            "sand*bag",
            "sand**",
            "ab*",
            " ".join(f"prefix{index}*" for index in range(MAX_TEXT_PREFIX_TERMS + 1)),
        )
        for query in invalid_queries:
            with self.subTest(query=query), self.assertRaises(ValueError):
                compile_boolean_text_query(query, "any_terms")

    def test_enforces_query_and_term_limits(self) -> None:
        with self.assertRaises(ValueError):
            compile_boolean_text_query("x" * (MAX_TEXT_QUERY_CHARS + 1), "phrase")
        with self.assertRaises(ValueError):
            compile_boolean_text_query(
                " ".join(f"term{index}" for index in range(MAX_TEXT_SEARCH_TERMS + 1)),
                "any_terms",
            )
        with self.assertRaises(ValueError):
            compile_boolean_text_query(
                " ".join(
                    f"optional{index}"
                    for index in range(MAX_ANY_TEXT_SEARCH_TERMS + 1)
                ),
                "any_terms",
            )

    def test_rejects_unknown_mode(self) -> None:
        with self.assertRaises(ValueError):
            compile_boolean_text_query("material", "natural_language")

    def test_apostrophes_use_one_indexed_part_per_term(self) -> None:
        for mode in ("phrase", "all_terms", "any_terms"):
            marker = "" if mode == "any_terms" else "+"
            with self.subTest(mode=mode):
                self.assertEqual(
                    compile_boolean_text_query("borrower's O’Neil* lender’s*", mode),
                    f"{marker}borrower {marker}neil* {marker}lender",
                )
                self.assertEqual(
                    compile_boolean_text_query("sellers' ‘buyer’", mode),
                    f"{marker}sellers {marker}buyer",
                )
        self.assertEqual(compile_boolean_text_query("it's due", "phrase"), "+due")
        for mode in ("all_terms", "any_terms"):
            for term in ("it's", "we’re", "the's", "O’n*"):
                with self.subTest(mode=mode, term=term), self.assertRaises(ValidationError):
                    _parsed_args(text_query=f"{term} due", text_match_mode=mode)
        with self.assertRaises(ValueError):
            compile_boolean_text_query("it’s", "phrase")

    def test_every_kind_of_apostrophe_and_quote_matches_the_others(self) -> None:
        from backend.services.snippets import focused_snippet, text_match_patterns, text_match_snippet

        marks = "'‘’‛′ʼ"
        for typed in marks:
            query = f"arm{typed}s length"
            self.assertEqual(compile_boolean_text_query(query, "all_terms"), "+arm +length")
            for printed in marks:
                printed_text = f"at Arm{printed}s-Length terms"
                with self.subTest(typed=typed, printed=printed):
                    self.assertTrue(_phrase_found(query, printed_text.casefold()))
                    for mode, found in (("phrase", [f"Arm{printed}s-Length"]), ("all_terms", [f"Arm{printed}s", "Length"])):
                        _, matched = text_match_snippet(
                            printed_text, patterns=text_match_patterns(query, mode), max_chars=120
                        )
                        self.assertEqual(matched, found)
        self.assertFalse(_phrase_found("arm's length", "the arms length"))
        for typed, printed_text in (('"Fee"', "the “Fee” means"), ("“Fee”", 'the "Fee" means'), ("arm's", "at arm’s length")):
            with self.subTest(focus=typed):
                self.assertEqual(focused_snippet(printed_text, focus_terms=[typed], max_chars=120)[1], [typed])

    def test_phrase_pattern_preserves_order_and_supports_prefixes(self) -> None:
        for normalized_text, found in (
            ("a material, adverse effect", True),
            ("material adverse eff", True),
            ("adverse material effect", False),
            ("material and adverse effect", False),
            ("material adverse side effect", False),
        ):
            with self.subTest(text=normalized_text):
                self.assertEqual(_phrase_found("material adverse eff*", normalized_text), found)

    def test_phrase_pattern_requires_whole_token_boundaries(self) -> None:
        for normalized_text, found in (
            ("a “no-shop” clause", True), ("no shopping", False), ("piano shop", False),
            ("x_no shop", False), ("no_shop", False), ("éno shop", False), ("no shopé", False),
        ):
            with self.subTest(text=normalized_text):
                self.assertEqual(_phrase_found("no shop", normalized_text), found)

    def test_short_terms_require_phrase_context(self) -> None:
        self.assertEqual(
            compile_boolean_text_query("no shop", "phrase"),
            "+shop",
        )
        for mode in ("all_terms", "any_terms"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                compile_boolean_text_query("no shop", mode)
        with self.assertRaises(ValueError):
            compile_boolean_text_query("no go", "phrase")
        self.assertEqual(
            compile_boolean_text_query("the agreement", "phrase"),
            "+agreement",
        )
        with self.assertRaises(ValueError):
            compile_boolean_text_query("the agreement", "all_terms")

    def test_a_prefix_that_covers_a_stop_word_never_narrows_the_candidates(self) -> None:
        # The index holds "without" but not "with", so +wit* would drop "with prejudice".
        for query in ("wit* prejudice", "with* prejudice", "prejudice wit*"):
            for mode in ("phrase", "all_terms"):
                with self.subTest(query=query, mode=mode):
                    self.assertEqual(compile_boolean_text_query(query, mode), "+prejudice")
        self.assertTrue(_phrase_found("wit* prejudice", "dismissed with prejudice"))
        self.assertTrue(_phrase_found("wit* prejudice", "without prejudice"))
        self.assertEqual(compile_boolean_text_query("without* prejudice", "phrase"), "+without* +prejudice")
        # Only the last part of a term with an apostrophe is a prefix.
        self.assertEqual(compile_boolean_text_query("company’s wil* act", "phrase"), "+company +act")
        self.assertEqual(compile_boolean_text_query("borrower'the*", "phrase"), "+borrower")

    def test_all_terms_checks_a_prefix_that_covers_a_stop_word(self) -> None:
        (pattern,) = compile_term_text_patterns("wit* prejudice", "all_terms")
        found = re.compile(pattern.replace("[[:>:]]", r"\b").replace("[:alnum:]", r"\w"))
        self.assertIsNotNone(found.search("released with no prejudice"))
        self.assertIsNone(found.search("prejudice to any party"))
        self.assertEqual(compile_term_text_patterns("without* prejudice", "all_terms"), [])

    def test_a_prefix_that_covers_a_stop_word_cannot_carry_a_search(self) -> None:
        for query, mode in (
            ("wit*", "phrase"), ("wit*", "all_terms"), ("wit*", "any_terms"),
            ("the wit*", "phrase"), ("wit* prejudice", "any_terms"),
        ):
            with self.subTest(query=query, mode=mode), self.assertRaises(ValidationError) as raised:
                _parsed_args(text_query=query, text_match_mode=mode)
            self.assertIn("also matches `with`", str(raised.exception))


class AccentTests(unittest.TestCase):
    """Phrases ignore accents, as MATCH does with the utf8mb4_unicode_ci column."""

    def test_a_phrase_matches_the_same_words_with_and_without_accents(self) -> None:
        for spellings in (
            ("société générale", "societe generale"),
            ("van cleef noël", "van cleef noel"),
            ("sacré-cœur school", "sacre-coeur school"),
            # İ becomes i and a combining dot in lower case.
            ("borsa i̇stanbul", "borsa istanbul"),
        ):
            for query in spellings:
                for normalized_text in spellings:
                    with self.subTest(query=query, text=normalized_text):
                        self.assertTrue(_phrase_found(query, f"shares of {normalized_text}, a company"))
                        self.assertEqual(
                            compile_boolean_text_query(query, "phrase"),
                            compile_boolean_text_query(spellings[1], "phrase"),
                        )

    def test_letters_that_match_keeps_apart_stay_apart(self) -> None:
        for query, normalized_text in (("soren berg", "søren berg"), ("societe generale", "sociétés générale")):
            with self.subTest(query=query):
                self.assertFalse(_phrase_found(query, normalized_text))

    def test_an_accent_never_makes_a_stop_word_required(self) -> None:
        self.assertEqual(compile_boolean_text_query("thé vert", "phrase"), "+vert")

    def test_one_pattern_with_the_fast_boundary_checks_every_spelling(self) -> None:
        # [[:<:]] before a character class makes MariaDB scan about ten times slower.
        column = Table("section_text_search", MetaData(), Column("normalized_text", Text)).c.normalized_text
        for query, mode in (
            ("état major", "phrase"), ("500 index", "phrase"), ("œuvre d’art", "phrase"),
            ("borrower’s cons*", "all_terms"), ("borrower’s cons*", "any_terms"),
        ):
            with self.subTest(query=query, mode=mode):
                statement = select(column).where(
                    build_section_text_match_expression(column, text_query=query, match_mode=mode)
                ).compile(dialect=mysql.dialect())
                self.assertEqual(str(statement).count("REGEXP"), 1)
                pattern = list(statement.params.values())[-1]
                self.assertTrue(pattern.startswith(r"\b"), pattern)
                self.assertNotIn("[[:<:]]", pattern)

    def test_the_excerpt_shows_the_place_with_the_most_terms(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        filler = "Other words of the section stand here. " * 20
        for name, query, text, shown in (
            ("both words close together", "ticking fee",
             f"A fee is due. {filler}The Ticking Fee starts on day 60. {filler}The ticking fee ends.",
             ["Ticking", "Fee"]),
            ("the first of two such places", "ticking fee",
             f"{filler}A first fee, ticking daily. {filler}The Ticking Fee.", ["ticking", "fee"]),
            ("words that are always far apart", "ticking fee",
             f"A fee. {filler}One fee. {filler}A clock is ticking. {filler}Last fee.", ["ticking"]),
            ("one word", "fee", f"{filler}A Fee. {filler}The fee.", ["Fee"]),
        ):
            for mode in ("all_terms", "any_terms"):
                with self.subTest(name, mode=mode):
                    snippet, matched = text_match_snippet(
                        text, patterns=text_match_patterns(query, mode), max_chars=160
                    )
                    self.assertLessEqual(len(snippet), 166)
                    for word in shown:
                        self.assertIn(word, snippet)
                        self.assertIn(word, matched)
                    self.assertEqual(len(matched), len(query.split()))

    def test_the_excerpt_shows_and_names_the_accented_match(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        filler = "Œuvre and İstanbul terms. "  # both change length when accents go
        for original in ("Société Générale", "SOCIÉTÉ GÉNÉRALE", "Societe Generale", "Socie\u0301te\u0301 Générale"):
            for query in ("societe generale", "Société Générale"):
                for mode in ("phrase", "all_terms"):
                    with self.subTest(original=original, query=query, mode=mode):
                        snippet, matched = text_match_snippet(
                            filler * 20 + original + ", as agent. " + filler * 20,
                            patterns=text_match_patterns(query, mode),
                            max_chars=120,
                        )
                        shown = unicodedata.normalize("NFC", original)
                        self.assertEqual(" ".join(matched), shown)
                        self.assertIn(shown + ", as agent", snippet)


class QuotedSnippetTests(unittest.TestCase):
    def test_matched_terms_hold_only_whole_words_that_the_snippet_shows(self):
        from backend.services.snippets import quoted_snippet

        quote = "Parent shall pay to the Company, by wire transfer of same day funds, a fee of $25,000,000 (the “Parent Termination Fee”)"
        text = f"{'Background words. ' * 20}{quote} within two Business Days."
        cuts = set()
        for max_chars in range(120, 260):
            with self.subTest(max_chars=max_chars):
                snippet, matched = quoted_snippet(text, quotes=[quote], max_chars=max_chars)
                self.assertEqual(len(matched), 1)
                self.assertIn(matched[0], snippet)
                self.assertTrue(quote.startswith(matched[0]))
                self.assertRegex(quote[len(matched[0]):], r"^(\W|$)")
                cuts.add(matched[0])
        self.assertIn(quote.rstrip("”)"), cuts)
        self.assertGreater(len(cuts), 5)


class TextMatchSnippetTests(unittest.TestCase):
    """Text search snippets for agreement previews and MCP section results."""

    def test_index_normalization_preserves_original_excerpt_and_match_offsets(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        for query, original in (
            ("confidential information", "Conﬁdential Information"),
            ("ARTICLE VIII", "Article Ⅷ"),
            ("strasse", "Straße"),
        ):
            with self.subTest(query=query):
                snippet, matches = text_match_snippet(
                    "ﬂood " * 150 + original + " terms " * 40,
                    patterns=text_match_patterns(query, "phrase"),
                    max_chars=120,
                )
                self.assertEqual(matches, [original])
                self.assertIn(original, snippet)

    def test_equal_length_normalization_can_move_a_match_boundary(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        # Each pair loses a character in the kana and gains one in the ligature.
        for source in ("ｶﾞ ﬁnal", "ﬁnal ｶﾞ"):
            snippet, terms = text_match_snippet(
                source, patterns=text_match_patterns("final", "phrase"), max_chars=120
            )
            self.assertEqual(terms, ["ﬁnal"])
            self.assertEqual(snippet, source)

    def test_explicit_focus_terms_keep_callers_labels_and_find_printed_ligatures(self) -> None:
        from backend.services.snippets import focused_snippet

        snippet, matched = focused_snippet(
            "ﬂood " * 150 + "Financing and ﬁnal price" + " later" * 50,
            focus_terms=["final", "financing"], max_chars=120,
        )
        self.assertEqual(matched, ["final", "financing"])
        self.assertIn("Financing and ﬁnal price", snippet)

    def test_leading_snippet_decodes_entities_before_truncation(self) -> None:
        from backend.services.snippets import strip_xml_snippet

        xml = "<section>R&amp;D &#160; costs &lt; $100</section>"
        expected = "R&D costs < $100"
        self.assertEqual(strip_xml_snippet(xml, max_chars=len(expected)), expected)
        self.assertEqual(strip_xml_snippet(xml, max_chars=12), "R&D costs <…")

    def test_focused_snippet_counts_ellipses_toward_the_limit(self) -> None:
        from backend.services.snippets import focused_snippet

        text = "Opening " + "before " * 30 + "Payment " + "after " * 30 + "Closing"
        for term, start, end in (
            ("Opening", "Opening", "..."),
            ("Payment", "...", "..."),
            ("Closing", "...", "Closing"),
            ("Missing", "Opening", "..."),
        ):
            with self.subTest(term=term):
                snippet, matched = focused_snippet(text, focus_terms=[term], max_chars=120)
                self.assertLessEqual(len(snippet), 120)
                self.assertTrue(snippet.startswith(start))
                self.assertTrue(snippet.endswith(end))
                self.assertEqual(matched, [term] if term in text else [])
                if matched:
                    self.assertIn(term, snippet)

    def test_snippet_terms_match_the_sanitized_fulltext_query(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        for query, mode, expected in (
            (" +(Adverse)  EFFECT* ", "phrase", ["Adverse Effects"]),
            ("effect* adverse effect*", "all_terms", ["Effects", "Adverse"]),
        ):
            with self.subTest(mode=mode):
                _, matched = text_match_snippet(
                    "Adverse Effects", patterns=text_match_patterns(query, mode), max_chars=120
                )
                self.assertEqual(matched, expected)

    def test_phrase_pattern_spans_punctuation_and_centers_the_window(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        text_content = ("Recitals. " * 40) + "Parent shall pay the Reverse-Termination  Fee promptly."
        snippet, matched = text_match_snippet(
            text_content,
            patterns=text_match_patterns("reverse termination fee", "phrase"),
            max_chars=80,
        )
        self.assertEqual(matched, ["Reverse-Termination Fee"])
        self.assertIn("Reverse-Termination Fee", snippet)
        self.assertLessEqual(len(snippet), 80)
        self.assertTrue(snippet.startswith("..."))

    def test_term_modes_report_each_distinct_matched_span(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        snippet, matched = text_match_snippet(
            "The Termination Fee is payable on termination of this Agreement.",
            patterns=text_match_patterns("termination fee", "all_terms"),
            max_chars=220,
        )
        self.assertEqual(matched, ["Termination", "Fee"])
        self.assertTrue(snippet.startswith("The Termination Fee"))

    def test_prefix_terms_match_word_continuations_only(self) -> None:
        from backend.services.snippets import text_match_patterns, text_match_snippet

        _snippet, matched = text_match_snippet(
            "Indemnifying parties and indemnification obligations.",
            patterns=text_match_patterns("indemnif*", "any_terms"),
            max_chars=220,
        )
        self.assertEqual(matched, ["Indemnifying"])
        _snippet, no_match = text_match_snippet(
            "Nonindemnified losses.",
            patterns=text_match_patterns("indemnif*", "any_terms"),
            max_chars=220,
        )
        self.assertEqual(no_match, [])

    def test_no_match_falls_back_to_the_opening_text(self) -> None:
        from backend.services.snippets import extract_text_from_xml, text_match_patterns, text_match_snippet

        text_content = extract_text_from_xml("<section><text>Governing Law.</text> <text>Delaware.</text></section>")
        snippet, matched = text_match_snippet(
            text_content, patterns=text_match_patterns("arbitration", "phrase"), max_chars=220
        )
        self.assertEqual(matched, [])
        self.assertTrue(snippet.startswith("Governing Law."))


# A page break as it appears in section XML (from a local `sections.xml_content` row).
_PAGE_BREAK_XML = (
    "<section><text>consent to, any such adjournments or postponements that together cause "
    "the date of the Company Stockholder Meeting to be more than 20</text>\n"
    "        <page>69</page>\n"
    "        <pageUUID>66af9b9a-20dc-11f1-ac97-be44a5e954c8</pageUUID>\n"
    "        <text>Business Days after the date for which the Company Stockholder Meeting "
    "was originally scheduled</text></section>"
)


class SnippetPageMarkerTests(unittest.TestCase):
    """Page numbers and page ids never reach snippet text."""

    def test_extracted_text_drops_page_markers(self) -> None:
        from backend.services.snippets import extract_text_from_xml

        text_content = extract_text_from_xml(_PAGE_BREAK_XML)
        self.assertIn("to be more than 20 Business Days after the date", text_content)
        self.assertNotIn("69", text_content)
        self.assertNotIn("66af9b9a", text_content)

    def test_phrase_across_a_page_break_matches_and_reports_the_span(self) -> None:
        from backend.services.snippets import extract_text_from_xml, text_match_patterns, text_match_snippet

        snippet, matched = text_match_snippet(
            extract_text_from_xml(_PAGE_BREAK_XML),
            patterns=text_match_patterns("more than 20 business days", "phrase"),
            max_chars=120,
        )
        self.assertEqual(matched, ["more than 20 Business Days"])
        self.assertIn("more than 20 Business Days", snippet)
        self.assertNotIn("66af9b9a", snippet)

    def test_leading_and_focused_snippets_drop_page_markers(self) -> None:
        from backend.services.snippets import extract_text_from_xml, focused_snippet, strip_xml_snippet

        leading = strip_xml_snippet(_PAGE_BREAK_XML, max_chars=1000)
        assert leading is not None
        self.assertIn("more than 20 Business Days", leading)
        self.assertNotIn("66af9b9a", leading)
        focused, terms = focused_snippet(
            extract_text_from_xml(_PAGE_BREAK_XML), focus_terms=["business days"], max_chars=80
        )
        self.assertEqual(terms, ["business days"])
        self.assertNotIn("69 ", focused)
        self.assertNotIn("66af9b9a", focused)

    def test_marker_variants_and_lookalike_tags(self) -> None:
        from backend.services.snippets import extract_text_from_xml

        self.assertEqual(
            extract_text_from_xml('<text>A</text><page n="4">4</page ><pageUUID/><text>B</text>'),
            "A B",
        )
        # Only the page elements go; a different tag starting with "page" keeps its text.
        self.assertEqual(extract_text_from_xml("<pages>Kept</pages>"), "Kept")


class SectionTextMatchExpressionTests(unittest.TestCase):
    def test_term_modes_verify_apostrophes_without_interpolating_user_text(self) -> None:
        column = Table("section_text_search", MetaData(), Column("normalized_text", Text)).c.normalized_text
        for mode, candidates in (
            ("all_terms", "+borrower +cons*"),
            ("any_terms", "borrower cons*"),
        ):
            with self.subTest(mode=mode):
                predicate = build_section_text_match_expression(
                    column, text_query="borrower’s cons*", match_mode=mode
                )
                statement = select(column).where(predicate).compile(dialect=mysql.dialect())
                self.assertIn("AGAINST (%s IN BOOLEAN MODE)", str(statement))
                self.assertIn("REGEXP %s", str(statement))
                self.assertNotIn("borrower", str(statement))
                self.assertEqual(
                    list(statement.params.values()),
                    [candidates, *compile_term_text_patterns("borrower’s cons*", mode)],
                )

    def test_neither_plan_requires_a_prefix_that_covers_a_stop_word(self) -> None:
        column = Table("section_text_search", MetaData(), Column("normalized_text", Text)).c.normalized_text
        for mode, check in (
            ("phrase", compile_phrase_text_pattern("wit* prejudice")),
            ("all_terms", *compile_term_text_patterns("wit* prejudice", "all_terms")),
        ):
            with self.subTest(mode=mode):
                fulltext = build_section_text_match_expression(column, text_query="wit* prejudice", match_mode=mode)
                self.assertEqual(
                    list(select(column).where(fulltext).compile(dialect=mysql.dialect()).params.values()),
                    ["+prejudice", check],
                )

    def test_mysql_fulltext_query_is_parameterized(self) -> None:
        metadata = MetaData()
        text_search = Table(
            "section_text_search",
            metadata,
            Column("normalized_text", Text),
        )
        statement = select(text_search.c.normalized_text).where(
            build_section_text_match_expression(
                text_search.c.normalized_text,
                text_query='material" operator one=one -- eff*',
                match_mode="all_terms",
            )
        )

        compiled = statement.compile(dialect=mysql.dialect())
        sql = str(compiled)
        self.assertIn("MATCH (section_text_search.normalized_text)", sql)
        self.assertIn("AGAINST (%s IN BOOLEAN MODE)", sql)
        self.assertNotIn("material", sql)
        self.assertEqual(
            list(compiled.params.values()),
            ["+material +operator +one +eff*"],
        )

    def test_phrase_uses_indexed_candidates_and_parameterized_order_filter(self) -> None:
        metadata = MetaData()
        text_search = Table(
            "section_text_search",
            metadata,
            Column("normalized_text", Text),
        )
        statement = select(text_search.c.normalized_text).where(
            build_section_text_match_expression(
                text_search.c.normalized_text,
                text_query="no shop*",
                match_mode="phrase",
            )
        )

        compiled = statement.compile(dialect=mysql.dialect())
        sql = str(compiled)
        self.assertIn("MATCH (section_text_search.normalized_text)", sql)
        self.assertIn("REGEXP", sql)
        self.assertNotIn("no shop", sql)
        self.assertEqual(
            list(compiled.params.values()),
            [
                "+shop*",
                compile_phrase_text_pattern("no shop*"),
            ],
        )

    def test_does_not_join_text_table_without_a_query(self) -> None:
        query = _query_mock()
        result = apply_section_text_join(
            query,
            latest=MagicMock(),
            section_text_search=MagicMock(),
            text_query=None,
        )
        self.assertIs(result, query)
        query.join.assert_not_called()
        query.filter.assert_not_called()

    def test_rejects_blank_query_before_joining(self) -> None:
        query = _query_mock()
        with self.assertRaises(ValueError):
            apply_section_text_join(
                query,
                latest=MagicMock(),
                section_text_search=MagicMock(),
                text_query="   ",
            )
        query.join.assert_not_called()


class SectionTextSearchAvailabilityTests(unittest.TestCase):
    def test_text_query_is_rejected_when_index_table_is_unavailable(self) -> None:
        query = _chained_query()
        deps = _service_deps(query, text_search_available=False)

        with self.assertRaises(ValidationError) as caught:
            _ = run_sections(
                deps,
                ctx=_CTX,
                parsed_args=_parsed_args(text_query="material adverse effect"),
            )

        self.assertEqual(
            caught.exception.messages,
            {"text_query": [SECTION_TEXT_SEARCH_UNAVAILABLE_MESSAGE]},
        )
        query.join.assert_not_called()
        query.all.assert_not_called()

    def test_non_text_search_ignores_unavailable_index_table(self) -> None:
        query = _chained_query()
        deps = _service_deps(query, text_search_available=False)

        response = run_sections(deps, ctx=_CTX, parsed_args=_parsed_args(year=[2020]))

        self.assertEqual(response["results"], [])
        query.join.assert_not_called()
        query.all.assert_called_once()

    def test_candidate_search_rejects_unavailable_index_before_joining(self) -> None:
        query = _query_mock()
        with self.assertRaisesRegex(ValidationError, "not available"):
            _ = apply_section_text_join(
                query,
                latest=MagicMock(),
                section_text_search=None,
                text_query="material adverse effect",
            )
        query.join.assert_not_called()


class StatementTimeoutTests(unittest.TestCase):
    def test_text_search_queries_carry_the_statement_timeout_option(self) -> None:
        session = Session(create_engine("sqlite://"))
        query = apply_section_text_join(
            session.query(LatestSectionsSearch.section_uuid),
            latest=LatestSectionsSearch,
            section_text_search=SectionTextSearch,
            text_query="material adverse effect",
        )

        self.assertEqual(
            query.get_execution_options()["max_statement_time"],
            TEXT_SEARCH_MAX_STATEMENT_SECONDS,
        )
        compiled_sql = str(query.statement.compile(dialect=mysql.dialect()))
        self.assertIn("INNER JOIN __main_schema__.section_text_search", compiled_sql)

    def test_bounded_statement_wraps_mysql_statements_that_opt_in(self) -> None:
        mysql_connection = SimpleNamespace(dialect=SimpleNamespace(name="mysql"))
        context = SimpleNamespace(execution_options={"max_statement_time": 20})

        statement, parameters = bounded_statement(
            mysql_connection, None, "SELECT 1", ("p",), context, False
        )

        self.assertEqual(statement, "SET STATEMENT max_statement_time=20 FOR SELECT 1")
        self.assertEqual(parameters, ("p",))

    def test_bounded_statement_leaves_other_statements_alone(self) -> None:
        mysql_connection = SimpleNamespace(dialect=SimpleNamespace(name="mysql"))
        sqlite_connection = SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))
        bounded = SimpleNamespace(execution_options={"max_statement_time": 20})
        unbounded = SimpleNamespace(execution_options={})

        for connection, context in (
            (mysql_connection, unbounded),
            (sqlite_connection, bounded),
            (mysql_connection, None),
        ):
            with self.subTest(dialect=connection.dialect.name, context=context):
                statement, _ = bounded_statement(
                    connection, None, "SELECT 1", (), context, False
                )
                self.assertEqual(statement, "SELECT 1")

    def test_sqlite_execution_passes_through_the_listener_unchanged(self) -> None:
        engine = create_engine("sqlite://")
        event.listen(engine, "before_cursor_execute", bounded_statement, retval=True)
        executed: list[str] = []

        @event.listens_for(engine, "after_cursor_execute")
        def _record(conn: object, cursor: object, statement: str, *args: object) -> None:
            executed.append(statement)

        with engine.connect() as connection:
            value = connection.execute(
                select(1).execution_options(max_statement_time=20)
            ).scalar()

        self.assertEqual(value, 1)
        self.assertTrue(all(not statement.startswith("SET STATEMENT") for statement in executed))

    def test_main_db_engine_gets_a_session_statement_ceiling_on_mysql_only(self) -> None:
        for uri, expected in (
            ("mysql+pymysql://user:pass@db.internal:3306/pdx", "SET SESSION max_statement_time=55, SESSION tx_read_only=1"),
            ("mariadb+pymysql://user:pass@db.internal:3306/pdx", "SET SESSION max_statement_time=55, SESSION tx_read_only=1"),
            ("sqlite:///:memory:", None),
        ):
            with self.subTest(uri=uri):
                app = Flask("statement-timeout-test")
                app.config["SQLALCHEMY_DATABASE_URI"] = uri
                app.config["MAIN_DB_SCHEMA"] = ""
                configure_auth_bind(app, auth_database_uri="sqlite:///:memory:")
                configure_main_db(app)
                connect_args = cast(
                    dict[str, object],
                    app.config["SQLALCHEMY_ENGINE_OPTIONS"].get("connect_args", {}),
                )
                self.assertEqual(connect_args.get("init_command"), expected)

    def test_main_db_socket_waits_are_bounded_above_the_statement_ceiling(self) -> None:
        # Regression (2026-12-21): the database machine stalled, the server-side
        # statement limit could not fire, and API threads waited on the socket
        # with no limit until /healthz starved.
        for uri, bounded in (
            ("mysql+pymysql://user:pass@db.internal:3306/pdx", True),
            ("mariadb+pymysql://user:pass@db.internal:3306/pdx", True),
            ("sqlite:///:memory:", False),
        ):
            with self.subTest(uri=uri):
                app = Flask("socket-timeout-test")
                app.config["SQLALCHEMY_DATABASE_URI"] = uri
                app.config["MAIN_DB_SCHEMA"] = ""
                configure_auth_bind(app, auth_database_uri="sqlite:///:memory:")
                configure_main_db(app)
                connect_args = cast(
                    dict[str, object],
                    app.config["SQLALCHEMY_ENGINE_OPTIONS"].get("connect_args", {}),
                )
                if not bounded:
                    self.assertNotIn("read_timeout", connect_args)
                    self.assertNotIn("write_timeout", connect_args)
                    continue
                for option in ("read_timeout", "write_timeout"):
                    seconds = cast(int, connect_args[option])
                    # Above the 55s statement ceiling, so a statement the server
                    # is still allowed to run is never cut off by the client.
                    self.assertGreater(seconds, 55)
                    self.assertLessEqual(seconds, 120)

    def test_main_db_socket_timeout_keeps_an_explicit_override(self) -> None:
        app = Flask("socket-timeout-override-test")
        app.config["SQLALCHEMY_DATABASE_URI"] = "mysql+pymysql://user:pass@db.internal:3306/pdx"
        app.config["MAIN_DB_SCHEMA"] = ""
        app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {"connect_args": {"read_timeout": 300}}
        configure_auth_bind(app, auth_database_uri="sqlite:///:memory:")
        configure_main_db(app)
        connect_args = cast(
            dict[str, object], app.config["SQLALCHEMY_ENGINE_OPTIONS"]["connect_args"]
        )
        self.assertEqual(connect_args["read_timeout"], 300)

    def test_is_statement_timeout_error_matches_mariadb_error_1969(self) -> None:
        self.assertTrue(is_statement_timeout_error(_statement_timeout()))
        self.assertFalse(
            is_statement_timeout_error(
                OperationalError("SELECT 1", {}, Exception(2013, "Lost connection"))
            )
        )
        self.assertFalse(is_statement_timeout_error(OperationalError("SELECT 1", {}, None)))

    def test_text_search_timeout_becomes_a_client_facing_error(self) -> None:
        query = _chained_query()
        query.all.side_effect = _statement_timeout()
        deps = _service_deps(query)

        with self.assertRaises(ValidationError) as caught:
            _ = run_sections(
                deps,
                ctx=_CTX,
                parsed_args=_parsed_args(text_query="agre*", text_match_mode="phrase"),
            )

        self.assertEqual(
            caught.exception.messages,
            {"text_query": [text_query_too_expensive_message("phrase", for_sections=True)]},
        )
        # A phrase search races both plans, so a query that times out under each
        # one rolls back per aborted attempt before the error surfaces.
        deps.db.session.rollback.assert_called()

    def test_a_page_without_text_that_times_out_says_how_to_get_one(self) -> None:
        query = _chained_query()
        query.all.side_effect = _statement_timeout()
        with self.assertRaises(ValidationError) as caught:
            _ = run_sections(_service_deps(query), ctx=_CTX, parsed_args=_parsed_args(year=[2020]))
        self.assertEqual(caught.exception.messages, {"page": [page_too_slow_message("year", 1)]})

    def test_the_advice_for_a_slow_page_leaves_out_what_the_request_already_does(self) -> None:
        for sort_by, page in (("year", 1), ("year", 2), ("target", 1), ("acquirer", 3)):
            with self.subTest(sort_by=sort_by, page=page):
                message = page_too_slow_message(sort_by, page)
                self.assertIn("took too long", message)
                self.assertEqual("sort by year" in message, sort_by != "year")
                self.assertEqual("earlier page" in message, page > 1)

    def test_other_operational_errors_propagate(self) -> None:
        for parsed_args, error in (
            (_parsed_args(text_query="material"), OperationalError("SELECT 1", {}, Exception(2013, "gone"))),
            (_parsed_args(year=[2020]), OperationalError("SELECT 1", {}, Exception(2013, "gone"))),
        ):
            with self.subTest(text_query=parsed_args["text_query"]):
                query = _chained_query()
                query.all.side_effect = error
                deps = _service_deps(query)
                with self.assertRaises(OperationalError):
                    _ = run_sections(deps, ctx=_CTX, parsed_args=parsed_args)
                deps.db.session.rollback.assert_not_called()


class SectionExactCountCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(patch("backend.services.sections_service.known_release_counts", return_value=None))

    def test_a_timed_out_count_leaves_only_a_bound(self) -> None:
        for mode in ("exact", "auto"):
            with self.subTest(mode=mode):
                query = _chained_query()
                query.all.return_value = [{}] * 6
                deps = _service_deps(query)
                args = _parsed_args(text_query="sample", page=3, page_size=5, count_mode=mode)
                with patch("backend.services.sections_service.budgeted_exact_count", return_value=None):
                    response = run_sections(deps, ctx=_CTX, parsed_args=args)
                self.assertEqual(response["count_metadata"]["method"], "filtered_lower_bound")
                self.assertEqual(response["count_metadata"]["planning_reliability"], "low")
                self.assertTrue(response["total_count_is_approximate"])

    def test_a_failed_count_is_tried_again_after_two_minutes(self) -> None:
        self.addCleanup(reset_text_plan_cache)
        now = 1000.0
        attempts = MagicMock(side_effect=[_statement_timeout(), 18652])
        with patch("backend.core.caching.time.time", side_effect=lambda: now):
            totals = []
            for now in (1000.0, 1100.0, 1121.0):
                totals.append(
                    budgeted_exact_count(
                        MagicMock(), cached_exact_query_count=attempts, query=MagicMock(), cache_key="slow-moment"
                    )
                )
        self.assertEqual(totals, [None, None, 18652])
        self.assertEqual(attempts.call_count, 2)

    def test_empty_page_offset_cannot_be_a_lower_bound_on_matches(self) -> None:
        for mode in ("exact", "auto"):
            with self.subTest(mode=mode):
                deps = _service_deps(_chained_query())
                args = _parsed_args(text_query="sample", page=3, page_size=5, count_mode=mode)
                with patch("backend.services.sections_service.budgeted_exact_count", return_value=None):
                    response = run_sections(deps, ctx=_CTX, parsed_args=args)
                self.assertEqual(response["total_count"], 0)
                self.assertTrue(response["total_count_is_approximate"])
                self.assertFalse(response["has_next"])

    def test_past_end_without_text_still_limits_count_duration(self) -> None:
        deps = _service_deps(_chained_query())
        args = _parsed_args(page=1000000, page_size=5, count_mode="auto")
        with patch("backend.services.sections_service.budgeted_exact_count", return_value=None) as counted:
            response = run_sections(deps, ctx=_CTX, parsed_args=args)
        counted.assert_called_once()
        self.assertEqual(response["count_metadata"]["method"], "filtered_lower_bound")
        self.assertEqual(response["total_count"], 0)
        self.assertFalse(response["has_next"])

    def test_last_page_section_total_survives_distinct_agreement_count_timeout(self) -> None:
        query = _chained_query()
        query.all.return_value = [{}] * 2
        deps = _service_deps(query)
        args = _parsed_args(text_query="sample", page=2, page_size=5, count_mode="exact")
        with patch("backend.services.sections_service.budgeted_exact_count", return_value=None):
            response = run_sections(deps, ctx=_CTX, parsed_args=args)
        self.assertEqual(response["total_count"], 7)
        self.assertFalse(response["total_count_is_approximate"])
        self.assertNotIn("total_agreement_count", response)
        notes = cast(dict[str, list[str]], response["interpretation"])["notes"]
        self.assertIn("The count of agreements timed out", notes[-1])
        self.assertFalse([note for note in notes if note.startswith("Counts were computed exactly")])

    def test_exact_count_mode_memoizes_section_and_agreement_counts(self) -> None:
        query = _chained_query()
        deps = _service_deps(query)
        deps._cached_exact_query_count.side_effect = [7, 3]
        parsed_args = _parsed_args(
            text_query="material adverse effect",
            count_mode="exact",
            page=2,
            page_size=5,
        )

        response = run_sections(deps, ctx=_CTX, parsed_args=parsed_args)

        cache_key = build_search_count_cache_key("sections", parsed_args)
        self.assertEqual(
            [call.kwargs["cache_key"] for call in deps._cached_exact_query_count.call_args_list],
            [cache_key, f"{cache_key}:agreements"],
        )
        self.assertEqual(response["total_agreement_count"], 3)
        self.assertEqual(response["count_metadata"]["method"], "query_count")
        self.assertEqual(response["count_metadata"]["mode"], "exact")
        query.one.assert_not_called()

    def test_visibility_changes_invalidate_both_cached_counts_within_a_release(self) -> None:
        deps = _service_deps(_chained_query())
        deps._cached_exact_query_count.side_effect = [7, 3, 6, 2]
        args = _parsed_args(text_query="sample", count_mode="exact", page=2, page_size=5)
        with patch("backend.services.sections_service._ineligible_section_agreement_uuids",
                   side_effect=[(), ("a1",)]):
            run_sections(deps, ctx=_CTX, parsed_args=args)
            run_sections(deps, ctx=_CTX, parsed_args=args)
        first, first_agreements, second, second_agreements = [
            call.kwargs["cache_key"] for call in deps._cached_exact_query_count.call_args_list
        ]
        self.assertNotEqual(first, second)
        self.assertNotEqual(first_agreements, second_agreements)

    def test_a_stored_total_answers_a_count_that_timed_out_before(self) -> None:
        reset_text_plan_cache()
        self.addCleanup(reset_text_plan_cache)
        self.enterContext(patch("backend.services.search_counts.unverified_dump_request", return_value=False))
        query = _chained_query()
        # The first statement reads agreements by position, and the page reads section IDs.
        query.all.return_value = [{0: "a1", 1: "Stored After Timeout"}] * 6
        deps = _service_deps(query)
        deps._cached_exact_query_count.side_effect = _statement_timeout()
        args = {"target": ["Stored After Timeout"], "page_size": 5}
        exact = _parsed_args(**args, count_mode="exact")
        self.addCleanup(search_count_store.clear)

        first = run_sections(deps, ctx=_CTX, parsed_args=exact)
        remember_exact_count(build_search_count_cache_key("sections", exact), 18_652)
        for mode in ("auto", "exact"):
            with self.subTest(mode=mode):
                response = run_sections(deps, ctx=_CTX, parsed_args=_parsed_args(**args, count_mode=mode))
                self.assertEqual(
                    (response["total_count"], response["total_count_is_approximate"]), (18_652, False)
                )

        self.assertEqual((first["total_count"], first["count_metadata"]["method"]), (6, "filtered_lower_bound"))


class SectionTextSchemaTests(unittest.TestCase):
    def test_text_search_rejects_unbounded_deep_pages(self) -> None:
        with self.assertRaisesRegex(ValidationError, "pages up to 100"):
            _ = SectionsArgsSchema().load(
                {"text_query": "material adverse effect", "page": 101}
            )

    def test_non_text_section_listing_keeps_existing_page_behavior(self) -> None:
        loaded = cast(dict[str, object], SectionsArgsSchema().load({"page": 101}))
        self.assertEqual(loaded["page"], 101)


if __name__ == "__main__":
    unittest.main()


class PhrasePlanRaceTests(unittest.TestCase):
    """A phrase search must survive either plan timing out on its own."""

    def setUp(self) -> None:
        reset_text_plan_cache()

    def tearDown(self) -> None:
        reset_text_plan_cache()

    def test_first_plan_timeout_falls_back_to_the_other_plan(self) -> None:
        query = _chained_query()
        query.all.side_effect = [_statement_timeout(), []]
        deps = _service_deps(query)

        result = run_sections(
            deps,
            ctx=cast(Any, _CTX),
            parsed_args=_parsed_args(
                text_query="material adverse effect", text_match_mode="phrase"
            ),
        )

        self.assertEqual(cast(dict[str, object], result)["results"], [])
        self.assertEqual(query.all.call_count, 2, "both plans should be attempted")
        deps.db.session.rollback.assert_called_once()

    def test_cold_cache_retries_the_first_plan_with_the_full_budget(self) -> None:
        # Just after a database restart: the date-ordered page misses its short
        # race budget, the FULLTEXT plan overflows its result cache on a common
        # phrase, and the date-ordered plan then succeeds given the full budget.
        parsed_args = _parsed_args(
            text_query="material adverse effect means", text_match_mode="phrase"
        )
        query = _chained_query()
        query.all.side_effect = [_statement_timeout(), _fts_out_of_memory(), []]
        deps = _service_deps(query)

        result = run_sections(deps, ctx=cast(Any, _CTX), parsed_args=parsed_args)

        self.assertEqual(cast(dict[str, object], result)["results"], [])
        self.assertEqual(query.all.call_count, 3)
        self.assertEqual(deps.db.session.rollback.call_count, 2)
        # The retry runs under its own budget, not the 2s race budget. No count
        # follows an empty first page, so the last budget set is the retry's.
        self.assertEqual(
            query.execution_options.call_args_list[-1].kwargs,
            {"max_statement_time": _TEXT_PLAN_COLD_RETRY_SECONDS},
        )
        self.assertEqual(
            _remembered_text_plan(_plan_key(parsed_args)),
            TEXT_PLAN_DATE_SCAN,
        )

    def test_no_retry_unless_the_fallback_overflowed_after_a_cut_short_first_try(
        self,
    ) -> None:
        # Only "date scan cut short, then FULLTEXT overflowed" says the phrase is
        # common and its date-ordered page cheap. Anything else fails as before.
        for first, second in (
            (_fts_out_of_memory(), _fts_out_of_memory()),
            (_statement_timeout(), _statement_timeout()),
            (_fts_out_of_memory(), _statement_timeout()),
        ):
            with self.subTest(first=first, second=second):
                reset_text_plan_cache()
                query = _chained_query()
                query.all.side_effect = [first, second, []]
                deps = _service_deps(query)
                with self.assertRaises(ValidationError):
                    _ = run_sections(
                        deps,
                        ctx=cast(Any, _CTX),
                        parsed_args=_parsed_args(
                            text_query="material adverse effect",
                            text_match_mode="phrase",
                        ),
                    )
                self.assertEqual(query.all.call_count, 2)

    def test_unrelated_fallback_error_is_not_retried(self) -> None:
        query = _chained_query()
        query.all.side_effect = [
            _statement_timeout(),
            InternalError("SELECT 1", {}, Exception(1105, "unknown")),
            [],
        ]
        deps = _service_deps(query)
        with self.assertRaises(InternalError):
            _ = run_sections(
                deps,
                ctx=cast(Any, _CTX),
                parsed_args=_parsed_args(
                    text_query="material adverse effect", text_match_mode="phrase"
                ),
            )
        self.assertEqual(query.all.call_count, 2)
        deps.db.session.rollback.assert_called_once()

    def _race_budgets(self, sections_in_range: object, **args: object) -> list[float]:
        """The time limits of a phrase search by common words that no plan answers."""
        reset_text_plan_cache()
        query = _chained_query()
        query.all.side_effect = [_statement_timeout(), _statement_timeout()]
        query.scalar.side_effect = [sections_in_range]
        with (
            patch("backend.services.sections_service.word_frequency", return_value=MANY_CANDIDATES),
            self.assertRaises(ValidationError),
        ):
            _ = run_sections(
                _service_deps(query),
                ctx=cast(Any, _CTX),
                parsed_args=_parsed_args(text_query="fiduciary out", text_match_mode="phrase", **args),
            )
        # The first calls build both plans. The race then sets the time of each try.
        return [round(call.kwargs["max_statement_time"]) for call in query.execution_options.call_args_list[-2:]]

    def test_only_a_short_date_range_gives_the_date_ordered_plan_the_larger_share(self) -> None:
        limit = text_search_plans._BOUNDED_SCAN_SECTIONS
        # The mock answers at once, so only the limit of one statement applies to the second try.
        usual = [_TEXT_PLAN_SHORT_ATTEMPT_SECONDS, TEXT_SEARCH_MAX_STATEMENT_SECONDS]
        for args in ({"year": [2000]}, {"filed_after": "2024-01-01", "filed_before": "2024-02-01"}):
            with self.subTest(args=args):
                self.assertEqual(self._race_budgets(limit, **args)[0], _TEXT_PLAN_BOUNDED_SCAN_SECONDS)
        for args in ({"year_min": 2001}, {"year": [2024]}, {"filed_before": "2024-01-01"}):
            with self.subTest(args=args):
                self.assertEqual(self._race_budgets(limit + 1, **args), usual)
                self.assertEqual(self._race_budgets(_statement_timeout(), **args), usual)
        for args in ({}, {"deal_type": ["merger"]}, {"year": [2000], "sort_by": "target"}):
            with self.subTest(args=args):
                self.assertEqual(self._race_budgets(AssertionError("counted the range"), **args), usual)

    def test_the_count_of_a_date_range_stops_at_the_limit_and_reads_only_the_date_index(self) -> None:
        statements: list[Any] = []

        def scalar(query: Any) -> int:
            statements.append(query)
            return 3

        with patch.object(Query, "scalar", scalar):
            short = text_search_plans.has_short_date_range(
                SimpleNamespace(session=Session(create_engine("sqlite://"))),
                latest=LatestSectionsSearch,
                parsed_args=_parsed_args(year=[2020], filed_after="2020-02-01", deal_type=["merger"]),
            )
        self.assertTrue(short)
        (query,) = statements
        sql = " ".join(
            str(query.statement.compile(dialect=mysql.dialect(), compile_kwargs={"literal_binds": True})).split()
        )
        self.assertRegex(
            sql,
            r"^SELECT count\(\*\) AS \w+ FROM \(SELECT 1 AS found FROM \S*latest_sections_search "
            r"WHERE \S+filing_date >= '2020-01-01' AND \S+filing_date < '2021-01-01' AND \S+filing_date >= '2020-02-01' "
            rf"LIMIT {text_search_plans._BOUNDED_SCAN_SECTIONS + 1}\) AS",
        )
        self.assertEqual(query.get_execution_options()["max_statement_time"], 2)

    def test_a_long_scan_leaves_the_full_text_plan_the_rest_of_the_race(self) -> None:
        clock = [1000.0]
        query = _chained_query()

        def time_out() -> list[object]:
            clock[0] += query.execution_options.call_args.kwargs["max_statement_time"]
            raise _statement_timeout()

        query.all.side_effect = time_out
        with (
            patch(f"{text_search_plans.__name__}.time", SimpleNamespace(monotonic=lambda: clock[0])),
            self.assertRaises(DatabaseError),
        ):
            _ = fetch_with_text_plan_race(
                MagicMock(), fulltext_query=query, date_scan_query=query, cache_key=None, offset=0, limit=11,
                frequency=lambda: MANY_CANDIDATES, bounded_scan=lambda: True,
            )
        self.assertEqual(clock[0] - 1000, text_search_plans._TEXT_PLAN_RACE_SECONDS)

    def test_a_page_that_ran_out_of_time_can_be_tried_again(self) -> None:
        # The failed try left pages in memory, so the same search often works at once.
        query = _chained_query()
        query.all.side_effect = [_statement_timeout(), _statement_timeout(), _statement_timeout(), []]

        def search() -> None:
            with patch("backend.services.sections_service.word_frequency", return_value=MANY_CANDIDATES):
                _ = run_sections(
                    _service_deps(query), ctx=cast(Any, _CTX),
                    parsed_args=_parsed_args(text_query="fiduciary out", text_match_mode="phrase"),
                )

        with self.assertRaises(ValidationError):
            search()
        search()
        self.assertEqual(query.all.call_count, 4)

    def test_cold_cache_retry_that_still_fails_is_a_client_error(self) -> None:
        query = _chained_query()
        query.all.side_effect = [_statement_timeout(), _fts_out_of_memory(), _statement_timeout()]
        deps = _service_deps(query)

        with self.assertRaises(ValidationError) as caught:
            _ = run_sections(
                deps,
                ctx=cast(Any, _CTX),
                parsed_args=_parsed_args(
                    text_query="material adverse effect means", text_match_mode="phrase"
                ),
            )

        self.assertEqual(
            caught.exception.messages, {"text_query": [text_query_too_expensive_message("phrase", for_sections=True)]}
        )
        self.assertEqual(query.all.call_count, 3)

    def test_remembered_plan_skips_the_race_on_later_pages(self) -> None:
        parsed_args = _parsed_args(
            text_query="material adverse effect", text_match_mode="phrase"
        )
        _remember_text_plan(_plan_key(parsed_args), TEXT_PLAN_DATE_SCAN)
        query = _chained_query()
        deps = _service_deps(query)

        _ = run_sections(deps, ctx=cast(Any, _CTX), parsed_args=parsed_args)

        self.assertEqual(
            query.all.call_count, 1, "a remembered plan should run without racing"
        )
        deps.db.session.rollback.assert_not_called()

    def test_clause_count_timeout_preserves_the_page_and_separate_count_fallback(self) -> None:
        for mode in ("any_terms", "all_terms"):
            with self.subTest(mode=mode):
                reset_text_plan_cache()
                query = _chained_query()
                window = _chained_query()
                query.add_columns.return_value = window
                window.all.side_effect = _statement_timeout()
                query.all.return_value = [{}] * 3
                deps = _service_deps(query)
                deps._cached_exact_query_count.side_effect = _statement_timeout()
                args = _parsed_args(text_query="sample*", text_match_mode=mode, standard_id=["example"], page_size=2)
                with (
                    patch("backend.services.sections_service.expand_taxonomy_standard_ids_cached", return_value=("example",)),
                    patch("backend.services.sections_service.standard_id_filter_expr", return_value=True),
                    patch("backend.services.sections_service.taxonomy_total_note", return_value=""),
                ):
                    response = run_sections(deps, ctx=_CTX, parsed_args=args)
                self.assertEqual(response["count_metadata"]["method"], "filtered_lower_bound")
                self.assertTrue(response["has_next"])
                self.assertTrue(response["total_count_is_approximate"])
                self.assertEqual(deps.db.session.rollback.call_count, 2)
                deps._cached_exact_query_count.assert_called_once()
                window.all.assert_called_once()
                query.all.assert_called_once()

    def test_a_requested_count_of_words_does_not_race(self) -> None:
        for mode in ("all_terms", "any_terms"):
            with self.subTest(mode=mode):
                reset_text_plan_cache()
                query = _chained_query()
                query.all.side_effect = [_statement_timeout(), []]
                deps = _service_deps(query)

                # The date-ordered plan stops at a full page, so it cannot give the total.
                with self.assertRaises(ValidationError):
                    _ = run_sections(
                        deps,
                        ctx=cast(Any, _CTX),
                        parsed_args=_parsed_args(
                            text_query="material adverse effect", text_match_mode=mode, count_mode="exact"
                        ),
                    )
                self.assertEqual(query.all.call_count, 1)

    def test_exhausted_remembered_plan_tries_the_other_with_the_short_budget(self) -> None:
        for remembered, alternate, error in (
            (TEXT_PLAN_DATE_SCAN, TEXT_PLAN_FULLTEXT, _statement_timeout()),
            (TEXT_PLAN_FULLTEXT, TEXT_PLAN_DATE_SCAN, _fts_out_of_memory()),
        ):
            with self.subTest(remembered=remembered):
                _remember_text_plan("same-filter", remembered)
                plans = {remembered: _chained_query(), alternate: _chained_query()}
                plans[remembered].all.side_effect = error
                plans[alternate].all.return_value = ["hit"]
                db = MagicMock()
                rows, _ = fetch_with_text_plan_race(
                    db,
                    fulltext_query=plans[TEXT_PLAN_FULLTEXT],
                    date_scan_query=plans[TEXT_PLAN_DATE_SCAN],
                    cache_key="same-filter",
                    offset=50,
                    limit=26,
                )
                self.assertEqual(rows, ["hit"])
                db.session.rollback.assert_called_once()
                plans[alternate].execution_options.assert_called_once_with(
                    max_statement_time=_TEXT_PLAN_SHORT_ATTEMPT_SECONDS
                )
                plans[alternate].offset.assert_called_once_with(50)
                plans[alternate].limit.assert_called_once_with(26)
                self.assertEqual(_remembered_text_plan("same-filter"), alternate)

    def test_remembered_plan_does_not_retry_unrelated_database_errors(self) -> None:
        args = _parsed_args(text_query="material adverse effect")
        _remember_text_plan(_plan_key(args), TEXT_PLAN_DATE_SCAN)
        query = _chained_query()
        query.all.side_effect = [OperationalError("SELECT 1", {}, Exception(2013, "gone")), []]
        with self.assertRaises(OperationalError):
            run_sections(_service_deps(query), ctx=cast(Any, _CTX), parsed_args=args)
        self.assertEqual(query.all.call_count, 1)

    def test_remembered_plan_never_gets_an_extra_cold_retry(self) -> None:
        args = _parsed_args(text_query="material adverse effect")
        _remember_text_plan(_plan_key(args), TEXT_PLAN_DATE_SCAN)
        query = _chained_query()
        query.all.side_effect = [_statement_timeout(), _fts_out_of_memory(), []]
        with self.assertRaises(ValidationError):
            run_sections(_service_deps(query), ctx=cast(Any, _CTX), parsed_args=args)
        self.assertEqual(query.all.call_count, 2)

    def test_plan_choice_is_remembered_after_a_fallback(self) -> None:
        parsed_args = _parsed_args(
            text_query="material adverse effect", text_match_mode="phrase"
        )
        query = _chained_query()
        query.all.side_effect = [_statement_timeout(), []]
        deps = _service_deps(query)
        _ = run_sections(deps, ctx=cast(Any, _CTX), parsed_args=parsed_args)

        # Second request for the same signature reuses the winner, no second attempt.
        second_query = _chained_query()
        second_deps = _service_deps(second_query)
        _ = run_sections(second_deps, ctx=cast(Any, _CTX), parsed_args=parsed_args)

        self.assertEqual(second_query.all.call_count, 1)
        second_deps.db.session.rollback.assert_not_called()


class SortPlanTests(unittest.TestCase):
    """No index can sort by target or acquirer, so the plan that wins by date can lose there."""

    def setUp(self) -> None:
        for reset in (reset_text_plan_cache, search_count_store.clear):
            reset()
            self.addCleanup(reset)
        self.attempts: list[tuple[str, int]] = []

    def _plan(self, name: str, outcome: object) -> MagicMock:
        """A query that records its name and its time limit when it runs."""
        plan = _chained_query()
        limits = [20]

        def options(**kwargs: int) -> MagicMock:
            limits.append(kwargs.get("max_statement_time", limits[-1]))
            return plan

        def run() -> object:
            self.attempts.append((name, limits[-1]))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        plan.execution_options.side_effect = options
        plan.all.side_effect = run
        return plan

    def _search(
        self, *, scan: object = (), fulltext: object = (), count: object = 0, **args: object
    ) -> list[tuple[str, int]]:
        """Run one phrase search and return its attempts, in order."""
        self.attempts.clear()
        query = self._plan("scan", scan)
        query.add_columns.return_value = self._plan("fulltext", fulltext)
        query.add_columns.side_effect = None
        deps = _service_deps(query)
        deps._cached_exact_query_count.side_effect = [count, count]
        _ = run_sections(
            deps, ctx=cast(Any, _CTX), parsed_args=_parsed_args(**{"text_query": "no shop", "page_size": 5, **args})
        )
        return list(self.attempts)

    def test_the_winner_of_a_date_sort_does_not_choose_the_plan_of_another_sort(self) -> None:
        self.assertEqual(self._search(), [("scan", 2)])
        self.assertEqual(self._search(page=2), [("scan", 20)])  # remembered
        self.assertEqual(self._search(sort_by="target"), [("scan", 2)])
        # Target and acquirer cost the same, so they share a plan.
        self.assertEqual(self._search(sort_by="acquirer"), [("scan", 20)])
        # The oldest filings can need the other plan than the newest.
        self.assertEqual(self._search(sort_direction="asc"), [("scan", 2)])
        # The other sorts left the choice for the date sort as it was.
        self.assertEqual(self._search(page=2), [("scan", 20)])

    def test_a_new_sort_starts_with_its_own_short_try(self) -> None:
        for sort_by in ("target", "acquirer"):
            with self.subTest(sort_by=sort_by):
                reset_text_plan_cache()
                _ = self._search()  # the scan wins by date
                first = self._search(sort_by=sort_by, scan=_statement_timeout())
                self.assertEqual(first, [("scan", 2), ("fulltext", 20)])
                self.assertEqual(self._search(sort_by=sort_by, page=2), [("fulltext", 20)])

    def test_no_search_page_holds_its_slot_longer_than_a_short_and_a_full_try(self) -> None:
        # The clock is read before and after the candidate count, and after the index runs
        # out of memory. The count and both tries share one time.
        for counted, elapsed, retry in (
            (0, 5, [("scan", 8)]), (0, 16, [("scan", 6)]), (0, 22, []), (2, 17, [("scan", 5)])
        ):
            with self.subTest(counted=counted, elapsed=elapsed):
                reset_text_plan_cache()
                with (
                    patch(
                        "backend.services.text_search_plans.time.monotonic",
                        side_effect=[100.0, 100.0 + counted, 100.0 + elapsed],
                    ),
                    self.assertRaises(ValidationError),
                ):
                    _ = self._search(sort_by="target", scan=_statement_timeout(), fulltext=_fts_out_of_memory())
                self.assertEqual(self.attempts, [("scan", 2), ("fulltext", 20 - counted), *retry])

    def test_both_plans_failing_is_the_documented_422(self) -> None:
        with self.assertRaises(ValidationError) as caught:
            _ = self._search(sort_by="target", scan=_statement_timeout(), fulltext=_statement_timeout())
        self.assertEqual(caught.exception.messages, {"text_query": [text_query_too_expensive_message("phrase", for_sections=True)]})
        self.assertEqual(len(self.attempts), 2)

    def test_a_remembered_plan_belongs_to_one_search_and_the_store_is_bounded(self) -> None:
        searches: list[dict[str, object]] = [
            {}, {"sort_direction": "asc"}, {"sort_by": "target"}, {"text_query": "material effect"},
            {"text_match_mode": "all_terms"}, {"year": [2020]}, {"target": ["A"]}, {"standard_id": ["ma.x"]},
        ]
        keys = {_plan_key(_parsed_args(**{"text_query": "material adverse", **args})) for args in searches}
        self.assertEqual(len(keys), len(searches))
        for number in range(_TEXT_PLAN_CACHE_MAX_KEYS + 50):
            _remember_text_plan(f"search-{number}", TEXT_PLAN_FULLTEXT)
        self.assertEqual(len(_text_plan_cache), _TEXT_PLAN_CACHE_MAX_KEYS)


class FtsResultCacheLimitTests(unittest.TestCase):
    """innodb_ft_result_cache_limit converts an OOM risk into a catchable error.

    Bounding the FULLTEXT result cache is what stops a dense phrase from
    exhausting the server, but it surfaces as error 128 rather than a timeout,
    so every path that already tolerates a timeout has to tolerate this too.
    """

    def setUp(self) -> None:
        reset_text_plan_cache()

    def tearDown(self) -> None:
        reset_text_plan_cache()

    def test_error_128_is_recognised_and_grouped_with_timeouts(self) -> None:
        self.assertTrue(is_fts_result_cache_error(_fts_out_of_memory()))
        self.assertFalse(is_fts_result_cache_error(_statement_timeout()))
        for exc in (_fts_out_of_memory(), _statement_timeout()):
            self.assertTrue(is_text_plan_exhausted_error(exc))
        self.assertFalse(
            is_text_plan_exhausted_error(
                OperationalError("SELECT 1", {}, Exception(2013, "gone"))
            )
        )

    def test_result_cache_overflow_falls_back_to_the_other_plan(self) -> None:
        query = _chained_query()
        query.all.side_effect = [_fts_out_of_memory(), []]
        deps = _service_deps(query)

        result = run_sections(
            deps,
            ctx=cast(Any, _CTX),
            parsed_args=_parsed_args(
                text_query="material adverse effect", text_match_mode="phrase"
            ),
        )

        self.assertEqual(cast(dict[str, object], result)["results"], [])
        self.assertEqual(query.all.call_count, 2)

    def test_result_cache_overflow_on_both_plans_is_a_client_error(self) -> None:
        query = _chained_query()
        query.all.side_effect = _fts_out_of_memory()
        deps = _service_deps(query)

        with self.assertRaises(ValidationError) as caught:
            _ = run_sections(
                deps,
                ctx=cast(Any, _CTX),
                parsed_args=_parsed_args(
                    text_query="material adverse effect", text_match_mode="phrase"
                ),
            )

        # Never a 500: the caller gets the same actionable message as a timeout.
        self.assertEqual(
            caught.exception.messages,
            {"text_query": [text_query_too_expensive_message("phrase", for_sections=True)]},
        )

    def test_unrelated_database_errors_still_propagate(self) -> None:
        query = _chained_query()
        query.all.side_effect = InternalError("SELECT 1", {}, Exception(1105, "unknown"))
        deps = _service_deps(query)

        with self.assertRaises(InternalError):
            _ = run_sections(
                deps,
                ctx=cast(Any, _CTX),
                parsed_args=_parsed_args(
                    text_query="material adverse effect", text_match_mode="phrase"
                ),
            )


class PhraseCountQueryShapeTests(unittest.TestCase):
    """An exact count must never be taken against the date-ordered plan.

    The two plans select the same rows, but only the FULLTEXT one carries a
    candidate predicate. Counting the other runs the phrase REGEXP across the
    whole corpus rather than across the phrase's candidates, which no budget can
    absorb -- it silently turned every exact count into a bare lower bound.
    """

    def setUp(self) -> None:
        reset_text_plan_cache()

    def tearDown(self) -> None:
        reset_text_plan_cache()

    def test_exact_count_uses_the_candidate_narrowed_query(self) -> None:
        parsed_args = _parsed_args(
            text_query="material adverse effect",
            text_match_mode="phrase",
            count_mode="exact",
        )
        # Force the date-ordered plan to serve the page.
        _remember_text_plan(_plan_key(parsed_args), TEXT_PLAN_DATE_SCAN)
        query = _chained_query()
        # The first page alone cannot tell us the total when there is another.
        query.all.return_value = [{}] * (parsed_args["page_size"] + 1)
        deps = _service_deps(query)
        counted: list[object] = []
        deps._cached_exact_query_count.side_effect = lambda q, **_kw: (
            counted.append(q) or 0
        )

        _ = run_sections(deps, ctx=cast(Any, _CTX), parsed_args=parsed_args)

        self.assertTrue(counted, "an exact count should have been attempted")
        # The mock collapses the chain, so assert on the predicate that was built:
        # the count must have been derived from the query carrying MATCH(...).
        candidate_calls = [
            call
            for call in query.filter.call_args_list
            if "MATCH" in str(call).upper()
        ]
        self.assertTrue(
            candidate_calls,
            "the counted query must retain the FULLTEXT candidate predicate",
        )


class FulltextInterruptedTests(unittest.TestCase):
    """The time limit reaches the client as error 188 inside the FULLTEXT engine."""

    def setUp(self) -> None:
        reset_text_plan_cache()

    def tearDown(self) -> None:
        reset_text_plan_cache()

    def test_188_is_the_time_limit_only_on_a_statement_with_its_own_limit(self) -> None:
        self.assertTrue(is_statement_timeout_error(_fts_interrupted()))
        self.assertTrue(is_text_plan_exhausted_error(_fts_interrupted()))
        self.assertFalse(is_text_plan_exhausted_error(_fts_interrupted("SELECT 1")))
        # A KILL outside the FULLTEXT engine is error 1317, with or without a limit.
        self.assertFalse(
            is_text_plan_exhausted_error(
                OperationalError(_bounded(), {}, Exception(1317, "Query execution was interrupted"))
            )
        )

    def test_a_driver_error_keeps_the_limit_in_its_statement(self) -> None:
        engine = create_engine("sqlite://")
        mysql_connection = SimpleNamespace(dialect=SimpleNamespace(name="mysql"))

        @event.listens_for(engine, "before_cursor_execute", retval=True)
        def _bound(conn: object, *args: Any) -> tuple[str, object]:
            return bounded_statement(mysql_connection, *args)

        # SQLite rejects SET STATEMENT, so SQLAlchemy wraps a real driver error.
        with engine.connect() as connection, self.assertRaises(OperationalError) as caught:
            _ = connection.execute(select(1).execution_options(max_statement_time=4))
        self.assertTrue(is_statement_timeout_error(_fts_interrupted(caught.exception.statement)))

    def test_188_falls_back_to_the_other_plan(self) -> None:
        query = _chained_query()
        query.all.side_effect = [_fts_interrupted(), []]
        result = run_sections(
            _service_deps(query),
            ctx=cast(Any, _CTX),
            parsed_args=_parsed_args(text_query="consideration effect"),
        )
        self.assertEqual(result["results"], [])
        self.assertEqual(query.all.call_count, 2)

    def test_188_in_every_plan_is_the_documented_422(self) -> None:
        for mode in ("phrase", "all_terms", "any_terms"):
            with self.subTest(mode=mode):
                reset_text_plan_cache()
                query = _chained_query()
                query.all.side_effect = _fts_interrupted()
                with self.assertRaises(ValidationError) as caught:
                    _ = run_sections(
                        _service_deps(query),
                        ctx=cast(Any, _CTX),
                        parsed_args=_parsed_args(
                            text_query="consideration effect", text_match_mode=mode
                        ),
                    )
                self.assertEqual(
                    caught.exception.messages, {"text_query": [text_query_too_expensive_message(mode, for_sections=True)]}
                )

    def test_188_in_the_count_keeps_the_page_and_its_fallback_total(self) -> None:
        for mode in ("auto", "exact"):
            with self.subTest(mode=mode):
                reset_text_plan_cache()
                query = _chained_query()
                query.all.return_value = [{}] * 6
                deps = _service_deps(query)
                deps._cached_exact_query_count.side_effect = _fts_interrupted()
                response = run_sections(
                    deps,
                    ctx=_CTX,
                    parsed_args=_parsed_args(
                        text_query="consideration effect", page_size=5, count_mode=mode
                    ),
                )
                self.assertEqual(response["count_metadata"]["method"], "filtered_lower_bound")
                self.assertTrue(response["has_next"])

    def test_a_kill_without_an_own_limit_stays_a_database_error(self) -> None:
        query = _chained_query()
        query.all.side_effect = _fts_interrupted("SELECT 1")
        with self.assertRaises(InternalError):
            _ = run_sections(
                _service_deps(query),
                ctx=cast(Any, _CTX),
                parsed_args=_parsed_args(text_query="consideration effect"),
            )


class PhraseTotalTests(unittest.TestCase):
    """The default total of a phrase search says what it counts."""

    def setUp(self) -> None:
        for reset in (reset_text_plan_cache, search_count_store.clear):
            reset()
            self.addCleanup(reset)

    def _run(self, deps: MagicMock, **args: object) -> dict[str, Any]:
        parsed_args = _parsed_args(**{"text_query": "S&P 500", "page_size": 5, **args})
        return cast("dict[str, Any]", run_sections(deps, ctx=_CTX, parsed_args=parsed_args))

    def test_the_fulltext_plan_carries_the_exact_phrase_total(self) -> None:
        query, with_total = _chained_query(), _chained_query()
        query.add_columns.return_value = with_total
        query.all.side_effect = _statement_timeout()  # the date-ordered plan
        with_total.all.return_value = [{"matched_total": 12}] * 6
        deps = _service_deps(query)

        response = self._run(deps)

        self.assertEqual(response["total_count"], 12)
        self.assertFalse(response["total_count_is_approximate"])
        self.assertEqual(response["count_metadata"]["method"], "query_count")
        deps._cached_exact_query_count.assert_not_called()
        window = str(query.add_columns.call_args.args[0].compile(dialect=mysql.dialect()))
        self.assertEqual(window, "count(*) OVER ()")

    def test_few_candidates_are_recounted_as_a_phrase(self) -> None:
        # The page of an earlier search came from the date-ordered plan.
        query = _chained_query()
        query.scalar.return_value = _CANDIDATE_LIMIT
        query.all.return_value = [{}] * 6
        deps = _service_deps(query)
        deps._cached_exact_query_count.side_effect = [931, 838]

        response = self._run(deps)

        self.assertEqual(response["total_count"], 838)
        self.assertEqual(response["count_metadata"]["planning_reliability"], "high")

    def test_a_recount_that_times_out_leaves_the_requested_exact_count_open(self) -> None:
        query = _chained_query()
        query.scalar.return_value = _CANDIDATE_LIMIT
        query.all.return_value = [{}] * 6
        deps = _service_deps(query)
        deps._cached_exact_query_count.side_effect = [931, _statement_timeout(), 931]
        for _ in range(2):  # the second page view does not repeat the recount
            self.assertEqual(self._run(deps)["count_metadata"]["method"], "fulltext_candidate_count")
        self.assertEqual(deps._cached_exact_query_count.call_count, 3)

        deps._cached_exact_query_count.side_effect = None
        deps._cached_exact_query_count.return_value = 838
        response = self._run(deps, count_mode="exact")

        self.assertEqual((response["total_count"], response["total_count_is_approximate"]), (838, False))

    def test_the_total_of_the_fulltext_plan_serves_the_other_pages(self) -> None:
        query, with_total = _chained_query(), _chained_query()
        query.add_columns.return_value = with_total
        query.all.side_effect = _statement_timeout()
        with_total.all.return_value = [{"matched_total": 12}] * 6
        deps = _service_deps(query)
        self.assertEqual(self._run(deps)["total_count"], 12)

        # The other plan serves these pages, without a total of its own.
        reset_text_plan_cache()
        query.all.side_effect = None
        for rows, args in (([{}] * 6, {"sort_by": "target"}), ([], {"page": 40})):
            with self.subTest(args=args):
                query.all.return_value = rows
                response = self._run(deps, **args)
                self.assertEqual((response["total_count"], response["total_count_is_approximate"]), (12, False))
        deps._cached_exact_query_count.assert_not_called()

    def test_many_candidates_get_a_bound_without_a_count(self) -> None:
        for mode in ("phrase", "all_terms", "any_terms"):
            with self.subTest(mode=mode):
                query = _chained_query()
                query.all.return_value = [{}] * 6
                deps = _service_deps(query)

                response = self._run(deps, text_query="escrow fund", text_match_mode=mode)

                deps._cached_exact_query_count.assert_not_called()
                self.assertEqual((response["total_count"], response["has_next"]), (6, True))
                self.assertTrue(response["total_count_is_approximate"])
                self.assertEqual(response["count_metadata"]["method"], "filtered_lower_bound")
                self.assertEqual(response["count_metadata"]["planning_reliability"], "low")
                self.assertIn("lower bound", " ".join(response["interpretation"]["notes"]))

    def test_many_candidates_still_get_a_requested_or_a_stored_total(self) -> None:
        self.enterContext(patch("backend.services.search_counts.unverified_dump_request", return_value=False))
        query = _chained_query()
        query.all.return_value = [{}] * 6
        deps = _service_deps(query)
        deps._cached_exact_query_count.return_value = 21_455
        response = self._run(deps, count_mode="exact")
        self.assertEqual((response["total_count"], response["total_count_is_approximate"]), (21_455, False))

        remember_exact_count(
            build_search_count_cache_key("sections", _parsed_args(text_query="S&P 500")), 21_455
        )
        response = self._run(deps, page=2)
        self.assertEqual((response["total_count"], response["total_count_is_approximate"]), (21_455, False))


class CandidateCountTests(unittest.TestCase):
    """A count with a limit says how common the words are, and that chooses the first plan."""

    def setUp(self) -> None:
        reset_text_plan_cache()
        self.addCleanup(reset_text_plan_cache)

    def _frequency(self, scalar: object, text_query: str = "escrow fund", mode: str = "phrase") -> tuple[str, MagicMock]:
        query = _chained_query()
        query.scalar.side_effect = [scalar]
        db = MagicMock()
        db.session.query.return_value = query
        return word_frequency(
            db, section_text_search=SectionTextSearch, text_query=text_query, match_mode=mode
        ), db

    def _race(self, frequency: str, *, short_scan: bool = False, **outcomes: object) -> list[tuple[str, object]]:
        attempts: list[tuple[str, object]] = []

        def plan(name: str) -> MagicMock:
            query = _chained_query()
            limits: list[object] = [TEXT_SEARCH_MAX_STATEMENT_SECONDS]

            def options(**kwargs: object) -> MagicMock:
                limits.append(kwargs["max_statement_time"])
                return query

            def run() -> object:
                attempts.append((name, limits[-1]))
                outcome = outcomes.get(name, ["hit"])
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

            query.execution_options.side_effect = options
            query.all.side_effect = run
            return query

        with contextlib.suppress(DatabaseError):
            _ = fetch_with_text_plan_race(
                MagicMock(), fulltext_query=plan("fulltext"), date_scan_query=plan("scan"),
                cache_key=f"race-{frequency}", offset=0, limit=11, frequency=lambda: frequency,
                short_scan=short_scan,
            )
        return attempts

    def test_the_count_stops_at_the_limit_and_reads_only_the_text_table(self) -> None:
        session = Session(create_engine("sqlite://"))
        statements: list[Any] = []

        def scalar(query: Any) -> int:
            statements.append(query)
            return 3

        with patch.object(Query, "scalar", scalar):
            frequency = word_frequency(
                SimpleNamespace(session=session), section_text_search=SectionTextSearch,
                text_query="seller's escrow", match_mode="all_terms",
            )
        self.assertEqual(frequency, FEW_CANDIDATES)
        (query,) = statements
        sql = " ".join(
            str(query.statement.compile(dialect=mysql.dialect(), compile_kwargs={"literal_binds": True})).split()
        )
        self.assertRegex(
            sql,
            r"^SELECT count\(\*\) AS \w+ FROM \(SELECT 1 AS found FROM \S*section_text_search "
            rf"WHERE MATCH \(\S+\) AGAINST \('\+seller \+escrow' IN BOOLEAN MODE\) LIMIT {_CANDIDATE_LIMIT + 1}\) AS",
        )
        self.assertEqual(query.get_execution_options()["max_statement_time"], 2)

    def test_the_result_is_few_many_or_too_many_and_is_kept(self) -> None:
        for number, (scalar, expected) in enumerate((
            (0, FEW_CANDIDATES), (_CANDIDATE_LIMIT, FEW_CANDIDATES), (_CANDIDATE_LIMIT + 1, MANY_CANDIDATES),
            (_statement_timeout(), MANY_CANDIDATES), (_fts_interrupted(), MANY_CANDIDATES),
            (_fts_out_of_memory(), TOO_MANY_CANDIDATES),
        )):
            with self.subTest(scalar=scalar):
                frequency, db = self._frequency(scalar, f"escrow fund {number}00")
                self.assertEqual(frequency, expected)
                self.assertEqual(db.session.rollback.call_count, isinstance(scalar, Exception))
                again, db = self._frequency(AssertionError("counted again"), f"escrow fund {number}00")
                self.assertEqual(again, expected)
                db.session.query.assert_not_called()

    def test_another_database_error_is_not_an_answer(self) -> None:
        with self.assertRaises(OperationalError):
            _ = self._frequency(OperationalError("SELECT 1", {}, Exception(2013, "gone")))
        self.assertEqual(self._frequency(5)[0], FEW_CANDIDATES)

    def test_few_candidates_start_with_the_fulltext_plan_and_its_full_time(self) -> None:
        self.assertEqual(self._race(FEW_CANDIDATES), [("fulltext", 20)])
        reset_text_plan_cache()
        self.assertEqual(
            self._race(FEW_CANDIDATES, fulltext=_statement_timeout()), [("fulltext", 20), ("scan", 2)]
        )

    def test_many_candidates_start_with_a_short_date_ordered_try(self) -> None:
        self.assertEqual(self._race(MANY_CANDIDATES), [("scan", 2)])
        reset_text_plan_cache()
        self.assertEqual(
            self._race(MANY_CANDIDATES, scan=_statement_timeout()), [("scan", 2), ("fulltext", 20)]
        )

    def test_words_that_overflow_the_index_get_only_the_date_ordered_plan(self) -> None:
        self.assertEqual(self._race(TOO_MANY_CANDIDATES), [("scan", 10)])
        reset_text_plan_cache()
        self.assertEqual(self._race(TOO_MANY_CANDIDATES, scan=_statement_timeout()), [("scan", 10)])

    def test_a_remembered_winner_needs_no_count(self) -> None:
        self.assertEqual(self._race(MANY_CANDIDATES), [("scan", 2)])
        with patch.object(_word_frequencies, "get", side_effect=AssertionError):
            self.assertEqual(self._race(MANY_CANDIDATES), [("scan", 20)])

    def test_a_later_page_of_words_leaves_the_date_order_before_it_gets_slow(self) -> None:
        self.assertEqual(self._race(MANY_CANDIDATES, short_scan=True), [("scan", 2)])
        self.assertEqual(
            self._race(MANY_CANDIDATES, short_scan=True, scan=_statement_timeout()),
            [("scan", 2), ("fulltext", 20)],
        )
        # The pages after it start with the plan that answered.
        self.assertEqual(self._race(MANY_CANDIDATES, short_scan=True), [("fulltext", 20)])

    def test_only_word_searches_keep_the_date_ordered_plan_short(self) -> None:
        for mode, short in (("phrase", False), ("all_terms", True), ("any_terms", True)):
            with self.subTest(mode=mode), patch(
                "backend.services.sections_service.fetch_with_text_plan_race", side_effect=RuntimeError
            ) as race:
                with self.assertRaises(RuntimeError):
                    _ = run_sections(
                        _service_deps(_chained_query()), ctx=cast(Any, _CTX),
                        parsed_args=_parsed_args(text_query="escrow fund", text_match_mode=mode),
                    )
                self.assertEqual(race.call_args.kwargs["short_scan"], short)

    def test_a_word_search_walks_by_date_only_for_an_automatic_total(self) -> None:
        for args, walks in (
            ({}, True), ({"sort_direction": "asc"}, True), ({"year": [2020]}, True),
            ({"count_mode": "exact"}, False), ({"sort_by": "target"}, False),
        ):
            with self.subTest(args=args):
                query = _chained_query()
                _ = run_sections(
                    _service_deps(query), ctx=cast(Any, _CTX),
                    parsed_args=_parsed_args(text_query="escrow fund", text_match_mode="all_terms", **args),
                )
                predicates = [str(call.args[0].compile(dialect=mysql.dialect())) for call in query.filter.call_args_list]
                self.assertEqual(sum("coalesce(MATCH" in predicate for predicate in predicates), walks)
