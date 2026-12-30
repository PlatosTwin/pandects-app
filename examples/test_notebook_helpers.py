"""Offline notebook checks. No API key or Jupyter installation needed."""

import ast
import importlib.util
import json
import re
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from math import comb
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch


def code_cells(notebook):
    path = Path(__file__).with_name(f"pandects_api_{notebook}.ipynb")
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            yield cell["id"], "".join(cell["source"])


def load_helpers(notebook, names):
    """Load just the requested definitions. The same cells also download data."""
    namespace = {"ET": ET, "json": json, "re": re}
    for cell_id, source in code_cells(notebook):
        tree = ast.parse(source)
        tree.body = [
            node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in names)
            or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in names)
        ]
        if tree.body:
            exec(compile(tree, f"{notebook}/{cell_id}", "exec"), namespace)
    return namespace


class NotebookExamples(unittest.TestCase):
    def test_quickstart_pagination(self):
        cell = dict(code_cells("quickstart"))["paginated-search-clause"]
        for total, full, expected in [(3, False, [1, 2]), (3, True, [1, 2, 3]), (1, False, [1])]:
            with self.subTest(total=total, full=full):
                session = Mock()
                pages = []
                for page in range(1, total + 1):
                    response = Mock()
                    response.json.return_value = {
                        "page": page,
                        "total_pages": total,
                        "results": [{"page": page}],
                        "has_next": page < total,
                        "next_num": page + 1 if page < total else None,
                    }
                    pages.append(response)
                session.get.side_effect = pages
                namespace = {
                    "API_BASE_URL": "https://example.invalid",
                    "session": session,
                    "time": Mock(time=Mock(return_value=0)),
                    "print": Mock(),
                }
                # Run the actual cell, including the one edit described in the quickstart.
                source = cell.replace("max_pages = 2", "max_pages = None") if full else cell
                exec(compile(source, "quickstart/paginated-search-clause", "exec"), namespace)
                params = [call.kwargs["params"] for call in session.get.call_args_list]
                self.assertEqual([p["page"] for p in params], expected)
                self.assertEqual([p["page_size"] for p in params], [100] * len(expected))
                self.assertTrue(all(p["standard_id"] == "ma.governing_law" for p in params))
                self.assertEqual(namespace["sections"], [{"page": page} for page in expected])

    def test_section_fragments_and_agreement_documents(self):
        preview = load_helpers("quickstart", {"PREVIEW_SECTION_TAGS", "xml_to_preview_text"})[
            "xml_to_preview_text"
        ]
        section = "<text>Start</text><page>3</page><pageUUID>id</pageUUID><text>End</text>"
        self.assertEqual(preview(section), "Start End")
        doc = f"<document><body>{section}</body><sigPages>Signed</sigPages></document>"
        self.assertEqual(preview(doc, tag="body"), "Start End")
        self.assertEqual(preview(doc, tag="sigPages"), "Signed")

    def test_missing_labels_and_multiple_labels(self):
        helpers = load_helpers("agreement_attributes", {
            "WORD_RE", "local_name", "count_words", "count_words_in_element",
            "parse_standard_ids_attr", "section_clause_word_totals",
        })
        for raw, expected in [
            (None, {}),
            ("", {}),
            ("<placeholder>", {}),
            ('"<placeholder>"', {}),
            ('["<placeholder>", ""]', {}),
            ("a", {"a": 4}),
            ('["a", "b"]', {"a": 2, "b": 2}),
            ('["a", "a", "b"]', {"a": 2, "b": 2}),
            ('["a", "<placeholder>", "b", "a"]', {"a": 2, "b": 2}),
        ]:
            with self.subTest(standard_id=raw):
                article = ET.Element("article")
                ET.SubElement(ET.SubElement(article, "section"), "text").text = "no label"
                section = ET.SubElement(article, "section")
                if raw is not None:
                    section.set("standardId", raw)
                ET.SubElement(section, "text").text = "one two three four"
                xml = ET.tostring(article, encoding="unicode")
                labels, unlabeled = helpers["section_clause_word_totals"](xml)
                self.assertEqual(labels, expected)
                self.assertEqual(unlabeled, 2 if expected else 6)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires the example's pandas dependency")
    def test_agreement_charts_count_distinct_ids_by_filing_year(self):
        import pandas as pd

        cells = dict(code_cells("agreement_attributes"))
        frame = pd.DataFrame({
            "agreement_uuid": ["a", "a", "b", "c", "d"],
            "year": [2020, 2020, 2020, 2022, None],
            "deal_type": ["Merger", "Merger", "Tender offer", "Merger", "Merger"],
        })
        for sample, expected in [(frame, {2020: 2, 2022: 1}), (frame[:1], {2020: 1}), (frame[-1:], {})]:
            with self.subTest(expected=expected), patch.object(pd.DataFrame, "plot") as stacked:
                ns = {"df": sample, "sns": Mock(), "plt": Mock(), "print": Mock()}
                exec(cells["7a273288-d900-4b31-96d5-d9f12f7b3803"], ns)
                exec(cells["de0f7cd7-1640-4d97-8a7c-f06b97950536"], ns)
                self.assertEqual(ns["counts"].set_index("year")["agreements"].to_dict(), expected)
                self.assertEqual(ns["wide"].sum(axis=1).to_dict(), expected)
                self.assertEqual(ns["sns"].barplot.called, bool(expected))
                self.assertEqual(stacked.called, bool(expected))

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires the example's pandas dependency")
    def test_agreement_composition_counts_words_even_when_most_deals_lack_back_matter(self):
        import numpy as np
        import pandas as pd

        frame = pd.DataFrame({
            "year": [2020, 2020, 2020, 2021],
            "word_count_front_toc": [100, 100, 100, 0],
            "word_count_body": [900, 900, 900, 500],
            "word_count_back": [0, 0, 3000, 0],
        })
        ns = {"df": frame, "np": np}
        cell = dict(code_cells("agreement_attributes"))["len-chart-3-code"]
        exec(cell.split("plt.figure", 1)[0], ns)
        composition = ns["component_by_year"].set_index("year")
        self.assertEqual(composition.loc[2020, "back_pct"], 50)
        self.assertEqual(composition.loc[2020, "front_toc_pct"], 5)
        self.assertEqual(composition.loc[2021, "body_pct"], 100)

    def test_clause_shares_use_section_words_in_labeled_mergers(self):
        ns = load_helpers("agreement_attributes", {
            "WORD_RE", "local_name", "count_words", "count_words_in_element", "require_release",
        })
        session = Mock()
        ns.update(Counter=Counter, session=session, time=Mock(time=Mock(return_value=0)),
                  API_BASE_URL="https://example.invalid", dump_hash="a" * 64, print=Mock())
        sample = [
            (2020, """<section standardId='["x", "y", "x"]'>one two three four five</section>
                      <section>six seven eight</section>"""),
            (2020, '<section standardId="z">nine ten</section>'),
            (2020, "<section>omit these words</section>"),
            (2021, '<section standardId="x"><page>1</page></section><section>unlabeled</section>'),
            (2023, '<section standardId="z">one two three four</section>'),
            (None, '<section standardId="unknown">omit this undated merger</section>'),
        ]
        taxonomy, page = Mock(), Mock()
        taxonomy.json.return_value = {}
        page.json.return_value = {
            "dump_version": {"hash": ns["dump_hash"]},
            "results": [
                {"agreement_uuid": str(i), "year": year,
                 "xml": f'<article standardId="article">outside section{sections}</article>'}
                for i, (year, sections) in enumerate(sample)
            ],
            "has_next": False,
        }
        session.get.side_effect = [taxonomy, page]
        cells = dict(code_cells("agreement_attributes")).values()
        exec(next(src for src in cells if "def section_clause_word_totals(" in src), ns)
        self.assertEqual(ns["missing_year"], 1)
        ns["MERGER_CLAUSE_TOP_N"] = 2
        chart = next(src for src in cells if "def yearly_clause_shares(" in src)
        exec(chart.split("yearly = pd.DataFrame", 1)[0], ns)
        self.assertEqual(ns["top_ids"], ["z", "x"])
        first, unlabeled, missing, last = ns["rows"]
        self.assertEqual(first, {
            "year": 2020, "mergers": 3, "included": 2, "section_words": 10,
            "z": 20, "x": 25, "Other / unlabeled": 55,
        })
        for row, year, count in [(unlabeled, 2021, 1), (missing, 2022, 0)]:
            self.assertEqual(row, {
                "year": year, "mergers": count, "included": 0, "section_words": 0,
                "z": None, "x": None, "Other / unlabeled": None,
            })
        self.assertEqual(last["z"], 100)
        self.assertEqual(last["x"], 0)
        with self.assertRaisesRegex(RuntimeError, "No mergers"):
            ns["yearly_clause_shares"]([(2020, {}, 100)], 10)

    def test_clause_shares_recompute_coverage_and_rankings_on_each_run(self):
        ns = load_helpers("agreement_attributes", {"MERGER_CLAUSE_OTHER_LABEL", "yearly_clause_shares"})
        ns["Counter"] = Counter
        for total, labeled in [(1, 1), (50, 1), (50, 49), (50, 50), (1_000, 200)]:
            with self.subTest(total=total, labeled=labeled):
                sample = [(2025, {"first": 3}, 1)] + [(2025, {"second": 2}, 2)] * (labeled - 1)
                sample.extend([(2025, {}, 100)] * (total - labeled))
                rows, leaders = ns["yearly_clause_shares"](sample, 10)
                self.assertEqual(leaders, ["first"] if labeled == 1 else ["second", "first"])
                self.assertEqual(rows[0]["mergers"], total)
                self.assertEqual(rows[0]["included"], labeled)
                self.assertEqual(rows[0]["section_words"], 4 * labeled)
                self.assertAlmostEqual(sum(rows[0][key] for key in leaders + ["Other / unlabeled"]), 100)

    def test_page_markers_are_excluded_but_their_tails_count(self):
        helpers = load_helpers("agreement_attributes", {
            "WORD_RE", "WS_RE", "local_name", "count_words", "count_words_in_element",
            "body_word_stats",
        })
        fragment = (
            "<text>First</text><page>42</page> second "
            '<pageUUID xmlns="urn:example">f67a-1234-5678</pageUUID> third'
        )
        section = ET.fromstring(f"<section>{fragment}</section>")
        self.assertEqual(helpers["count_words_in_element"](section), 3)
        self.assertEqual(helpers["body_word_stats"](section), (3, "First second third", [3]))
        text = load_helpers("governing_law", {"section_text"})["section_text"]
        self.assertEqual(text(fragment), "First second third")
        self.assertEqual(text("A &amp; B"), "A & B")

    def test_governing_law_overview_counts_agreements_including_multiple_matches(self):
        ns = load_helpers("governing_law", {"DEAL_TYPE_MAP", "agreement_overview_rows"})
        ns["sections_gov"] = [
            {
                "agreement_uuid": uid, "section_uuid": section_id,
                "year": year, "acquirer": "Acquirer", "metadata": {"deal_type": deal_type},
            }
            for uid, section_id, year, deal_type in [
                ("a", "a1", 2023, "merger"),
                ("b", "b1", 2023, "merger"),
                ("a", "a2", 2023, "merger"),
                ("c", "c1", None, None),
            ]
        ]
        # Capture the shared input to the rankings and both charts without installing pandas.
        ns.update(pd=MagicMock(), print=Mock())
        cell = next(src for _, src in code_cells("governing_law") if "gov_agreements =" in src)
        exec(cell, ns)
        rows = ns["pd"].DataFrame.call_args.args[0]
        self.assertCountEqual(
            [(r["agreement_uuid"], r["filing_year"], r["acquirer"], r["deal_type"]) for r in rows],
            [
                ("a", "2023", "Acquirer", "Merger"),
                ("b", "2023", "Acquirer", "Merger"),
                ("c", "Unknown", "Acquirer", "Unclassified"),
            ],
        )

    def test_forum_presence_counts_an_agreement_with_several_sections_once(self):
        ns = load_helpers("governing_law", {"matching_agreement_ids"})
        ns["sections_for"] = [{"agreement_uuid": uid} for uid in ("a", "b", "a")]
        # Run the input to the actual chart, before its pandas grouping.
        chart = next(src for _, src in code_cells("governing_law") if "forum_prevalence_df =" in src)
        exec(chart.split("forum_prevalence_df =", 1)[0], ns)
        self.assertEqual(ns["forum_ids"], {"a", "b"})

    def test_combined_labels_require_one_recognized_jurisdiction(self):
        ns = load_helpers("governing_law", {
            "US_STATES", "FOREIGN_JURISDICTIONS", "JURISDICTIONS", "canon_unique",
            "_state_canon", "_state_re", "_standard_id_list", "has_one_jurisdiction", "is_clause_family_eligible",
        })
        eligible = ns["is_clause_family_eligible"]
        labels = ["ma.governing_law", "ma.forum_selection"]
        mentions = ns["_state_re"].findall("Canada, CANADIAN, Dutch and Netherlands")
        self.assertEqual(ns["canon_unique"](mentions), ["Canada", "Netherlands"])
        for matches, expected in [
            ([], False),
            (["Delaware", "New York"], False),
            (["Delaware", "DELAWARE"], True),
            (["Canada"], True),
            (["Canada", "Canadian"], True),
            (["Canadian", "New York"], False),
        ]:
            with self.subTest(matches=matches):
                states = ns["canon_unique"](matches)
                self.assertEqual(ns["has_one_jurisdiction"](states), expected)
                for label in labels:
                    self.assertEqual(eligible(labels, states, label), expected)
                    self.assertTrue(eligible([label], states, label))
                    self.assertFalse(eligible(["other"], states, label))

    def test_jurisdiction_names_that_share_words_stay_apart(self):
        ns = load_helpers("governing_law", {
            "US_STATES", "FOREIGN_JURISDICTIONS", "JURISDICTIONS", "canon_unique", "_state_canon", "_state_re",
        })
        for text, expected in [
            ("the laws of the British Virgin Islands", ["British Virgin Islands"]),
            ("the BVI Business Companies Act", ["British Virgin Islands"]),
            ("the Province of British Columbia and the federal laws of Canada", ["Canada"]),
            ("the Province of Ontario", ["Canada"]),
            ("the Province of Québec", ["Canada"]),
            ("the laws of the Cayman Islands", ["Cayman Islands"]),
            ("the Cayman Companies Act", ["Cayman Islands"]),
            ("the laws of Bermuda", ["Bermuda"]),
            ("the laws of England and Wales", ["England and Wales"]),
            ("the courts of England", ["England and Wales"]),
            ("shall be governed by English law", ["England and Wales"]),
            ("The language of the arbitration shall be English", ["N/A"]),
            ("the laws of Northern Ireland", ["Northern Ireland"]),
            ("the laws of Ireland", ["Ireland"]),
            ("the laws of Great Britain", ["United Kingdom"]),
            ("New Jersey law", ["New Jersey"]),
            ("the laws of Jersey", ["Jersey (Channel Islands)"]),
            ("the State of New Mexico", ["New Mexico"]),
            ("the laws of the Netherlands Antilles", ["Netherlands Antilles"]),
            ("the laws of the Republic of Korea", ["South Korea"]),
            ("the Commonwealth of Puerto Rico", ["Puerto Rico"]),
            ("the State of West Virginia", ["West Virginia"]),
        ]:
            with self.subTest(text=text):
                self.assertEqual(ns["canon_unique"](ns["_state_re"].findall(text)), expected)

    def test_governing_law_posterior_uses_the_single_jurisdiction_chart_sample(self):
        ns = load_helpers("governing_law", {
            "US_STATES", "FOREIGN_JURISDICTIONS", "JURISDICTIONS", "has_one_jurisdiction",
        })
        cells = dict(code_cells("governing_law")).values()
        chart = next(src for src in cells if "df_gov_single =" in src)
        posterior = next(src for src in cells if "posterior_rows =" in src)
        # Observe the actual filter and group inputs without importing pandas.
        frame = MagicMock()
        ns.update(df_gov_only=frame, np=MagicMock(), pd=MagicMock(), print=Mock())
        exec(chart.split("# Aggregate successes", 1)[0], ns)
        predicate = frame["states"].map.call_args.args[0]
        states = [["Delaware"]] * 7 + [["New York"]] * 3 + [["N/A"]] * 90 + [["Delaware", "New York"]]
        self.assertEqual(sum(map(predicate, states)), 10)
        frame.loc.__getitem__.assert_called_once_with(frame["states"].map.return_value)
        sample = ns["df_gov_single"]
        sample.melt.assert_called_once()
        exec(posterior, ns)
        sample.groupby.assert_called_once_with("deal_type")
        ns["pd"].concat.assert_not_called()

        # Check the three posterior parameters even in CI without NumPy or pandas.
        group = MagicMock()
        group.__len__.return_value = 10
        group.__getitem__.side_effect = {"only_delaware": Mock(), "only_new_york": Mock()}.__getitem__
        group["only_delaware"].sum.return_value = 7
        group["only_new_york"].sum.return_value = 0
        sample.groupby.return_value = [("Merger", group)]
        exec(posterior.split("# Store summary metrics.", 1)[0], ns)
        ns["rng"].dirichlet.assert_called_once_with([8, 1, 4], size=ns["draws"])

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires the example's pandas dependency")
    def test_governing_law_posterior_pairs_draws_and_recomputes_sparse_samples(self):
        import numpy as np
        import pandas as pd

        posterior = next(src for _, src in code_cells("governing_law") if "posterior_rows =" in src)
        ns = dict(np=np, pd=pd, display=Mock(), print=Mock(), plt=Mock(), sns=MagicMock())
        for de, ny, other in [(24, 16, 0), (0, 1, 5), (1, 0, 0), (0, 0, 3), (0, 0, 0)]:
            with self.subTest(de=de, ny=ny, other=other):
                n = de + ny + other
                ns["df_gov_single"] = pd.DataFrame({
                    "deal_type": ["Merger"] * n,
                    "only_delaware": [True] * de + [False] * (ny + other),
                    "only_new_york": [False] * de + [True] * ny + [False] * other,
                })
                ns["display"].reset_mock()
                exec(posterior, ns)
                if not n:
                    ns["display"].assert_not_called()
                    self.assertTrue(ns["bayes_df"].empty and ns["posterior_df"].empty)
                    continue
                row = ns["bayes_df"].iloc[0]
                self.assertEqual(list(row[["n", "Delaware", "New York", "Other"]]), [n, de, ny, other])
                plotted = ns["posterior_df"]
                left, right = (plotted.loc[plotted.state == state, "p"].to_numpy()
                               for state in ("Delaware", "New York"))
                self.assertTrue(np.all(left + right <= 100))
                probability = row["Pr(Delaware > New York)"] / 100
                self.assertAlmostEqual(probability, (left > right).mean())
                # Conditional on either state, Delaware's share is Beta(de+1, ny+1).
                trials = de + ny + 1
                expected = sum(comb(trials, i) for i in range(de + 1)) / 2**trials
                self.assertAlmostEqual(probability, expected, delta=0.015)
                self.assertAlmostEqual(left.mean() / 100, (de + 1) / (n + 3), delta=0.015)
                self.assertAlmostEqual(right.mean() / 100, (ny + 1) / (n + 3), delta=0.015)

    def test_empty_label_search_keeps_the_release_for_other_analyses(self):
        ns = load_helpers("governing_law", {"download_sections_for_standard_id", "require_release"})
        session = Mock()
        session.get.return_value.json.return_value = {
            "dump_version": {"hash": "a" * 64}, "results": [],
            "page": 1, "total_pages": 0, "has_next": False,
        }
        ns.update(time=time, print=Mock())
        rows, release = ns["download_sections_for_standard_id"](
            session, "https://example.invalid", "ma.governing_law",
        )
        self.assertEqual(rows, [])
        self.assertEqual(release, "a" * 64)

    @unittest.skipUnless(importlib.util.find_spec("pandas"), "requires the example's pandas dependency")
    def test_sparse_wording_samples_skip_only_the_empty_charts(self):
        import pandas as pd

        ns = load_helpers("governing_law", {
            "US_STATES", "FOREIGN_JURISDICTIONS", "JURISDICTIONS", "_state_canon", "_state_re",
            "canon_unique", "DEAL_TYPE_MAP", "prepare_clause_df", "add_state_columns",
            "section_text", "xml_to_text", "dated_mergers", "plot_distribution", "plot_yearly_mentions",
        })
        ns.update(pd=pd, print=Mock())
        cells = dict(code_cells("governing_law"))
        sections = [
            {"agreement_uuid": uid, "year": year, "metadata": {"deal_type": deal_type},
             "xml": "<text>Canada Canadian</text>"}
            for uid, year, deal_type in [
                ("a", None, "merger"), ("b", 2025, "merger"), ("c", 2024, "stock_acquisition"),
            ]
        ]
        for rows, expected in [(sections, [2025]), (sections[:1], []), ([], []), (sections * 2, [])]:
            frame = ns["add_state_columns"](ns["prepare_clause_df"](rows))
            ns["df_gov_eligible"] = frame
            for marker in ('wording = xml_to_text', 'both_states =', 'example = both_states'):
                exec(next(src for src in cells.values() if marker in src), ns)
            self.assertFalse(ns["example"].any())
            dated = ns["dated_mergers"](frame)
            self.assertEqual(dated["year"].tolist(), expected)
            if dated.empty:
                ns["plot_distribution"](dated, "Empty")
                ns["plot_yearly_mentions"](dated, "Empty")
            else:
                self.assertEqual(dated["states"].tolist(), [["Canada"]])
                self.assertEqual(len(frame), 3)

    def test_analysis_notebooks_require_the_same_verified_release(self):
        for name in ("agreement_attributes", "governing_law"):
            check = load_helpers(name, {"require_release"})["require_release"]
            payload = {"dump_version": {"hash": "a" * 64}}
            self.assertEqual(check(payload, None), "a" * 64)
            self.assertEqual(check(payload, "a" * 64), "a" * 64)
            for invalid in ({}, {"dump_version": None}, {"dump_version": {"hash": "partial"}}):
                with self.assertRaisesRegex(RuntimeError, "verify"):
                    check(invalid, "a" * 64)
            with self.assertRaisesRegex(RuntimeError, "release changed"):
                check(payload, "b" * 64)


class AgreementCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.session = Mock()
        self.ns = {
            "ET": ET, "json": json, "re": re, "time": time, "print": Mock(),
            "session": self.session, "API_BASE_URL": "https://example.invalid",
            "Path": lambda path: Path(temp.name) / path,
            "os": SimpleNamespace(getenv=lambda key, default=None: default),
            "requests": SimpleNamespace(exceptions=SimpleNamespace(
                ReadTimeout=TimeoutError, ConnectionError=ConnectionError,
            )),
        }
        self.cell = next(src for _, src in code_cells("agreement_attributes") if "def save_progress(" in src)

    @staticmethod
    def page(release, uid, more=False):
        response = Mock()
        response.json.return_value = {
            "dump_version": {"hash": release * 64},
            "results": [{"agreement_uuid": uid, "xml": "<document><body>Example</body></document>"}],
            "has_next": more, "next_cursor": "next" if more else None,
            "access": {"tier": "api_key"},
        }
        return response

    def download(self, *responses):
        self.session.get.side_effect = responses
        exec(self.cell, self.ns)

    def test_changed_release_never_appends_or_completes_a_partial_cache(self):
        first = self.page("a", "first", more=True)
        with self.assertRaisesRegex(RuntimeError, "release changed"):
            self.download(first, self.page("b", "second"))
        before = self.ns["load_progress"]()
        self.assertFalse(before["completed"])
        self.assertEqual(before["dump_hash"], "a" * 64)
        with self.assertRaisesRegex(RuntimeError, "release changed"):
            self.download(self.page("b", "different"))
        self.assertEqual(self.ns["load_progress"](), before)
        self.assertEqual([r["agreement_uuid"] for r in self.ns["load_cached_rows"]()], ["first"])

        self.download(first, self.page("a", "second"))
        self.assertEqual(self.session.get.call_args.kwargs["params"]["cursor"], "next")
        self.assertTrue(self.ns["load_progress"]()["completed"])
        self.assertEqual([r["agreement_uuid"] for r in self.ns["agreement_rows"]], ["first", "second"])

    def test_completed_and_legacy_cache_checks(self):
        self.download(self.page("a", "first"))
        self.download(self.page("a", "version-probe"))
        self.assertEqual(self.ns["agreement_rows"][0]["agreement_uuid"], "first")
        with self.assertRaisesRegex(RuntimeError, "release changed"):
            self.download(self.page("b", "other"))
        self.ns["PROGRESS_CACHE_PATH"].write_text('{"completed": true}')
        with self.assertRaisesRegex(RuntimeError, "Unverified"):
            self.download()
