"""Offline notebook checks. No API key or Jupyter installation needed."""

import ast
import json
import re
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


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

    def test_forum_presence_counts_an_agreement_with_several_sections_once(self):
        ns = load_helpers("governing_law", {"matching_agreement_ids"})
        ns["sections_for"] = [{"agreement_uuid": uid} for uid in ("a", "b", "a")]
        # Run the input to the actual chart, before its pandas grouping.
        chart = next(src for _, src in code_cells("governing_law") if "forum_prevalence_df =" in src)
        exec(chart.split("forum_prevalence_df =", 1)[0], ns)
        self.assertEqual(ns["forum_ids"], {"a", "b"})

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
