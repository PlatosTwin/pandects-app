"""Offline notebook checks. No API key or Jupyter installation needed."""

import ast
import json
import re
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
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
