"""What the web page of an agreement shows before the reader loads, and the lists of those pages."""

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import json
import unittest
import xml.etree.ElementTree as ET
from datetime import date, datetime

from sqlalchemy import text

import backend.app as backend_app
from backend.schemas.ui_api import AgreementPageResponseSchema, AgreementPagesResponseSchema
from backend.services.agreements.pages import (
    OPENING_MAX_CHARS,
    _modified_date,
    _year_key,
    opening_and_outline,
)
from backend.services.redaction import redact_agreement_xml
from backend.tests.support.main_dataset import MainRoutesTestCase

_A1_XML = """<document>
  <frontMatter><text>COVER PAGE</text></frontMatter>
  <tableOfContents><text>CONTENTS LINE</text></tableOfContents>
  <body>
    <text>AGREEMENT  AND PLAN
      OF MERGER</text>
    <pageUUID>PAGE-ID</pageUUID>
    <text>This Agreement is between Parent &amp; the Company.</text>
    <article uuid="00000000-0000-0000-0000-0000000000a1" title="ARTICLE I"><text>ARTICLE PREAMBLE</text>
      <section uuid="00000000-0000-0000-0000-000000000001" title="Section 1"><text>SECRET SECTION TEXT</text></section>
    </article>
    <text>TEXT AFTER THE ARTICLES</text>
  </body>
</document>"""


def opening_paragraphs(xml: str) -> list[str]:
    return opening_and_outline(xml)[0]


class OpeningAndOutlineTests(unittest.TestCase):
    def test_outline_nests_sections_under_their_article(self):
        outline = opening_and_outline(
            '<document><body><section uuid="s0" title="Loose"/>'
            '<article title="ARTICLE I"><section uuid="s1" title="1.1 Merger"/><section uuid="s2"/></article>'
            '<article title="ARTICLE II"/></body>'
            '<backMatter><article title="EXHIBIT"/></backMatter></document>'
        )[1]
        self.assertEqual(
            outline,
            [
                {"title": None, "sections": [{"section_uuid": "s0", "title": "Loose"}]},
                {
                    "title": "ARTICLE I",
                    "sections": [
                        {"section_uuid": "s1", "title": "1.1 Merger"},
                        {"section_uuid": "s2", "title": None},
                    ],
                },
                {"title": "ARTICLE II", "sections": []},
            ],
        )

    def test_stops_at_the_first_article_and_joins_broken_lines(self):
        self.assertEqual(
            opening_paragraphs(_A1_XML),
            ["AGREEMENT AND PLAN OF MERGER", "This Agreement is between Parent & the Company."],
        )

    def test_shows_only_text_that_signed_out_readers_get(self):
        redacted = ET.fromstring(
            redact_agreement_xml(_A1_XML, focus_section_uuid=None, neighbor_sections=1)
        )
        visible = " ".join("".join(redacted.itertext()).split())
        for paragraph in opening_paragraphs(_A1_XML):
            self.assertIn(paragraph, visible)

    def test_is_empty_without_a_body_or_when_a_section_comes_first(self):
        for xml in (
            "<document><article><section><text>HIDE</text></section></article></document>",
            "<document><body><section><text>HIDE</text></section></body></document>",
            "<document><body/><backMatter><text>EXHIBIT</text></backMatter></document>",
        ):
            with self.subTest(xml=xml):
                self.assertEqual(opening_paragraphs(xml), [])

    def test_cuts_a_long_opening_at_a_word(self):
        xml = f"<document><body><text>{'word ' * 2000}</text><text>LATER</text></body></document>"
        [paragraph] = opening_paragraphs(xml)
        self.assertLessEqual(len(paragraph), OPENING_MAX_CHARS + 1)
        self.assertTrue(paragraph.endswith("word…"))


class ModifiedDateTests(unittest.TestCase):
    def test_takes_the_later_of_the_details_and_the_text(self):
        details, words = date(2026, 12, 1), datetime(2026, 11, 2, 3, 4)
        for row, expected in (
            ({"modified_updated_date": details, "modified_created_date": words}, "2026-12-01"),
            ({"modified_updated_date": None, "modified_created_date": words}, "2026-11-02"),
            ({}, None),
        ):
            with self.subTest(row=row):
                self.assertEqual(_modified_date(row), expected)


class AgreementPageRouteTests(MainRoutesTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.client = self.app.test_client()

    def _execute(self, sql: str, **values: object) -> None:
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(text(sql), values)

    def _add_sections(self, agreement_uuid: str, count: int) -> None:
        for number in range(count):
            self._execute(
                "INSERT INTO latest_sections_search (section_uuid, agreement_uuid) VALUES (:s, :a)",
                s=f"{agreement_uuid}-extra-{number}",
                a=agreement_uuid,
            )

    def test_page_has_the_details_counsel_outline_and_opening(self):
        self._execute("UPDATE xml SET xml = :xml WHERE agreement_uuid = 'a1' AND latest = 1", xml=_A1_XML)
        response = self.client.get("/v1/agreement-pages/A1")
        self.assertEqual(response.status_code, 200)
        # No verified release in this test, so nothing may keep the answer.
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertNotIn("Set-Cookie", response.headers)
        page = response.get_json()
        self.assertEqual(AgreementPageResponseSchema().validate(page), {})
        self.assertEqual(
            (page["target"], page["acquirer"], page["filing_date"], page["transaction_price_total"]),
            ("Target A", "Acquirer A", "2020-01-01", 50000000.0),
        )
        self.assertEqual(
            page["counsel"],
            {
                "target": ["Wilson Sonsini Goodrich & Rosati", "Goodwin Procter"],
                "acquirer": ["Wiggin & Dana"],
            },
        )
        self.assertEqual(
            page["outline"],
            [
                {
                    "title": "ARTICLE I",
                    "sections": [
                        {
                            "section_uuid": "00000000-0000-0000-0000-000000000001",
                            "title": "Section 1",
                        }
                    ],
                }
            ],
        )
        self.assertEqual(page["opening"][0], "AGREEMENT AND PLAN OF MERGER")
        body = json.dumps(page)
        for hidden in ("SECRET", "ARTICLE PREAMBLE", "TEXT AFTER", "COVER PAGE", "<text>"):
            self.assertNotIn(hidden, body)

    def test_page_is_404_when_the_agreement_is_not_served(self):
        # a4's latest text failed validation.
        for agreement_uuid in ("a4", "missing", "a1%27"):
            with self.subTest(agreement_uuid=agreement_uuid):
                response = self.client.get(f"/v1/agreement-pages/{agreement_uuid}")
                self.assertEqual(response.status_code, 404)
        self._execute("UPDATE agreements SET status = 'invalid' WHERE agreement_uuid = 'a1'")
        self.assertEqual(self.client.get("/v1/agreement-pages/a1").status_code, 404)

    def test_indexable_needs_ten_sections_and_both_parties(self):
        self._add_sections("a1", 8)  # nine with the base section
        self.assertIs(self.client.get("/v1/agreement-pages/a1").get_json()["indexable"], False)
        self._execute(
            "INSERT INTO latest_sections_search (section_uuid, agreement_uuid) VALUES ('tenth', 'a1')"
        )
        self.assertIs(self.client.get("/v1/agreement-pages/a1").get_json()["indexable"], True)
        [listed] = self.client.get("/v1/agreement-pages?year=2020").get_json()["results"]
        self.assertIs(listed["indexable"], True)
        self._execute("UPDATE agreements SET acquirer = NULL WHERE agreement_uuid = 'a1'")
        self.assertIs(self.client.get("/v1/agreement-pages/a1").get_json()["indexable"], False)

    def test_related_puts_the_same_parties_before_the_same_industry(self):
        self._execute("UPDATE agreements SET target_industry = '511' WHERE agreement_uuid IN ('a1', 'a2')")
        self._execute("UPDATE agreements SET acquirer = 'Target A' WHERE agreement_uuid = 'a3'")
        related = self.client.get("/v1/agreement-pages/a1").get_json()["related"]
        self.assertEqual([row["agreement_uuid"] for row in related], ["a3", "a2"])

    def test_related_takes_the_nearest_deals_of_the_industry_from_both_sides(self):
        self._execute("UPDATE agreements SET target_industry = '511' WHERE agreement_uuid IN ('a1', 'a2', 'a3')")
        self._execute("UPDATE agreements SET filing_date = '2021-03-01' WHERE agreement_uuid = 'a1'")
        for nearest, earlier, later in ((["a3", "a2"], "2020-01-01", "2021-03-02"),
                                        (["a2", "a3"], "2021-02-28", "2022-01-01")):
            with self.subTest(nearest=nearest):
                self._execute("UPDATE agreements SET filing_date = :d WHERE agreement_uuid = 'a2'", d=earlier)
                self._execute("UPDATE agreements SET filing_date = :d WHERE agreement_uuid = 'a3'", d=later)
                related = self.client.get("/v1/agreement-pages/a1").get_json()["related"]
                self.assertEqual([row["agreement_uuid"] for row in related], nearest)

    def test_counsel_keep_their_recorded_order(self):
        self._execute("UPDATE agreement_counsel SET position = 10 - position WHERE agreement_uuid = 'a1'")
        self.assertEqual(
            self.client.get("/v1/agreement-pages/a1").get_json()["counsel"]["target"],
            ["Goodwin Procter", "Wilson Sonsini Goodrich & Rosati"],
        )

    def test_cache_keeps_the_years_apart(self):
        with self.app.app_context():
            keys = {_year_key(None, year) for year in (2020, 2021)}
        self.assertEqual(len(keys), 2)

    def test_lists_the_years_and_one_year(self):
        body = self.client.get("/v1/agreement-pages").get_json()
        self.assertEqual(
            body,
            {"years": [{"year": 2022, "count": 1}, {"year": 2021, "count": 1}, {"year": 2020, "count": 1}]},
        )
        body = self.client.get("/v1/agreement-pages?year=2021").get_json()
        self.assertEqual(AgreementPagesResponseSchema().validate(body), {})
        self.assertEqual([row["agreement_uuid"] for row in body["results"]], ["a2"])

    def test_rejects_a_bad_year_and_404s_an_empty_one(self):
        for year, status in (("20", 400), ("2020x", 400), ("", 400), ("1999", 404), ("2023", 404)):
            with self.subTest(year=year):
                response = self.client.get("/v1/agreement-pages", query_string={"year": year})
                self.assertEqual(response.status_code, status)

    def test_has_its_own_rate_limit_bucket(self):
        ctx = backend_app.AccessContext(tier="anonymous")
        for path, expected in (
            ("/v1/agreement-pages", ("pages:anon:ip", 300)),
            ("/v1/agreement-pages/a1", ("pages:anon:ip", 300)),
            ("/v1/agreement-pagesx", ("anon:ip", 60)),
        ):
            with self.subTest(path=path), self.app.test_request_context(path, method="GET"):
                self.assertEqual(
                    backend_app._apply_search_read_rate_limit(ctx, "anon:ip", 60), expected
                )


if __name__ == "__main__":
    unittest.main()
