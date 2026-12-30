"""The stored sources behind an agreement's deal details, over REST and MCP."""

import json
import unittest
from typing import Any

from sqlalchemy import text

from backend.schemas.public_api import AgreementResponseSchema
from backend.services.agreements.sources import _PAYLOAD_FIELDS, agreement_sources
from backend.tests.support.main_dataset import MainRoutesTestCase

_LEGS = ("total", "stock", "cash", "assets", "rollover", "buyer_owned")
_PRICE = {
    "field": "purchase_price.cash",
    "url": "https://example.com/release",
    "source_type": "press_release",
    "published_at": "2023-09-21",
    "locator": "Lead paragraph",
    "excerpt": "approximately $28 billion in equity value",
}
_PRICE_SOURCE = {
    "field": "transaction_price_cash",
    "url": "https://example.com/release",
    "published_at": "2023-09-21",
    "locator": "Lead paragraph",
    "quote": "approximately $28 billion in equity value",
    "model": None,
}


def _read(citations: object, **payload: object) -> dict[str, Any]:
    stored = {
        "metadata_sources": {"citations": citations, "notes": "internal", "null_reasons": {"purpose": "internal"}},
        "metadata_run_stats": {"search_count": 3},
    }
    return agreement_sources(json.dumps(stored), payload)


class AgreementSourcesTests(unittest.TestCase):
    def test_uses_payload_field_names_and_drops_repeats(self):
        """The source type and any other stored key hold internal notes, so they stay out."""
        noted = {**_PRICE, "source_type": "source read in the price pass", "comment": "internal"}
        body = _read([_PRICE, noted, {**_PRICE, "field": "target_public", "model": "a-model"}])
        self.assertEqual(
            body["sources"], [_PRICE_SOURCE, {**_PRICE_SOURCE, "field": "target_type", "model": "a-model"}]
        )

    def test_uncited_fields_are_the_values_without_a_source(self):
        body = _read([_PRICE], transaction_price_cash=1.0, target_pe=False, purpose=None, deal_type="merger", year=2020)
        self.assertEqual(body["uncited_fields"], ["target_pe", "deal_type"])

    def test_every_field_name_is_a_response_field(self):
        renamed = {f"purchase_price.{leg}": f"transaction_price_{leg}" for leg in _LEGS}
        renamed |= {
            "consideration_type": "transaction_consideration",
            "target_public": "target_type",
            "acquirer_public": "acquirer_type",
        }
        known = AgreementResponseSchema().fields
        cited = _read([{**_PRICE, "field": name} for name in (*_PAYLOAD_FIELDS, "internal_name")])
        self.assertEqual(
            [source["field"] for source in cited["sources"]], [renamed.get(name, name) for name in _PAYLOAD_FIELDS]
        )
        self.assertEqual(set(_PAYLOAD_FIELDS.values()) - set(known), set())

    def test_reads_the_older_shapes(self):
        """Some rows hold citations at the top level, or one citation for several fields."""
        grouped = {"url": "https://example.com/news", "fields": ["purpose", "announce_date"]}
        body: dict[str, Any] = agreement_sources(
            json.dumps({"citations": [grouped], "metadata_sources": {"citations": [_PRICE]}}), {}
        )
        self.assertEqual(
            [(source["field"], source["quote"]) for source in body["sources"]],
            [("transaction_price_cash", _PRICE["excerpt"]), ("purpose", None), ("announce_date", None)],
        )

    def test_skips_a_citation_without_a_usable_link(self):
        unusable = ("javascript:alert(1)", None, "https://a.com/ (see the release)", "https://a.com ; https://b.com")
        for url in (*unusable, "https://6-9-14.11:09am.example.com/x"):
            self.assertEqual(_read([{**_PRICE, "url": url}])["sources"], [])

    def test_nothing_structured_is_an_empty_list(self):
        for stored in (None, "", "All-stock structure and exchange ratio from the agreement."):
            self.assertEqual(
                agreement_sources(stored, {"purpose": "strategic"}), {"sources": [], "uncited_fields": ["purpose"]}
            )


class AgreementSourcesRouteTests(MainRoutesTestCase):
    def test_sources_are_returned_only_on_request(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(
                text("UPDATE agreements SET metadata_sources = :sources WHERE agreement_uuid = 'a1'"),
                {"sources": json.dumps({"metadata_sources": {"citations": [_PRICE]}})},
            )
        client = self.app.test_client()
        plain = client.get("/v1/agreements/a1").get_json()
        self.assertNotIn("sources", plain)
        self.assertNotIn("uncited_fields", plain)
        cited = client.get("/v1/agreements/a1?include_sources=true").get_json()
        uncited = [f for f in _PAYLOAD_FIELDS.values() if plain[f] is not None and f != "transaction_price_cash"]
        self.assertIn("deal_type", uncited)
        self.assertEqual(cited, {**plain, "sources": [_PRICE_SOURCE], "uncited_fields": uncited})
        self.assertEqual(AgreementResponseSchema().validate(cited), {})


if __name__ == "__main__":
    unittest.main()
