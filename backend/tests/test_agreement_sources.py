"""The stored sources behind an agreement's deal details, over REST and MCP."""

import json
import unittest
from typing import Any

from sqlalchemy import text

from backend.schemas.public_api import AgreementResponseSchema
from backend.services.agreements.sources import agreement_sources
from backend.tests.support.main_dataset import MainRoutesTestCase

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
    "source_type": "press_release",
    "published_at": "2023-09-21",
    "locator": "Lead paragraph",
    "quote": "approximately $28 billion in equity value",
    "model": None,
}


def _read(citations: object, uncited: object = None) -> dict[str, Any]:
    return agreement_sources(
        {
            "metadata_sources": json.dumps({"metadata_sources": {"citations": citations, "notes": "internal"}}),
            "metadata_uncited_fields": None if uncited is None else json.dumps(uncited),
        }
    )


class AgreementSourcesTests(unittest.TestCase):
    def test_uses_payload_field_names_and_drops_repeats(self):
        body = _read([_PRICE, _PRICE, {**_PRICE, "field": "target_public", "model": "a-model"}], ["acquirer_public"])
        self.assertEqual(
            body,
            {
                "sources": [_PRICE_SOURCE, {**_PRICE_SOURCE, "field": "target_type", "model": "a-model"}],
                "uncited_fields": ["acquirer_type"],
            },
        )

    def test_every_field_name_is_a_response_field(self):
        fields = [f"purchase_price.{leg}" for leg in ("total", "stock", "cash", "assets", "rollover", "buyer_owned")]
        fields += ["consideration_type", "target_public", "acquirer_public", "target_pe", "acquirer_pe"]
        fields += ["target_industry", "acquirer_industry", "announce_date", "close_date"]
        fields += ["deal_status", "attitude", "deal_type", "purpose"]
        named = _read([{**_PRICE, "field": field} for field in fields], fields)
        known = set(AgreementResponseSchema().fields)
        self.assertEqual({source["field"] for source in named["sources"]} - known, set())
        self.assertEqual(set(named["uncited_fields"]) - known, set())

    def test_reads_the_older_shapes(self):
        """Some rows hold citations at the top level, or one citation for several fields."""
        grouped = {"url": "https://example.com/news", "fields": ["purpose", "announce_date"]}
        body: dict[str, Any] = agreement_sources(
            {"metadata_sources": json.dumps({"citations": [grouped], "metadata_sources": {"citations": [_PRICE]}})}
        )
        self.assertEqual(
            [(source["field"], source["quote"]) for source in body["sources"]],
            [("transaction_price_cash", _PRICE["excerpt"]), ("purpose", None), ("announce_date", None)],
        )

    def test_skips_a_citation_without_a_web_link(self):
        self.assertEqual(_read([{**_PRICE, "url": "javascript:alert(1)"}, {**_PRICE, "url": None}])["sources"], [])

    def test_nothing_structured_is_an_empty_list(self):
        for stored in (None, "", "All-stock structure and exchange ratio from the agreement."):
            self.assertEqual(
                agreement_sources({"metadata_sources": stored, "metadata_uncited_fields": stored}),
                {"sources": [], "uncited_fields": []},
            )


class AgreementSourcesRouteTests(MainRoutesTestCase):
    def test_sources_are_returned_only_on_request(self):
        with self.app.app_context(), self.app_module.db.engine.begin() as conn:
            conn.execute(
                text("UPDATE agreements SET metadata_sources = :sources, metadata_uncited_fields = :uncited WHERE agreement_uuid = 'a1'"),
                {"sources": json.dumps({"metadata_sources": {"citations": [_PRICE]}}), "uncited": json.dumps(["purpose"])},
            )
        client = self.app.test_client()
        plain = client.get("/v1/agreements/a1").get_json()
        self.assertNotIn("sources", plain)
        self.assertNotIn("uncited_fields", plain)
        cited = client.get("/v1/agreements/a1?include_sources=true").get_json()
        self.assertEqual(cited, {**plain, "sources": [_PRICE_SOURCE], "uncited_fields": ["purpose"]})
        self.assertEqual(AgreementResponseSchema().validate(cited), {})


if __name__ == "__main__":
    unittest.main()
