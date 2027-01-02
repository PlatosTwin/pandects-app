# pyright: reportAny=false
import json
import unittest
from datetime import date
from decimal import Decimal
from typing import cast

from etl.domain.i_tx_metadata import (
    build_tx_metadata_request_body_web_search_only,
    build_web_search_retry_context,
    _dedupe_citations,
    _prefer_stored_citations,
    merge_retry_web_search_response,
    stamp_citation_model,
    parse_tx_metadata_response_text_web_search,
)
from etl.domain.i_tx_metadata_offline import build_offline_tx_metadata_request_body
from etl.domain.i_tx_metadata_schema import json_schema_transaction_metadata_web_search_only
from etl.domain.i_tx_metadata_update_params import (
    _validate_date_str,  # pyright: ignore[reportPrivateUsage]
    _validate_naics,  # pyright: ignore[reportPrivateUsage]
    build_tx_metadata_update_params,
    build_tx_metadata_update_params_web_search_only,
    build_web_search_runtime_metadata,
)


class TxMetadataDomainTests(unittest.TestCase):
    def _valid_web_search_obj(self) -> dict[str, object]:
        return {
            "consideration_type": "all_cash",
            "purchase_price": {"cash": 100.0, "stock": 0.0, "assets": 0.0},
            "target_public": True,
            "acquirer_public": False,
            "target_pe": None,
            "acquirer_pe": True,
            "target_industry": "311",
            "acquirer_industry": "52",
            "announce_date": "2024-01-01",
            "close_date": None,
            "deal_status": "pending",
            "attitude": "friendly",
            "purpose": "strategic",
            "metadata_sources": {
                "citations": [
                    self._citation("consideration_type"),
                    self._citation("purchase_price.cash"),
                    self._citation("purchase_price.stock"),
                    self._citation("purchase_price.assets"),
                    self._citation("target_public"),
                    self._citation("acquirer_public"),
                    self._citation("acquirer_pe"),
                    self._citation("target_industry"),
                    self._citation("acquirer_industry"),
                    self._citation("announce_date"),
                    self._citation("deal_status"),
                    self._citation("attitude"),
                    self._citation("purpose"),
                ],
                "notes": None,
            },
        }

    def _add_citation(self, payload: dict[str, object], field: str) -> None:
        sources = cast(dict[str, object], payload["metadata_sources"])
        citations = cast(list[dict[str, object]], sources["citations"])
        citations.append(self._citation(field))

    def _citation(self, field: str) -> dict[str, object]:
        return {
            "field": field,
            "url": "https://example.com/deal",
            "source_type": "company_press_release",
            "published_at": "2024-01-01",
            "locator": "press release",
            "excerpt": f"Support for {field}.",
        }

    def _usage(self) -> dict[str, int]:
        return {"input_tokens": 111, "output_tokens": 22, "total_tokens": 133}

    def _requeue_agreement_row(self, **overrides: object) -> dict[str, object]:
        row: dict[str, object] = {
            "agreement_uuid": "agreement-1",
            "target": "Target A",
            "acquirer": "Acquirer A",
            "filing_date": "2024-01-01",
            "url": "https://www.sec.gov/Archives/edgar/data/123/abc.htm",
            "transaction_consideration": "cash",
            "transaction_price_cash": 100.0,
            "transaction_price_stock": None,
            "transaction_price_assets": None,
            "transaction_price_rollover": None,
            "transaction_price_buyer_owned": None,
            "transaction_price_total": 100.0,
            "target_type": "public",
            "acquirer_type": "private",
            "target_pe": None,
            "acquirer_pe": True,
            "target_industry": "311",
            "acquirer_industry": "52",
            "announce_date": "2024-01-01",
            "close_date": None,
            "deal_status": "complete",
            "attitude": "friendly",
            "purpose": "strategic",
            "metadata_sources": json.dumps(
                {
                    "metadata_sources": {
                        "citations": [
                            self._citation("consideration_type"),
                            self._citation("purchase_price.cash"),
                            self._citation("target_public"),
                            self._citation("acquirer_public"),
                            self._citation("acquirer_pe"),
                            self._citation("target_industry"),
                            self._citation("acquirer_industry"),
                            self._citation("announce_date"),
                            self._citation("deal_status"),
                            self._citation("attitude"),
                            self._citation("purpose"),
                        ],
                        "notes": "Existing trusted metadata.",
                    },
                    "metadata_run_stats": {"token_usage": self._usage(), "search_count": 1},
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            "metadata_uncited_fields": json.dumps(["close_date"], ensure_ascii=False, separators=(",", ":")),
            "initial_metadata_pass": 0,
        }
        row.update(overrides)
        return row

    def test_schema_web_search_only_excludes_deal_type(self) -> None:
        schema = json_schema_transaction_metadata_web_search_only()
        self.assertNotIn("deal_type", schema["properties"])
        self.assertNotIn("deal_type", schema["required"])
        self.assertNotIn("metadata_run_stats", schema["properties"])
        field_enum = schema["properties"]["metadata_sources"]["properties"]["citations"]["items"][
            "properties"
        ]["field"]["enum"]
        self.assertNotIn("deal_type", field_enum)

    def test_parse_web_search_response_requires_all_keys(self) -> None:
        invalid_payload = {"consideration_type": "all_cash"}
        with self.assertRaisesRegex(ValueError, "Missing required keys"):
            _ = parse_tx_metadata_response_text_web_search(json.dumps(invalid_payload))

    def test_build_update_params_web_search_only_maps_valid_payload(self) -> None:
        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=self._valid_web_search_obj(),
            response_usage=self._usage(),
        )
        self.assertEqual(params["uuid"], "agreement-1")
        self.assertEqual(params["consideration"], "cash")
        self.assertEqual(params["target_type"], "public")
        self.assertEqual(params["acquirer_type"], "private")
        self.assertEqual(params["price_total"], 100.0)
        self.assertIsInstance(params["metadata_sources"], str)
        self.assertEqual(params["metadata_uncited_fields"], "[]")
        self.assertNotIn("deal_type", params)
        metadata_payload = json.loads(params["metadata_sources"])
        self.assertEqual(
            metadata_payload["metadata_run_stats"],
            {"token_usage": self._usage(), "search_count": 0},
        )

    def test_build_update_params_web_search_only_totals_all_cash_when_other_components_null(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 562_500_000.0, "stock": None, "assets": None}
        payload["consideration_type"] = "all_cash"

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_total"], 562_500_000.0)

    def test_build_update_params_web_search_only_keeps_total_null_when_mixed_is_incomplete(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 10.0, "stock": None, "assets": None}
        payload["consideration_type"] = "mixed"

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertIsNone(params["price_total"])

    def test_build_update_params_web_search_only_totals_mixed_cash_and_stock(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 152_400_000.0, "stock": 493_637_000.0, "assets": None}
        payload["consideration_type"] = "mixed"

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_total"], 646_037_000.0)

    def test_build_update_params_web_search_only_totals_mixed_cash_and_assets(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 10.0, "stock": None, "assets": 5.0}
        payload["consideration_type"] = "mixed"

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_total"], 15.0)

    def test_build_update_params_web_search_only_totals_mixed_stock_and_assets(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": None, "stock": 10.0, "assets": 5.0}
        payload["consideration_type"] = "mixed"

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_total"], 15.0)

    def test_build_update_params_web_search_only_adds_rollover_to_cash_total(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 100.0, "stock": None, "assets": None, "rollover": 20.0}
        payload["consideration_type"] = "all_cash"
        self._add_citation(payload, "purchase_price.rollover")

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["consideration"], "cash")
        self.assertEqual(params["price_cash"], 100.0)
        self.assertEqual(params["price_rollover"], 20.0)
        self.assertEqual(params["price_total"], 120.0)

    def test_build_update_params_web_search_only_rollover_alone_gives_no_total(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": None, "stock": None, "assets": None, "rollover": 20.0}
        payload["consideration_type"] = "all_cash"
        self._add_citation(payload, "purchase_price.rollover")

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_rollover"], 20.0)
        self.assertIsNone(params["price_total"])

    def test_build_update_params_web_search_only_logs_uncited_rollover(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 100.0, "stock": None, "assets": None, "rollover": 20.0}

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_rollover"], 20.0)
        self.assertIn("purchase_price.rollover", json.loads(params["metadata_uncited_fields"]))

    def test_build_update_params_web_search_only_zero_leg_ignores_rollover_in_total(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 0.0, "stock": None, "assets": None, "rollover": 20.0}
        payload["consideration_type"] = "all_cash"
        self._add_citation(payload, "purchase_price.rollover")

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_rollover"], 20.0)
        self.assertEqual(params["price_total"], 0.0)

    def test_build_update_params_web_search_only_maps_zero_rollover_to_null(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": 100.0, "stock": None, "assets": None, "rollover": 0.0}

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertIsNone(params["price_rollover"])
        self.assertEqual(params["price_total"], 100.0)
        self.assertNotIn("purchase_price.rollover", json.loads(params["metadata_uncited_fields"]))

    def test_retry_keeps_stored_uncited_rollover_when_model_returns_null(self) -> None:
        agreement = self._requeue_agreement_row(transaction_price_rollover=20.0, transaction_price_total=120.0)
        retry_payload = self._valid_web_search_obj()
        retry_payload["purchase_price"] = {"cash": 100.0, "stock": None, "assets": None, "rollover": None}

        merged = merge_retry_web_search_response(agreement=agreement, tx_metadata_obj=retry_payload)
        merged_price = cast(dict[str, object], merged["purchase_price"])
        self.assertEqual(merged_price["rollover"], 20.0)

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=merged,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_rollover"], 20.0)
        self.assertEqual(params["price_total"], 120.0)
        self.assertIn("purchase_price.rollover", json.loads(params["metadata_uncited_fields"]))

    def test_build_update_params_web_search_only_keeps_buyer_owned_out_of_total(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "rollover": 20.0,
            "buyer_owned": 300.0,
        }
        payload["consideration_type"] = "all_cash"
        self._add_citation(payload, "purchase_price.rollover")
        self._add_citation(payload, "purchase_price.buyer_owned")

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["consideration"], "cash")
        self.assertEqual(params["price_buyer_owned"], 300.0)
        self.assertEqual(params["price_total"], 120.0)

    def test_build_update_params_web_search_only_buyer_owned_alone_gives_no_total(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {
            "cash": None,
            "stock": None,
            "assets": None,
            "rollover": None,
            "buyer_owned": 300.0,
        }
        self._add_citation(payload, "purchase_price.buyer_owned")

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_buyer_owned"], 300.0)
        self.assertIsNone(params["price_total"])

    def test_build_update_params_web_search_only_logs_uncited_buyer_owned(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "rollover": None,
            "buyer_owned": 300.0,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_buyer_owned"], 300.0)
        self.assertIn("purchase_price.buyer_owned", json.loads(params["metadata_uncited_fields"]))

    def test_build_update_params_web_search_only_maps_zero_buyer_owned_to_null(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "rollover": None,
            "buyer_owned": 0.0,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertIsNone(params["price_buyer_owned"])
        self.assertEqual(params["price_total"], 100.0)
        self.assertNotIn("purchase_price.buyer_owned", json.loads(params["metadata_uncited_fields"]))

    def test_retry_keeps_stored_uncited_buyer_owned_when_model_returns_null(self) -> None:
        agreement = self._requeue_agreement_row(
            transaction_price_buyer_owned=300.0, transaction_price_total=100.0
        )
        retry_payload = self._valid_web_search_obj()
        retry_payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "rollover": None,
            "buyer_owned": None,
        }

        merged = merge_retry_web_search_response(agreement=agreement, tx_metadata_obj=retry_payload)
        merged_price = cast(dict[str, object], merged["purchase_price"])
        self.assertEqual(merged_price["buyer_owned"], 300.0)

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=merged,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_buyer_owned"], 300.0)
        self.assertEqual(params["price_total"], 100.0)
        self.assertIn("purchase_price.buyer_owned", json.loads(params["metadata_uncited_fields"]))

    def test_retry_cited_zero_rollover_keeps_stored_value(self) -> None:
        agreement = self._requeue_agreement_row(transaction_price_rollover=300.0, transaction_price_total=120.0)
        retry_payload = self._valid_web_search_obj()
        retry_payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "rollover": 0.0,
            "buyer_owned": None,
        }
        self._add_citation(retry_payload, "purchase_price.rollover")

        merged = merge_retry_web_search_response(agreement=agreement, tx_metadata_obj=retry_payload)
        merged_price = cast(dict[str, object], merged["purchase_price"])
        self.assertEqual(merged_price["rollover"], 300.0)

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=merged,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_rollover"], 300.0)

    def test_build_update_params_web_search_only_maps_negative_rollover_to_null(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "rollover": -5.0,
            "buyer_owned": None,
        }
        self._add_citation(payload, "purchase_price.rollover")

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertIsNone(params["price_rollover"])
        self.assertEqual(params["price_total"], 100.0)

    def test_retry_cited_zero_buyer_owned_keeps_stored_value(self) -> None:
        agreement = self._requeue_agreement_row(transaction_price_buyer_owned=300.0, transaction_price_total=100.0)
        retry_payload = self._valid_web_search_obj()
        retry_payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "buyer_owned": 0.0,
            "rollover": None,
        }
        self._add_citation(retry_payload, "purchase_price.buyer_owned")

        merged = merge_retry_web_search_response(agreement=agreement, tx_metadata_obj=retry_payload)
        merged_price = cast(dict[str, object], merged["purchase_price"])
        self.assertEqual(merged_price["buyer_owned"], 300.0)

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=merged,
            response_usage=self._usage(),
        )

        self.assertEqual(params["price_buyer_owned"], 300.0)

    def test_build_update_params_web_search_only_maps_negative_buyer_owned_to_null(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {
            "cash": 100.0,
            "stock": None,
            "assets": None,
            "buyer_owned": -5.0,
            "rollover": None,
        }
        self._add_citation(payload, "purchase_price.buyer_owned")

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertIsNone(params["price_buyer_owned"])
        self.assertEqual(params["price_total"], 100.0)

    def test_build_tx_metadata_request_body_web_search_only_includes_sec_url(self) -> None:
        request_body = build_tx_metadata_request_body_web_search_only(
            {
                "target": "Target A",
                "acquirer": "Acquirer A",
                "filing_date": "2024-01-01",
                "url": "https://www.sec.gov/Archives/edgar/data/123/abc.htm",
            },
            model="gpt-5.4",
        )
        input_text = request_body.get("input")
        self.assertIsInstance(input_text, str)
        assert isinstance(input_text, str)
        self.assertIn("acquirer: Acquirer A", input_text)
        self.assertIn("target: Target A", input_text)
        self.assertIn("sec_filing_url: https://www.sec.gov/Archives/edgar/data/123/abc.htm", input_text)
        instructions = request_body.get("instructions")
        self.assertIsInstance(instructions, str)
        assert isinstance(instructions, str)
        self.assertIn("no more than 12 web searches", instructions)

    def test_build_tx_metadata_request_body_web_search_only_names_only_mode(self) -> None:
        request_body = build_tx_metadata_request_body_web_search_only(
            {
                "target": "Target A",
                "acquirer": "Acquirer A",
                "filing_date": "2024-01-01",
                "url": None,
            },
            model="gpt-5.4",
        )
        input_text = request_body.get("input")
        self.assertIsInstance(input_text, str)
        assert isinstance(input_text, str)
        self.assertIn("acquirer: Acquirer A", input_text)
        self.assertIn("target: Target A", input_text)
        self.assertIn("sec_filing_date: 2024-01-01", input_text)
        self.assertNotIn("sec_filing_url:", input_text)

    def test_build_tx_metadata_request_body_web_search_only_url_only_mode(self) -> None:
        request_body = build_tx_metadata_request_body_web_search_only(
            {
                "target": None,
                "acquirer": "Acquirer A",
                "filing_date": "2024-01-01",
                "url": "https://www.sec.gov/Archives/edgar/data/123/abc.htm",
            },
            model="gpt-5.4",
        )
        input_text = request_body.get("input")
        self.assertIsInstance(input_text, str)
        assert isinstance(input_text, str)
        self.assertIn("sec_filing_url: https://www.sec.gov/Archives/edgar/data/123/abc.htm", input_text)
        self.assertIn("acquirer: Acquirer A", input_text)
        self.assertIn("sec_filing_date: 2024-01-01", input_text)
        self.assertNotIn("target:", input_text)

    def test_build_offline_tx_metadata_request_body_includes_spac_acquirer_disambiguation(self) -> None:
        request_body = build_offline_tx_metadata_request_body(
            agreement_uuid="agreement-1",
            concatenated_page_text="Sample agreement text",
            model="gpt-5.4",
        )

        body = cast(dict[str, object], request_body["body"])
        instructions = body.get("instructions")
        self.assertIsInstance(instructions, str)
        assert isinstance(instructions, str)
        self.assertIn("For SPAC / de-SPAC business combination agreements with multiple parties", instructions)
        self.assertIn("the acquirer is the SPAC itself", instructions)
        self.assertIn("NOT the new holding company that survives the combination", instructions)

    def test_build_web_search_retry_context_targets_close_date_and_deal_status(self) -> None:
        retry_context = build_web_search_retry_context(self._requeue_agreement_row())

        assert retry_context is not None
        self.assertEqual(retry_context["focus_fields"], ["close_date", "deal_status"])
        self.assertEqual(retry_context["known_values"]["consideration_type"], "all_cash")
        self.assertEqual(retry_context["known_values"]["target_public"], True)

    def test_build_web_search_retry_context_targets_cash_price_not_stock_for_cash_deal(self) -> None:
        retry_context = build_web_search_retry_context(
            self._requeue_agreement_row(
                transaction_price_cash=None,
                transaction_price_total=None,
                metadata_uncited_fields="[]",
            )
        )

        assert retry_context is not None
        self.assertEqual(retry_context["focus_fields"], ["purchase_price.cash", "close_date", "deal_status"])

    def test_build_web_search_retry_context_accepts_date_objects_from_db(self) -> None:
        retry_context = build_web_search_retry_context(
            self._requeue_agreement_row(
                announce_date=date(2024, 1, 1),
                close_date=date(2024, 2, 1),
                metadata_uncited_fields="[]",
            )
        )

        assert retry_context is not None
        self.assertEqual(retry_context["known_values"]["announce_date"], "2024-01-01")
        self.assertEqual(retry_context["known_values"]["close_date"], "2024-02-01")

    def test_build_web_search_retry_context_accepts_legacy_flat_metadata_sources_shape(self) -> None:
        retry_context = build_web_search_retry_context(
            self._requeue_agreement_row(
                metadata_sources=json.dumps(
                    {
                        "citations": [
                            self._citation("consideration_type"),
                            self._citation("purchase_price.cash"),
                            self._citation("target_public"),
                        ],
                        "notes": "Legacy flat metadata_sources payload.",
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        )

        assert retry_context is not None
        self.assertEqual(retry_context["known_values"]["consideration_type"], "all_cash")

    def test_build_web_search_retry_context_tolerates_invalid_metadata_sources_json(self) -> None:
        retry_context = build_web_search_retry_context(
            self._requeue_agreement_row(
                metadata_sources="{not valid json",
            )
        )

        assert retry_context is not None
        self.assertEqual(retry_context["known_values"]["consideration_type"], "all_cash")

    def test_build_web_search_retry_context_normalizes_db_native_bool_and_decimal_types(self) -> None:
        retry_context = build_web_search_retry_context(
            self._requeue_agreement_row(
                transaction_price_cash=Decimal("194000000.00"),
                transaction_price_total=Decimal("194000000.00"),
                target_pe=1,
                acquirer_pe=0,
                metadata_uncited_fields="[]",
            )
        )

        assert retry_context is not None
        self.assertEqual(retry_context["known_values"]["purchase_price.cash"], 194000000.0)
        self.assertEqual(retry_context["known_values"]["target_pe"], True)
        self.assertEqual(retry_context["known_values"]["acquirer_pe"], False)

    def test_build_tx_metadata_request_body_web_search_only_includes_retry_focus_and_locked_fields(self) -> None:
        retry_context = build_web_search_retry_context(self._requeue_agreement_row())
        request_body = build_tx_metadata_request_body_web_search_only(
            self._requeue_agreement_row(),
            model="gpt-5.4",
            retry_context=retry_context,
        )

        instructions = request_body.get("instructions")
        self.assertIsInstance(instructions, str)
        assert isinstance(instructions, str)
        self.assertIn("Treat the listed known trusted metadata as locked context", instructions)
        self.assertIn("stronger contradictory evidence", instructions)

        input_text = request_body.get("input")
        self.assertIsInstance(input_text, str)
        assert isinstance(input_text, str)
        self.assertIn("focus_fields: close_date, deal_status", input_text)
        self.assertIn("known_trusted_metadata:", input_text)
        self.assertIn("consideration_type: all_cash", input_text)
        self.assertIn("target_public: true", input_text)

    def test_merge_retry_web_search_response_preserves_locked_fields_on_null_retry(self) -> None:
        agreement = self._requeue_agreement_row()
        retry_payload = self._valid_web_search_obj()
        retry_payload["target_public"] = None
        retry_payload["acquirer_public"] = None
        retry_payload["purchase_price"] = {"cash": None, "stock": None, "assets": None}
        retry_payload["metadata_sources"] = {
            "citations": [
                self._citation("close_date"),
                self._citation("deal_status"),
            ],
            "notes": "Retry only found timeline evidence.",
        }

        merged = merge_retry_web_search_response(
            agreement=agreement,
            tx_metadata_obj=retry_payload,
        )

        self.assertEqual(merged["target_public"], True)
        self.assertEqual(merged["acquirer_public"], False)
        self.assertEqual(merged["purchase_price"]["cash"], 100.0)
        merged_fields = {
            citation["field"]
            for citation in cast(list[dict[str, object]], cast(dict[str, object], merged["metadata_sources"])["citations"])
            if isinstance(citation.get("field"), str)
        }
        self.assertIn("target_public", merged_fields)
        self.assertIn("purchase_price.cash", merged_fields)

    def test_merge_retry_web_search_response_accepts_cited_revision_for_locked_field(self) -> None:
        agreement = self._requeue_agreement_row()
        retry_payload = self._valid_web_search_obj()
        retry_payload["target_public"] = False
        retry_payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("purchase_price.cash"),
                self._citation("purchase_price.stock"),
                self._citation("purchase_price.assets"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
                self._citation("target_industry"),
                self._citation("acquirer_industry"),
                self._citation("announce_date"),
                self._citation("deal_status"),
                self._citation("attitude"),
                self._citation("purpose"),
            ],
            "notes": "Found stronger contradictory evidence on target listing status.",
        }

        merged = merge_retry_web_search_response(
            agreement=agreement,
            tx_metadata_obj=retry_payload,
        )

        self.assertEqual(merged["target_public"], False)

    def test_merge_retry_web_search_response_dedupes_preserved_citations(self) -> None:
        agreement = self._requeue_agreement_row()
        retry_payload = self._valid_web_search_obj()
        retry_payload["target_public"] = None
        retry_payload["metadata_sources"] = {
            "citations": [
                self._citation("target_public"),
                self._citation("close_date"),
                self._citation("deal_status"),
            ],
            "notes": "Retry only found timeline evidence.",
        }

        merged = merge_retry_web_search_response(
            agreement=agreement,
            tx_metadata_obj=retry_payload,
        )

        merged_citations = cast(list[dict[str, object]], cast(dict[str, object], merged["metadata_sources"])["citations"])
        target_public_citations = [
            citation
            for citation in merged_citations
            if citation.get("field") == "target_public"
        ]
        self.assertEqual(len(target_public_citations), 1)

    def test_merge_retry_web_search_response_never_relabels_a_stored_citation(self) -> None:
        stored = self._citation("close_date")
        agreement = self._requeue_agreement_row()
        agreement["metadata_sources"] = json.dumps({"metadata_sources": {"citations": [stored], "notes": None}})
        retry_payload = self._valid_web_search_obj()
        retry_payload["metadata_sources"] = {
            "citations": [self._citation("close_date"), self._citation("deal_status")],
            "notes": None,
        }
        stamp_citation_model(retry_payload, "gpt-5.4")

        merged = merge_retry_web_search_response(agreement=agreement, tx_metadata_obj=retry_payload)

        # close_date is open, so the retry fills it; the same evidence was cited before, by no recorded model.
        citations = cast(list[dict[str, object]], cast(dict[str, object], merged["metadata_sources"])["citations"])
        self.assertEqual(citations, [stored, {**self._citation("deal_status"), "model": "gpt-5.4"}])

    def test_merge_retry_keeps_a_stored_citation_without_an_excerpt(self) -> None:
        stored = [self._citation(field) for field in ("target_public", "close_date")]
        for citation in stored:
            del citation["excerpt"]
        agreement = self._requeue_agreement_row()
        agreement["metadata_sources"] = json.dumps({"metadata_sources": {"citations": stored, "notes": None}})
        retry_payload = self._valid_web_search_obj()
        retry_payload["target_public"] = None
        sources = cast(dict[str, list[dict[str, object]]], retry_payload["metadata_sources"])
        sources["citations"] = [c for c in sources["citations"] if c["field"] != "target_public"]

        merged = merge_retry_web_search_response(agreement=agreement, tx_metadata_obj=retry_payload)

        self.assertEqual(merged["target_public"], True)
        citations = cast(list[dict[str, object]], cast(dict[str, object], merged["metadata_sources"])["citations"])
        self.assertIn(stored[0], citations)
        # The stored citation covers its field, so the builder takes the merged answer.
        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1", tx_metadata_obj=merged, response_usage=self._usage()
        )
        self.assertEqual(params["target_type"], "public")

        # A new answer still needs an excerpt for every citation, on a first pass and on a retry.
        del sources["citations"][0]["excerpt"]
        for initial_pass in (0, 1):
            with self.subTest(initial_pass=initial_pass), self.assertRaisesRegex(TypeError, r"citations\[0\].excerpt"):
                _ = merge_retry_web_search_response(
                    agreement={**agreement, "initial_metadata_pass": initial_pass}, tx_metadata_obj=retry_payload
                )

    def test_update_params_reject_an_empty_excerpt(self) -> None:
        for excerpt in ("", " ", None, 5):
            with self.subTest(excerpt=excerpt):
                payload = self._valid_web_search_obj()
                sources = cast(dict[str, list[dict[str, object]]], payload["metadata_sources"])
                sources["citations"][0]["excerpt"] = excerpt
                with self.assertRaisesRegex(TypeError, "excerpt must be a non-empty string"):
                    _ = build_tx_metadata_update_params_web_search_only(
                        agreement_uuid="agreement-1", tx_metadata_obj=payload, response_usage=self._usage()
                    )

    def test_a_new_quote_is_kept_beside_a_stored_citation_without_one(self) -> None:
        quoted = {**self._citation("close_date"), "quote_check": "no saved copy"}
        bare = {k: v for k, v in self._citation("close_date").items() if k != "excerpt"}
        self.assertEqual(_dedupe_citations([*_prefer_stored_citations([quoted], [bare]), bare]), [quoted, bare])

    def test_stamp_citation_model_leaves_malformed_sources_to_the_builder(self) -> None:
        for sources in (None, [], {"citations": None}, {"citations": ["x"]}):
            with self.subTest(sources=sources):
                obj: dict[str, object] = {"metadata_sources": sources}
                stamp_citation_model(obj, "gpt-5.4")
                self.assertEqual(obj, {"metadata_sources": sources})

    def test_update_params_reject_an_empty_citation_model(self) -> None:
        for model in ("", " ", None, 5):
            with self.subTest(model=model):
                payload = self._valid_web_search_obj()
                sources = cast(dict[str, list[dict[str, object]]], payload["metadata_sources"])
                sources["citations"][0]["model"] = model
                with self.assertRaisesRegex(TypeError, "model must be a non-empty string"):
                    _ = build_tx_metadata_update_params_web_search_only(
                        agreement_uuid="agreement-1",
                        tx_metadata_obj=payload,
                        response_usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                    )

    def test_build_update_params_web_search_only_requires_citation_coverage_for_non_null_fields(self) -> None:
        payload = self._valid_web_search_obj()
        payload["metadata_sources"] = {
            "citations": [self._citation("consideration_type")],
            "notes": None,
        }

        with self.assertRaisesRegex(ValueError, "must cover every non-null output field"):
            _ = build_tx_metadata_update_params_web_search_only(
                agreement_uuid="agreement-1",
                tx_metadata_obj=payload,
                response_usage=self._usage(),
            )

    def test_build_update_params_web_search_only_allows_missing_non_core_citations(self) -> None:
        payload = self._valid_web_search_obj()
        payload["target_pe"] = True
        payload["acquirer_pe"] = False
        payload["deal_status"] = "pending"
        payload["attitude"] = "friendly"
        payload["purpose"] = "strategic"
        payload["target_industry"] = "311"
        payload["acquirer_industry"] = "52"
        payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("purchase_price.cash"),
                self._citation("purchase_price.stock"),
                self._citation("purchase_price.assets"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
                self._citation("announce_date"),
            ],
            "notes": None,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )
        self.assertEqual(
            params["metadata_uncited_fields"],
            json.dumps(
                [
                    "acquirer_industry",
                    "acquirer_pe",
                    "attitude",
                    "deal_status",
                    "purpose",
                    "target_industry",
                    "target_pe",
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
        self.assertEqual(params["deal_status"], "pending")

    def test_build_update_params_web_search_only_allows_missing_date_citations(self) -> None:
        payload = self._valid_web_search_obj()
        payload["announce_date"] = "2024-01-01"
        payload["close_date"] = "2024-02-01"
        payload["deal_status"] = "complete"
        payload["target_pe"] = None
        payload["acquirer_pe"] = None
        payload["target_industry"] = None
        payload["acquirer_industry"] = None
        payload["attitude"] = None
        payload["purpose"] = None
        payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("purchase_price.cash"),
                self._citation("purchase_price.stock"),
                self._citation("purchase_price.assets"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
            ],
            "notes": None,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )
        self.assertEqual(
            params["metadata_uncited_fields"],
            json.dumps(
                ["announce_date", "close_date", "deal_status"],
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        )
        self.assertEqual(params["deal_status"], "complete")

    def test_build_update_params_web_search_only_nulls_pending_for_old_filing(self) -> None:
        payload = self._valid_web_search_obj()
        payload["deal_status"] = "pending"

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
            filing_date="2000-01-01",
            pending_max_age_years=3,
        )
        self.assertIsNone(params["deal_status"])

    def test_build_update_params_web_search_only_rejects_pending_with_close_date(self) -> None:
        payload = self._valid_web_search_obj()
        payload["deal_status"] = "pending"
        payload["close_date"] = "2024-02-01"
        payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("purchase_price.cash"),
                self._citation("purchase_price.stock"),
                self._citation("purchase_price.assets"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
                self._citation("acquirer_pe"),
                self._citation("target_industry"),
                self._citation("acquirer_industry"),
                self._citation("announce_date"),
                self._citation("close_date"),
                self._citation("deal_status"),
                self._citation("attitude"),
                self._citation("purpose"),
            ],
            "notes": None,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
            filing_date=date.today().isoformat(),
            pending_max_age_years=3,
        )
        self.assertEqual(params["deal_status"], "pending")
        self.assertIsNone(params["close_date"])

    def test_build_update_params_web_search_only_allows_pending_for_recent_filing(self) -> None:
        payload = self._valid_web_search_obj()
        payload["deal_status"] = "pending"
        today_iso = date.today().isoformat()

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
            filing_date=today_iso,
            pending_max_age_years=3,
        )
        self.assertEqual(params["deal_status"], "pending")

    def test_build_update_params_web_search_only_rejects_legacy_citation_shape(self) -> None:
        payload = self._valid_web_search_obj()
        payload["metadata_sources"] = {
            "citations": [{"url": "https://example.com/deal", "fields": ["consideration_type"]}],
            "notes": None,
        }
        with self.assertRaisesRegex(TypeError, "citations\\[\\]\\.field"):
            _ = build_tx_metadata_update_params_web_search_only(
                agreement_uuid="agreement-1",
                tx_metadata_obj=payload,
                response_usage=self._usage(),
            )

    def test_build_update_params_web_search_only_rejects_non_usd_note_with_prices(self) -> None:
        payload = self._valid_web_search_obj()
        metadata_sources = payload["metadata_sources"]
        self.assertIsInstance(metadata_sources, dict)
        payload["metadata_sources"] = {
            "citations": cast(dict[str, object], metadata_sources)["citations"],
            "notes": "Price omitted because consideration is not stated in USD.",
        }
        with self.assertRaisesRegex(ValueError, "Non-USD price notes require"):
            _ = build_tx_metadata_update_params_web_search_only(
                agreement_uuid="agreement-1",
                tx_metadata_obj=payload,
                response_usage=self._usage(),
            )

    def test_build_update_params_web_search_only_nulls_invalid_citation_published_at(self) -> None:
        payload = self._valid_web_search_obj()
        metadata_sources = cast(dict[str, object], payload["metadata_sources"])
        citations = cast(list[dict[str, object]], metadata_sources["citations"])
        citations[0]["published_at"] = "2024-02-30"

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        metadata_payload = json.loads(params["metadata_sources"])
        self.assertIsNone(metadata_payload["metadata_sources"]["citations"][0]["published_at"])

    def test_build_update_params_web_search_only_nulls_complete_status_without_close_date(self) -> None:
        payload = self._valid_web_search_obj()
        payload["deal_status"] = "complete"
        payload["close_date"] = None
        payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("purchase_price.cash"),
                self._citation("purchase_price.stock"),
                self._citation("purchase_price.assets"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
                self._citation("acquirer_pe"),
                self._citation("target_industry"),
                self._citation("acquirer_industry"),
                self._citation("announce_date"),
                self._citation("deal_status"),
                self._citation("attitude"),
                self._citation("purpose"),
            ],
            "notes": None,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertIsNone(params["deal_status"])
        self.assertIsNone(params["close_date"])

    def test_build_update_params_web_search_only_nulls_close_date_when_earlier_than_announce_date(self) -> None:
        payload = self._valid_web_search_obj()
        payload["deal_status"] = "complete"
        payload["announce_date"] = "2024-03-01"
        payload["close_date"] = "2024-02-01"
        payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("purchase_price.cash"),
                self._citation("purchase_price.stock"),
                self._citation("purchase_price.assets"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
                self._citation("acquirer_pe"),
                self._citation("target_industry"),
                self._citation("acquirer_industry"),
                self._citation("announce_date"),
                self._citation("close_date"),
                self._citation("deal_status"),
                self._citation("attitude"),
                self._citation("purpose"),
            ],
            "notes": None,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["announce_date"], "2024-03-01")
        self.assertIsNone(params["close_date"])
        self.assertIsNone(params["deal_status"])

    def test_build_update_params_web_search_only_allows_close_date_before_announce_for_private_target(self) -> None:
        payload = self._valid_web_search_obj()
        payload["target_public"] = False
        payload["deal_status"] = "complete"
        payload["announce_date"] = "2024-03-01"
        payload["close_date"] = "2024-02-01"
        payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("purchase_price.cash"),
                self._citation("purchase_price.stock"),
                self._citation("purchase_price.assets"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
                self._citation("acquirer_pe"),
                self._citation("target_industry"),
                self._citation("acquirer_industry"),
                self._citation("announce_date"),
                self._citation("close_date"),
                self._citation("deal_status"),
                self._citation("attitude"),
                self._citation("purpose"),
            ],
            "notes": None,
        }

        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )

        self.assertEqual(params["target_type"], "private")
        self.assertEqual(params["announce_date"], "2024-03-01")
        self.assertEqual(params["close_date"], "2024-02-01")
        self.assertEqual(params["deal_status"], "complete")

    def test_build_update_params_web_search_only_allows_non_usd_note_with_null_prices(self) -> None:
        payload = self._valid_web_search_obj()
        payload["purchase_price"] = {"cash": None, "stock": None, "assets": None}
        payload["metadata_sources"] = {
            "citations": [
                self._citation("consideration_type"),
                self._citation("target_public"),
                self._citation("acquirer_public"),
                self._citation("acquirer_pe"),
                self._citation("target_industry"),
                self._citation("acquirer_industry"),
                self._citation("announce_date"),
                self._citation("deal_status"),
                self._citation("attitude"),
                self._citation("purpose"),
            ],
            "notes": "Price omitted because consideration is not stated in USD.",
        }
        params = build_tx_metadata_update_params_web_search_only(
            agreement_uuid="agreement-1",
            tx_metadata_obj=payload,
            response_usage=self._usage(),
        )
        self.assertIsNone(params["price_cash"])
        self.assertIsNone(params["price_total"])

    def test_build_web_search_runtime_metadata_validates_usage(self) -> None:
        self.assertEqual(
            build_web_search_runtime_metadata(
                response_usage=self._usage(),
                search_count=3,
            ),
            {"token_usage": self._usage(), "search_count": 3},
        )
        with self.assertRaisesRegex(TypeError, "response_usage.input_tokens"):
            _ = build_web_search_runtime_metadata(
                response_usage={"input_tokens": "bad", "output_tokens": 2, "total_tokens": 3},
                search_count=0,
            )
        with self.assertRaisesRegex(ValueError, "search_count must be >= 0"):
            _ = build_web_search_runtime_metadata(
                response_usage=self._usage(),
                search_count=-1,
            )

    def test_today_anchors_the_pending_age_cutoff(self) -> None:
        # Filed 2020-01-01 with a 3-year limit: the cutoff passes the filing date on 2023-01-01.
        for today, expected in ((date(2022, 12, 31), "pending"), (date(2023, 1, 1), None)):
            with self.subTest(today=today):
                params = build_tx_metadata_update_params_web_search_only(
                    agreement_uuid="agreement-1",
                    tx_metadata_obj=self._valid_web_search_obj(),
                    response_usage=self._usage(),
                    filing_date="2020-01-01",
                    pending_max_age_years=3,
                    today=today,
                )
                self.assertEqual(params["deal_status"], expected)
                full = build_tx_metadata_update_params(
                    agreement_uuid="agreement-1",
                    tx_metadata_obj=self._valid_web_search_obj(),
                    filing_date="2020-01-01",
                    pending_max_age_years=3,
                    today=today,
                )
                self.assertEqual(full["deal_status"], expected)

    def test_field_validators_keep_their_messages(self) -> None:
        self.assertIsNone(_validate_naics(None, field_name="target_industry"))
        self.assertEqual(_validate_naics(" 523 ", field_name="target_industry"), "523")
        with self.assertRaisesRegex(TypeError, "^target_industry must be a string or null.$"):
            _ = _validate_naics(52, field_name="target_industry")
        with self.assertRaisesRegex(TypeError, "^target_industry must be a 2- or 3-digit NAICS code string or null.$"):
            _ = _validate_naics("5231", field_name="target_industry")

    def test_an_industry_code_must_be_in_the_catalog(self) -> None:
        # NAICS 2022 codes, sector 92's other parts, and numbers that are no code.
        for code in ("513", "516", "459", "922", "283", "679", "38"):
            with self.subTest(code=code), self.assertRaisesRegex(TypeError, f"^acquirer_industry {code} is not a code"):
                _ = _validate_naics(code, field_name="acquirer_industry")
        for code in ("511", "453", "92", "31"):
            self.assertEqual(_validate_naics(code, field_name="acquirer_industry"), code)

    def test_field_validators_read_dates(self) -> None:
        self.assertIsNone(_validate_date_str(None, field_name="close_date"))
        self.assertEqual(_validate_date_str(" 2024-02-29 ", field_name="close_date"), "2024-02-29")
        with self.assertRaisesRegex(TypeError, "^close_date must be a string or null.$"):
            _ = _validate_date_str(date(2024, 1, 1), field_name="close_date")
        with self.assertRaisesRegex(TypeError, "^close_date must be a YYYY-MM-DD string or null.$"):
            _ = _validate_date_str("2024/01/01", field_name="close_date")
        with self.assertRaisesRegex(TypeError, "^close_date must be a valid calendar date in YYYY-MM-DD format.$"):
            _ = _validate_date_str("2023-02-29", field_name="close_date")
