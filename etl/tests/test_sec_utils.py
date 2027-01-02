# pyright: reportPrivateUsage=false
"""The SEC contact setting: required, placed in the User-Agent, checked before any request."""

import os
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

from dagster import AssetExecutionContext
from requests import HTTPError, Response

import etl.tools.backfill_auto_verify_edgar as backfill
from etl.defs.a_staging_asset import _run_staging
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.a_staging import (
    StagingFetchSettings,
    classify_exhibit_candidates,
    fetch_document_signature,
)
from etl.models.exhibit_classifier import create_agreement_data
from etl.utils.sec_fetch import SecRequestRefused, pull_agreement_content
from etl.utils.sec_utils import SEC_CONTACT_EMAIL_ENV, SecContactMissing, sec_user_agent

_URL = "https://www.sec.gov/Archives/edgar/data/1/2/ex2.htm"
_UNSET = {SEC_CONTACT_EMAIL_ENV: ""}
_SET = {SEC_CONTACT_EMAIL_ENV: "sec-test@example.com"}


def _no_request(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("an SEC request was sent")


class SecUserAgentTests(unittest.TestCase):
    def test_missing_setting_raises_and_names_the_variable(self) -> None:
        for env in (_UNSET, {SEC_CONTACT_EMAIL_ENV: "   "}):
            with self.subTest(env=env), patch.dict(os.environ, env):
                with self.assertRaisesRegex(RuntimeError, "SEC_CONTACT_EMAIL is not set"):
                    _ = sec_user_agent()

    def test_unset_variable_raises(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "SEC_CONTACT_EMAIL is not set"):
                _ = sec_user_agent()

    def test_value_that_is_not_one_address_raises(self) -> None:
        for value in (
            "not-an-address",
            "a@example.com b@example.com",
            "a@example.com,b@example.com",
            "a@example.com;b@example.com",
            "a@",
            "@x.com",
            "a@@x.com",
            "a@b@x.com",
            "a@localhost",
            "<a@x.com>",
            "Name <a@x.com>",
            '"a"@x.com',
            "a\u200b@x.com",
            "a\x7f@x.com",
            "a\u00e9@x.com",
        ):
            with self.subTest(value=value), patch.dict(os.environ, {SEC_CONTACT_EMAIL_ENV: value}):
                with self.assertRaisesRegex(SecContactMissing, "must be one plain email address"):
                    _ = sec_user_agent()

    def test_missing_message_does_not_promise_that_every_tool_loads_etl_env(self) -> None:
        with patch.dict(os.environ, _UNSET):
            with self.assertRaisesRegex(
                SecContactMissing, r"in the environment \(for example in etl/\.env for tools"
            ):
                _ = sec_user_agent()

    def test_plain_addresses_pass(self) -> None:
        for value in ("a@x.com", "first.last+sec@sub.example.org"):
            with self.subTest(value=value), patch.dict(os.environ, {SEC_CONTACT_EMAIL_ENV: value}):
                self.assertEqual(sec_user_agent(), f"Pandects {value}")

    def test_user_agent_is_name_then_contact_email(self) -> None:
        with patch.dict(os.environ, {SEC_CONTACT_EMAIL_ENV: " sec-test@example.com "}):
            self.assertEqual(sec_user_agent(), "Pandects sec-test@example.com")


class NoRequestWithoutContactTests(unittest.TestCase):
    def test_agreement_fetch_sends_nothing(self) -> None:
        get = MagicMock(side_effect=_no_request)
        with patch.dict(os.environ, _UNSET), self.assertRaises(RuntimeError):
            _ = pull_agreement_content(_URL, get=get)
        get.assert_not_called()

    def test_document_signature_sends_nothing(self) -> None:
        with (
            patch.dict(os.environ, _UNSET),
            patch("etl.domain.a_staging._fetch_exhibit_content", side_effect=_no_request) as fetch,
            self.assertRaises(RuntimeError),
        ):
            _ = fetch_document_signature(_URL)
        fetch.assert_not_called()

    def test_exhibit_classification_sends_nothing(self) -> None:
        with (
            patch.dict(os.environ, _UNSET),
            patch(
                "etl.domain.a_staging.fetch_material_exhibit_links", side_effect=_no_request
            ) as links,
            self.assertRaises(RuntimeError),
        ):
            _ = classify_exhibit_candidates(
                exhibit_classifier=cast(object, None),  # pyright: ignore[reportArgumentType]
                context=SimpleNamespace(log=MagicMock()),  # pyright: ignore[reportArgumentType]
                start_date="2026-03-11",
                fetch_settings=StagingFetchSettings(
                    rate_limit_max_requests=10,
                    rate_limit_window_seconds=1.0,
                    max_workers=1,
                    use_keyword_filter=True,
                ),
                days_override=1,
            )
        links.assert_not_called()

    def test_staging_asset_stops_before_the_database_and_sec(self) -> None:
        db = MagicMock()
        with (
            patch.dict(os.environ, _UNSET),
            patch(
                "etl.defs.a_staging_asset._parse_staging_target_date",
                return_value=None,
            ),
            self.assertRaisesRegex(RuntimeError, "SEC_CONTACT_EMAIL"),
        ):
            _ = _run_staging(
                cast(AssetExecutionContext, MagicMock()),
                cast(DBResource, db),
                PipelineConfig(staging_target_date="2026-03-13"),
            )
        db.get_engine.assert_not_called()

    def test_backfill_stops_before_the_database_scan(self) -> None:
        with (
            patch.dict(os.environ, _UNSET),
            patch.object(backfill, "load_env_file", return_value=True),
            patch.object(backfill.logging, "basicConfig"),
            patch.object(backfill, "db_resource_from_env") as db_from_env,
            self.assertRaisesRegex(RuntimeError, "SEC_CONTACT_EMAIL"),
        ):
            _ = backfill.run(
                "dry-run",
                None,
                max_workers=1,
                rate_limit_max_requests=10,
                rate_limit_window_seconds=1.0,
            )
        db_from_env.assert_not_called()

    def test_training_data_fetch_sends_nothing(self) -> None:
        with (
            patch.dict(os.environ, _UNSET),
            patch.object(create_agreement_data, "_REQUESTS_GET", side_effect=_no_request) as get,
            self.assertRaises(RuntimeError),
        ):
            _ = create_agreement_data._fetch_texts_from_links([_URL], "positive")
        get.assert_not_called()


class ContactInRequestTests(unittest.TestCase):
    def test_training_data_fetch_stops_on_a_refusal(self) -> None:
        response = Response()
        response.status_code = 403
        with (
            patch.dict(os.environ, _SET),
            patch.object(create_agreement_data, "_REQUESTS_GET", side_effect=HTTPError(response=response)) as get,
            self.assertRaises(SecRequestRefused),
        ):
            _ = create_agreement_data._fetch_texts_from_links([_URL, _URL + ".txt"], "positive")
        self.assertEqual(get.call_count, 1)

    def test_document_signature_sends_the_contact_user_agent(self) -> None:
        with (
            patch.dict(os.environ, _SET),
            patch("etl.domain.a_staging._fetch_exhibit_content", return_value=None) as fetch,
        ):
            self.assertIsNone(fetch_document_signature(_URL))
        fetch.assert_called_once_with(_URL, user_agent="Pandects sec-test@example.com", limiter=None)

    def test_training_data_fetch_sends_the_contact_user_agent(self) -> None:
        response = SimpleNamespace(
            text="", headers={}, raise_for_status=lambda: None
        )
        with (
            patch.dict(os.environ, _SET),
            patch.object(create_agreement_data, "_REQUESTS_GET", return_value=response) as get,
            patch("builtins.print"),
        ):
            _ = create_agreement_data._fetch_texts_from_links([_URL], "positive")
        self.assertEqual(
            get.call_args.kwargs["headers"], {"User-Agent": "Pandects sec-test@example.com"}
        )


if __name__ == "__main__":
    _ = unittest.main()
