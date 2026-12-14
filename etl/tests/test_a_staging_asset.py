# pyright: reportAny=false, reportPrivateUsage=false
import datetime
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

from dagster import AssetExecutionContext
from requests.exceptions import HTTPError
from requests.models import Response

from etl.defs.a_staging_asset import staging_asset
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.a_staging import classify_exhibit_candidates
from etl.domain.a_staging_sec_fetch import (
    DailyIndexListing,
    ExhibitCandidate,
    SecDailyIndexUnavailable,
    SecIndexListingUnavailable,
    SecRequestRefused,
    parse_company_index_text,
    parse_daily_index_listing,
    parse_index_file,
)

_QTR1 = "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR1"
_LISTING_Q1 = f"{_QTR1}/index.json"

# A literal company.YYYYMMDD.idx sample. The company name fills 62 columns.
_COMPANY_IDX_SAMPLE = """Description:           Daily Index of EDGAR Dissemination Feed by Company Name
Last Data Received:    December 7, 2026
Comments:              webmaster@sec.gov
Anonymous FTP:         ftp://ftp.sec.gov/edgar/

Company Name                                                  Form Type   CIK         Date Filed  File Name
---------------------------------------------------------------------------------------------------------------------------------------------
ACME HOLDINGS, INC.                                           8-K         1234567     20261207    edgar/data/1234567/0001234567-26-000001.txt
BETA  CAPITAL, L.P., SERIES A                                 SC 13D      7654321     20261207    edgar/data/7654321/0007654321-26-000002.txt
GAMMA CORP                                                    10-K        111222      20261207    edgar/data/111222/0000111222-26-000003.txt
DELTA LLC                                                     4           333444      20261207    edgar/data/333444/0000333444-26-000004.txt
"""


def _http_error(status_code: int) -> HTTPError:
    response = cast(Response, cast(object, SimpleNamespace(status_code=status_code)))
    return HTTPError(response=response)


def _ok_response(*, text: str = "", payload: object = None) -> Response:
    return cast(
        Response,
        cast(
            object,
            SimpleNamespace(
                status_code=200,
                text=text,
                raise_for_status=lambda: None,
                json=lambda: payload,
            ),
        ),
    )


def _listing_payload(*names: str) -> dict[str, object]:
    return {
        "directory": {
            "item": [{"name": name, "type": "file"} for name in names],
            "name": "daily-index/2026/QTR1/",
        }
    }


class _FakeLog:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, msg: str) -> None:
        self.messages.append(msg)

    def warning(self, msg: str) -> None:
        self.messages.append(msg)

    def error(self, msg: str) -> None:
        self.messages.append(msg)


class _ParseContext:
    def __init__(self) -> None:
        self.log = _FakeLog()


class _SelectResult:
    def __init__(self, value: datetime.datetime | None) -> None:
        self._value = value

    def scalar_one_or_none(self) -> datetime.datetime | None:
        return self._value


class _InsertResult:
    def __init__(self, lastrowid: int) -> None:
        self.lastrowid = lastrowid


class _ExecuteResult:
    def __init__(self, rowcount: int = 1) -> None:
        self.rowcount = rowcount


class _FakeConn:
    def __init__(self, last_run: datetime.datetime) -> None:
        self._last_run = last_run
        self.progress_updates: list[dict[str, object]] = []
        self.success_update: dict[str, object] | None = None
        self.started_payload: dict[str, object] | None = None
        self.failed = False

    def execute(self, statement: object, params: dict[str, object] | None = None) -> object:
        sql = str(statement)
        if "SELECT last_pulled_to" in sql:
            return _SelectResult(self._last_run)
        if "INSERT INTO pdx.pipeline_runs" in sql and params is not None:
            self.started_payload = params
            return _InsertResult(lastrowid=99)
        if "status = 'SUCCEEDED'" in sql and params is not None:
            self.success_update = params
            return _ExecuteResult()
        if "status = 'FAILED'" in sql:
            self.failed = True
            return _ExecuteResult()
        if "SET last_pulled_to = :pulled_to" in sql and params is not None:
            self.progress_updates.append(params)
            return _ExecuteResult()
        raise AssertionError(f"Unexpected SQL in test: {sql}")


class _FakeBeginContext:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    def __enter__(self) -> _FakeConn:
        return self._conn

    def __exit__(self, *_exc: object) -> None:
        return None


class _FakeEngine:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    def begin(self) -> _FakeBeginContext:
        return _FakeBeginContext(self._conn)


class StagingAssetTests(unittest.TestCase):
    def test_parse_index_file_raises_when_form_and_company_index_return_404(self) -> None:
        response = cast(Response, cast(object, SimpleNamespace(status_code=404)))
        error = HTTPError(response=response)

        def _missing_index(*_args: object, **_kwargs: object) -> Response:
            raise error

        context = _ParseContext()

        with self.assertRaises(SecDailyIndexUnavailable):
            _ = parse_index_file(
                index_url="https://www.sec.gov/Archives/edgar/daily-index/2026/QTR1/form.20260314.idx",
                user_agent="test-agent",
                context=context,
                rate_limited_get=_missing_index,
            )

    def test_parse_index_file_raises_refused_when_daily_index_returns_403(self) -> None:
        def _forbidden_index(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(403)

        with self.assertRaises(SecRequestRefused) as caught:
            _ = parse_index_file(
                index_url=f"{_QTR1}/form.20260312.idx",
                user_agent="test-agent",
                context=_ParseContext(),
                rate_limited_get=_forbidden_index,
            )
        self.assertEqual(caught.exception.status_code, 403)
        self.assertEqual(caught.exception.url, f"{_QTR1}/form.20260312.idx")

    def test_parse_index_file_reads_company_index_when_form_index_is_missing(self) -> None:
        requested: list[str] = []

        def _get(url: str, **_kwargs: object) -> Response:
            requested.append(url)
            if "/form." in url:
                raise _http_error(404)
            return _ok_response(text=_COMPANY_IDX_SAMPLE)

        filings = parse_index_file(
            index_url=f"{_QTR1}/form.20260312.idx",
            user_agent="test-agent",
            context=_ParseContext(),
            rate_limited_get=_get,
        )

        self.assertEqual(
            requested, [f"{_QTR1}/form.20260312.idx", f"{_QTR1}/company.20260312.idx"]
        )
        self.assertEqual(
            filings,
            [
                {
                    "form_type": "8-K",
                    "company_name": "ACME HOLDINGS, INC.",
                    "cik": "1234567",
                    "date_filed": "20261207",
                    "file_name": "edgar/data/1234567/0001234567-26-000001.txt",
                },
                {
                    "form_type": "10-K",
                    "company_name": "GAMMA CORP",
                    "cik": "111222",
                    "date_filed": "20261207",
                    "file_name": "edgar/data/111222/0000111222-26-000003.txt",
                },
            ],
        )

    def test_parse_index_file_raises_refused_when_company_index_returns_403(self) -> None:
        def _get(url: str, **_kwargs: object) -> Response:
            raise _http_error(404 if "/form." in url else 403)

        with self.assertRaises(SecRequestRefused) as caught:
            _ = parse_index_file(
                index_url=f"{_QTR1}/form.20260312.idx",
                user_agent="test-agent",
                context=_ParseContext(),
                rate_limited_get=_get,
            )
        self.assertEqual(caught.exception.url, f"{_QTR1}/company.20260312.idx")

    def test_parse_company_index_text_keeps_commas_and_spaced_form_types(self) -> None:
        filings = parse_company_index_text(
            _COMPANY_IDX_SAMPLE, target_forms=frozenset({"SC 13D", "4"})
        )

        self.assertEqual(
            filings,
            [
                {
                    "form_type": "SC 13D",
                    "company_name": "BETA CAPITAL, L.P., SERIES A",
                    "cik": "7654321",
                    "date_filed": "20261207",
                    "file_name": "edgar/data/7654321/0007654321-26-000002.txt",
                },
                {
                    "form_type": "4",
                    "company_name": "DELTA LLC",
                    "cik": "333444",
                    "date_filed": "20261207",
                    "file_name": "edgar/data/333444/0000333444-26-000004.txt",
                },
            ],
        )

    def test_parse_company_index_text_default_forms_skip_non_targets(self) -> None:
        forms = [filing["form_type"] for filing in parse_company_index_text(_COMPANY_IDX_SAMPLE)]
        self.assertEqual(forms, ["8-K", "10-K"])

    def test_parse_daily_index_listing_collects_dates_from_file_names(self) -> None:
        payload = _listing_payload(
            "company.20260312.idx", "form.20260313.idx.gz", "master.20260313.idx", "index.json"
        )
        self.assertEqual(
            parse_daily_index_listing(payload), frozenset({"20260312", "20260313"})
        )
        with self.assertRaises(ValueError):
            _ = parse_daily_index_listing({"unexpected": []})

    def test_daily_index_listing_fetches_each_quarter_once(self) -> None:
        requested: list[str] = []

        def _get(url: str, **_kwargs: object) -> Response:
            requested.append(url)
            return _ok_response(payload=_listing_payload("form.20260312.idx"))

        listing = DailyIndexListing("test-agent", _ParseContext(), rate_limited_get=_get)
        first = listing.dates_with_files(datetime.date(2026, 3, 12))
        second = listing.dates_with_files(datetime.date(2026, 1, 5))
        _ = listing.dates_with_files(datetime.date(2026, 4, 1))

        self.assertEqual(first, frozenset({"20260312"}))
        self.assertEqual(second, first)
        self.assertEqual(
            requested,
            [_LISTING_Q1, "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR2/index.json"],
        )

    def test_daily_index_listing_raises_when_listing_cannot_be_read(self) -> None:
        def _refused(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(403)

        listing = DailyIndexListing("test-agent", _ParseContext(), rate_limited_get=_refused)
        with self.assertRaises(SecIndexListingUnavailable) as caught:
            _ = listing.dates_with_files(datetime.date(2026, 3, 12))
        self.assertEqual(caught.exception.url, _LISTING_Q1)
        self.assertIn("HTTP 403", caught.exception.reason)

        def _bad_json(*_args: object, **_kwargs: object) -> Response:
            return _ok_response(payload=["not", "a", "listing"])

        listing = DailyIndexListing("test-agent", _ParseContext(), rate_limited_get=_bad_json)
        with self.assertRaises(SecIndexListingUnavailable):
            _ = listing.dates_with_files(datetime.date(2026, 3, 12))

    def test_parse_index_file_reraises_non_403_or_404_http_error(self) -> None:
        response = cast(Response, cast(object, SimpleNamespace(status_code=500)))
        error = HTTPError(response=response)

        def _server_error(*_args: object, **_kwargs: object) -> Response:
            raise error

        context = _ParseContext()

        with self.assertRaises(HTTPError):
            _ = parse_index_file(
                index_url="https://www.sec.gov/Archives/edgar/daily-index/2026/QTR1/form.20260314.idx",
                user_agent="test-agent",
                context=context,
                rate_limited_get=_server_error,
            )

    def test_classify_exhibit_candidates_prints_fetch_progress(self) -> None:
        # .pdf exhibits are skipped before any request, so nothing is fetched.
        candidates = [
            ExhibitCandidate(
                exhibit_url=f"https://www.sec.gov/Archives/edgar/data/1/{i}/ex2.pdf",
                form_type="8-K",
                filing_company_name="ACME HOLDINGS, INC.",
                filing_company_cik="1",
                filing_date="20260312",
                exhibit_type="2",
            )
            for i in range(12)
        ]
        context = _ParseContext()

        with patch(
            "etl.domain.a_staging.fetch_material_exhibit_links", return_value=candidates
        ):
            results = classify_exhibit_candidates(
                exhibit_classifier=cast(object, None),  # pyright: ignore[reportArgumentType]
                context=context,
                start_date="2026-03-11",
                pipeline_config=PipelineConfig(),
                days_override=1,
            )

        self.assertEqual(results, [])
        progress = [m for m in context.log.messages if m.startswith("PROGRESS ")]
        self.assertEqual(
            progress,
            [
                "PROGRESS staging_fetch 0/12",
                "PROGRESS staging_fetch 10/12",
                "PROGRESS staging_fetch 12/12",
            ],
        )

    def _run_asset(
        self,
        *,
        target_date: str,
        fetch_side_effect: list[object],
        cutoff: datetime.date | None = None,
        listing_get: object = None,
    ) -> tuple[object, _FakeConn, _FakeLog, MagicMock]:
        """Run staging from a cursor at 2026-03-10 (a Tuesday) with fakes.

        Returns the result or the raised exception, the fake connection, the
        log and the fetch mock.
        """
        conn = _FakeConn(last_run=datetime.datetime(2026, 3, 10, 17, 30))
        engine = _FakeEngine(conn)
        log = _FakeLog()
        context = SimpleNamespace(log=log)
        db = SimpleNamespace(database="pdx", get_engine=lambda: engine)
        pipeline_config = PipelineConfig(staging_target_date=target_date)

        def _listing_factory(staging_context: object, _config: object) -> DailyIndexListing:
            if listing_get is None:
                raise AssertionError("the quarter listing was not expected to be read")
            return DailyIndexListing(
                "test-agent",
                cast(_ParseContext, staging_context),
                rate_limited_get=cast(Callable[..., Response], listing_get),
            )

        with (
            patch("etl.defs.a_staging_asset.ExhibitClassifier.load", return_value=object()),
            patch(
                "etl.defs.a_staging_asset._latest_sec_index_date_available",
                return_value=cutoff if cutoff is not None else datetime.date(2026, 3, 16),
            ),
            patch(
                "etl.defs.a_staging_asset._today_eastern",
                return_value=datetime.date(2026, 3, 31),
            ),
            patch(
                "etl.defs.a_staging_asset.fetch_new_filings_sec_index",
                side_effect=fetch_side_effect,
            ) as fetch_new_filings,
            patch(
                "etl.defs.a_staging_asset._make_daily_index_listing",
                side_effect=_listing_factory,
            ),
            patch("etl.defs.a_staging_asset.assert_tables_exist", return_value=None),
            patch("etl.defs.a_staging_asset._retry_pending_signatures", return_value=None),
            patch(
                "etl.defs.a_staging_asset._reconcile_corpus_duplicates",
                return_value=(0, set()),
            ),
        ):
            decorated_fn = getattr(cast(object, staging_asset.op.compute_fn), "decorated_fn")
            try:
                outcome: object = decorated_fn(
                    cast(AssetExecutionContext, cast(object, context)),
                    db=cast(DBResource, cast(object, db)),
                    pipeline_config=pipeline_config,
                )
            except Exception as exc:
                outcome = exc
        return outcome, conn, log, fetch_new_filings

    @staticmethod
    def _pulled_to(conn: _FakeConn) -> list[object]:
        return [update["pulled_to"] for update in conn.progress_updates]

    def test_staging_asset_raises_on_refusal_and_keeps_cursor_at_last_good_day(self) -> None:
        refused = SecRequestRefused(f"{_QTR1}/form.20260312.idx", 403)

        outcome, conn, _, fetch_new_filings = self._run_asset(
            target_date="2026-03-13", fetch_side_effect=[[], refused]
        )

        self.assertIsInstance(outcome, RuntimeError)
        message = str(outcome)
        self.assertIn("2026-03-12", message)
        self.assertIn(f"{_QTR1}/form.20260312.idx", message)
        self.assertIn("HTTP 403", message)
        self.assertIn("SEC refused", message)
        self.assertIn("cursor stays at 2026-03-11", message)
        self.assertEqual(fetch_new_filings.call_count, 2)
        self.assertEqual(self._pulled_to(conn), [datetime.datetime(2026, 3, 11)])
        self.assertTrue(conn.failed)
        self.assertIsNone(conn.success_update)

    def test_staging_asset_skips_weekend_days_without_fetching(self) -> None:
        # 2026-03-14 and 2026-03-15 are Saturday and Sunday.
        outcome, conn, _, fetch_new_filings = self._run_asset(
            target_date="2026-03-16", fetch_side_effect=[[], [], [], []]
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(fetch_new_filings.call_count, 4)
        fetched_starts = [
            call.kwargs["start_date"] for call in fetch_new_filings.call_args_list
        ]
        # start_date lags the index day by one: these fetch Wed, Thu, Fri and Mon.
        self.assertEqual(
            fetched_starts, ["2026-03-10", "2026-03-11", "2026-03-12", "2026-03-15"]
        )
        self.assertEqual(len(conn.progress_updates), 6)
        success_update = cast(dict[str, object], conn.success_update)
        self.assertEqual(success_update["pulled_to"], datetime.datetime(2026, 3, 16))

    def test_staging_asset_treats_unlisted_missing_weekday_as_holiday(self) -> None:
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260312.idx", f"{_QTR1}/company.20260312.idx"
        )
        requested: list[str] = []

        def _listing_get(url: str, **_kwargs: object) -> Response:
            requested.append(url)
            return _ok_response(
                payload=_listing_payload("form.20260311.idx", "form.20260313.idx")
            )

        outcome, conn, log, fetch_new_filings = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[[], unavailable, []],
            listing_get=_listing_get,
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(fetch_new_filings.call_count, 3)
        self.assertEqual(requested, [_LISTING_Q1])
        self.assertEqual(
            self._pulled_to(conn),
            [
                datetime.datetime(2026, 3, 11),
                datetime.datetime(2026, 3, 12),
                datetime.datetime(2026, 3, 13),
            ],
        )
        self.assertFalse(conn.failed)
        self.assertTrue(any("market holiday" in message for message in log.messages))

    def test_staging_asset_raises_when_listing_shows_the_missing_day(self) -> None:
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260312.idx", f"{_QTR1}/company.20260312.idx"
        )

        def _listing_get(_url: str, **_kwargs: object) -> Response:
            return _ok_response(payload=_listing_payload("master.20260312.idx"))

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[[], unavailable, []],
            listing_get=_listing_get,
        )

        self.assertIsInstance(outcome, RuntimeError)
        message = str(outcome)
        self.assertIn("2026-03-12", message)
        self.assertIn(f"{_QTR1}/company.20260312.idx", message)
        self.assertIn("HTTP 404", message)
        self.assertIn(_LISTING_Q1, message)
        self.assertIn("cursor stays at 2026-03-11", message)
        self.assertEqual(self._pulled_to(conn), [datetime.datetime(2026, 3, 11)])
        self.assertTrue(conn.failed)

    def test_staging_asset_raises_when_listing_cannot_be_fetched(self) -> None:
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260312.idx", f"{_QTR1}/company.20260312.idx"
        )

        def _listing_get(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(503)

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[[], unavailable, []],
            listing_get=_listing_get,
        )

        self.assertIsInstance(outcome, RuntimeError)
        message = str(outcome)
        self.assertIn("2026-03-12", message)
        self.assertIn(_LISTING_Q1, message)
        self.assertIn("HTTP 503", message)
        self.assertIn("cursor stays at 2026-03-11", message)
        self.assertEqual(self._pulled_to(conn), [datetime.datetime(2026, 3, 11)])
        self.assertTrue(conn.failed)

    def test_staging_asset_reads_quarter_listing_once_per_run(self) -> None:
        unavailable_wed = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260311.idx", f"{_QTR1}/company.20260311.idx"
        )
        unavailable_fri = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260313.idx", f"{_QTR1}/company.20260313.idx"
        )
        requested: list[str] = []

        def _listing_get(url: str, **_kwargs: object) -> Response:
            requested.append(url)
            return _ok_response(payload=_listing_payload("form.20260312.idx"))

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[unavailable_wed, [], unavailable_fri],
            listing_get=_listing_get,
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(requested, [_LISTING_Q1])
        self.assertEqual(len(conn.progress_updates), 3)

    def test_staging_asset_stops_before_unavailable_day_at_or_past_cutoff(self) -> None:
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260313.idx", f"{_QTR1}/company.20260313.idx"
        )

        outcome, conn, _, fetch_new_filings = self._run_asset(
            target_date="2026-03-16",
            fetch_side_effect=[[], [], unavailable],
            cutoff=datetime.date(2026, 3, 13),
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(fetch_new_filings.call_count, 3)
        self.assertEqual(len(conn.progress_updates), 2)
        self.assertFalse(conn.failed)
        success_update = cast(dict[str, object], conn.success_update)
        self.assertEqual(success_update["pulled_to"], datetime.datetime(2026, 3, 12))

    def test_staging_asset_prints_progress_from_the_start(self) -> None:
        outcome, _, log, _ = self._run_asset(
            target_date="2026-03-14", fetch_side_effect=[[], [], []]
        )

        self.assertEqual(outcome, 0)
        progress = [message for message in log.messages if message.startswith("PROGRESS ")]
        self.assertEqual(
            progress,
            [
                "PROGRESS staging 0/4 days, 0 filings",
                "PROGRESS staging 1/4 days, 0 filings",
                "PROGRESS staging 2/4 days, 0 filings",
                "PROGRESS staging 3/4 days, 0 filings",
                "PROGRESS staging 4/4 days, 0 filings",
            ],
        )


if __name__ == "__main__":
    _ = unittest.main()
