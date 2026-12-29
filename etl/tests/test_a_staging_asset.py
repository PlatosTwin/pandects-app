# pyright: reportAny=false, reportPrivateUsage=false
import datetime
import os
import threading
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

from dagster import AssetExecutionContext
from requests.exceptions import HTTPError, InvalidURL, MissingSchema, Timeout
from requests.models import Response
from sqlalchemy.exc import OperationalError

from etl.defs.a_staging_asset import _latest_sec_index_date_available, _run_staging, staging_asset
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.a_staging import (
    FilingMetadata,
    StagedFiling,
    StagingFetchSettings,
    classify_exhibit_candidates,
)
from etl.utils.agreement_signature_store import PendingSignature
from etl.utils.sec_fetch import (
    DailyIndexListing,
    ExhibitCandidate,
    IndexFiling,
    SecDailyIndexUnavailable,
    SecIndexListingUnavailable,
    SecIndexUnparseable,
    SecRateLimiter,
    SecRequestFailed,
    SecRequestRefused,
    check_filing_for_keywords,
    fetch_material_exhibit_links,
    get_exhibit_links_from_index_page,
    parse_company_index_text,
    parse_daily_index_listing,
    parse_form_index_text,
    parse_index_file,
)
from fakes import FakeDB, FakeLog, FakeResult, LogLevel, RecordingConnection, result_spec

_FETCH_SETTINGS = StagingFetchSettings(
    rate_limit_max_requests=10, rate_limit_window_seconds=1.025, max_workers=1, use_keyword_filter=True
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


# The old hand-written log offered these levels.
_LOG_LEVELS: tuple[LogLevel, ...] = ("info", "warning", "error", "exception")


class _ParseContext:
    def __init__(self) -> None:
        self.log: FakeLog = FakeLog(allow=_LOG_LEVELS)


class _FakeConn(RecordingConnection):
    def __init__(self, last_run: datetime.datetime) -> None:
        super().__init__()
        self._last_run = last_run
        self.progress_updates: list[dict[str, object]] = []
        self.success_update: dict[str, object] | None = None
        self.started_payload: dict[str, object] | None = None
        self.failed = False

    def respond(self, sql: str, params: object) -> FakeResult | None:
        payload = cast(dict[str, object] | None, params)
        if "SELECT last_pulled_to" in sql:
            return FakeResult([(self._last_run,)], spec=result_spec("scalar_one_or_none"))
        if "INSERT INTO pdx.pipeline_runs" in sql and payload is not None:
            self.started_payload = payload
            return FakeResult(lastrowid=99, spec=result_spec("lastrowid"))
        if "status = 'SUCCEEDED'" in sql and payload is not None:
            self.success_update = payload
            return FakeResult(rowcount=1, spec=result_spec("rowcount"))
        if "status = 'FAILED'" in sql:
            self.failed = True
            return FakeResult(rowcount=1, spec=result_spec("rowcount"))
        if "SET last_pulled_to = :pulled_to" in sql and payload is not None:
            self.progress_updates.append(payload)
            return FakeResult(rowcount=1, spec=result_spec("rowcount"))
        return None


_SEC_CONTACT = {"SEC_CONTACT_EMAIL": "sec-test@example.com"}


@patch.dict(os.environ, _SEC_CONTACT)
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

    def test_parse_index_file_routes_403_on_both_index_files_to_listing_check(self) -> None:
        def _forbidden_index(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(403)

        with self.assertRaises(SecDailyIndexUnavailable) as caught:
            _ = parse_index_file(
                index_url=f"{_QTR1}/form.20260312.idx",
                user_agent="test-agent",
                context=_ParseContext(),
                rate_limited_get=_forbidden_index,
            )
        self.assertEqual(caught.exception.status_codes, (403, 403))
        self.assertTrue(caught.exception.refused)
        self.assertEqual(caught.exception.fallback_url, f"{_QTR1}/company.20260312.idx")

    def test_parse_index_file_raises_refused_on_429(self) -> None:
        def _throttled(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(429)

        with self.assertRaises(SecRequestRefused) as caught:
            _ = parse_index_file(
                index_url=f"{_QTR1}/form.20260312.idx",
                user_agent="test-agent",
                context=_ParseContext(),
                rate_limited_get=_throttled,
            )
        self.assertEqual(caught.exception.status_code, 429)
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

    def test_parse_index_file_reads_company_index_after_form_index_403(self) -> None:
        def _get(url: str, **_kwargs: object) -> Response:
            if "/form." in url:
                raise _http_error(403)
            return _ok_response(text=_COMPANY_IDX_SAMPLE)

        filings = parse_index_file(
            index_url=f"{_QTR1}/form.20260312.idx",
            user_agent="test-agent",
            context=_ParseContext(),
            rate_limited_get=_get,
        )
        self.assertEqual([filing["form_type"] for filing in filings], ["8-K", "10-K"])

    def test_parse_index_file_raises_on_unparseable_company_index(self) -> None:
        body = (
            f"{'Company Name':<62}{'Form Type':<12}{'CIK':<12}{'Date Filed':<12}File Name\n"
            + "-" * 141
            + "\nthis line is not an index row\nnor is this one\n"
        )

        def _get(url: str, **_kwargs: object) -> Response:
            if "/form." in url:
                raise _http_error(404)
            return _ok_response(text=body)

        with self.assertRaises(SecIndexUnparseable) as caught:
            _ = parse_index_file(
                index_url=f"{_QTR1}/form.20260312.idx",
                user_agent="test-agent",
                context=_ParseContext(),
                rate_limited_get=_get,
            )
        self.assertEqual(caught.exception.url, f"{_QTR1}/company.20260312.idx")
        self.assertIn("2 data lines and none parse", caught.exception.detail)

    def test_parse_index_file_skips_one_bad_date_line_with_a_warning(self) -> None:
        body = _COMPANY_IDX_SAMPLE.replace(
            "20261207    edgar/data/111222", "12/07/2026  edgar/data/111222"
        )

        def _get(url: str, **_kwargs: object) -> Response:
            if "/form." in url:
                raise _http_error(404)
            return _ok_response(text=body)

        context = _ParseContext()
        filings = parse_index_file(
            index_url=f"{_QTR1}/form.20260312.idx",
            user_agent="test-agent",
            context=context,
            rate_limited_get=_get,
        )

        self.assertEqual([filing["company_name"] for filing in filings], ["ACME HOLDINGS, INC."])
        self.assertTrue(
            any("Skipped 1 index line(s) with an unknown date format" in m for m in context.log.messages)
        )

    def test_parse_company_index_text_raises_when_every_date_is_unknown(self) -> None:
        body = _COMPANY_IDX_SAMPLE.replace("20261207    ", "12/07/2026  ")
        with self.assertRaises(ValueError):
            _ = parse_company_index_text(body)

    def test_parse_index_file_raises_on_unparseable_form_index(self) -> None:
        bodies = {
            "html page": "<html><body>Request rate exceeded</body></html>",
            "empty body": "",
            "no row parses": "Form Type   Company Name\n" + "-" * 80 + "\ngarbage\nmore garbage\n",
        }
        for label, body in bodies.items():

            def _get(_url: str, _body: str = body, **_kwargs: object) -> Response:
                return _ok_response(text=_body)

            with self.subTest(label), self.assertRaises(SecIndexUnparseable) as caught:
                _ = parse_index_file(
                    index_url=f"{_QTR1}/form.20260312.idx",
                    user_agent="test-agent",
                    context=_ParseContext(),
                    rate_limited_get=_get,
                )
            self.assertEqual(caught.exception.url, f"{_QTR1}/form.20260312.idx")

    def test_parse_form_index_text_keeps_an_index_with_no_rows(self) -> None:
        body = "Form Type   Company Name\n" + "-" * 80 + "\n\n"
        self.assertEqual(parse_form_index_text(body), [])

    def test_form_index_keeps_names_that_touch_the_cik(self) -> None:
        header = f"{'Form Type':<12}{'Company Name':<62}{'CIK':<12}{'Date Filed':<12}File Name"
        companies = [("ACME INC", "111"), ("B" * 62, "222"), ("C" * 61 + " SERIES 15", "333")]
        rows = [
            f"{'8-K':<12}{name:<62}{cik:<12}{'20261207':<12}edgar/data/{cik}/a.txt"
            for name, cik in companies
        ]
        filings = parse_form_index_text("\n".join([header, "-" * 141, *rows]))
        self.assertEqual([(row["company_name"], row["cik"]) for row in filings], companies)

    def test_parse_company_index_text_reads_long_names_and_normalizes_dates(self) -> None:
        long_name = "INTERCONTINENTAL TRANSPORTATION AND LOGISTICS HOLDINGS, INC. / DE"
        self.assertGreater(len(long_name), 62)
        header = f"{'Company Name':<62}{'Form Type':<12}{'CIK':<12}{'Date Filed':<12}File Name"
        rows = [
            # A long name pushes the later columns right, as fixed-width printing does.
            f"{long_name:<62}{'8-K':<12}{'5550001':<12}{'20261207':<12}edgar/data/5550001/a.txt",
            f"{'ACME CORP':<62}{'NT 10-K':<12}{'5550002':<12}{'2026-12-07':<12}edgar/data/5550002/b.txt",
            f"{'B' * 62}{'10-K':<12}{'5550003':<12}{'20261207':<12}edgar/data/5550003/c.txt",
            # A long name with a space at the form column edge: "...SERIES 1510-D".
            f"{'C' * 61 + ' SERIES 15':<62}{'10-D':<12}{'5550004':<12}{'20261207':<12}"
            + "edgar/data/5550004/d.txt",
        ]
        body = "\n".join([header, "-" * 141, *rows])

        filings = parse_company_index_text(body)

        self.assertEqual(
            [(f["company_name"], f["form_type"], f["date_filed"]) for f in filings],
            [
                (long_name, "8-K", "20261207"),
                ("B" * 62, "10-K", "20261207"),
                ("C" * 61 + " SERIES 15", "10-D", "20261207"),
            ],
        )
        # NT 10-K parses as its own form type, not as 10-K.
        all_forms = parse_company_index_text(body, target_forms=frozenset({"NT 10-K"}))
        self.assertEqual([(f["form_type"], f["date_filed"]) for f in all_forms], [("NT 10-K", "20261207")])

    def test_form_and_company_parsers_give_equal_rows_for_one_filing(self) -> None:
        form_body = (
            f"{'Form Type':<12}{'Company Name':<62}{'CIK':<12}{'Date Filed':<12}File Name\n"
            + "-" * 141
            + "\n"
            + f"{'8-K':<12}{'ACME HOLDINGS, INC.':<62}{'1234567':<12}{'20261207':<12}"
            + "edgar/data/1234567/0001234567-26-000001.txt\n"
        )

        def _get(_url: str, **_kwargs: object) -> Response:
            return _ok_response(text=form_body)

        from_form = parse_index_file(
            index_url=f"{_QTR1}/form.20261207.idx",
            user_agent="test-agent",
            context=_ParseContext(),
            rate_limited_get=_get,
        )
        from_company = parse_company_index_text(_COMPANY_IDX_SAMPLE)

        self.assertEqual(from_form, from_company[:1])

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
            "company.20260312.idx",
            "form.20260313.idx.gz",
            "master.20260316.idx",
            "sitemap.20260317.xml",
            "index.json",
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

    def test_parse_index_file_raises_failed_on_5xx_after_retries(self) -> None:
        def _server_error(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(500)

        with self.assertRaises(SecRequestFailed) as caught:
            _ = parse_index_file(
                index_url=f"{_QTR1}/form.20260312.idx",
                user_agent="test-agent",
                context=_ParseContext(),
                rate_limited_get=_server_error,
            )
        self.assertIn("HTTP 500", caught.exception.detail)

    def test_check_filing_for_keywords_raises_on_403_and_skips_404(self) -> None:
        for status, expected in ((403, SecRequestRefused), (503, SecRequestFailed)):

            def _get(*_args: object, _status: int = status, **_kwargs: object) -> Response:
                raise _http_error(_status)

            with self.assertRaises(expected):
                _ = check_filing_for_keywords("edgar/data/1/a.txt", "ua", _ParseContext(), _get)

        def _timeout(*_args: object, **_kwargs: object) -> Response:
            raise Timeout("slow")

        with self.assertRaises(SecRequestFailed):
            _ = check_filing_for_keywords("edgar/data/1/a.txt", "ua", _ParseContext(), _timeout)

        def _missing(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(404)

        self.assertFalse(
            check_filing_for_keywords("edgar/data/1/a.txt", "ua", _ParseContext(), _missing)
        )

        def _gone(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(410)

        context = _ParseContext()
        self.assertFalse(check_filing_for_keywords("edgar/data/1/a.txt", "ua", context, _gone))
        self.assertIn("Skipping filing edgar/data/1/a.txt", context.log.warnings[0])

    def test_default_scan_uses_exhibit_types_before_fetching_filing_indexes(self) -> None:
        filings = [
            "<DOCUMENT>\n<TYPE>EX-2.1\n<DESCRIPTION>AGREEMENT AND PLAN OF MERGER",
            b"<DOCUMENT> <TYPE>EX-10.2 <SEQUENCE>3 <DESCRIPTION>AGREEMENT OF PURCHASE AND SALE",
            "<TYPE>EX-21.1\n<TYPE>EX-101.INS\n<TYPE>EX-20\n<TYPE>EX-100.1\n<TYPE>EX-2A",
            "<TYPE>8-K\n<TEXT>See EX-2.1 and EX-10.1",
            "<TYPE>EX-2\n<TYPE>EX-10",
            "<DESCRIPTION>EXHIBIT 10.1",
            "ITEM INFORMATION: Entry into a Material Definitive Agreement",
        ]
        exhibits = {"1": "EX-2.1", "2": "EX-10.2", "5": "EX-2", "6": "EX-10.1", "7": "EX-10"}
        index = "---\n" + "\n".join(
            f"10-Q Example {i} 20260312 edgar/data/{i}/a.txt" for i in range(1, len(filings) + 1)
        )
        requests: list[str] = []

        def get(url: str, **_kwargs: object) -> Response:
            requests.append(url)
            if url.endswith(".idx"):
                return _ok_response(text=index)
            cik = url.split("/data/")[1].split("/")[0]
            if url.endswith(".txt"):
                response = MagicMock(spec=Response)
                response.iter_lines.return_value = filings[int(cik) - 1].splitlines()
                return cast(Response, response)
            exhibit = exhibits[cik]
            return _ok_response(text=(
                '<table class="tableFile"><tr><th>Seq</th></tr>'
                f'<tr><td>1</td><td></td><td><a href="doc.htm">doc</a></td><td>{exhibit}</td></tr></table>'
            ))

        with patch("etl.utils.sec_fetch.Session.get", side_effect=get):
            candidates = fetch_material_exhibit_links(
                start_date="2026-03-11", days=1, user_agent="ua", context=_ParseContext(),
                max_workers=1, rate_limit_max_requests=0,
            )
        self.assertEqual(
            [(c.filing_company_cik, c.exhibit_type) for c in candidates],
            [("1", "2"), ("2", "10"), ("5", "2"), ("6", "10"), ("7", "10")],
        )
        self.assertEqual(len(requests), 1 + len(filings) + len(exhibits))

    def test_get_exhibit_links_raises_on_403_and_skips_404(self) -> None:
        path = "edgar/data/1234567/0001234567-26-000001.txt"

        def _forbidden(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(403)

        with self.assertRaises(SecRequestRefused) as caught:
            _ = get_exhibit_links_from_index_page(path, "ua", _ParseContext(), _forbidden)
        self.assertIn("000123456726000001", caught.exception.url)

        def _missing(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(404)

        self.assertEqual(
            get_exhibit_links_from_index_page(path, "ua", _ParseContext(), _missing), []
        )

        def _bad_link(*_args: object, **_kwargs: object) -> Response:
            raise MissingSchema("no scheme")

        self.assertEqual(
            get_exhibit_links_from_index_page(path, "ua", _ParseContext(), _bad_link), []
        )

    def test_classify_exhibit_candidates_raises_on_403_and_skips_404(self) -> None:
        candidates = [
            ExhibitCandidate(
                exhibit_url="https://www.sec.gov/Archives/edgar/data/1/2/ex2.htm",
                form_type="8-K",
                filing_company_name="ACME HOLDINGS, INC.",
                filing_company_cik="1",
                filing_date="20260312",
                exhibit_type="2",
            )
        ]
        errors: list[tuple[str, Exception]] = [
            ("403", _http_error(403)),
            ("404", _http_error(404)),
            ("410", _http_error(410)),
            ("invalid url", InvalidURL("bad link")),
        ]
        for label, error in errors:
            with (
                patch(
                    "etl.domain.a_staging.fetch_material_exhibit_links",
                    return_value=candidates,
                ),
                patch(
                    "etl.domain.a_staging._fetch_exhibit_content",
                    side_effect=error,
                ),
            ):
                call = lambda: classify_exhibit_candidates(  # noqa: E731
                    exhibit_classifier=cast(object, None),  # pyright: ignore[reportArgumentType]
                    context=_ParseContext(),
                    start_date="2026-03-11",
                    fetch_settings=_FETCH_SETTINGS,
                    days_override=1,
                )
                with self.subTest(label):
                    if label == "403":
                        with self.assertRaises(SecRequestRefused):
                            _ = call()
                    else:
                        self.assertEqual(call(), [])

    def test_fetch_material_exhibit_links_fails_day_on_first_worker_error(self) -> None:
        filings: list[IndexFiling] = [
            {
                "form_type": "8-K",
                "company_name": f"COMPANY {i}",
                "cik": str(i),
                "date_filed": "20260312",
                "file_name": f"edgar/data/{i}/0000000000-26-00000{i}.txt",
            }
            for i in range(10)
        ]
        started: list[str] = []
        started_lock = threading.Lock()
        never = threading.Event()

        def _keyword_check(file_path: str, *_args: object) -> bool:
            with started_lock:
                started.append(file_path)
            if file_path == filings[0]["file_name"]:
                raise SecRequestRefused(f"https://www.sec.gov/Archives/{file_path}", 403)
            # Hold the worker so queued filings stay queued until they are cancelled.
            _ = never.wait(0.3)
            return False

        with (
            patch("etl.utils.sec_fetch.parse_index_file", return_value=filings),
            patch(
                "etl.utils.sec_fetch.check_filing_for_keywords",
                side_effect=_keyword_check,
            ),
            patch("etl.utils.sec_fetch.get_exhibit_links_from_index_page") as links,
        ):
            with self.assertRaises(SecRequestRefused):
                _ = fetch_material_exhibit_links(
                    start_date="2026-03-11",
                    days=1,
                    user_agent="ua",
                    context=_ParseContext(),
                    max_workers=2,
                )
        links.assert_not_called()
        # Two workers: the failing one, the one running beside it, and at most
        # one more taken before the cancel. The other queued filings never run.
        self.assertLessEqual(len(started), 3)
        self.assertTrue(
            set(started) <= {filing["file_name"] for filing in filings[:3]}, started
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
                fetch_settings=_FETCH_SETTINGS,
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
        last_run: datetime.datetime | None = None,
        config_overrides: dict[str, object] | None = None,
        pending: list[PendingSignature] | None = None,
    ) -> tuple[object, _FakeConn, FakeLog, MagicMock]:
        """Run staging from a cursor at 2026-03-10 (a Tuesday) with fakes.

        Returns the result or the raised exception, the fake connection, the
        log and the fetch mock.
        """
        conn = _FakeConn(
            last_run=last_run if last_run is not None else datetime.datetime(2026, 3, 10, 17, 30)
        )
        log = FakeLog(allow=_LOG_LEVELS)
        context = SimpleNamespace(log=log)
        db = FakeDB(conn)
        pipeline_config = PipelineConfig(
            staging_target_date=target_date,
            **(config_overrides or {}),  # pyright: ignore[reportArgumentType]
        )

        def _listing_factory(
            user_agent: str, staging_context: object, *, limiter: SecRateLimiter
        ) -> DailyIndexListing:
            self.assertEqual(user_agent, "Pandects sec-test@example.com")
            self.assertIs(limiter, fetch_new_filings.call_args.kwargs["limiter"])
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
                return_value=datetime.date(2027, 12, 31),
            ),
            patch(
                "etl.defs.a_staging_asset.fetch_new_filings_sec_index",
                side_effect=fetch_side_effect,
            ) as fetch_new_filings,
            patch(
                "etl.defs.a_staging_asset.DailyIndexListing",
                side_effect=_listing_factory,
            ),
            patch("etl.defs.a_staging_asset.assert_tables_exist", return_value=None),
            patch("etl.defs.a_staging_asset.load_pending", return_value=pending or []),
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

    def test_one_rate_window_spans_index_days_exhibits_and_pending_signatures(self) -> None:
        # A missing day uses both index files and the quarter listing.
        # The next day has one exhibit that needs a retry.
        index = "---\n8-K COMPANY 1 20260312 edgar/data/1/0000000001-26-000001.txt"
        links = (
            '<table class="tableFile"><tr><th>Seq</th></tr>'
            '<tr><td>1</td><td></td><td><a href="ex2.htm">doc</a></td><td>EX-2</td></tr></table>'
        )
        responses = iter([
            _http_error(404), _http_error(404),
            _ok_response(payload=_listing_payload("form.20260312.idx")),
            _ok_response(text=index), _ok_response(text=links),
            _http_error(503), _http_error(404), _http_error(404),
        ])
        now = 0.0
        attempts: list[float] = []

        def advance(seconds: float) -> None:
            nonlocal now
            now += seconds

        def request(*_args: object, **_kwargs: object) -> Response:
            attempts.append(now)
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response

        limiter = SecRateLimiter(2, 1.0, clock=lambda: now, sleep=advance)
        conn = _FakeConn(datetime.datetime(2026, 3, 10))
        pending = PendingSignature("p", "https://example.invalid/p.htm", "missing", 0)
        with (
            patch("requests.sessions.Session.request", side_effect=request),
            patch("etl.utils.sec_fetch.time.sleep") as backoff,
            patch("etl.domain.a_staging.SecRateLimiter", return_value=limiter) as create,
            patch("etl.defs.a_staging_asset._today_eastern", return_value=datetime.date(2026, 3, 16)),
            patch("etl.defs.a_staging_asset.assert_tables_exist"),
            patch("etl.defs.a_staging_asset.ExhibitClassifier.load"),
            patch("etl.defs.a_staging_asset.load_pending", return_value=[pending]),
            patch("etl.defs.a_staging_asset._select_existing_agreement_uuids", return_value={"p"}),
            patch("etl.defs.a_staging_asset.record_pending") as record,
            patch("etl.defs.a_staging_asset._reconcile_corpus_duplicates", return_value=(0, set())),
        ):
            result = _run_staging(
                cast(AssetExecutionContext, cast(object, _ParseContext())),
                cast(DBResource, cast(object, FakeDB(conn))),
                PipelineConfig(
                    staging_target_date="2026-03-12",
                    staging_rate_limit_max_requests=2,
                    staging_rate_limit_window_seconds=1.0,
                    staging_max_workers=1,
                    staging_use_keyword_filter=False,
                ),
            )
        self.assertEqual(result, (0, []))
        create.assert_called_once_with(2, 1.0)
        backoff.assert_called_once_with(2.0)
        record.assert_called_once()
        self.assertEqual(attempts, [0, 0, 1, 1, 2, 2, 3, 3])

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

    def test_pending_signature_stops_after_recording_an_sec_failure(self) -> None:
        pending = [PendingSignature(str(i), f"https://example.com/{i}.htm", "missing", 0) for i in range(2)]
        for error, expected in (
            (_http_error(403), SecRequestRefused),
            (_http_error(429), SecRequestRefused),
            (_http_error(503), SecRequestFailed),
            (Timeout("slow"), SecRequestFailed),
            (SecRequestRefused(pending[0].url, 403), SecRequestRefused),
        ):
            with (
                self.subTest(error=error),
                patch("etl.defs.a_staging_asset._select_existing_agreement_uuids", return_value={"0", "1"}),
                patch("etl.defs.a_staging_asset.fetch_document_signature", side_effect=error) as fetch,
                patch("etl.defs.a_staging_asset.record_pending") as record,
                patch("etl.defs.a_staging_asset.clear_pending") as clear,
            ):
                outcome, conn, _, discover = self._run_asset(
                    target_date="2026-03-11", fetch_side_effect=[[]], pending=pending
                )
                self.assertIsInstance(outcome, expected)
                fetch.assert_called_once_with(
                    pending[0].url, user_agent="Pandects sec-test@example.com", limiter=discover.call_args.kwargs["limiter"]
                )
                record.assert_called_once_with(
                    conn, "pdx", agreement_uuid="0", url=pending[0].url, reason="missing", error=str(outcome)
                )
                clear.assert_not_called()
                self.assertTrue(conn.failed)
                self.assertIsNone(conn.success_update)
                self.assertEqual(self._pulled_to(conn), [datetime.datetime(2026, 3, 11)])

    def test_missing_or_unreadable_pending_document_does_not_stop_the_queue(self) -> None:
        errors = [_http_error(404), _http_error(410), InvalidURL("bad link"), ValueError("bad document")]
        pending = [PendingSignature(str(i), f"https://example.com/{i}.htm", "missing", 0) for i in range(len(errors))]
        with (
            patch(
                "etl.defs.a_staging_asset._select_existing_agreement_uuids",
                return_value={e.agreement_uuid for e in pending},
            ),
            patch("etl.defs.a_staging_asset.fetch_document_signature", side_effect=errors) as fetch,
            patch("etl.defs.a_staging_asset.record_pending") as record,
        ):
            outcome, conn, _, _ = self._run_asset(target_date="2026-03-10", fetch_side_effect=[], pending=pending)
        self.assertEqual(outcome, 0)
        self.assertIsNotNone(conn.success_update)
        self.assertEqual(fetch.call_count, len(pending))
        self.assertEqual(record.call_count, len(pending))

    def test_staging_asset_skips_weekend_days_without_fetching(self) -> None:
        # 2026-03-14 and 2026-03-15 are Saturday and Sunday.
        outcome, conn, _, fetch_new_filings = self._run_asset(
            target_date="2026-03-16", fetch_side_effect=[[], [], [], []]
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(fetch_new_filings.call_count, 4)
        for call in fetch_new_filings.call_args_list:
            self.assertIs(call.kwargs["defer_dedupe"], True)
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
            return _ok_response(payload=_listing_payload("company.20260312.idx"))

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
            return _ok_response(payload=_listing_payload("form.20260312.idx", "form.20260316.idx"))

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[unavailable_wed, [], unavailable_fri],
            listing_get=_listing_get,
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(requested, [_LISTING_Q1])
        self.assertEqual(len(conn.progress_updates), 3)

    def _missing_403(self, day: str) -> SecDailyIndexUnavailable:
        quarter = "QTR2" if day[4:6] in ("04", "05", "06") else "QTR1"
        base = f"https://www.sec.gov/Archives/edgar/daily-index/2026/{quarter}"
        return SecDailyIndexUnavailable(
            f"{base}/form.{day}.idx", f"{base}/company.{day}.idx", (403, 403)
        )

    def test_staging_asset_403_on_both_files_with_later_listed_file_is_holiday(self) -> None:
        def _listing_get(_url: str, **_kwargs: object) -> Response:
            return _ok_response(payload=_listing_payload("form.20260311.idx", "form.20260313.idx"))

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[[], self._missing_403("20260312"), []],
            listing_get=_listing_get,
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(len(conn.progress_updates), 3)
        self.assertFalse(conn.failed)

    def test_staging_asset_403_on_both_files_with_listed_date_fails_as_refusal(self) -> None:
        def _listing_get(_url: str, **_kwargs: object) -> Response:
            return _ok_response(payload=_listing_payload("form.20260312.idx", "form.20260313.idx"))

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[[], self._missing_403("20260312"), []],
            listing_get=_listing_get,
        )

        self.assertIsInstance(outcome, RuntimeError)
        message = str(outcome)
        self.assertIn("SEC refused the request", message)
        self.assertIn("HTTP 403/403", message)
        self.assertIn("shows index files for that date", message)
        self.assertIn("cursor stays at 2026-03-11", message)
        self.assertEqual(self._pulled_to(conn), [datetime.datetime(2026, 3, 11)])
        self.assertTrue(conn.failed)

    def test_staging_asset_403_on_both_files_with_unreadable_listing_fails(self) -> None:
        def _listing_get(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(403)

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[[], self._missing_403("20260312"), []],
            listing_get=_listing_get,
        )

        self.assertIsInstance(outcome, RuntimeError)
        message = str(outcome)
        self.assertIn("SEC refused the request", message)
        self.assertIn(f"{_LISTING_Q1} could not be read (HTTP 403)", message)
        self.assertEqual(self._pulled_to(conn), [datetime.datetime(2026, 3, 11)])
        self.assertTrue(conn.failed)

    def test_staging_asset_stops_when_listing_has_no_later_file(self) -> None:
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260312.idx", f"{_QTR1}/company.20260312.idx"
        )

        def _listing_get(_url: str, **_kwargs: object) -> Response:
            return _ok_response(payload=_listing_payload("form.20260311.idx"))

        outcome, conn, log, fetch_new_filings = self._run_asset(
            target_date="2026-03-13",
            fetch_side_effect=[[], unavailable, []],
            listing_get=_listing_get,
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(fetch_new_filings.call_count, 2)
        self.assertEqual(self._pulled_to(conn), [datetime.datetime(2026, 3, 11)])
        self.assertFalse(conn.failed)
        success_update = cast(dict[str, object], conn.success_update)
        self.assertEqual(success_update["pulled_to"], datetime.datetime(2026, 3, 11))
        self.assertTrue(any("index may be late" in message for message in log.messages))

    def test_staging_asset_quarter_end_holiday_uses_next_quarter_listing(self) -> None:
        # 2026-03-31 is a Tuesday and the last day of Q1.
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260331.idx", f"{_QTR1}/company.20260331.idx"
        )
        requested: list[str] = []

        def _listing_get(url: str, **_kwargs: object) -> Response:
            requested.append(url)
            if "QTR1" in url:
                return _ok_response(payload=_listing_payload("form.20260330.idx"))
            return _ok_response(payload=_listing_payload("form.20260401.idx"))

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-04-01",
            fetch_side_effect=[unavailable, []],
            cutoff=datetime.date(2026, 4, 2),
            listing_get=_listing_get,
            last_run=datetime.datetime(2026, 3, 30),
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(
            requested,
            [_LISTING_Q1, "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR2/index.json"],
        )
        self.assertEqual(
            self._pulled_to(conn),
            [datetime.datetime(2026, 3, 31), datetime.datetime(2026, 4, 1)],
        )

    def test_staging_asset_quarter_end_stops_before_next_quarter_starts(self) -> None:
        # 2026-03-30 is a Monday near quarter end. The cutoff is 2026-03-31, so
        # Q2 has not started and its listing is not read. With no later file in
        # Q1, staging stops and the cursor stays.
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260330.idx", f"{_QTR1}/company.20260330.idx"
        )
        requested: list[str] = []

        def _listing_get(url: str, **_kwargs: object) -> Response:
            requested.append(url)
            return _ok_response(payload=_listing_payload("form.20260327.idx"))

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-30",
            fetch_side_effect=[unavailable],
            cutoff=datetime.date(2026, 3, 31),
            listing_get=_listing_get,
            last_run=datetime.datetime(2026, 3, 29),
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(requested, [_LISTING_Q1])
        self.assertEqual(conn.progress_updates, [])
        self.assertFalse(conn.failed)

    def test_daily_index_listing_treats_404_as_empty(self) -> None:
        def _missing(*_args: object, **_kwargs: object) -> Response:
            raise _http_error(404)

        listing = DailyIndexListing("test-agent", _ParseContext(), rate_limited_get=_missing)
        self.assertEqual(listing.dates_with_files(datetime.date(2027, 1, 1)), frozenset())

    def test_staging_asset_quarter_start_holiday_with_404_listing_stops_cleanly(self) -> None:
        # 2027-01-01 is a Friday holiday; SEC has no 2027/QTR1 directory yet.
        base = "https://www.sec.gov/Archives/edgar/daily-index/2027/QTR1"
        unavailable = SecDailyIndexUnavailable(
            f"{base}/form.20270101.idx", f"{base}/company.20270101.idx", (404, 404)
        )
        requested: list[str] = []

        def _listing_get(url: str, **_kwargs: object) -> Response:
            requested.append(url)
            raise _http_error(404)

        outcome, conn, log, _ = self._run_asset(
            target_date="2027-01-01",
            fetch_side_effect=[unavailable],
            cutoff=datetime.date(2027, 1, 4),
            listing_get=_listing_get,
            last_run=datetime.datetime(2026, 12, 31),
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(requested, [f"{base}/index.json"])
        self.assertEqual(conn.progress_updates, [])
        self.assertFalse(conn.failed)
        success_update = cast(dict[str, object], conn.success_update)
        self.assertEqual(success_update["pulled_to"], datetime.datetime(2026, 12, 31))
        self.assertTrue(any("index may be late" in message for message in log.messages))

    def test_staging_asset_quarter_end_with_404_next_quarter_listing_stops_cleanly(self) -> None:
        unavailable = SecDailyIndexUnavailable(
            f"{_QTR1}/form.20260331.idx", f"{_QTR1}/company.20260331.idx"
        )

        def _listing_get(url: str, **_kwargs: object) -> Response:
            if "QTR1" in url:
                return _ok_response(payload=_listing_payload("form.20260330.idx"))
            raise _http_error(404)

        outcome, conn, _, _ = self._run_asset(
            target_date="2026-03-31",
            fetch_side_effect=[unavailable],
            cutoff=datetime.date(2026, 4, 2),
            listing_get=_listing_get,
            last_run=datetime.datetime(2026, 3, 30),
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(conn.progress_updates, [])
        self.assertFalse(conn.failed)

    def test_latest_sec_index_date_uses_eastern_today(self) -> None:
        with patch(
            "etl.defs.a_staging_asset._today_eastern", return_value=datetime.date(2026, 3, 10)
        ):
            self.assertEqual(_latest_sec_index_date_available(), datetime.date(2026, 3, 9))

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

    def test_staging_asset_passes_the_staging_settings_to_the_fetch(self) -> None:
        outcome, _, _, fetch_new_filings = self._run_asset(
            target_date="2026-03-11",
            fetch_side_effect=[[]],
            config_overrides={
                "staging_rate_limit_max_requests": 3,
                "staging_rate_limit_window_seconds": 2.5,
                "staging_max_workers": 2,
                "staging_use_keyword_filter": False,
            },
        )

        self.assertEqual(outcome, 0)
        self.assertEqual(
            fetch_new_filings.call_args.kwargs["fetch_settings"],
            StagingFetchSettings(
                rate_limit_max_requests=3,
                rate_limit_window_seconds=2.5,
                max_workers=2,
                use_keyword_filter=False,
            ),
        )

    def test_staging_asset_upsert_error_keeps_its_type(self) -> None:
        staged = StagedFiling(
            metadata=FilingMetadata(agreement_uuid="a1", url="https://www.sec.gov/a.htm"),
            signature=None,
            cover_identity=None,
        )
        error = OperationalError("SELECT agreement_uuid", {}, Exception("lock wait timeout"))
        with patch(
            "etl.defs.a_staging_asset._select_existing_agreement_uuids", side_effect=error
        ):
            outcome, conn, log, _ = self._run_asset(
                target_date="2026-03-11", fetch_side_effect=[[staged]]
            )

        self.assertIs(outcome, error)
        self.assertIn("Error upserting agreements for 2026-03-11", log.messages)
        self.assertTrue(conn.failed)


if __name__ == "__main__":
    _ = unittest.main()
