# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
# pyright: reportMissingTypeStubs=false
"""SEC requests: the daily index, exhibit links in filings, exhibit and agreement content.

Every SEC GET goes through sec_get, which retries a timeout, a connection
error, HTTP 429 and HTTP 500, 502, 503 and 504, and waits for a SecRateLimiter
slot before each attempt when it is given one. sec.gov refuses clients that
send too many requests, so run one fetch job at a time.
"""

import datetime
import logging
import re
import time
from dataclasses import dataclass
from collections import deque
from collections.abc import Callable, Iterable
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, Protocol, TypedDict, TypeVar, cast
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from bs4.element import Tag
from requests.api import get as requests_get
from requests.models import Response
from requests.sessions import Session

from etl.utils.sec_utils import sec_user_agent

_MODULE_LOG = logging.getLogger(__name__)


class _Logger(Protocol):
    def info(self, msg: str) -> None: ...

    def warning(self, msg: str) -> None: ...


class _Context(Protocol):
    @property
    def log(self) -> _Logger: ...


@dataclass
class ExhibitCandidate:
    """An exhibit URL with its associated filing metadata from the idx file."""

    exhibit_url: str
    form_type: str
    filing_company_name: str
    filing_company_cik: str
    filing_date: str  # YYYYMMDD format from idx
    exhibit_type: str  # "2" or "10"


class SecDailyIndexUnavailable(Exception):
    """Raised when a day's form index and company index both answer 404 or 403.

    SEC answers 403 for some missing index files as well as for refused
    clients, so the caller decides with the quarter listing.
    """

    def __init__(
        self,
        index_url: str,
        fallback_url: str | None = None,
        status_codes: tuple[int, ...] = (404,),
    ) -> None:
        self.index_url = index_url
        self.fallback_url = fallback_url
        self.status_codes = status_codes
        tried = index_url if fallback_url is None else f"{index_url} and {fallback_url}"
        statuses = "/".join(str(code) for code in status_codes)
        super().__init__(f"SEC daily index unavailable (HTTP {statuses}): {tried}")

    @property
    def refused(self) -> bool:
        return 403 in self.status_codes


class SecFetchError(Exception):
    """A SEC request or index problem that must fail the whole staging day."""

    def __init__(self, url: str, detail: str) -> None:
        self.url = url
        self.detail = detail
        super().__init__(f"{detail}: {url}")


class SecRequestRefused(SecFetchError):
    """Raised when SEC refuses a request (HTTP 403 or 429)."""

    def __init__(self, url: str, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(url, f"SEC refused the request (HTTP {status_code})")


class SecRequestFailed(SecFetchError):
    """Raised when a SEC request still fails after retries (5xx, timeout, connection)."""


class SecIndexUnparseable(SecFetchError):
    """Raised when a daily index body has data lines but none of them parse."""


class SecIndexListingUnavailable(Exception):
    """Raised when the quarter directory listing of daily indexes cannot be read."""

    def __init__(self, url: str, reason: str) -> None:
        self.url = url
        self.reason = reason
        super().__init__(f"SEC daily index listing unavailable ({reason}): {url}")


# HTTP statuses that mean SEC refused the client, not that the file is absent.
_REFUSAL_STATUSES = frozenset({403, 429})

_TARGET_FORMS = frozenset(
    {
        "S-1",
        "S-3",
        "SF-1",
        "SF-3",
        "S-4",
        "S-11",
        "F-1",
        "F-3",
        "F-4",
        "10",
        "8-K",
        "10-D",
        "10-Q",
        "10-K",
    }
)

# Missing daily index files answer 404, and sometimes 403.
_MISSING_INDEX_STATUSES = frozenset({403, 404})

# A missing or removed document skips only that document.
_GONE_DOCUMENT_STATUSES = frozenset({404, 410})
_BAD_LINK_ERRORS = (
    requests.exceptions.InvalidURL,
    requests.exceptions.MissingSchema,
    requests.exceptions.InvalidSchema,
    requests.exceptions.URLRequired,
)


def sec_fetch_error_for(url: str, exc: Exception) -> SecFetchError | None:
    """Map a request error to the error that fails the staging day.

    Returns None for a problem of one document, which the caller skips: a 404
    or 410, a malformed link, and errors that are not request errors (a parse
    problem of one document).
    """
    if isinstance(exc, SecFetchError):
        return exc
    if isinstance(exc, _BAD_LINK_ERRORS):
        return None
    if isinstance(exc, requests.exceptions.HTTPError):
        status_code = exc.response.status_code if exc.response is not None else None
        if status_code in _GONE_DOCUMENT_STATUSES:
            return None
        if status_code is not None and status_code in _REFUSAL_STATUSES:
            return SecRequestRefused(url, status_code)
        return SecRequestFailed(url, f"SEC request failed after retries (HTTP {status_code})")
    if isinstance(exc, requests.exceptions.RequestException):
        return SecRequestFailed(url, f"SEC request failed after retries ({type(exc).__name__})")
    return None


def raise_if_sec_refused(url: str, exc: Exception, *, limiter: "SecRateLimiter | None" = None) -> None:
    """Stop a best-effort scan on a refusal, even when it skips other failed requests."""
    error = sec_fetch_error_for(url, exc)
    if isinstance(error, SecRequestRefused):
        if limiter is not None:
            limiter.stop(error)
        if error is exc:
            raise error
        raise error from exc


class IndexFiling(TypedDict):
    form_type: str
    company_name: str
    cik: str
    date_filed: str
    file_name: str


# One retry policy for every SEC request: 3 attempts, waits of 2 s and 4 s.
_FETCH_MAX_RETRIES = 3
_FETCH_RETRY_BACKOFF_BASE = 2.0
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def sec_get(
    get: Callable[..., Response],
    url: str,
    *,
    log: _Logger,
    limiter: "SecRateLimiter | None" = None,
    max_attempts: int = _FETCH_MAX_RETRIES,
    backoff_seconds: float = _FETCH_RETRY_BACKOFF_BASE,
    sleep: Callable[[float], None] = _sleep,
    **kwargs: Any,
) -> Response:
    """GET a SEC URL and return a response with a 2xx status.

    Retries a timeout, a connection error and the statuses in _RETRY_STATUSES.
    The wait after failed attempt n is backoff_seconds * 2 ** (n - 1). With a
    limiter, every attempt first takes a rate slot. Raises the last error when
    the attempts run out, and any other error at once.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    for attempt in range(1, max_attempts + 1):
        if limiter is not None:
            limiter.acquire()
        try:
            response = get(url, **kwargs)
            response.raise_for_status()
            return response
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code not in _RETRY_STATUSES or attempt == max_attempts:
                raise
            reason = str(status_code)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            if attempt == max_attempts:
                raise
            reason = type(exc).__name__
        wait_seconds = backoff_seconds * 2 ** (attempt - 1)
        log.info(f"Retry {attempt}/{max_attempts} for {url}: {reason}, waiting {wait_seconds}s")
        sleep(wait_seconds)
    raise AssertionError("unreachable: the last attempt returns or raises")


def _fetch_exhibit_content(  # pyright: ignore[reportUnusedFunction]
    exhibit_url: str,
    user_agent: str,
    timeout: float = 25.0,
    *,
    log: _Logger = _MODULE_LOG,
    get: Callable[..., Response] = requests_get,
    limiter: "SecRateLimiter | None" = None,
) -> tuple[str, bool, bool] | None:
    """Fetch exhibit content from URL with retry on transient errors.

    Returns None for unsupported file types (only .txt, .htm, .html are supported).
    """
    # Check suffix before fetching to skip unsupported file types
    path = urlparse(exhibit_url).path
    suffix = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    if suffix not in {"txt", "htm", "html"}:
        return None

    response = sec_get(
        get,
        exhibit_url,
        log=log,
        limiter=limiter if limiter is not None else _AGREEMENT_FETCH_LIMITER,
        headers={"User-Agent": user_agent},
        timeout=timeout,
    )
    content = response.text
    if suffix in {"htm", "html"}:
        return content, False, True
    return content, True, False


# One limiter for every agreement fetch in the process, across threads.
_AGREEMENT_FETCH_LIMITER_MAX_REQUESTS = 10
_AGREEMENT_FETCH_LIMITER_WINDOW_SECONDS = 1.025


def pull_agreement_content(
    url: str,
    timeout: float = 30.0,
    *,
    max_attempts: int = _FETCH_MAX_RETRIES,
    backoff_seconds: float = _FETCH_RETRY_BACKOFF_BASE,
    get: Callable[..., Response] = requests_get,
    sleep: Callable[[float], None] = _sleep,
) -> str:
    """Fetch an agreement document as text, at most 10 requests per 1.025 s.

    Raises requests.HTTPError on a bad status and another
    requests.exceptions.RequestException on a connection problem or timeout.
    """
    headers = {
        "User-Agent": sec_user_agent(),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate",
        "Host": "www.sec.gov",
        "Connection": "keep-alive",
    }
    response = sec_get(
        get,
        url,
        log=_MODULE_LOG,
        limiter=_AGREEMENT_FETCH_LIMITER,
        max_attempts=max_attempts,
        backoff_seconds=backoff_seconds,
        sleep=sleep,
        headers=headers,
        timeout=timeout,
    )
    return response.text


def get_sec_index_urls(start_date_str: str, days_to_fetch: int) -> list[str]:
    """Generate daily index URLs for the next N days."""
    base_url = "https://www.sec.gov/Archives/edgar/daily-index"
    links: list[str] = []

    try:
        current_date = datetime.datetime.strptime(start_date_str, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"Invalid date format: {start_date_str}")

    for i in range(1, days_to_fetch + 1):
        next_date = current_date + datetime.timedelta(days=i)
        year = next_date.year
        month = next_date.month
        quarter = (month - 1) // 3 + 1
        file_date_str = next_date.strftime("%Y%m%d")
        url = f"{base_url}/{year}/QTR{quarter}/form.{file_date_str}.idx"
        links.append(url)

    return links


def parse_index_file(
    index_url: str,
    user_agent: str,
    context: _Context,
    rate_limited_get: Callable[..., Response],
) -> list[IndexFiling]:
    """Download and parse a daily index file for specific form types.

    When form.YYYYMMDD.idx answers 404 or 403, read company.YYYYMMDD.idx for
    the same day instead. Raises SecDailyIndexUnavailable when both answer 404
    or 403, and a SecFetchError for any other failure.
    """
    response, form_status = _get_daily_index(index_url, user_agent, context, rate_limited_get)
    if response is None:
        company_url = company_index_url_for(index_url)
        company_response, company_status = _get_daily_index(
            company_url, user_agent, context, rate_limited_get
        )
        if company_response is None:
            raise SecDailyIndexUnavailable(
                index_url,
                company_url,
                (cast(int, form_status), cast(int, company_status)),
            )
        try:
            filings, bad_dates = _parse_company_index(company_response.text, _TARGET_FORMS)
        except ValueError as exc:
            raise SecIndexUnparseable(company_url, f"company index cannot be parsed ({exc})") from exc
        _warn_bad_dates(context, company_url, bad_dates)
        context.log.info(
            f"company.idx fallback: {len(filings)} target filings from {company_url}"
        )
        return filings

    try:
        filings, bad_dates = _parse_form_index(response.text, _TARGET_FORMS)
    except ValueError as exc:
        raise SecIndexUnparseable(index_url, f"form index cannot be parsed ({exc})") from exc
    _warn_bad_dates(context, index_url, bad_dates)
    return filings


def _warn_bad_dates(context: _Context, url: str, bad_dates: list[str]) -> None:
    if bad_dates:
        context.log.warning(
            f"Skipped {len(bad_dates)} index line(s) with an unknown date format in {url}; "
            + f"first: {bad_dates[0]!r}"
        )


def _lines_after_separator(text: str) -> tuple[list[str], list[str]]:
    """Split an index body at its '---' separator line. Raise when there is none."""
    lines = text.splitlines()
    separator_index = next(
        (index for index, line in enumerate(lines) if line.startswith("---")), None
    )
    if separator_index is None:
        raise ValueError("no header separator line")
    return lines[:separator_index], lines[separator_index + 1 :]


def _check_parsed(data_lines: int, parsed_lines: int) -> None:
    if data_lines and not parsed_lines:
        raise ValueError(f"{data_lines} data lines and none parse")


def _parse_form_index(
    text: str, target_forms: frozenset[str]
) -> tuple[list[IndexFiling], list[str]]:
    """Parse a form.YYYYMMDD.idx body. Return the target rows and bad-date lines."""
    head, data = _lines_after_separator(text)
    header = next((h for h in reversed(head) if "CIK" in h and "Date Filed" in h), None)
    cik_column = header.index("CIK") if header else 0
    cik_width = header.index("Date Filed") - cik_column if header else 0
    filings: list[IndexFiling] = []
    bad_dates: list[str] = []
    data_lines = 0
    parsed_lines = 0
    for line in data:
        if not line.strip():
            continue
        data_lines += 1
        parts = line.split()
        # A full company column can run into the CIK, even ending in digits.
        # The CIK keeps its width immediately before the date as the name grows.
        if cik_width > 0 and len(parts) >= 4:
            date_start = line.rindex(parts[-2], 0, line.rindex(parts[-1]))
            cik_start = date_start - cik_width
            cik = line[cik_start:date_start].strip()
            if cik_start >= cik_column and cik.isdigit() and cik != parts[-3]:
                parts = [*line[:cik_start].split(), cik, *parts[-2:]]
        if len(parts) < 5 or not parts[-3].isdigit():
            continue
        try:
            date_filed = _normalize_idx_date(parts[-2])
        except ValueError:
            bad_dates.append(line)
            continue
        parsed_lines += 1
        form_type = parts[0]
        if form_type in target_forms:
            filings.append(
                {
                    "form_type": form_type,
                    "company_name": " ".join(parts[1:-3]),
                    "cik": parts[-3],
                    "date_filed": date_filed,
                    "file_name": parts[-1],
                }
            )
    _check_parsed(data_lines, parsed_lines)
    return filings, bad_dates


def parse_form_index_text(
    text: str, target_forms: frozenset[str] = _TARGET_FORMS
) -> list[IndexFiling]:
    """Parse a form.YYYYMMDD.idx body into filing rows.

    Lines with an unknown date format are skipped. Raises ValueError when the
    separator line is missing, or when the body has data lines and none parse.
    """
    return _parse_form_index(text, target_forms)[0]


def company_index_url_for(form_index_url: str) -> str:
    """Return the company.YYYYMMDD.idx URL for the same day as a form index URL."""
    return form_index_url.replace("/form.", "/company.")


def _get_daily_index(
    url: str,
    user_agent: str,
    context: _Context,
    rate_limited_get: Callable[..., Response],
) -> tuple[Response | None, int | None]:
    """Fetch one daily index file.

    Returns (None, status) on 404 or 403, which can mean a missing file.
    Raises a SecFetchError for a 429 or any other failure after retries.
    """
    try:
        response = rate_limited_get(url, headers={"User-Agent": user_agent}, timeout=10.0)
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        status_code = (
            exc.response.status_code
            if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None
            else None
        )
        if status_code is not None and status_code in _MISSING_INDEX_STATUSES:
            context.log.info(f"SEC daily index not available (HTTP {status_code}): {url}")
            return None, status_code
        error = sec_fetch_error_for(url, exc)
        if error is None:
            raise
        raise error from exc
    return response, None


_COMPANY_IDX_HEADER_COLUMNS = ("Company Name", "Form Type", "CIK", "Date Filed", "File Name")
_COMPANY_IDX_TAIL = re.compile(r"\s(?P<cik>\d+)\s+(?P<date>\S+)\s+(?P<file>\S+)\s*$")
_IDX_DATE_FORMATS = (
    re.compile(r"^(\d{4})(\d{2})(\d{2})$"),
    re.compile(r"^(\d{4})-(\d{2})-(\d{2})$"),
)


def _normalize_idx_date(value: str) -> str:
    """Return an index date as YYYYMMDD, the form.idx form. Raise on another format."""
    for pattern in _IDX_DATE_FORMATS:
        match = pattern.match(value)
        if match:
            return "".join(match.groups())
    raise ValueError(f"unexpected date format {value!r}")


def parse_company_index_text(
    text: str, target_forms: frozenset[str] = _TARGET_FORMS
) -> list[IndexFiling]:
    """Parse a company.YYYYMMDD.idx body into the rows parse_index_file returns.

    The column positions come from the header line. CIK, date filed and file
    name have no spaces, so they are read from the right. The company name and
    the form type split at the header's "Form Type" column. A company name
    longer than its column pushes the later columns right, so when the CIK
    starts past the header's "CIK" column, the split moves right by the same
    amount. A form type with spaces (SC 13D, NT 10-K) stays whole.

    Lines with an unknown date format are skipped. Raises ValueError when the
    separator or header is missing, or when the body has data lines and none
    of them parse.
    """
    return _parse_company_index(text, target_forms)[0]


def _parse_company_index(
    text: str, target_forms: frozenset[str]
) -> tuple[list[IndexFiling], list[str]]:
    """Parse a company.YYYYMMDD.idx body. Return the target rows and bad-date lines."""
    head, data = _lines_after_separator(text)
    header = next(
        (
            line
            for line in reversed(head)
            if all(column in line for column in _COMPANY_IDX_HEADER_COLUMNS)
        ),
        None,
    )
    if header is None:
        raise ValueError("no header line with the expected column names")
    form_start = header.index("Form Type")
    cik_start = header.index("CIK")

    filings: list[IndexFiling] = []
    bad_dates: list[str] = []
    data_lines = 0
    parsed_lines = 0
    for line in data:
        if not line.strip():
            continue
        data_lines += 1
        match = _COMPANY_IDX_TAIL.search(line)
        if match is None or len(line) <= form_start:
            continue
        cik_pos = match.start("cik")
        split_at = form_start
        shift = cik_pos - cik_start
        # A name that fits its column leaves at least two spaces before the
        # form column. Otherwise a long name ran into it, and the split moves
        # right with the CIK.
        if shift > 0 and line[form_start - 2 : form_start] != "  ":
            split_at = form_start + shift
        if cik_pos <= split_at:
            continue
        form_type = line[split_at:cik_pos].strip()
        company_name = " ".join(line[:split_at].split())
        if not form_type or not company_name:
            continue
        try:
            date_filed = _normalize_idx_date(match.group("date"))
        except ValueError:
            bad_dates.append(line)
            continue
        parsed_lines += 1
        if form_type not in target_forms:
            continue
        filings.append(
            {
                "form_type": form_type,
                "company_name": company_name,
                "cik": match.group("cik"),
                "date_filed": date_filed,
                "file_name": match.group("file"),
            }
        )
    _check_parsed(data_lines, parsed_lines)
    return filings, bad_dates


def next_quarter_start(day: datetime.date) -> datetime.date:
    """Return the first day of the quarter after the day's quarter."""
    quarter = (day.month - 1) // 3 + 1
    if quarter == 4:
        return datetime.date(day.year + 1, 1, 1)
    return datetime.date(day.year, quarter * 3 + 1, 1)


def daily_index_listing_url(day: datetime.date) -> str:
    """Return the quarter directory listing URL that holds the day's index files."""
    quarter = (day.month - 1) // 3 + 1
    return f"https://www.sec.gov/Archives/edgar/daily-index/{day.year}/QTR{quarter}/index.json"


# Only form and company index files show that SEC published an index for a day.
_LISTING_INDEX_NAME = re.compile(r"^(?:form|company)\.(\d{8})\.idx(?:\.gz|\.Z)?$")


def parse_daily_index_listing(payload: object) -> frozenset[str]:
    """Return every YYYYMMDD date that has a form or company index file in a listing."""
    if not isinstance(payload, dict):
        raise ValueError("listing JSON is not an object")
    directory = cast(dict[str, object], payload).get("directory")
    if not isinstance(directory, dict):
        raise ValueError("listing JSON has no directory object")
    items = cast(dict[str, object], directory).get("item")
    if not isinstance(items, list):
        raise ValueError("listing JSON has no item list")
    dates: set[str] = set()
    for item in cast(list[object], items):
        if not isinstance(item, dict):
            continue
        name = cast(dict[str, object], item).get("name")
        if isinstance(name, str):
            match = _LISTING_INDEX_NAME.match(name)
            if match:
                dates.add(match.group(1))
    return frozenset(dates)


class DailyIndexListing:
    """Read SEC quarter listings of daily index files, at most once per quarter."""

    def __init__(
        self,
        user_agent: str,
        context: _Context,
        *,
        rate_limit_max_requests: int = 10,
        rate_limit_window_seconds: float = 1.025,
        rate_limited_get: Callable[..., Response] | None = None,
        limiter: "SecRateLimiter | None" = None,
    ) -> None:
        self._user_agent = user_agent
        self._session: Session | None = None
        if rate_limited_get is None:
            self._session = Session()
            if limiter is None:
                limiter = SecRateLimiter(rate_limit_max_requests, rate_limit_window_seconds)
            rate_limited_get = make_rate_limited_get(self._session, context, limiter)
        self._get = rate_limited_get
        self._dates_by_quarter: dict[str, frozenset[str]] = {}

    def dates_with_files(self, day: datetime.date) -> frozenset[str]:
        """Return the YYYYMMDD dates that have any file in the day's quarter listing.

        A listing that answers 404 counts as empty: a new quarter has no
        directory until SEC publishes its first file. Raises
        SecIndexListingUnavailable when the listing cannot be read otherwise.
        """
        url = daily_index_listing_url(day)
        cached = self._dates_by_quarter.get(url)
        if cached is not None:
            return cached
        try:
            response = self._get(url, headers={"User-Agent": self._user_agent}, timeout=10.0)
            response.raise_for_status()
            dates = parse_daily_index_listing(cast(object, response.json()))
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code != 404:
                raise SecIndexListingUnavailable(url, f"HTTP {status_code}") from exc
            dates = frozenset[str]()
        except Exception as exc:
            raise SecIndexListingUnavailable(url, f"{type(exc).__name__}: {exc}") from exc
        self._dates_by_quarter[url] = dates
        return dates

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None


_EXHIBIT_TYPE = re.compile(r"(?:EX|Exhibit)[\s-]*(10|2)(?:\..*)?", re.IGNORECASE)
_DOCUMENT_TYPE = re.compile(r"^\s*(?:<DOCUMENT>\s*)?<TYPE>\s*([^<]+)", re.IGNORECASE)


def check_filing_for_keywords(
    file_relative_path: str,
    user_agent: str,
    context: _Context,
    rate_limited_get: Callable[..., Response],
) -> bool:
    """Scan a filing stream for material definitive agreement keywords."""
    base_url = "https://www.sec.gov/Archives/"
    full_url = base_url + file_relative_path
    headers = {"User-Agent": user_agent}

    item_pattern = re.compile(
        r"ITEM INFORMATION:.*Entry into a Material Definitive Agreement",
        re.IGNORECASE,
    )
    desc_pattern = re.compile(
        r"<DESCRIPTION>\s*(EX|Exhibit|EX\.)[\s\-]*(10|2)[\.\s]",
        re.IGNORECASE,
    )

    response: Response | None = None
    try:
        response = rate_limited_get(
            full_url, headers=headers, stream=True, timeout=10.0
        )
        response.raise_for_status()
        for line in cast(Iterable[str | bytes], response.iter_lines(decode_unicode=True)):
            # Requests leaves lines as bytes when the response omits its encoding.
            if isinstance(line, bytes):
                line = line.decode("latin-1")
            if line and (item_pattern.search(line) or desc_pattern.search(line)):
                return True
            # The description may be just the agreement title. Use the same
            # exhibit numbers here as on the filing's HTML index.
            document_type = _DOCUMENT_TYPE.match(line)
            if document_type and _EXHIBIT_TYPE.fullmatch(document_type.group(1).strip()):
                return True
    except Exception as exc:
        error = sec_fetch_error_for(full_url, exc)
        if error is not None:
            raise error from exc
        context.log.warning(f"Skipping filing {file_relative_path}: {exc}")
    finally:
        if response is not None:
            response.close()

    return False


def get_exhibit_links_from_index_page(
    file_path: str,
    user_agent: str,
    context: _Context,
    rate_limited_get: Callable[..., Response],
) -> list[tuple[str, str]]:
    """Visit the filing's index page and scrape Exhibit 10.* and 2.* links.
    
    Returns list of (url, exhibit_type) tuples where exhibit_type is "2" or "10".
    """
    base_sec_url = "https://www.sec.gov/Archives/"

    try:
        filename = file_path.split("/")[-1]
        accession_number = filename.replace(".txt", "")
        accession_no_dashes = accession_number.replace("-", "")
        path_parts = file_path.split("/")
        data_index = path_parts.index("data")
        cik = path_parts[data_index + 1]
    except Exception as exc:
        context.log.info(f"Could not parse path {file_path}: {exc}")
        return []

    index_page_url = (
        f"{base_sec_url}edgar/data/{cik}/{accession_no_dashes}/{accession_number}-index.html"
    )
    file_base_url = f"{base_sec_url}edgar/data/{cik}/{accession_no_dashes}/"

    headers = {"User-Agent": user_agent}
    final_links: list[tuple[str, str]] = []

    try:
        response = rate_limited_get(index_page_url, headers=headers, timeout=10.0)
        response.raise_for_status()
    except Exception as exc:
        error = sec_fetch_error_for(index_page_url, exc)
        if error is not None:
            raise error from exc
        context.log.warning(f"Skipping filing index page {index_page_url}: {exc}")
        return final_links

    soup = BeautifulSoup(response.text, "html.parser")
    tables = soup.find_all("table", class_="tableFile")
    document_table: Tag | None = None
    for table in tables:
        first_row = table.find("tr")
        if first_row is None:
            continue
        if "Document Format Files" in str(table) or "Seq" in str(first_row):
            document_table = table
            break

    if not document_table:
        return final_links

    for row in document_table.find_all("tr"):
        cols = row.find_all("td")
        if len(cols) < 4:
            continue

        doc_type = cols[3].get_text().strip()
        match = _EXHIBIT_TYPE.fullmatch(doc_type)
        if not match:
            continue
        exhibit_type = match.group(1)  # "2" or "10"

        link_cell = cols[2]
        link_tag = link_cell.find("a")
        if isinstance(link_tag, Tag):
            rel_link = link_tag.get("href")
            if isinstance(rel_link, str):
                if rel_link.startswith("/Archives/"):
                    final_links.append(("https://www.sec.gov" + rel_link, exhibit_type))
                else:
                    final_links.append((file_base_url + rel_link, exhibit_type))

    return final_links


_T = TypeVar("_T")


def _result_or_cancel(future: Future[_T], futures: Iterable[Future[_T]]) -> _T:
    """Return a worker's result. On its error, cancel the queued work and raise it.

    The first SecFetchError from a worker thread then fails the day at once.
    """
    try:
        return future.result()
    except BaseException:
        for other in futures:
            _ = other.cancel()
        raise


class SecRateLimiter:
    """Allow at most max_requests SEC requests per sliding window, across threads.

    A limit or window of 0 or less turns the limiter off.
    """

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._clock = clock
        self._sleep = sleep
        self._request_times: deque[float] = deque()
        self._lock = threading.Lock()
        self._refusal: tuple[str, int] | None = None

    def stop(self, refusal: SecRequestRefused) -> None:
        """Stop a scan's queued requests, including workers waiting for a rate slot."""
        with self._lock:
            self._refusal = (refusal.url, refusal.status_code)

    def acquire(self) -> None:
        while True:
            with self._lock:
                if self._refusal is not None:
                    raise SecRequestRefused(*self._refusal)
                if self._max_requests <= 0 or self._window_seconds <= 0:
                    return
                now = self._clock()
                while self._request_times and now - self._request_times[0] >= self._window_seconds:
                    _ = self._request_times.popleft()
                if len(self._request_times) < self._max_requests:
                    self._request_times.append(now)
                    return
                wait_seconds = self._window_seconds - (now - self._request_times[0])
            self._sleep(wait_seconds)


_AGREEMENT_FETCH_LIMITER = SecRateLimiter(
    _AGREEMENT_FETCH_LIMITER_MAX_REQUESTS, _AGREEMENT_FETCH_LIMITER_WINDOW_SECONDS
)


def make_rate_limited_get(
    session: Session, context: _Context, limiter: SecRateLimiter
) -> Callable[..., Response]:
    """Return a GET that takes a rate slot before each attempt and retries transient errors."""

    def rate_limited_get(url: str, **kwargs: Any) -> Response:
        return sec_get(session.get, url, log=context.log, limiter=limiter, **kwargs)

    return rate_limited_get


def fetch_material_exhibit_links(
    start_date: str,
    days: int,
    user_agent: str,
    context: _Context,
    rate_limit_max_requests: int = 10,
    rate_limit_window_seconds: float = 1.025,
    max_workers: int = 4,
    use_keyword_filter: bool = True,
    *,
    limiter: SecRateLimiter | None = None,
) -> list[ExhibitCandidate]:
    """Fetch exhibit links from filings likely to contain definitive agreements."""
    all_exhibit_candidates: list[ExhibitCandidate] = []
    index_urls = get_sec_index_urls(start_date, days)
    context.log.info(
        f"Generated {len(index_urls)} daily index URLs for {days} days after {start_date}"
    )

    if limiter is None:
        limiter = SecRateLimiter(rate_limit_max_requests, rate_limit_window_seconds)
    thread_local = threading.local()
    sessions: list[Session] = []
    sessions_lock = threading.Lock()

    def get_session() -> Session:
        session = getattr(thread_local, "session", None)
        if session is None:
            session = Session()
            thread_local.session = session
            with sessions_lock:
                sessions.append(session)
        return session

    def make_session_get(session: Session) -> Callable[..., Response]:
        return make_rate_limited_get(session, context, limiter)

    max_workers = max(1, max_workers)
    try:
        for idx_url in index_urls:
            context.log.info(f"Processing index {idx_url}")
            index_start = time.perf_counter()
            index_session = get_session()
            index_rate_limited_get = make_session_get(index_session)
            filings = parse_index_file(
                idx_url, user_agent, context, index_rate_limited_get
            )
            index_elapsed = time.perf_counter() - index_start
            context.log.info(
                f"Timing: parse_index_file {idx_url} in {index_elapsed:.2f}s"
            )
            context.log.info(
                f"Found {len(filings)} candidate filings matching target form types."
            )

            if not use_keyword_filter:
                context.log.info(
                    "Skipping keyword scan; scraping exhibit links for all filings."
                )
                relevant_filings = filings
            else:
                def keyword_task(filing: IndexFiling) -> tuple[IndexFiling, bool]:
                    file_path = filing["file_name"]
                    keyword_start = time.perf_counter()
                    session = get_session()
                    rate_limited_get = make_session_get(session)
                    try:
                        is_relevant = check_filing_for_keywords(
                            file_path, user_agent, context, rate_limited_get
                        )
                    except SecRequestRefused as exc:
                        limiter.stop(exc)
                        raise
                    keyword_elapsed = time.perf_counter() - keyword_start
                    context.log.info(
                        f"Timing: check_filing_for_keywords {file_path} in {keyword_elapsed:.2f}s"
                    )
                    return filing, is_relevant

                relevant_filings: list[IndexFiling] = []
                if max_workers == 1:
                    for i, filing in enumerate(filings, start=1):
                        if i % 10 == 0:
                            context.log.info(
                                f"Scanning filing {i}/{len(filings)} for agreement keywords."
                            )
                        filing, is_relevant = keyword_task(filing)
                        if is_relevant:
                            relevant_filings.append(filing)
                else:
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        futures = {
                            executor.submit(keyword_task, filing): filing
                            for filing in filings
                        }
                        for i, future in enumerate(as_completed(futures), start=1):
                            if i % 10 == 0:
                                context.log.info(
                                    f"Scanning filing {i}/{len(filings)} for agreement keywords."
                                )
                            filing, is_relevant = _result_or_cancel(future, futures)
                            if is_relevant:
                                relevant_filings.append(filing)

            def exhibits_task(filing: IndexFiling) -> tuple[IndexFiling, list[tuple[str, str]]]:
                file_path = filing["file_name"]
                exhibit_start = time.perf_counter()
                session = get_session()
                rate_limited_get = make_session_get(session)
                try:
                    exhibits = get_exhibit_links_from_index_page(
                        file_path, user_agent, context, rate_limited_get
                    )
                except SecRequestRefused as exc:
                    limiter.stop(exc)
                    raise
                exhibit_elapsed = time.perf_counter() - exhibit_start
                context.log.info(
                    f"Timing: get_exhibit_links_from_index_page {file_path} in {exhibit_elapsed:.2f}s"
                )
                return filing, exhibits

            def _make_candidates(filing: IndexFiling, exhibits: list[tuple[str, str]]) -> list[ExhibitCandidate]:
                return [
                    ExhibitCandidate(
                        exhibit_url=url,
                        form_type=filing["form_type"],
                        filing_company_name=filing["company_name"],
                        filing_company_cik=filing["cik"],
                        filing_date=filing["date_filed"],
                        exhibit_type=exhibit_type,
                    )
                    for url, exhibit_type in exhibits
                ]

            if max_workers == 1:
                for filing in relevant_filings:
                    company_name = filing["company_name"]
                    form_type = filing["form_type"]
                    context.log.info(f"Match: {company_name} ({form_type})")
                    _, exhibits = exhibits_task(filing)
                    if exhibits:
                        context.log.info(
                            f"Found {len(exhibits)} exhibit(s) for {company_name}."
                        )
                        all_exhibit_candidates.extend(_make_candidates(filing, exhibits))
                    else:
                        context.log.info(
                            f"No Exhibit 10/2 links found for {company_name}."
                        )
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(exhibits_task, filing): filing
                        for filing in relevant_filings
                    }
                    for future in as_completed(futures):
                        filing, exhibits = _result_or_cancel(future, futures)
                        company_name = filing["company_name"]
                        form_type = filing["form_type"]
                        context.log.info(f"Match: {company_name} ({form_type})")
                        if exhibits:
                            context.log.info(
                                f"Found {len(exhibits)} exhibit(s) for {company_name}."
                            )
                            all_exhibit_candidates.extend(_make_candidates(filing, exhibits))
                        else:
                            context.log.info(
                                f"No Exhibit 10/2 links found for {company_name}."
                            )
    finally:
        for session in sessions:
            session.close()

    return all_exhibit_candidates
