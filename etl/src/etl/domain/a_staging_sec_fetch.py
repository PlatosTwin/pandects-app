# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
# pyright: reportMissingTypeStubs=false
"""Read the SEC daily index, find exhibit links in filings, and fetch exhibit content."""

import datetime
import re
import time
from dataclasses import dataclass
from collections import deque
from collections.abc import Callable, Iterable
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Protocol, TypedDict, cast
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from bs4.element import Tag
from requests.api import get as requests_get
from requests.models import Response
from requests.sessions import Session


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
    """Raised when SEC answers 404 for a day's form index and its company index."""

    def __init__(self, index_url: str, fallback_url: str | None = None) -> None:
        self.index_url = index_url
        self.fallback_url = fallback_url
        tried = index_url if fallback_url is None else f"{index_url} and {fallback_url}"
        super().__init__(f"SEC daily index unavailable (HTTP 404): {tried}")


class SecRequestRefused(Exception):
    """Raised when SEC refuses a daily index request (HTTP 403 or 429)."""

    def __init__(self, url: str, status_code: int) -> None:
        self.url = url
        self.status_code = status_code
        super().__init__(f"SEC refused the request (HTTP {status_code}): {url}")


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

# company.YYYYMMDD.idx is fixed width: the company name fills the first 62 columns.
_COMPANY_IDX_NAME_WIDTH = 62


class IndexFiling(TypedDict):
    form_type: str
    company_name: str
    cik: str
    date_filed: str
    file_name: str


# Retry configuration for transient HTTP errors (503, 429, etc.)
_FETCH_MAX_RETRIES = 3
_FETCH_RETRY_BACKOFF_BASE = 2.0  # Exponential backoff: 2s, 4s, 8s


def _fetch_exhibit_content(  # pyright: ignore[reportUnusedFunction]
    exhibit_url: str, user_agent: str, timeout: float = 25.0
) -> tuple[str, bool, bool] | None:
    """Fetch exhibit content from URL with retry on transient errors.
    
    Returns None for unsupported file types (only .txt, .htm, .html are supported).
    Retries up to 3 times with exponential backoff for 5xx and 429 errors.
    """
    # Check suffix before fetching to skip unsupported file types
    path = urlparse(exhibit_url).path
    suffix = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    if suffix not in {"txt", "htm", "html"}:
        return None

    headers = {"User-Agent": user_agent}
    last_exception: Exception | None = None
    
    for attempt in range(_FETCH_MAX_RETRIES):
        try:
            response = requests_get(exhibit_url, headers=headers, timeout=timeout)
            response.raise_for_status()
            content = response.text

            if suffix in {"htm", "html"}:
                return content, False, True
            if suffix == "txt":
                return content, True, False
            # Fallback to Content-Type header (shouldn't reach here given suffix check above)
            content_type = response.headers.get("Content-Type", "").lower()
            if "html" in content_type:
                return content, False, True
            return content, True, False
            
        except requests.exceptions.HTTPError as e:
            # Retry on 5xx server errors and 429 rate limiting
            if e.response is not None and e.response.status_code in {429, 500, 502, 503, 504}:
                last_exception = e
                if attempt < _FETCH_MAX_RETRIES - 1:
                    wait_time = _FETCH_RETRY_BACKOFF_BASE ** (attempt + 1)
                    print(f"Retry {attempt + 1}/{_FETCH_MAX_RETRIES} for {exhibit_url}: {e.response.status_code}, waiting {wait_time}s")
                    _ = time.sleep(wait_time)
                    continue
            raise  # Non-retryable HTTP error
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            # Retry on timeout and connection errors
            last_exception = e
            if attempt < _FETCH_MAX_RETRIES - 1:
                wait_time = _FETCH_RETRY_BACKOFF_BASE ** (attempt + 1)
                print(f"Retry {attempt + 1}/{_FETCH_MAX_RETRIES} for {exhibit_url}: {type(e).__name__}, waiting {wait_time}s")
                _ = time.sleep(wait_time)
                continue
            raise
    
    # Should not reach here, but satisfy type checker
    if last_exception:
        raise last_exception
    return None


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

    When form.YYYYMMDD.idx answers 404, read company.YYYYMMDD.idx for the same
    day instead. Raises SecRequestRefused on HTTP 403 or 429, and
    SecDailyIndexUnavailable when both files answer 404.
    """
    response = _get_daily_index(index_url, user_agent, context, rate_limited_get)
    if response is None:
        company_url = company_index_url_for(index_url)
        company_response = _get_daily_index(
            company_url, user_agent, context, rate_limited_get
        )
        if company_response is None:
            raise SecDailyIndexUnavailable(index_url, company_url)
        filings = parse_company_index_text(company_response.text)
        context.log.info(
            f"company.idx fallback: {len(filings)} target filings from {company_url}"
        )
        return filings

    filings: list[IndexFiling] = []
    lines = response.text.splitlines()
    found_separator = False

    for line in lines:
        if line.startswith("---"):
            found_separator = True
            continue
        if not found_separator:
            continue

        parts = line.split()
        if len(parts) < 5:
            continue

        form_type = parts[0]
        if form_type in _TARGET_FORMS:
            filing_entry: IndexFiling = {
                "form_type": form_type,
                "company_name": " ".join(parts[1:-3]),
                "cik": parts[-3],
                "date_filed": parts[-2],
                "file_name": parts[-1],
            }
            filings.append(filing_entry)

    return filings


def company_index_url_for(form_index_url: str) -> str:
    """Return the company.YYYYMMDD.idx URL for the same day as a form index URL."""
    return form_index_url.replace("/form.", "/company.")


def _get_daily_index(
    url: str,
    user_agent: str,
    context: _Context,
    rate_limited_get: Callable[..., Response],
) -> Response | None:
    """Fetch one daily index file. Return None on 404; raise on a refusal."""
    try:
        response = rate_limited_get(url, headers={"User-Agent": user_agent}, timeout=10.0)
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else None
        if status_code == 404:
            context.log.info(f"SEC daily index not found (404): {url}")
            return None
        if status_code in _REFUSAL_STATUSES:
            raise SecRequestRefused(url, status_code) from exc
        raise
    return response


def parse_company_index_text(
    text: str, target_forms: frozenset[str] = _TARGET_FORMS
) -> list[IndexFiling]:
    """Parse a company.YYYYMMDD.idx body into the rows parse_index_file returns.

    The company name fills the first 62 columns. The rest of the line holds the
    form type, CIK, date filed and file name. The form type can hold spaces, so
    the last three fields are taken from the right.
    """
    filings: list[IndexFiling] = []
    found_separator = False
    for line in text.splitlines():
        if line.startswith("---"):
            found_separator = True
            continue
        if not found_separator or len(line) <= _COMPANY_IDX_NAME_WIDTH:
            continue
        tail = line[_COMPANY_IDX_NAME_WIDTH:].split()
        if len(tail) < 4:
            continue
        form_type = " ".join(tail[:-3])
        if form_type not in target_forms:
            continue
        filings.append(
            {
                "form_type": form_type,
                # Collapse runs of spaces, as the form.idx parser does.
                "company_name": " ".join(line[:_COMPANY_IDX_NAME_WIDTH].split()),
                "cik": tail[-3],
                "date_filed": tail[-2],
                "file_name": tail[-1],
            }
        )
    return filings


def daily_index_listing_url(day: datetime.date) -> str:
    """Return the quarter directory listing URL that holds the day's index files."""
    quarter = (day.month - 1) // 3 + 1
    return f"https://www.sec.gov/Archives/edgar/daily-index/{day.year}/QTR{quarter}/index.json"


_LISTING_DATE_PATTERN = re.compile(r"(?<!\d)(\d{8})(?!\d)")


def parse_daily_index_listing(payload: object) -> frozenset[str]:
    """Return every YYYYMMDD date that names at least one file in a listing JSON."""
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
            dates.update(_LISTING_DATE_PATTERN.findall(name))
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
    ) -> None:
        self._user_agent = user_agent
        self._session: Session | None = None
        if rate_limited_get is None:
            self._session = Session()
            rate_limited_get = make_rate_limited_get(
                self._session,
                context,
                SecRateLimiter(rate_limit_max_requests, rate_limit_window_seconds),
            )
        self._get = rate_limited_get
        self._dates_by_quarter: dict[str, frozenset[str]] = {}

    def dates_with_files(self, day: datetime.date) -> frozenset[str]:
        """Return the YYYYMMDD dates that have any file in the day's quarter listing.

        Raises SecIndexListingUnavailable when the listing cannot be read.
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
            raise SecIndexListingUnavailable(url, f"HTTP {status_code}") from exc
        except Exception as exc:
            raise SecIndexListingUnavailable(url, f"{type(exc).__name__}: {exc}") from exc
        self._dates_by_quarter[url] = dates
        return dates

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None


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
        for line in cast(Iterable[str], response.iter_lines(decode_unicode=True)):
            if line and (item_pattern.search(line) or desc_pattern.search(line)):
                return True
    except Exception as exc:
        context.log.info(f"Error reading filing {file_relative_path}: {exc}")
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
        context.log.info(f"Error parsing index page {index_page_url}: {exc}")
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

    type_pattern = re.compile(r"(?i)(EX|Exhibit)[\s\-]*(10|2)(\..*)?$")

    for row in document_table.find_all("tr"):
        cols = row.find_all("td")
        if len(cols) < 4:
            continue

        doc_type = cols[3].get_text().strip()
        match = type_pattern.match(doc_type)
        if not match:
            continue
        exhibit_type = match.group(2)  # "2" or "10"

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


class SecRateLimiter:
    """Allow at most max_requests SEC requests per sliding window, across threads."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._request_times: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        if self._max_requests <= 0 or self._window_seconds <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                while self._request_times and now - self._request_times[0] >= self._window_seconds:
                    _ = self._request_times.popleft()
                if len(self._request_times) < self._max_requests:
                    self._request_times.append(now)
                    return
                wait_seconds = self._window_seconds - (now - self._request_times[0])
            time.sleep(wait_seconds)


def make_rate_limited_get(
    session: Session, context: _Context, limiter: SecRateLimiter
) -> Callable[..., Response]:
    """Return a GET that takes a rate slot and retries transient errors."""

    def rate_limited_get(url: str, **kwargs: Any) -> Response:
        limiter.acquire()
        last_exception: Exception | None = None
        for attempt in range(_FETCH_MAX_RETRIES):
            try:
                response = session.get(url, **kwargs)
                response.raise_for_status()
                return response
            except requests.exceptions.HTTPError as e:
                # Retry on 5xx server errors and 429 rate limiting
                if e.response is not None and e.response.status_code in {429, 500, 502, 503, 504}:
                    last_exception = e
                    if attempt < _FETCH_MAX_RETRIES - 1:
                        wait_time = _FETCH_RETRY_BACKOFF_BASE ** (attempt + 1)
                        context.log.info(f"Retry {attempt + 1}/{_FETCH_MAX_RETRIES} for {url}: {e.response.status_code}, waiting {wait_time}s")
                        _ = time.sleep(wait_time)
                        continue
                raise
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
                last_exception = e
                if attempt < _FETCH_MAX_RETRIES - 1:
                    wait_time = _FETCH_RETRY_BACKOFF_BASE ** (attempt + 1)
                    context.log.info(f"Retry {attempt + 1}/{_FETCH_MAX_RETRIES} for {url}: {type(e).__name__}, waiting {wait_time}s")
                    _ = time.sleep(wait_time)
                    continue
                raise
        # Should not reach here
        if last_exception:
            raise last_exception
        raise RuntimeError("Unexpected: retry loop exited without result")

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
) -> list[ExhibitCandidate]:
    """Fetch exhibit links from filings likely to contain definitive agreements."""
    all_exhibit_candidates: list[ExhibitCandidate] = []
    index_urls = get_sec_index_urls(start_date, days)
    context.log.info(
        f"Generated {len(index_urls)} daily index URLs for {days} days after {start_date}"
    )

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
                    is_relevant = check_filing_for_keywords(
                        file_path, user_agent, context, rate_limited_get
                    )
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
                            filing, is_relevant = future.result()
                            if is_relevant:
                                relevant_filings.append(filing)

            def exhibits_task(filing: IndexFiling) -> tuple[IndexFiling, list[tuple[str, str]]]:
                file_path = filing["file_name"]
                exhibit_start = time.perf_counter()
                session = get_session()
                rate_limited_get = make_session_get(session)
                exhibits = get_exhibit_links_from_index_page(
                    file_path, user_agent, context, rate_limited_get
                )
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
                        filing, exhibits = future.result()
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
