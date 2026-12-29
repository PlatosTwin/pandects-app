# pyright: reportPrivateUsage=false
"""SEC request retry and rate-limit behavior, with a fake HTTP layer and a fake clock.

No test here opens a network connection.
"""

import os
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import requests
from requests.models import Response

import etl.domain.b_pre_processing as b_pre_processing
import etl.utils.sec_fetch as sec_fetch
from etl.utils.sec_fetch import (
    SecRateLimiter,
    _fetch_exhibit_content,
    make_rate_limited_get,
    pull_agreement_content,
    sec_get,
)

_URL = "https://www.sec.gov/Archives/edgar/data/1/2/ex2.htm"


def _response(status_code: int = 200, text: str = "ok") -> Response:
    def raise_for_status() -> None:
        if status_code >= 400:
            raise requests.exceptions.HTTPError(response=cast(Response, cast(object, fake)))

    fake = SimpleNamespace(status_code=status_code, text=text, raise_for_status=raise_for_status)
    return cast(Response, cast(object, fake))


class _FakeHttp:
    """Answers each GET with the next outcome: a response, or an error to raise."""

    def __init__(self, *outcomes: Response | Exception) -> None:
        self.outcomes: list[Response | Exception] = list(outcomes)
        self.calls: list[tuple[str, dict[str, object]]] = []

    def get(self, url: str, **kwargs: object) -> Response:
        self.calls.append((url, kwargs))
        if not self.outcomes:
            raise AssertionError("more GET calls than the test expects")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeClock:
    """A clock that moves only when the code under test sleeps."""

    def __init__(self) -> None:
        self.now: float = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _FakeLog:
    def __init__(self) -> None:
        self.infos: list[str] = []

    def info(self, msg: str) -> None:
        self.infos.append(msg)

    def warning(self, msg: str) -> None:
        raise AssertionError(f"unexpected warning: {msg}")


class _CountingLimiter(SecRateLimiter):
    def __init__(self) -> None:
        super().__init__(0, 0)
        self.acquired: int = 0

    def acquire(self) -> None:
        self.acquired += 1


class SecGetTests(unittest.TestCase):
    def _get(self, http: _FakeHttp, **kwargs: object) -> tuple[Response, _FakeClock, _FakeLog]:
        clock = _FakeClock()
        log = _FakeLog()
        response = sec_get(http.get, _URL, log=log, sleep=clock.sleep, **kwargs)  # pyright: ignore[reportArgumentType]
        return response, clock, log

    def test_returns_the_first_good_response_without_waiting(self) -> None:
        http = _FakeHttp(_response(text="body"))

        response, clock, log = self._get(http, headers={"User-Agent": "ua"}, timeout=7.0)

        self.assertEqual(response.text, "body")
        self.assertEqual(http.calls, [(_URL, {"headers": {"User-Agent": "ua"}, "timeout": 7.0})])
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(log.infos, [])

    def test_retries_each_retry_status_and_waits_2_then_4_seconds(self) -> None:
        for status in (429, 500, 502, 503, 504):
            with self.subTest(status=status):
                http = _FakeHttp(_response(status), _response(status), _response(text="late"))

                response, clock, log = self._get(http)

                self.assertEqual(response.text, "late")
                self.assertEqual(len(http.calls), 3)
                self.assertEqual(clock.sleeps, [2.0, 4.0])
                self.assertEqual(
                    log.infos,
                    [
                        f"Retry 1/3 for {_URL}: {status}, waiting 2.0s",
                        f"Retry 2/3 for {_URL}: {status}, waiting 4.0s",
                    ],
                )

    def test_raises_the_last_error_after_three_attempts(self) -> None:
        last = requests.exceptions.ConnectionError("refused")
        http = _FakeHttp(requests.exceptions.ReadTimeout("slow"), _response(503), last)
        clock = _FakeClock()
        log = _FakeLog()

        with self.assertRaises(requests.exceptions.ConnectionError) as caught:
            _ = sec_get(http.get, _URL, log=log, sleep=clock.sleep)

        self.assertIs(caught.exception, last)
        self.assertEqual(clock.sleeps, [2.0, 4.0])
        self.assertEqual(
            log.infos,
            [
                f"Retry 1/3 for {_URL}: ReadTimeout, waiting 2.0s",
                f"Retry 2/3 for {_URL}: 503, waiting 4.0s",
            ],
        )

    def test_other_statuses_and_errors_raise_at_once(self) -> None:
        errors: list[Response | Exception] = [
            _response(403),
            _response(404),
            _response(410),
            _response(501),
            requests.exceptions.MissingSchema("no scheme"),
        ]
        for outcome in errors:
            with self.subTest(outcome=outcome):
                http = _FakeHttp(outcome)
                clock = _FakeClock()

                with self.assertRaises(requests.exceptions.RequestException):
                    _ = sec_get(http.get, _URL, log=_FakeLog(), sleep=clock.sleep)

                self.assertEqual(len(http.calls), 1)
                self.assertEqual(clock.sleeps, [])

    def test_takes_a_rate_slot_before_every_attempt(self) -> None:
        http = _FakeHttp(_response(503), _response(503), _response())
        limiter = _CountingLimiter()

        _ = sec_get(http.get, _URL, log=_FakeLog(), limiter=limiter, sleep=_FakeClock().sleep)

        self.assertEqual(limiter.acquired, 3)

    def test_attempts_and_backoff_can_be_set(self) -> None:
        http = _FakeHttp(_response(500), _response(500), _response(500), _response())

        _, clock, _ = self._get(http, max_attempts=4, backoff_seconds=0.5)

        self.assertEqual(clock.sleeps, [0.5, 1.0, 2.0])

    def test_rejects_fewer_than_one_attempt(self) -> None:
        with self.assertRaises(ValueError):
            _ = sec_get(_FakeHttp().get, _URL, log=_FakeLog(), max_attempts=0)


class SecRateLimiterTests(unittest.TestCase):
    def test_a_refusal_during_the_wait_cancels_the_next_request(self) -> None:
        def stop_scan(_seconds: float) -> None:
            limiter.stop(sec_fetch.SecRequestRefused(_URL, 403))

        limiter = SecRateLimiter(1, 1.0, clock=lambda: 0.0, sleep=stop_scan)
        limiter.acquire()
        http = _FakeHttp()
        with self.assertRaises(sec_fetch.SecRequestRefused):
            _ = sec_get(http.get, _URL, log=_FakeLog(), limiter=limiter)
        self.assertEqual(http.calls, [])

    def test_waits_for_the_oldest_request_to_leave_the_window(self) -> None:
        clock = _FakeClock()
        limiter = SecRateLimiter(3, 1.0, clock=clock.time, sleep=clock.sleep)

        for _ in range(3):
            limiter.acquire()
        self.assertEqual(clock.sleeps, [])

        clock.now = 0.25
        limiter.acquire()
        self.assertEqual(clock.sleeps, [0.75])
        self.assertEqual(clock.now, 1.0)

    def test_requests_spread_over_the_window_need_no_wait(self) -> None:
        clock = _FakeClock()
        limiter = SecRateLimiter(2, 1.0, clock=clock.time, sleep=clock.sleep)

        for step in range(6):
            clock.now = step * 0.5
            limiter.acquire()

        self.assertEqual(clock.sleeps, [])

    def test_a_zero_limit_turns_the_limiter_off(self) -> None:
        clock = _FakeClock()
        for limiter in (
            SecRateLimiter(0, 1.0, clock=clock.time, sleep=clock.sleep),
            SecRateLimiter(5, 0.0, clock=clock.time, sleep=clock.sleep),
        ):
            for _ in range(20):
                limiter.acquire()
        self.assertEqual(clock.sleeps, [])

    def test_agreement_fetches_share_one_limit_of_10_per_1025_ms(self) -> None:
        limiter = sec_fetch._AGREEMENT_FETCH_LIMITER
        self.assertEqual((limiter._max_requests, limiter._window_seconds), (10, 1.025))


@patch.dict(os.environ, {"SEC_CONTACT_EMAIL": "sec-test@example.com"})
class PullAgreementContentTests(unittest.TestCase):
    def _pull(self, http: _FakeHttp, **kwargs: object) -> tuple[str, _FakeClock, _CountingLimiter]:
        clock = _FakeClock()
        limiter = _CountingLimiter()
        with patch.object(sec_fetch, "_AGREEMENT_FETCH_LIMITER", limiter):
            content = pull_agreement_content(
                "https://www.sec.gov/Archives/test.html",
                get=http.get,
                sleep=clock.sleep,
                **kwargs,  # pyright: ignore[reportArgumentType]
            )
        return content, clock, limiter

    def test_retries_a_read_timeout(self) -> None:
        http = _FakeHttp(requests.exceptions.ReadTimeout("slow"), _response(text="<html>ok</html>"))

        content, clock, limiter = self._pull(http, timeout=1.0, max_attempts=2, backoff_seconds=0.5)

        self.assertEqual(content, "<html>ok</html>")
        self.assertEqual(clock.sleeps, [0.5])
        self.assertEqual(limiter.acquired, 2)
        url, kwargs = http.calls[0]
        self.assertEqual(url, "https://www.sec.gov/Archives/test.html")
        self.assertEqual(kwargs["timeout"], 1.0)
        headers = cast(dict[str, str], kwargs["headers"])
        self.assertEqual(headers["Host"], "www.sec.gov")
        self.assertEqual(headers["User-Agent"], "Pandects sec-test@example.com")

    def test_default_policy_is_three_attempts_with_waits_of_2_and_4_seconds(self) -> None:
        http = _FakeHttp(_response(502), _response(429), _response(text="x"))

        content, clock, _ = self._pull(http)

        self.assertEqual(content, "x")
        self.assertEqual(clock.sleeps, [2.0, 4.0])
        self.assertEqual(http.calls[0][1]["timeout"], 30.0)

    def test_does_not_retry_http_501(self) -> None:
        http = _FakeHttp(_response(501))

        with self.assertRaises(requests.exceptions.HTTPError):
            _ = self._pull(http)
        self.assertEqual(len(http.calls), 1)

    def test_pre_processing_uses_this_function(self) -> None:
        self.assertIs(b_pre_processing.pull_agreement_content, pull_agreement_content)


class ExhibitFetchTests(unittest.TestCase):
    def test_skips_unsupported_types_without_a_request(self) -> None:
        http = _FakeHttp()
        self.assertIsNone(
            _fetch_exhibit_content("https://www.sec.gov/a/ex2.pdf", "ua", get=http.get)
        )
        self.assertEqual(http.calls, [])

    def test_reads_html_and_text_and_logs_retries_to_the_given_log(self) -> None:
        log = _FakeLog()
        http = _FakeHttp(_response(503), _response(text="<p>x</p>"), _response(text="plain"))
        staging = _CountingLimiter()
        standalone = _CountingLimiter()

        with (
            patch.object(sec_fetch, "_AGREEMENT_FETCH_LIMITER", standalone),
            patch.object(sec_fetch.time, "sleep") as sleep,
            patch("builtins.print") as printed,
        ):
            html = _fetch_exhibit_content(_URL, "ua", log=log, get=http.get, limiter=staging)
            text = _fetch_exhibit_content("https://www.sec.gov/a/ex2.txt", "ua", log=log, get=http.get)

        self.assertEqual(staging.acquired, 2)
        self.assertEqual(standalone.acquired, 1)
        self.assertEqual(html, ("<p>x</p>", False, True))
        self.assertEqual(text, ("plain", True, False))
        self.assertEqual(http.calls[0][1], {"headers": {"User-Agent": "ua"}, "timeout": 25.0})
        self.assertEqual(log.infos, [f"Retry 1/3 for {_URL}: 503, waiting 2.0s"])
        sleep.assert_called_once_with(2.0)
        printed.assert_not_called()


class RateLimitedGetTests(unittest.TestCase):
    def test_takes_a_slot_per_attempt_and_logs_to_the_context(self) -> None:
        http = _FakeHttp(requests.exceptions.ConnectTimeout("slow"), _response(text="ok"))
        session = SimpleNamespace(get=http.get)
        limiter = _CountingLimiter()
        context = SimpleNamespace(log=_FakeLog())

        with patch.object(sec_fetch.time, "sleep") as sleep:
            get = make_rate_limited_get(session, context, limiter)  # pyright: ignore[reportArgumentType]
            response = get(_URL, stream=True, timeout=10.0)

        self.assertEqual(response.text, "ok")
        self.assertEqual(limiter.acquired, 2)
        self.assertEqual(http.calls[1], (_URL, {"stream": True, "timeout": 10.0}))
        self.assertEqual(context.log.infos, [f"Retry 1/3 for {_URL}: ConnectTimeout, waiting 2.0s"])
        sleep.assert_called_once_with(2.0)


if __name__ == "__main__":
    _ = unittest.main()
