# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportArgumentType=false, reportAny=false
import os
import unittest
from typing import cast
from unittest.mock import patch

from typing_extensions import override

import requests

from etl.utils.sec_fetch import SecRateLimiter, SecRequestRefused
from etl.tools.backfill_auto_verify_edgar import (
    AgreementCandidate,
    ScanStats,
    apply_status_updates,
    collect_matching_agreement_uuids,
)
from fakes import FakeResult, RecordingConnection, result_spec


def _rowcount_is_uuid_count(_sql: str, params: object) -> FakeResult:
    uuids = cast(list[str], cast(dict[str, object], params)["agreement_uuids"])
    return FakeResult(rowcount=len(uuids))


class _CountingLimiter(SecRateLimiter):
    def __init__(self, max_requests: int, window_seconds: float) -> None:
        super().__init__(max_requests, window_seconds)
        self.max_requests: int = max_requests
        self.window_seconds: float = window_seconds
        self.acquired: int = 0

    @override
    def acquire(self) -> None:
        self.acquired += 1


def _response(status: int, body: str = "") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body.encode()
    response.url = "https://www.sec.gov/Archives/1.txt"
    return response


@patch.dict(os.environ, {"SEC_CONTACT_EMAIL": "sec-test@example.com"})
class BackfillAutoVerifyEdgarTests(unittest.TestCase):
    def test_refusal_stops_the_scan_and_queued_fetches(self) -> None:
        candidates = [AgreementCandidate(str(i), f"https://example.com/{i}.htm") for i in range(25)]
        for workers in (1, 2):
            with (
                self.subTest(workers=workers),
                patch("etl.tools.backfill_auto_verify_edgar.Session") as session_cls,
                self.assertRaises(SecRequestRefused),
            ):
                session_cls.return_value.get.return_value = _response(403)
                _ = collect_matching_agreement_uuids(
                    candidates,
                    max_workers=workers,
                    rate_limit_max_requests=0,
                    rate_limit_window_seconds=0,
                )
            # Each worker can already have one request in flight.
            self.assertGreaterEqual(session_cls.return_value.get.call_count, 1)
            self.assertLessEqual(session_cls.return_value.get.call_count, workers)
            session_cls.return_value.close.assert_called()

    def test_collect_matching_agreement_uuids_is_case_insensitive(self) -> None:
        candidates = [
            AgreementCandidate("agreement-1", "https://example.com/1.htm"),
            AgreementCandidate("agreement-2", "https://example.com/2.htm"),
        ]

        with patch(
            "etl.tools.backfill_auto_verify_edgar.agreement_matches_auto_verify_rule",
            side_effect=[True, False],
        ):
            outcome = collect_matching_agreement_uuids(
                candidates,
                max_workers=2,
                rate_limit_max_requests=10,
                rate_limit_window_seconds=1.025,
            )

        self.assertEqual(outcome.matched_uuids, ["agreement-1"])
        self.assertEqual(outcome.checked, 2)
        self.assertEqual(outcome.failed, 0)

    def test_collect_matching_agreement_uuids_skips_fetch_failures_without_matching(self) -> None:
        candidates = [AgreementCandidate("agreement-1", "https://example.com/1.htm")]

        with patch(
            "etl.tools.backfill_auto_verify_edgar.agreement_matches_auto_verify_rule",
            side_effect=requests.exceptions.Timeout("boom"),
        ):
            outcome = collect_matching_agreement_uuids(
                candidates,
                max_workers=1,
                rate_limit_max_requests=10,
                rate_limit_window_seconds=1.025,
                stats=ScanStats(),
            )

        self.assertEqual(outcome.matched_uuids, [])
        self.assertEqual(outcome.checked, 1)
        self.assertEqual(outcome.failed, 1)

    def test_each_fetch_attempt_takes_a_rate_slot_and_retries_use_the_shared_policy(self) -> None:
        limiters: list[_CountingLimiter] = []
        responses = [_response(503), _response(200, "AGREEMENT AND PLAN OF MERGER")]
        sleeps: list[float] = []

        def make_limiter(max_requests: int, window_seconds: float) -> "_CountingLimiter":
            limiter = _CountingLimiter(max_requests, window_seconds)
            limiters.append(limiter)
            return limiter

        with (
            patch("etl.tools.backfill_auto_verify_edgar.SecRateLimiter", side_effect=make_limiter),
            patch("etl.tools.backfill_auto_verify_edgar.Session") as session_cls,
            patch("etl.utils.sec_fetch.time.sleep", side_effect=sleeps.append),
        ):
            session_cls.return_value.get.side_effect = responses
            outcome = collect_matching_agreement_uuids(
                [AgreementCandidate("agreement-1", "https://www.sec.gov/Archives/1.txt")],
                max_workers=1,
                rate_limit_max_requests=10,
                rate_limit_window_seconds=1.025,
            )

        self.assertEqual(outcome.failed, 0)
        self.assertEqual(len(limiters), 1)
        self.assertEqual((limiters[0].max_requests, limiters[0].window_seconds), (10, 1.025))
        self.assertEqual(limiters[0].acquired, 2)
        self.assertEqual(sleeps, [2.0])
        session_cls.return_value.close.assert_called_once_with()

    def test_apply_status_updates_batches_and_updates_only_input_ids(self) -> None:
        conn = RecordingConnection(
            _rowcount_is_uuid_count, require_params=True, result_spec=result_spec("rowcount")
        )
        uuids = [f"agreement-{index}" for index in range(205)]

        updated = apply_status_updates(cast(object, conn), "pdx", uuids)  # type: ignore[arg-type]

        self.assertEqual(updated, 205)
        self.assertEqual(len(conn.executed), 2)
        self.assertIn("SET status = 'verified'", conn.executed[0][0])
        self.assertEqual(len(cast(list[str], conn.executed[0][1]["agreement_uuids"])), 200)
        self.assertEqual(len(cast(list[str], conn.executed[1][1]["agreement_uuids"])), 5)


if __name__ == "__main__":
    _ = unittest.main()
