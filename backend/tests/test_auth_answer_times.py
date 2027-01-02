"""One sign-in or sign-up takes the same time for an email with and without an account."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from werkzeug.exceptions import BadRequest, ServiceUnavailable

from backend.auth import provider_calls
from backend.core import rate_limit
from backend.routes.auth import website_auth
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_PASSWORD = "a-good-password-1"
_WRONG_PASSWORD = "wrong-password-2"
_SESSION_PATH = r"/v2/sessions/.+"
_HASH_SECONDS = 1.0
_HELD_SECONDS = 1.5


class AnswerTimeTests(AuthFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        owner = Browser(self)
        self.assertEqual(
            self.finish(owner, owner.open_link(owner.sign_up_and_get_email(_PASSWORD))), EMAIL
        )
        self.now = 1000.0
        # Each wait, the free turns during it, and the failures recorded before it.
        self.waits: list[tuple[float, int, int]] = []
        clock = SimpleNamespace(monotonic=lambda: self.now, sleep=self._sleep)
        for module in (website_auth, provider_calls):
            _ = self.enterContext(patch.object(module, "time", clock))
        _ = self.enterContext(
            patch.object(provider_calls, "HELD_ANSWER_SECONDS", (_HELD_SECONDS, _HELD_SECONDS))
        )

    def _sleep(self, seconds: float) -> None:
        self.waits.append(
            (seconds, provider_calls._turns._value, len(rate_limit.account_login_failure_state))
        )
        self.now += seconds

    def _hash_a_password(self) -> None:
        self.now += _HASH_SECONDS

    def _timed(self, res: Any, started: float) -> tuple[int, Any, float]:
        return res.status_code, res.get_json(), round(self.now - started, 6)

    def test_a_failed_sign_in_takes_as_long_without_an_account(self) -> None:
        answers = []
        for email in (EMAIL, "nobody@example.com"):
            self.zitadel.fail_next(
                "PATCH", _SESSION_PATH, BadRequest(description="Password is invalid"), before=self._hash_a_password
            )
            rate_limit.reset_rate_limit_state()
            started = self.now
            answers.append(self._timed(Browser(self).sign_in(_WRONG_PASSWORD, email), started))
        self.assertEqual(answers[0], answers[1])
        self.assertEqual((answers[0][0], answers[0][2]), (401, _HELD_SECONDS))
        # The wait holds one turn, and the failures (per caller and per email) come first.
        free = provider_calls.PROVIDER_CALLS_PER_PROCESS - 1
        self.assertEqual(
            self.waits, [(_HELD_SECONDS - _HASH_SECONDS, free, 2), (_HELD_SECONDS, free, 2)]
        )

    def test_a_sign_up_takes_as_long_for_a_known_email(self) -> None:
        times = []
        for email in (EMAIL, "new@example.com"):
            self.zitadel.after_next("POST", "/v2/users/human", self._hash_a_password)
            started = self.now
            status, _body, seconds = self._timed(Browser(self).sign_up(_PASSWORD, email), started)
            times.append((status, seconds))
        self.assertEqual(times, [(200, _HELD_SECONDS)] * 2)

    def test_a_good_password_and_an_outage_do_not_wait(self) -> None:
        self.assertEqual(Browser(self).sign_in(_PASSWORD).status_code, 200)
        self.zitadel.fail_next("PATCH", _SESSION_PATH, ServiceUnavailable(description="Down"))
        self.assertEqual(Browser(self).sign_in(_WRONG_PASSWORD).status_code, 503)
        self.assertEqual(self.waits, [])

    def test_the_answer_goes_out_when_no_turn_comes(self) -> None:
        for _ in range(provider_calls.PROVIDER_CALLS_PER_PROCESS):
            self.assertTrue(provider_calls._turns.acquire(blocking=False))
            self.addCleanup(provider_calls._turns.release)
        with patch.object(provider_calls, "PROVIDER_TURN_SECONDS", 0.01):
            self.assertEqual(Browser(self).sign_up(_PASSWORD, "new@example.com").status_code, 200)
        self.assertEqual(self.waits, [])
        self.assertGreater(provider_calls.PROVIDER_TURN_SECONDS, 1.85)
