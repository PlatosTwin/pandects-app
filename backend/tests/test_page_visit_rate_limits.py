"""What people behind one internet address can open in a minute, signed out, and how long to wait."""

import unittest
from collections.abc import Callable
from unittest.mock import patch

from backend.tests.support.app_case import AuthDbTestCase

import backend.app as backend_app
from backend.auth.session_runtime import AccessContext
from backend.core.rate_limit import (
    ACCOUNT_LOGIN_FAILURE_LIMIT,
    check_account_login_rate_limit,
    record_account_login_failure,
    reset_rate_limit_state,
)
from werkzeug.exceptions import HTTPException

_AGREEMENT = "/v1/agreements/d974d050-2831-5432-b8d6-bdb6c7197c07"
_FRONT_PAGE = (
    ("GET", "/v1/auth/me"),
    ("GET", "/v1/changelog"),
    ("GET", "/v1/dumps"),
    ("GET", "/v1/agreements-deal-types-summary"),
)
_AGREEMENT_PAGE = (
    ("GET", "/v1/auth/me"),
    ("GET", _AGREEMENT),
    ("GET", f"{_AGREEMENT}/sections"),
    ("GET", f"{_AGREEMENT}/reader-index"),
    ("GET", "/v1/taxonomy"),
)
_ANONYMOUS = AccessContext(tier="anonymous")


class PageVisitRateLimitTests(AuthDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        reset_rate_limit_state()
        self.addCleanup(reset_rate_limit_state)

    def allowed(
        self,
        method: str,
        path: str,
        ctx: AccessContext = _ANONYMOUS,
        check: Callable[[AccessContext], None] = backend_app._check_rate_limit,
    ) -> bool:
        with self.app.test_request_context(path, method=method):
            try:
                check(ctx)
            except HTTPException as exc:
                assert exc.response is not None
                self.assertEqual(exc.response.status_code, 429)
                return False
        return True

    def allowed_of(self, tries: int, method: str, path: str, ctx: AccessContext = _ANONYMOUS) -> int:
        return sum(self.allowed(method, path, ctx) for _ in range(tries))

    def test_forty_people_can_open_the_front_page_and_an_agreement(self) -> None:
        for person in range(40):
            for method, path in _FRONT_PAGE + _AGREEMENT_PAGE:
                self.assertTrue(self.allowed(method, path), f"person {person + 1}: {path}")

    def test_one_address_still_gets_sixty_agreement_texts_a_minute(self) -> None:
        self.assertEqual(self.allowed_of(70, "GET", _AGREEMENT), 60)
        self.assertEqual(self.allowed_of(70, "GET", f"{_AGREEMENT}?focus_section_uuid=x"), 0)
        self.assertEqual(self.allowed_of(70, "GET", f"{_AGREEMENT}/sections"), 60)
        self.assertEqual(self.allowed_of(70, "GET", f"{_AGREEMENT}/reader-index"), 60)

    def test_other_requests_share_the_general_limit(self) -> None:
        paths = ("/v1/agreements", f"{_AGREEMENT}/tax-clauses", "/v1/naics", "/v1/me/favorites")
        self.assertEqual(sum(self.allowed_of(30, "GET", path) for path in paths), 60)
        for method, path in (("POST", "/v1/auth/login/password"), ("POST", "/v1/auth/me")):
            self.assertFalse(self.allowed(method, path), path)

    def test_accounts_and_api_keys_keep_one_limit_for_all_these_reads(self) -> None:
        for ctx, limit in (
            (AccessContext(tier="user", user_id="u"), 120),
            (AccessContext(tier="api_key", api_key_id="k"), 300),
        ):
            with self.subTest(tier=ctx.tier):
                self.assertEqual(self.allowed_of(limit, "GET", _AGREEMENT, ctx), limit)
                self.assertFalse(self.allowed("GET", "/v1/auth/me", ctx))

    def test_a_page_view_counts_only_against_its_own_limit(self) -> None:
        def endpoint_check(_ctx: AccessContext) -> None:
            backend_app._check_endpoint_rate_limit()

        for _ in range(60):
            self.assertTrue(self.allowed("POST", "/v1/page-views"))
            self.assertTrue(self.allowed("POST", "/v1/page-views", check=endpoint_check))
        self.assertFalse(self.allowed("POST", "/v1/page-views", check=endpoint_check))
        self.assertTrue(self.allowed("GET", "/v1/agreements"))

    def test_a_request_after_exactly_retry_after_seconds_is_accepted(self) -> None:
        def refused_for(check: Callable[[], None]) -> int | None:
            with self.app.test_request_context("/v1/auth/login/password", method="POST"):
                try:
                    check()
                except HTTPException as exc:
                    assert exc.response is not None
                    return int(exc.response.headers["Retry-After"])
            return None

        def sign_in_check() -> None:
            check_account_login_rate_limit("reader@example.com", lambda: None)

        checks: dict[str, tuple[Callable[[], None], int]] = {
            "caller": (lambda: backend_app._check_rate_limit(_ANONYMOUS), 60),
            "endpoint": (backend_app._check_endpoint_rate_limit, 60),
            "account": (sign_in_check, 15 * 60),
        }
        for name, (check, window) in checks.items():
            for elapsed in (0.0, 0.25, 7.5, window - 0.25):
                with self.subTest(limit=name, elapsed=elapsed), patch("time.time") as clock:
                    reset_rate_limit_state()
                    clock.return_value = 1_800_000_000.75
                    if name == "account":
                        for _ in range(ACCOUNT_LOGIN_FAILURE_LIMIT):
                            record_account_login_failure("reader@example.com")
                    else:
                        while refused_for(check) is None:
                            pass
                    clock.return_value += elapsed
                    wait = refused_for(check)
                    assert wait is not None
                    self.assertLess(wait - (window - elapsed), 1)
                    clock.return_value += wait
                    self.assertIsNone(refused_for(check))


if __name__ == "__main__":
    unittest.main()
