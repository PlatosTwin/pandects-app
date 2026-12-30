"""What a visitor, a member, and an API key can open in a minute, and how long to wait."""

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
# What the page also reads for a member: the saved passages, and the stars of the
# agreement and of the sections on the screen.
_SAVED_IN_AGREEMENT = (
    ("GET", f"/v1/me/favorites?item_type=excerpt&agreement_uuid={_AGREEMENT[-36:]}"),
    ("GET", "/v1/me/favorites/exists?item_type=agreement"),
    ("GET", "/v1/me/favorites/exists?item_type=section"),
    ("GET", "/v1/me/favorites/exists?item_type=section"),
)
_STAR_PRESS = (("GET", "/v1/me/favorites?item_type=section"), ("POST", "/v1/me/favorites?view=minimal"))
_ANONYMOUS = AccessContext(tier="anonymous")
_MEMBER = AccessContext(tier="user", user_id="u")
_API_KEY = AccessContext(tier="api_key", api_key_id="k")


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

    def test_a_member_can_open_as_many_agreements_as_a_visitor_and_still_save(self) -> None:
        for agreement in range(60):
            for method, path in _AGREEMENT_PAGE + _SAVED_IN_AGREEMENT:
                self.assertTrue(self.allowed(method, path, _MEMBER), f"{agreement + 1}: {path}")
            if agreement % 4 == 0:
                for method, path in _STAR_PRESS:
                    self.assertTrue(self.allowed(method, path, _MEMBER), f"star {agreement + 1}: {path}")
        # Reads can reach their limits. Changes still work.
        for path in ("/v1/agreements", "/v1/me/favorites"):
            _ = self.allowed_of(301, "GET", path, _MEMBER)
            self.assertFalse(self.allowed("GET", path, _MEMBER))
        self.assertFalse(self.allowed("POST", "/v1/me/favorites/section-details", _MEMBER))
        self.assertTrue(self.allowed("GET", "/v1/auth/me", _MEMBER))
        self.assertEqual(self.allowed_of(130, "PATCH", "/v1/me/favorites/f", _MEMBER), 105)

    def test_an_account_or_key_gets_at_least_what_a_visitor_gets(self) -> None:
        paths = [path for _method, path in _FRONT_PAGE + _AGREEMENT_PAGE]
        paths += ["/v1/agreements", "/v1/sections", "/v1/filter-options", "/v1/agreement-pages"]
        for path in dict.fromkeys(paths):
            reset_rate_limit_state()
            visitor, member, api_key = (
                self.allowed_of(1300, "GET", path, ctx) for ctx in (_ANONYMOUS, _MEMBER, _API_KEY)
            )
            with self.subTest(path=path):
                self.assertGreaterEqual(member, visitor)
                self.assertGreaterEqual(api_key, visitor)
        for ctx, limit in ((_MEMBER, 120), (_API_KEY, 300)):
            reset_rate_limit_state()
            for path in (_AGREEMENT, f"{_AGREEMENT}/sections", f"{_AGREEMENT}/reader-index"):
                with self.subTest(tier=ctx.tier, path=path):
                    self.assertEqual(self.allowed_of(limit + 10, "GET", path, ctx), limit)
            self.assertTrue(self.allowed("GET", "/v1/auth/me", ctx))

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
