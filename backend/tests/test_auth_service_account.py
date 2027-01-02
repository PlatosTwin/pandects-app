"""A provider that refuses the backend's own account is an outage, not a wrong password."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from unittest.mock import patch

from werkzeug.exceptions import BadRequest, Forbidden, HTTPException, NotFound, Unauthorized

from backend.core import rate_limit
from backend.routes.auth.zitadel_api import ZitadelApiClient
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_PASSWORD = "a-good-password-1"
_RESET_PATH = "/v1/auth/password-reset/request"
_OTHER_EMAIL = "nobody@example.com"


def _refusals() -> list[HTTPException]:
    return [
        Unauthorized(description="auth header missing"),
        Forbidden(description="No matching permissions found"),
        NotFound(description="membership not found"),
    ]


class ServiceAccountTests(AuthFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        owner = Browser(self)
        self.assertEqual(
            self.finish(owner, owner.open_link(owner.sign_up_and_get_email(_PASSWORD))), EMAIL
        )
        rate_limit.reset_rate_limit_state()

    def _assert_outage(self, path: str, body: dict[str, object]) -> None:
        with self.assertLogs(self.app.logger, "ERROR") as logs:
            res = Browser(self).post(path, body)
        self.assertEqual((res.status_code, res.get_json()["error"]), (503, "service_unavailable"))
        self.assertIn("zitadel_service_account_refused", "\n".join(logs.output))

    def test_a_sign_in_is_not_called_wrong_and_does_not_count(self) -> None:
        body: dict[str, object] = {"email": EMAIL, "password": _PASSWORD}
        for refusal in _refusals():
            for method, path in (("POST", "/v2/sessions"), ("PATCH", r"/v2/sessions/.+")):
                with self.subTest(status=refusal.code, method=method):
                    self.zitadel.fail_next(method, path, refusal)
                    self._assert_outage("/v1/auth/login/password", body)
        for refusal in (BadRequest("invalid_client"), Unauthorized("invalid_client")):
            with self.subTest(token_status=refusal.code):
                with patch.object(ZitadelApiClient, "access_token", side_effect=refusal):
                    self._assert_outage("/v1/auth/login/password", body)
        self.assertEqual(rate_limit.account_login_failure_state, {})

    def test_a_wrong_password_and_an_unknown_email_get_one_answer(self) -> None:
        answers = [
            (res.status_code, res.get_json())
            for res in (
                Browser(self).sign_in("wrong-password-2"),
                Browser(self).sign_in(_PASSWORD, _OTHER_EMAIL),
            )
        ]
        self.assertEqual(answers[0], answers[1])
        self.assertEqual((answers[0][0], answers[0][1]["message"]), (401, "Invalid email or password."))

    def test_a_reset_request_fails_for_a_known_and_an_unknown_email(self) -> None:
        for email in (EMAIL, _OTHER_EMAIL):
            for refusal in _refusals():
                with self.subTest(email=email, status=refusal.code):
                    self.zitadel.fail_next("GET" if email == EMAIL else "POST", r"/v2/users.*", refusal)
                    self._assert_outage(_RESET_PATH, {"email": email})
            with self.subTest(email=email, token=True):
                with patch.object(
                    ZitadelApiClient, "access_token", side_effect=BadRequest("invalid_client")
                ):
                    self._assert_outage(_RESET_PATH, {"email": email})
