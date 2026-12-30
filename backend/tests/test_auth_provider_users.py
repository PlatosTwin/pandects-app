"""How the website creates, keeps and deletes the provider user of an unverified account."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from werkzeug.exceptions import Forbidden, HTTPException, NotFound

from backend.core.errors import REMOTE_ERROR_ID_ATTR
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_FIRST_PASSWORD = "first-password-1"
_SECOND_PASSWORD = "second-password-2"
_CHOSEN_PASSWORD = "chosen-later-password-3"
_USER_PATH = r"/v2/users/[^/]+"


def _refusal(error: HTTPException, error_id: str) -> HTTPException:
    setattr(error, REMOTE_ERROR_ID_ATTR, error_id)
    return error


class ProviderUserTests(AuthFlowTestCase):
    # -- a delete that the provider refuses -----------------------------------------------

    def _refusals(self) -> list[HTTPException]:
        return [
            _refusal(Forbidden(description="No matching permissions found"), "AUTH-AWfge"),
            # ZITADEL answers 404 when the service account has no role at all.
            _refusal(NotFound(description="membership not found"), "AUTHZ-cdgFk"),
        ]

    def test_a_refused_delete_is_logged_and_explained_in_plain_words(self) -> None:
        for refusal in self._refusals():
            for step in ("signup", "link"):
                with self.subTest(status=refusal.code, step=step):
                    self.start_over()
                    first, second = Browser(self), Browser(self)
                    mail = first.sign_up_and_get_email(_FIRST_PASSWORD)
                    self.zitadel.fail_next("DELETE", _USER_PATH, refusal)
                    with self.assertLogs(self.app.logger, "ERROR") as logs:
                        if step == "signup":
                            res = second.sign_up(_SECOND_PASSWORD)
                        else:
                            res = second.open_link(mail, _SECOND_PASSWORD)

                    self.assertEqual(res.status_code, 503)
                    self.assertEqual(
                        res.get_json()["message"],
                        "We could not finish setting up this account. Please try again later.",
                    )
                    text = "\n".join(logs.output)
                    self.assertIn(
                        f"zitadel_user_delete_refused zitadel_subject={mail.user_id} "
                        f"status={refusal.code} error_id={getattr(refusal, REMOTE_ERROR_ID_ATTR)}",
                        text,
                    )
                    self.assertNotIn(EMAIL, text)
                    self.assertNotIn(mail.code, text)
                    self.assert_account_closed()
                    self.assert_no_session(first.sign_in(_FIRST_PASSWORD))

    def test_account_deletion_finishes_and_logs_a_refused_delete(self) -> None:
        for refusal in self._refusals():
            with self.subTest(status=refusal.code):
                self.start_over()
                owner = Browser(self)
                mail = owner.sign_up_and_get_email(_FIRST_PASSWORD)
                token = owner.open_link(mail).get_json()["session_token"]
                self.zitadel.fail_next("DELETE", _USER_PATH, refusal)
                with self.assertLogs(self.app.logger, "ERROR") as logs:
                    res = owner.client.post(
                        "/v1/auth/account/delete",
                        json={"confirm": "Delete"},
                        headers={"Authorization": f"Bearer {token}"},
                    )
                self.assertEqual(res.status_code, 200)
                self.assertIn("zitadel_user_delete_refused", "\n".join(logs.output))
