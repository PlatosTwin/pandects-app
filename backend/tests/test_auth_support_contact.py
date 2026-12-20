"""Pin the support contact address in user-facing auth text."""

import uuid
from unittest.mock import patch

from itsdangerous import URLSafeTimedSerializer

from backend.tests.support.app_case import AuthDbTestCase

# backend.app reads the env at import, so the test support above comes first.
from backend.app import db
from backend.auth import email_runtime
from backend.core.config import SUPPORT_CONTACT_EMAIL
from backend.models.auth import AuthUser
from backend.routes.auth.website_auth import WebsiteAuthService

_LEGAL = {"legal": {"checked_at_ms": 1700000000000, "docs": ["tos", "privacy", "license"]}}


class SupportContactTests(AuthDbTestCase):
    def test_support_address_is_unchanged(self) -> None:
        self.assertEqual(SUPPORT_CONTACT_EMAIL, "nmbogdan@alumni.stanford.edu")

    def test_finalize_without_verification_email_names_the_contact(self) -> None:
        with self.app.app_context():
            user = AuthUser()
            user.email = f"unverified-{uuid.uuid4().hex}@example.com"
            user.password_hash = None
            db.session.add(user)
            db.session.commit()
            user_id = user.id
        cookie = URLSafeTimedSerializer(
            secret_key="test-auth-secret", salt="pandects-zitadel-pending-cookie"
        ).dumps({"user_id": user_id, "next": "/account"})
        self.client.set_cookie("pdcts_zitadel_pending", cookie, path="/v1/auth/zitadel/finalize")
        with patch.object(WebsiteAuthService, "send_email_verification_for_user", return_value=False):
            res = self.client.post("/v1/auth/zitadel/finalize", json=_LEGAL)
        self.assertEqual(res.status_code, 400)
        self.assertEqual(
            res.get_json()["message"],
            "We could not send a verification email for this account. "
            "To finish setting it up, please contact Nikita Bogdanov at "
            "nmbogdan [at] alumni [dot] stanford [dot] edu.",
        )

    def _auth_email(self, notification_type: str, code: str | None = None):
        with (
            self.app.app_context(),
            patch.object(
                email_runtime,
                "render_react_email_template",
                return_value=("<p>x</p>", "Rendered text"),
            ) as render,
            patch.object(email_runtime, "send_resend_html_email") as send,
        ):
            email_runtime.send_pandects_auth_email(
                notification_type=notification_type,
                to_email="to@example.com",
                action_url="https://pandects.org/act",
                code=code,
            )
        return render, send.call_args.kwargs

    def test_auth_emails_send_the_rendered_text(self) -> None:
        for notification_type, url_prop in (
            ("verify-email", "VERIFY_URL"),
            ("reset-password", "RESET_URL"),
        ):
            render, sent = self._auth_email(notification_type)
            self.assertEqual(render.call_args.kwargs["template_name"], notification_type)
            self.assertEqual(
                render.call_args.kwargs["props"][url_prop], "https://pandects.org/act"
            )
            self.assertEqual(sent["html"], "<p>x</p>")
            self.assertEqual(sent["text"], "Rendered text")

    def test_auth_email_text_keeps_the_verification_code(self) -> None:
        _, sent = self._auth_email("verify-email", code=" 123456 ")
        self.assertEqual(sent["text"], "Rendered text\n\nVerification code: 123456")

    def test_welcome_email_reply_to(self) -> None:
        with (
            self.app.app_context(),
            patch.object(
                email_runtime,
                "render_react_email_template",
                return_value=("<p>x</p>", "Rendered welcome"),
            ),
            patch.object(email_runtime, "send_resend_html_email") as send,
        ):
            email_runtime.send_welcome_email(to_email="to@example.com", name="Ada Lovelace")
        self.assertEqual(send.call_args.kwargs["reply_to"], "nmbogdan@alumni.stanford.edu")
        self.assertEqual(send.call_args.kwargs["text"], "Rendered welcome")
