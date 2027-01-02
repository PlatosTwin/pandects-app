"""The Resend send path: the request it builds and when it skips sending."""

import contextlib
import json
import os
import unittest
from datetime import datetime
from email.message import Message
from typing import ClassVar
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

from flask import Flask
from werkzeug.exceptions import ServiceUnavailable

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.auth import email_runtime
from backend.core.config import SUPPORT_CONTACT_EMAIL
from backend.services import notifications

_RESEND_ENV = {
    "RESEND_API_KEY": "re_test_key",
    "RESEND_FROM_EMAIL": "noreply@example.com",
    "RESEND_FROM_NAME": "Pandects",
}


class _Recorder:
    def __init__(self, error: Exception | None = None) -> None:
        self.requests: list[tuple[Request, float]] = []
        self.error = error

    def __call__(self, req: Request, *, timeout: float) -> bytes:
        self.requests.append((req, timeout))
        if self.error is not None:
            raise self.error
        return b"{}"


class ResendSendTests(unittest.TestCase):
    app: ClassVar[Flask]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.app = Flask(__name__)
        cls.app.testing = True

    def setUp(self) -> None:
        ctx = self.app.app_context()
        ctx.push()
        self.addCleanup(ctx.pop)

    def _send(self, recorder: _Recorder, env: dict[str, str], **kwargs) -> None:
        with patch.dict(os.environ, env), patch.object(email_runtime, "_urlopen_read_bytes", recorder):
            email_runtime.send_resend_html_email(to_email="to@example.com", **kwargs)

    def test_request_shape(self) -> None:
        recorder = _Recorder()
        with patch.object(email_runtime.uuid, "uuid4") as uuid4:
            uuid4.return_value.hex = "ref123"
            self._send(
                recorder,
                _RESEND_ENV,
                subject="Subject",
                html="<p>Hi</p>",
                text="Hi",
                scheduled_at="2026-01-01T00:00:00Z",
            )
        ((req, timeout),) = recorder.requests
        self.assertEqual(timeout, 15)
        self.assertEqual(req.full_url, "https://api.resend.com/emails")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(
            dict(req.header_items()),
            {
                "Authorization": "Bearer re_test_key",
                "Content-type": "application/json",
                "Accept": "application/json",
                "Idempotency-key": "ref123",
                "User-agent": "PandectsBackend/1.0 (+https://pandects.org)",
            },
        )
        assert isinstance(req.data, bytes)
        self.assertEqual(
            json.loads(req.data),
            {
                "from": "Pandects <noreply@example.com>",
                "to": ["to@example.com"],
                "subject": "Subject",
                "headers": {"X-Entity-Ref-ID": "ref123"},
                "reply_to": [SUPPORT_CONTACT_EMAIL],
                "scheduled_at": "2026-01-01T00:00:00Z",
                "text": "Hi",
                "html": "<p>Hi</p>",
            },
        )

    def test_the_existing_account_email_has_its_subject_and_links(self) -> None:
        recorder = _Recorder()
        env = {**_RESEND_ENV, "PUBLIC_FRONTEND_BASE_URL": "https://site.example.com/"}
        with (
            patch.dict(os.environ, env),
            patch.object(email_runtime, "_urlopen_read_bytes", recorder),
            patch.object(
                email_runtime, "render_react_email_template", return_value=("<p>h</p>", "t")
            ) as render,
        ):
            email_runtime.send_account_exists_email(to_email="to@example.com")
        self.assertEqual(render.call_args.kwargs["template_name"], "account-exists")
        props = render.call_args.kwargs["props"]
        self.assertEqual(props.keys(), {"LOGIN_URL", "RESET_URL"})
        self.assertEqual(props["LOGIN_URL"], "https://site.example.com/login")
        self.assertEqual(props["RESET_URL"], "https://site.example.com/reset-password")
        ((req, _timeout),) = recorder.requests
        assert isinstance(req.data, bytes)
        sent = json.loads(req.data)
        self.assertEqual(
            (sent["from"], sent["to"], sent["subject"], sent["html"], sent["text"]),
            ("Pandects <noreply@example.com>", ["to@example.com"], "You already have an account", "<p>h</p>", "t"),
        )

    def test_the_security_notice_has_its_text_and_link(self) -> None:
        recorder = _Recorder()
        env = {**_RESEND_ENV, "PUBLIC_FRONTEND_BASE_URL": "https://site.example.com/"}
        with (
            patch.dict(os.environ, env),
            patch.object(email_runtime, "_urlopen_read_bytes", recorder),
            patch.object(
                email_runtime, "render_react_email_template", return_value=("<p>h</p>", "t")
            ) as render,
        ):
            email_runtime.send_security_notice_email(
                to_email="to@example.com", title="Title", message="Message"
            )
        self.assertEqual(render.call_args.kwargs["template_name"], "security-notice")
        props = render.call_args.kwargs["props"]
        self.assertEqual(props.keys(), {"TITLE", "MESSAGE", "RESET_URL"})
        self.assertEqual(props["RESET_URL"], "https://site.example.com/reset-password")
        ((req, _timeout),) = recorder.requests
        assert isinstance(req.data, bytes)
        sent = json.loads(req.data)
        self.assertEqual((sent["to"], sent["subject"]), (["to@example.com"], "Title"))

    def test_optional_fields_are_left_out_when_blank(self) -> None:
        recorder = _Recorder()
        self._send(recorder, _RESEND_ENV, subject="S", html="<p>x</p>", text=" ")
        ((req, _timeout),) = recorder.requests
        assert isinstance(req.data, bytes)
        self.assertEqual(
            sorted(json.loads(req.data)), ["from", "headers", "html", "reply_to", "subject", "to"]
        )

    def test_missing_key_or_sender_skips_the_request(self) -> None:
        for missing in ("RESEND_API_KEY", "RESEND_FROM_EMAIL"):
            with self.subTest(missing=missing):
                recorder = _Recorder()
                with self.assertLogs(self.app.logger, level="WARNING") as logs:
                    self._send(recorder, {**_RESEND_ENV, missing: ""}, subject="S", html="<p>x</p>")
                self.assertEqual(recorder.requests, [])
                self.assertIn("Email send skipped", logs.output[0])

    def test_html_send_raises_delivery_errors(self) -> None:
        http_error = HTTPError("https://api.resend.com/emails", 422, "bad", Message(), None)
        for error in (http_error, URLError("down")):
            with self.subTest(error=type(error).__name__):
                with self.assertRaises(type(error)), self.assertLogs(self.app.logger, level="ERROR"):
                    self._send(_Recorder(error), _RESEND_ENV, subject="S", html="<p>x</p>")

    def test_a_background_send_tries_once_more_with_the_same_key(self) -> None:
        def _http(code: int) -> HTTPError:
            return HTTPError("https://api.resend.com/emails", code, "no", Message(), None)

        for error, tries in ((_http(429), 2), (_http(503), 2), (URLError("down"), 2), (_http(422), 1)):
            recorder = _Recorder(error)
            with (
                self.subTest(error=str(error)),
                patch.object(email_runtime.time, "sleep"),
                self.assertRaises(type(error)),
                self.assertLogs(self.app.logger, level="ERROR"),
            ):
                self._send(recorder, _RESEND_ENV, subject="S", html="<p>x</p>", retry=True)
            self.assertEqual(len(recorder.requests), tries)
            keys = {req.get_header("Idempotency-key") for req, _timeout in recorder.requests}
            self.assertEqual(len(keys), 1)
            self.assertLessEqual(sum(timeout for _req, timeout in recorder.requests), 20)

    def _auth_email(
        self, recorder: _Recorder, env: dict[str, str], url: str, to_email: str = "to@example.com"
    ) -> None:
        with (
            patch.dict(os.environ, env),
            patch.object(email_runtime, "_urlopen_read_bytes", recorder),
            patch.object(email_runtime, "render_react_email_template", return_value=("<p>h</p>", "t")),
        ):
            email_runtime.send_pandects_auth_email(
                notification_type="verify-email", to_email=to_email, action_url=url
            )

    def test_a_repeated_notification_is_the_same_message(self) -> None:
        recorder = _Recorder()
        for code in ("one", "one", "two"):
            self._auth_email(recorder, _RESEND_ENV, f"https://site.example.com/verify-email?code={code}")
        first, again, other = (req for req, _timeout in recorder.requests)
        self.assertEqual(first.get_header("Idempotency-key"), again.get_header("Idempotency-key"))
        self.assertEqual(first.data, again.data)
        self.assertNotEqual(first.get_header("Idempotency-key"), other.get_header("Idempotency-key"))

    def test_the_same_notification_to_two_people_is_two_messages(self) -> None:
        recorder = _Recorder()
        url = "https://site.example.com/verify-email?code=one"
        self._auth_email(recorder, _RESEND_ENV, url)
        self._auth_email(recorder, _RESEND_ENV, url, to_email="other@example.com")
        keys = {req.get_header("Idempotency-key") for req, _timeout in recorder.requests}
        self.assertEqual(len(keys), 2)

    def test_every_background_email_is_tried_again(self) -> None:
        env_vars = {**_RESEND_ENV, "PUBLIC_FRONTEND_BASE_URL": "https://site.example.com"}
        senders = {
            "account exists": lambda: email_runtime.send_account_exists_email(to_email="to@example.com"),
            "security notice": lambda: email_runtime.send_security_notice_email(
                to_email="to@example.com", title="Title", message="Message"
            ),
            "welcome": lambda: email_runtime.send_welcome_email(to_email="to@example.com", name="Ada"),
            "sign-up notice": lambda: notifications.send_signup_notification_email(
                new_user_email="new@example.com",
                provider="email",
                signed_up_at=datetime(2026, 1, 1),
            ),
        }
        for name, send in senders.items():
            recorder = _Recorder(URLError("down"))
            with (
                self.subTest(name),
                patch.dict(os.environ, env_vars),
                patch.object(email_runtime, "_urlopen_read_bytes", recorder),
                patch.object(email_runtime.time, "sleep"),
                patch.object(email_runtime, "render_react_email_template", return_value=("<p>h</p>", "t")),
                patch.object(notifications, "_run_in_background", lambda send_it: send_it()),
                self.assertLogs(self.app.logger, level="ERROR"),
                contextlib.suppress(URLError),
            ):
                send()
            self.assertEqual(len(recorder.requests), 2, name)

    def test_a_reply_to_an_issue_report_goes_to_the_reporter(self) -> None:
        recorder = _Recorder()
        with (
            patch.dict(os.environ, _RESEND_ENV),
            patch.object(email_runtime, "_urlopen_read_bytes", recorder),
        ):
            sent = notifications.send_flag_notification_email(
                user_email="reader@example.com",
                submitted_at=datetime(2026, 1, 1),
                source="reader",
                agreement_uuid="a1",
                section_uuid=None,
                message="Typo.",
                request_follow_up=True,
                issue_types=[],
            )
        self.assertTrue(sent)
        ((req, _timeout),) = recorder.requests
        assert isinstance(req.data, bytes)
        self.assertEqual(json.loads(req.data)["reply_to"], ["reader@example.com"])

    def test_an_account_email_that_cannot_be_sent_is_not_reported_as_sent(self) -> None:
        recorder = _Recorder()
        with self.assertRaises(ServiceUnavailable), self.assertLogs(self.app.logger, level="WARNING"):
            self._auth_email(recorder, {**_RESEND_ENV, "RESEND_API_KEY": ""}, "https://site.example.com/")
        self.assertEqual(recorder.requests, [])

    def test_text_send_logs_delivery_errors(self) -> None:
        recorder = _Recorder(URLError("down"))
        with (
            patch.dict(os.environ, _RESEND_ENV),
            patch.object(email_runtime, "_urlopen_read_bytes", recorder),
            self.assertLogs(self.app.logger, level="ERROR") as logs,
        ):
            email_runtime.send_resend_text_email(to_email="to@example.com", subject="S", text="body")
        self.assertEqual(len(recorder.requests), 1)
        self.assertIn("network error", logs.output[0])


if __name__ == "__main__":
    unittest.main()
