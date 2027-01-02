"""The Resend send path: the request it builds and when it skips sending."""

import json
from email.message import Message
import os
import unittest
from typing import ClassVar
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

from flask import Flask

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.auth import email_runtime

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
                reply_to="reply@example.com",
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
                "reply_to": ["reply@example.com"],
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
        self.assertEqual(props.keys(), {"LOGIN_URL", "RESET_URL", "YEAR"})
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
        self.assertEqual(props.keys(), {"TITLE", "MESSAGE", "RESET_URL", "YEAR"})
        self.assertEqual(props["RESET_URL"], "https://site.example.com/reset-password")
        ((req, _timeout),) = recorder.requests
        assert isinstance(req.data, bytes)
        sent = json.loads(req.data)
        self.assertEqual((sent["to"], sent["subject"]), (["to@example.com"], "Title"))

    def test_optional_fields_are_left_out_when_blank(self) -> None:
        recorder = _Recorder()
        self._send(recorder, _RESEND_ENV, subject="S", html="<p>x</p>", text=" ", reply_to=" ")
        ((req, _timeout),) = recorder.requests
        assert isinstance(req.data, bytes)
        self.assertEqual(
            sorted(json.loads(req.data)), ["from", "headers", "html", "subject", "to"]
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
