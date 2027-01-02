"""The props that the backend sends are the props that each email template declares.

The other backend tests replace the renderer, and the emails check renders with its
own copy of the names. So only this test sees a rename on one side.
"""

import re
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.auth import email_runtime

_EMAILS = Path(__file__).resolve().parents[2] / "emails"


class EmailTemplatePropsTests(unittest.TestCase):
    def _sent_props(self) -> dict[str, set[str]]:
        app = Flask(__name__)
        sent: dict[str, set[str]] = {}

        def _render(template_name: str, props: dict[str, str]) -> tuple[str, str]:
            sent[template_name] = set(props)
            page = " ".join(props.values())
            return page, page

        with (
            app.app_context(),
            patch.dict("os.environ", {"PUBLIC_FRONTEND_BASE_URL": "https://site.example.com"}),
            patch.dict(email_runtime._rendered_emails, clear=True),
            patch.object(email_runtime, "_run_email_render", _render),
            patch.object(email_runtime, "send_resend_html_email", return_value=True),
        ):
            for kind in ("verify-email", "reset-password"):
                email_runtime.send_pandects_auth_email(
                    notification_type=kind, to_email="to@example.com", action_url="https://a.test/"
                )
            email_runtime.send_account_exists_email(to_email="to@example.com")
            email_runtime.send_security_notice_email(
                to_email="to@example.com", title="Title", message="Message"
            )
            email_runtime.send_welcome_email(to_email="to@example.com", name="Ada")
        return sent

    def test_every_template_declares_what_the_backend_sends(self) -> None:
        declared: dict[str, set[str]] = {}
        for template in (_EMAILS / "emails").glob("*.tsx"):
            body = re.search(r"interface \w+Props \{(.*?)\n\}", template.read_text("utf-8"), re.S)
            assert body is not None, template.name
            declared[template.stem] = set(re.findall(r"^\s*(\w+)\??:", body[1], re.M))
        self.assertEqual(self._sent_props(), declared)

    def test_the_render_check_uses_the_same_names(self) -> None:
        cases = (_EMAILS / "scripts" / "check-render.ts").read_text("utf-8")
        cases = cases[cases.index("const CASES") : cases.index("const emailsDir")]
        checked = {
            name: set(re.findall(r"\b([A-Z][A-Z_]+):", body))
            for name, body in re.findall(r"^  '?([a-z-]+)'?: \{(.*?)\},$", cases, re.S | re.M)
        }
        self.assertEqual(self._sent_props(), checked)


if __name__ == "__main__":
    unittest.main()
