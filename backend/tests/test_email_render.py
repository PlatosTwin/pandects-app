import json
import os
import stat
import tempfile
import time
import unittest
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from unittest import mock

from flask import Flask
from werkzeug.exceptions import HTTPException

from backend.auth import email_runtime

_LINK_MARKER = "https://email-link.invalid/VERIFY_URL"


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class RenderReactEmailTemplateTests(unittest.TestCase):
    """Runs the real subprocess path with a shell script standing in for tsx."""

    def setUp(self) -> None:
        self.enterContext(mock.patch.dict(email_runtime._rendered_emails, clear=True))
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.emails_dir = Path(self._tmp.name)
        (self.emails_dir / "node_modules" / ".bin").mkdir(parents=True)
        (self.emails_dir / "scripts").mkdir()
        (self.emails_dir / "scripts" / "render-template.ts").touch()
        self.pid_file = self.emails_dir / "pids"
        patcher = mock.patch.object(
            email_runtime, "_emails_workspace_dir", return_value=self.emails_dir
        )
        _ = patcher.start()
        self.addCleanup(patcher.stop)
        app = Flask(__name__)
        ctx = app.app_context()
        ctx.push()
        self.addCleanup(ctx.pop)

    def _fake_tsx(self, body: str) -> None:
        tsx = self.emails_dir / "node_modules" / ".bin" / "tsx"
        _ = tsx.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        tsx.chmod(tsx.stat().st_mode | stat.S_IXUSR)

    @staticmethod
    def _echo_link(html: str, text: str) -> str:
        page = {"html": html.format(_LINK_MARKER), "text": text.format(_LINK_MARKER)}
        return f"echo '{json.dumps(page)}'"

    def _render(self) -> tuple[str, str]:
        return email_runtime.render_react_email_template(
            template_name="verify-email", props={"VERIFY_URL": "https://example.com/v"}
        )

    def _assert_503(self) -> None:
        with self.assertRaises(HTTPException) as caught:
            _ = self._render()
        self.assertEqual(caught.exception.code, 503)

    def test_render_returns_html_and_text_and_passes_props_on_stdin(self) -> None:
        stdin_file = self.emails_dir / "stdin"
        self._fake_tsx(
            f'cat > "{stdin_file}"\n'
            f'printf "\\n%s" "$2" >> "{stdin_file}"\n'
            + self._echo_link(" <html>{}</html> ", " {} ")
        )
        link = "https://example.com/v"
        self.assertEqual(self._render(), (f"<html>{link}</html>", link))
        self.assertEqual(
            stdin_file.read_text(encoding="utf-8").splitlines(),
            [
                json.dumps({"YEAR": str(datetime.now(timezone.utc).year), "VERIFY_URL": _LINK_MARKER}),
                "verify-email",
            ],
        )

    def test_the_second_email_of_a_kind_starts_no_process_and_has_its_own_link(self) -> None:
        self._fake_tsx(
            f'echo run >> "{self.pid_file}"\n'
            """echo '{"html": "<a href=\\"https://email-link.invalid/VERIFY_URL\\">x</a>","""
            """ "text": "Go to https://email-link.invalid/VERIFY_URL"}'"""
        )
        for code in ("one", 'two"><script>'):
            html, text = email_runtime.render_react_email_template(
                template_name="verify-email", props={"VERIFY_URL": f"https://example.com/v?a=1&code={code}"}
            )
            self.assertEqual(text, f"Go to https://example.com/v?a=1&code={code}")
            self.assertEqual(html, f'<a href="https://example.com/v?a=1&amp;code={escape(code)}">x</a>')
        self.assertEqual(self.pid_file.read_text(encoding="utf-8"), "run\n")

    def test_one_render_runs_at_a_time(self) -> None:
        self._fake_tsx(self._echo_link("<p>{}</p>", "{}"))
        with (
            mock.patch.object(email_runtime, "_EMAIL_RENDER_WAIT_SECONDS", 0.01),
            email_runtime._render_turn,
        ):
            self._assert_503()
        self.assertEqual(self._render(), ("<p>https://example.com/v</p>", "https://example.com/v"))

    def test_names_share_one_render_and_are_escaped(self) -> None:
        self._fake_tsx(
            f'echo run >> "{self.pid_file}"\n'
            """echo '{"html": "<p>Hi EMAILNAMEMARKER</p>", "text": "Hi EMAILNAMEMARKER"}'"""
        )
        for name in ("Ada", "O'Brien"):
            html, text = email_runtime.render_react_email_template(
                template_name="welcome", props={"NAME": name}
            )
            self.assertEqual((html, text), (f"<p>Hi {escape(name)}</p>", f"Hi {name}"))
        self.assertEqual(self.pid_file.read_text(encoding="utf-8"), "run\n")

    def test_other_text_and_a_new_year_each_get_their_own_render(self) -> None:
        self._fake_tsx(f'echo run >> "{self.pid_file}"\n' """echo '{"html": "<p>h</p>", "text": "t"}'""")

        def _render(title: str) -> None:
            _ = email_runtime.render_react_email_template(
                template_name="security-notice", props={"TITLE": title}
            )

        for title in ("One", "Two", "Two"):
            _render(title)
        with mock.patch.object(email_runtime, "datetime") as clock:
            clock.now.return_value = datetime(1999, 1, 1, tzinfo=timezone.utc)
            _render("Two")
        self.assertEqual(self.pid_file.read_text(encoding="utf-8"), "run\n" * 3)

    def test_a_template_that_leaves_out_a_link_aborts_with_503_every_time(self) -> None:
        for html, text in (("<p>{}</p>", "no link"), ("<p>no link</p>", "{}")):
            self._fake_tsx(self._echo_link(html, text))
            for _ in range(2):
                with self.assertLogs(level="ERROR") as logs:
                    self._assert_503()
                self.assertIn("does not show VERIFY_URL", logs.output[0])

    def test_a_renamed_link_does_not_get_the_earlier_render(self) -> None:
        self._fake_tsx(self._echo_link("<p>{}</p>", "{}"))
        _ = self._render()
        with self.assertRaises(HTTPException):
            _ = email_runtime.render_react_email_template(
                template_name="verify-email", props={"CONFIRM_URL": "https://example.com/v"}
            )

    def test_render_output_that_is_not_json_aborts_with_503(self) -> None:
        self._fake_tsx("echo '<html>old output</html>'")
        self._assert_503()

    def test_render_output_without_text_aborts_with_503(self) -> None:
        self._fake_tsx("""echo '{"html": "<html></html>"}'""")
        self._assert_503()

    def test_render_output_with_empty_html_aborts_with_503(self) -> None:
        self._fake_tsx("""echo '{"html": " ", "text": "t"}'""")
        self._assert_503()

    def test_render_failure_aborts_with_503(self) -> None:
        self._fake_tsx("echo broken >&2; exit 1")
        with self.assertRaises(HTTPException) as caught:
            _ = self._render()
        self.assertEqual(caught.exception.code, 503)

    def test_render_timeout_aborts_with_503_and_kills_the_process_group(self) -> None:
        # The child stands in for node and the esbuild service that tsx starts.
        self._fake_tsx(f'sleep 300 &\necho $! > "{self.pid_file}"\necho $$ >> "{self.pid_file}"\nsleep 300')
        with mock.patch.object(email_runtime, "EMAIL_RENDER_TIMEOUT_SECONDS", 1):
            with self.assertRaises(HTTPException) as caught:
                _ = self._render()
        self.assertEqual(caught.exception.code, 503)
        pids = [int(line) for line in self.pid_file.read_text(encoding="utf-8").split()]
        self.assertEqual(len(pids), 2)
        deadline = time.monotonic() + 5
        while any(_process_alive(pid) for pid in pids) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual([pid for pid in pids if _process_alive(pid)], [])


if __name__ == "__main__":
    _ = unittest.main()
