import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from flask import Flask
from werkzeug.exceptions import HTTPException

from backend.auth import email_runtime


class RenderReactEmailTemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        emails_dir = Path(self._tmp.name)
        (emails_dir / "node_modules" / ".bin").mkdir(parents=True)
        (emails_dir / "node_modules" / ".bin" / "tsx").touch()
        (emails_dir / "scripts").mkdir()
        (emails_dir / "scripts" / "render-template.ts").touch()
        patcher = mock.patch.object(email_runtime, "_emails_workspace_dir", return_value=emails_dir)
        _ = patcher.start()
        self.addCleanup(patcher.stop)
        app = Flask(__name__)
        ctx = app.app_context()
        ctx.push()
        self.addCleanup(ctx.pop)

    def _render(self) -> str:
        return email_runtime.render_react_email_template(
            template_name="verify-email", props={"VERIFY_URL": "https://example.com/v"}
        )

    def test_render_passes_a_timeout(self) -> None:
        done = subprocess.CompletedProcess(args=[], returncode=0, stdout="<html></html>\n", stderr="")
        with mock.patch.object(email_runtime.subprocess, "run", return_value=done) as run:
            self.assertEqual(self._render(), "<html></html>")
        self.assertEqual(run.call_args.kwargs["timeout"], email_runtime.EMAIL_RENDER_TIMEOUT_SECONDS)

    def test_render_timeout_aborts_with_503(self) -> None:
        expired = subprocess.TimeoutExpired(cmd=["tsx"], timeout=20)
        with mock.patch.object(email_runtime.subprocess, "run", side_effect=expired):
            with self.assertRaises(HTTPException) as caught:
                _ = self._render()
        self.assertEqual(caught.exception.code, 503)


if __name__ == "__main__":
    _ = unittest.main()
