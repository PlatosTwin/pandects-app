import contextlib
import importlib.util
import io
import os
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

_SCRIPT = Path(__file__).resolve().parents[2] / "pg" / "nuke_auth_postgres.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("nuke_auth_postgres", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nuke = _load_script()


class NukeNormalizerTests(unittest.TestCase):
    def test_nuke_script_normalizer_pins_psycopg2(self) -> None:
        for raw in (
            "postgres://u:p@h:5432/db",
            "postgresql://u:p@h:5432/db",
            "  postgres://u:p@h/db?sslmode=disable  ",
        ):
            with self.subTest(raw=raw):
                uri = nuke._normalize_database_uri(raw)
                url = make_url(uri)
                self.assertEqual(url.drivername, "postgresql+psycopg2")
                self.assertEqual(url.query.get("connect_timeout"), "5")
                self.assertEqual(url.host, "h")
                self.assertEqual(url.database, "db")
                # Builds an engine without connecting; fails if the driver is missing.
                self.assertEqual(create_engine(uri).dialect.driver, "psycopg2")


class _FakeEngine:
    def __init__(self) -> None:
        self.statements: list[str] = []
        self.dialect = create_engine("postgresql+psycopg2://u:p@localhost/db").dialect

    @contextlib.contextmanager
    def begin(self):
        engine = self

        class _Conn:
            def execute(self, statement: object) -> None:
                engine.statements.append(str(statement))

        yield _Conn()


class _FakeInspector:
    def get_table_names(self, schema: str) -> list[str]:
        assert schema == "public"
        return ["auth_users", "alembic_version", "auth_sessions"]


class NukeGuardTests(unittest.TestCase):
    def _run(self, argv: list[str]) -> tuple[int, str, _FakeEngine, mock.Mock]:
        engine = _FakeEngine()
        create = mock.Mock(return_value=engine)
        out = io.StringIO()
        with (
            mock.patch.object(nuke, "create_engine", create),
            mock.patch.object(nuke, "inspect", return_value=_FakeInspector()),
            contextlib.redirect_stdout(out),
        ):
            code = nuke.main(argv)
        return code, out.getvalue(), engine, create

    def test_default_is_a_dry_run(self) -> None:
        code, out, engine, _ = self._run(["--uri", "postgres://u:p@localhost/db"])
        self.assertEqual(code, 0)
        self.assertIn("Dry run", out)
        self.assertIn("public.auth_users", out)
        self.assertNotIn("public.alembic_version", out)
        self.assertEqual(engine.statements, [])

    def test_dry_run_wins_over_yes(self) -> None:
        code, out, engine, _ = self._run(
            ["--uri", "postgres://u:p@localhost/db", "--yes", "--dry-run"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Dry run", out)
        self.assertEqual(engine.statements, [])

    def test_yes_on_localhost_truncates(self) -> None:
        for host in ("localhost", "127.0.0.1", "[::1]"):
            with self.subTest(host=host):
                code, _, engine, _ = self._run(["--uri", f"postgres://u:p@{host}/db", "--yes"])
                self.assertEqual(code, 0)
                self.assertEqual(len(engine.statements), 1)
                self.assertIn("TRUNCATE TABLE", engine.statements[0])
                self.assertIn("public.auth_users", engine.statements[0])

    def test_remote_host_is_refused_before_connecting(self) -> None:
        for extra in ([], ["--yes"], ["--confirm-host", "other.example.com", "--yes"]):
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(RuntimeError, "db.example.com"):
                    _ = self._run(["--uri", "postgres://u:p@db.example.com/db", *extra])

    def test_remote_host_is_refused_without_creating_an_engine(self) -> None:
        create = mock.Mock(side_effect=AssertionError("must not connect"))
        with mock.patch.object(nuke, "create_engine", create):
            with self.assertRaises(RuntimeError):
                _ = nuke.main(["--uri", "postgres://u:p@db.example.com/db", "--yes"])
        create.assert_not_called()

    def test_confirm_host_allows_a_remote_host(self) -> None:
        code, _, engine, _ = self._run(
            [
                "--uri",
                "postgres://u:p@db.example.com/db",
                "--confirm-host",
                "db.example.com",
                "--yes",
            ]
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(engine.statements), 1)

    def test_uri_is_required_and_env_is_ignored(self) -> None:
        env = {"AUTH_DATABASE_URI": "postgres://u:p@localhost/db", "DATABASE_URL": "postgres://u:p@localhost/db"}
        with mock.patch.dict(os.environ, env), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                _ = self._run(["--yes"])
        self.assertEqual(caught.exception.code, 2)

    def test_script_does_not_load_dotenv(self) -> None:
        self.assertNotIn("dotenv", _SCRIPT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    _ = unittest.main()
