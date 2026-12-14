import contextlib
import importlib.util
import io
import os
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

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


class _FakeResult:
    def __init__(self, row: tuple[object, ...]) -> None:
        self._row = row

    def one(self) -> tuple[object, ...]:
        return self._row

    def scalar_one(self) -> object:
        return self._row[0]


class _FakeConn:
    def __init__(self, engine: "_FakeEngine") -> None:
        self._engine = engine

    def execute(self, statement: object) -> _FakeResult:
        sql = str(statement)
        self._engine.statements.append(sql)
        if "inet_server_addr" in sql:
            return _FakeResult(("127.0.0.1/32", 5432, self._engine.database, "17.2"))
        if sql.startswith("SELECT count(*)"):
            return _FakeResult((3,))
        return _FakeResult(())


class _FakeEngine:
    def __init__(self, database: str = "auth") -> None:
        self.database = database
        self.statements: list[str] = []
        self.dialect = create_engine("postgresql+psycopg2://u:p@localhost/db").dialect

    @contextlib.contextmanager
    def begin(self):
        yield _FakeConn(self)

    @property
    def truncates(self) -> list[str]:
        return [sql for sql in self.statements if sql.startswith("TRUNCATE")]


class _FakeInspector:
    def get_table_names(self, schema: str) -> list[str]:
        assert schema == "public"
        return ["auth_users", "alembic_version", "auth_sessions"]


_REAL = ["--yes", "--confirm-database", "auth"]

# Each of these must be refused before any engine is created, even on a real run.
_REFUSED: list[tuple[str, list[str]]] = [
    ("postgres://u:p@localhost/auth?host=prod.flycast", []),
    ("postgres://u:p@localhost/auth?hostaddr=203.0.113.9", []),
    ("postgres://u:p@localhost/auth?host=localhost&host=prod.flycast", []),
    ("postgres://u:p@/auth?host=prod.flycast", ["--confirm-host", ""]),
    ("postgres://u:p@/auth?host=prod.flycast", []),
    ("postgres://u:p@/auth?host=prod.flycast", ["--unix-socket"]),
    ("postgres://u@localhost/auth?service=prod", []),
    ("postgres://u@localhost/auth?passfile=/tmp/x", []),
    ("postgres://u@localhost/auth?options=-csearch_path%3Dx", []),
    ("postgres://u:s3cr@t@localhost/auth", []),
    ("postgres://u:s3cr@t@prod.flycast/auth", ["--confirm-host", "t@prod.flycast"]),
    ("postgres://u:p@localhost./auth", []),
    ("postgres://u:p@localhost.evil.example/auth", []),
    ("postgres://u:p@127.0.0.1.nip.io/auth", []),
    ("postgres://u:p@pandects-pg.flycast/auth", []),
    ("postgres://u:p@pandects-pg.internal/auth", []),
    ("postgres://u:p@%6Cocalhost/auth", []),
    ("postgres://u:p@%6Cocalhost/auth", ["--confirm-host", "%6Cocalhost"]),
    ("postgres://u:p@localhost,prod.flycast/auth", []),
    ("postgres://u:p@localhost:5432,prod.flycast:5432/auth", []),
    ("postgres://u:p@[2001:db8::1]/auth", []),
    ("postgres://u:p@db.example.com/auth", []),
    ("postgres://u:p@db.example.com/auth", ["--confirm-host", "other.example.com"]),
    ("postgres://u:p@db.example.com/auth", ["--confirm-host", ""]),
    ("postgres://u:p@/auth", []),
    ("postgres://u:p@localhost/auth", ["--unix-socket"]),
    ("mysql://u:p@localhost/auth", []),
]

# Each of these must pass the guard; the value is the host psycopg2 gets.
_ALLOWED: list[tuple[str, list[str], str | None]] = [
    ("postgres://u:p@localhost/auth", [], "localhost"),
    ("postgres://u:p@LOCALHOST/auth", [], "LOCALHOST"),
    ("postgres://u:p@127.0.0.1:5433/auth", [], "127.0.0.1"),
    ("postgres://u:p@[::1]/auth", [], "::1"),
    ("postgres://u:p@[::1]:5433/auth", [], "::1"),
    ("postgres://u%40x:p%40y@localhost/auth", [], "localhost"),
    ("postgres://u:p@localhost/auth?sslmode=require&application_name=wipe", [], "localhost"),
    ("postgres://u:p@/auth", ["--unix-socket"], None),
    ("postgres://u:p@db.example.com/auth", ["--confirm-host", "db.example.com"], "db.example.com"),
]


class NukeGuardTests(unittest.TestCase):
    def _run(
        self, argv: list[str], *, database: str = "auth"
    ) -> tuple[int, str, _FakeEngine, mock.Mock]:
        engine = _FakeEngine(database)
        create = mock.Mock(return_value=engine)
        out = io.StringIO()
        with (
            mock.patch.object(nuke, "create_engine", create),
            mock.patch.object(nuke, "inspect", return_value=_FakeInspector()),
            contextlib.redirect_stdout(out),
        ):
            code = nuke.main(argv)
        return code, out.getvalue(), engine, create

    def test_refused_targets_never_create_an_engine(self) -> None:
        for uri, extra in _REFUSED:
            for mode in ([], _REAL):
                with self.subTest(uri=uri, extra=extra, mode=mode):
                    create = mock.Mock(side_effect=AssertionError("must not connect"))
                    with mock.patch.object(nuke, "create_engine", create):
                        with self.assertRaises(RuntimeError) as caught:
                            _ = nuke.main(["--uri", uri, *extra, *mode])
                    create.assert_not_called()
                    message = str(caught.exception)
                    self.assertNotIn("s3cr", message)
                    self.assertNotIn("t@", message)

    def test_allowed_targets_reach_the_expected_host(self) -> None:
        for uri, extra, host in _ALLOWED:
            with self.subTest(uri=uri, extra=extra):
                url, params = nuke._resolve_target(
                    nuke._normalize_database_uri(uri),
                    confirm_host=extra[1] if extra[:1] == ["--confirm-host"] else None,
                    unix_socket="--unix-socket" in extra,
                )
                self.assertEqual(params.get("host"), host)
                code, _, engine, create = self._run(["--uri", uri, *extra, *_REAL])
                self.assertEqual(code, 0)
                self.assertEqual(len(engine.truncates), 1)
                self.assertEqual(create.call_args.args[0].host, url.host)

    def test_libpq_target_env_vars_are_cleared_before_connecting(self) -> None:
        env = {name: "prod.flycast" for name in nuke._LIBPQ_TARGET_ENV_VARS}
        with mock.patch.dict(os.environ, env):
            seen: dict[str, str | None] = {}

            def _create(_url: object) -> _FakeEngine:
                for name in nuke._LIBPQ_TARGET_ENV_VARS:
                    seen[name] = os.environ.get(name)
                return _FakeEngine()

            with (
                mock.patch.object(nuke, "create_engine", side_effect=_create),
                mock.patch.object(nuke, "inspect", return_value=_FakeInspector()),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                _ = nuke.main(["--uri", "postgres://u:p@localhost/auth"])
        self.assertEqual(set(seen), set(nuke._LIBPQ_TARGET_ENV_VARS))
        self.assertTrue(all(value is None for value in seen.values()))

    def test_default_is_a_dry_run_that_shows_the_server(self) -> None:
        code, out, engine, _ = self._run(["--uri", "postgres://u:p@localhost/auth"])
        self.assertEqual(code, 0)
        self.assertIn("Dry run", out)
        self.assertIn("Server address: 127.0.0.1/32, port 5432", out)
        self.assertIn("Database: auth", out)
        self.assertIn("Server version: 17.2", out)
        self.assertIn("Rows in public.auth_users: 3", out)
        self.assertIn("public.auth_users", out)
        self.assertNotIn("public.alembic_version", out)
        self.assertIn("--confirm-database auth", out)
        self.assertNotIn(":p@", out)
        self.assertEqual(engine.truncates, [])

    def test_dry_run_wins_over_yes(self) -> None:
        code, out, engine, _ = self._run(
            ["--uri", "postgres://u:p@localhost/auth", "--yes", "--dry-run"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Dry run", out)
        self.assertEqual(engine.truncates, [])

    def test_yes_needs_confirm_database_before_connecting(self) -> None:
        for extra in ([], ["--confirm-database", ""]):
            with self.subTest(extra=extra):
                create = mock.Mock(side_effect=AssertionError("must not connect"))
                with mock.patch.object(nuke, "create_engine", create):
                    with self.assertRaisesRegex(RuntimeError, "confirm-database"):
                        _ = nuke.main(["--uri", "postgres://u:p@localhost/auth", "--yes", *extra])
                create.assert_not_called()

    def test_wrong_confirm_database_writes_nothing(self) -> None:
        engine = _FakeEngine("pandects_prod")
        with (
            mock.patch.object(nuke, "create_engine", return_value=engine),
            mock.patch.object(nuke, "inspect", return_value=_FakeInspector()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(RuntimeError):
                _ = nuke.main(["--uri", "postgres://u:p@localhost/auth", *_REAL])
        self.assertEqual(engine.truncates, [])

    def test_password_prompt_sets_the_password(self) -> None:
        with mock.patch.object(nuke.getpass, "getpass", return_value="typed-secret"):
            _, out, _, create = self._run(["--uri", "postgres://u@localhost/auth", "--password-prompt"])
        self.assertEqual(create.call_args.args[0].password, "typed-secret")
        self.assertNotIn("typed-secret", out)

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
