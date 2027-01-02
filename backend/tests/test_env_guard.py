"""The test process reads no .env file and never connects to a real database."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dotenv
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from backend.tests.support import env as env_guard

# backend.app reads the env at import, so the env guard above comes first.
from backend.app import create_test_app

_SENTINEL = "dotenv-sentinel-4b1d"


class EnvGuardTests(unittest.TestCase):
    def test_dotenv_file_reaches_neither_env_nor_app_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dotenv_path = Path(tmp) / ".env"
            dotenv_path.write_text(
                f"DATABASE_URL=postgresql://u:{_SENTINEL}@{_SENTINEL}.invalid/auth\n"
                f"RESEND_API_KEY=re_{_SENTINEL}\n"
                f"ADMIN_NOTIFICATION_EMAIL=admin@{_SENTINEL}.invalid\n"
                f"CORS_ORIGINS=https://{_SENTINEL}.invalid\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ):
                # backend.app makes this same call at import.
                loaded = dotenv.load_dotenv(dotenv_path=dotenv_path)
                leaked_env = sorted(key for key, value in os.environ.items() if _SENTINEL in value)
                app = create_test_app(config_overrides={"SQLALCHEMY_BINDS": {"auth": "sqlite://"}})
                leaked_config = sorted(key for key, value in app.config.items() if _SENTINEL in str(value))
        self.assertFalse(loaded)
        self.assertEqual(leaked_env, [])
        self.assertEqual(leaked_config, [])

    def test_no_database_url_names_a_server(self) -> None:
        self.assertEqual(os.environ.get("PYTHON_DOTENV_DISABLED"), "1")
        for key in ("AUTH_DATABASE_URI", "DATABASE_URL", "MAIN_DATABASE_URI"):
            value = os.environ.get(key, "")
            with self.subTest(key=key):
                self.assertTrue(value == "" or value.startswith("sqlite"), value)

    def test_engines_refuse_non_sqlite_servers_before_the_driver_connects(self) -> None:
        for url in (
            "mysql+pymysql://root:password@guard-check.example:3306/pdx",
            "postgresql+psycopg2://user:secret@guard-check.example:5432/auth",
        ):
            engine = create_engine(url)
            with self.subTest(dialect=engine.dialect.name):
                with patch.object(
                    engine.dialect.loaded_dbapi, "connect", side_effect=AssertionError("driver connect was called")
                ):
                    with self.assertRaises(OperationalError) as err:
                        engine.connect()
                self.assertIn("backend tests never connect", str(err.exception))
            engine.dispose()

    def test_sqlite_engines_still_connect(self) -> None:
        engine = create_engine("sqlite://")
        with engine.connect() as conn:
            self.assertEqual(conn.exec_driver_sql("SELECT 1").scalar(), 1)
        engine.dispose()

    def test_guard_refuses_to_start_after_backend_app_was_imported(self) -> None:
        spec = importlib.util.spec_from_file_location("_env_guard_second_copy", env_guard.__file__)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ), self.assertRaises(RuntimeError) as err:
            spec.loader.exec_module(module)
        self.assertIn("backend.app", str(err.exception))


if __name__ == "__main__":
    unittest.main()
