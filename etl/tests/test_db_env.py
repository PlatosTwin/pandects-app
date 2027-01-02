# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
"""Env-file loading and the one MARIADB_* to DBResource helper."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from etl.utils import db_env

_SETTINGS = {
    "MARIADB_USER": "user",
    "MARIADB_PASSWORD": "secret",
    "MARIADB_HOST": "127.0.0.1",
    "MARIADB_PORT": "3306",
    "MARIADB_DATABASE": "pdx",
}


class LoadEnvFileTests(unittest.TestCase):
    def test_loads_lines_and_keeps_values_already_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            _ = env_path.write_text(
                '# comment\nMARIADB_HOST=from-file\nMARIADB_USER="quoted"\n\nnot a setting\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"MARIADB_HOST": "from-shell"}, clear=True):
                self.assertTrue(db_env.load_env_file(env_path))
                self.assertEqual(os.environ["MARIADB_HOST"], "from-shell")
                self.assertEqual(os.environ["MARIADB_USER"], "quoted")

    def test_missing_file(self) -> None:
        missing = Path("/nonexistent/etl.env")
        self.assertFalse(db_env.load_env_file(missing))
        with self.assertRaisesRegex(FileNotFoundError, "etl.env"):
            _ = db_env.load_env_file(missing, required=True)


class DbResourceFromEnvTests(unittest.TestCase):
    def test_builds_the_resource_from_the_five_settings(self) -> None:
        with patch.dict(os.environ, _SETTINGS, clear=True):
            db = db_env.db_resource_from_env()
        self.assertEqual(
            (db.user, db.password, db.host, db.port, db.database),
            ("user", "secret", "127.0.0.1", "3306", "pdx"),
        )

    def test_names_every_missing_or_empty_setting(self) -> None:
        settings = {**_SETTINGS, "MARIADB_PASSWORD": ""}
        del settings["MARIADB_PORT"]
        with patch.dict(os.environ, settings, clear=True):
            with self.assertRaisesRegex(
                RuntimeError, r"^Missing database settings: MARIADB_PASSWORD, MARIADB_PORT\. Try again\.$"
            ):
                _ = db_env.db_resource_from_env(missing_hint=" Try again.")

    def test_build_engine_from_env_uses_the_resource_engine(self) -> None:
        with (
            patch.dict(os.environ, _SETTINGS, clear=True),
            patch.object(db_env, "load_env_file") as load,
            patch("etl.defs.resources.create_engine") as create_engine,
            patch("etl.defs.resources._restore_read_write_after_read_only_sessions"),
        ):
            runtime_db = db_env.build_engine_from_env()
        load.assert_called_once_with(db_env.ETL_ENV_PATH)
        self.assertIs(runtime_db.engine, create_engine.return_value)
        self.assertEqual(runtime_db.database, "pdx")
        self.assertEqual(create_engine.call_args.kwargs, {"pool_pre_ping": True, "pool_recycle": 3600})


if __name__ == "__main__":
    _ = unittest.main()
