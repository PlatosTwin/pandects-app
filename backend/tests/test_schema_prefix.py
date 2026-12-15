import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SKIP_MAIN_DB_REFLECTION", "1")

from flask import Flask  # noqa: E402

from backend.core.config import configure_main_db  # noqa: E402
from backend.models.main_db import main_db_schema_from_env, schema_prefix  # noqa: E402


class SchemaPrefixTests(unittest.TestCase):
    def test_app_config_wins_inside_app_context(self) -> None:
        app = Flask(__name__)
        app.config["MAIN_DB_SCHEMA"] = " serving "
        with app.app_context(), patch.dict(os.environ, {"MAIN_DB_SCHEMA": "envschema"}):
            self.assertEqual(schema_prefix(), "serving.")

    def test_empty_or_non_string_config_gives_no_prefix(self) -> None:
        app = Flask(__name__)
        for value in ("", "   ", None, 5):
            app.config["MAIN_DB_SCHEMA"] = value
            with app.app_context():
                self.assertEqual(schema_prefix(), "", value)

    def test_missing_config_key_gives_no_prefix(self) -> None:
        app = Flask(__name__)
        with app.app_context():
            self.assertEqual(schema_prefix(), "")

    def test_env_is_used_outside_app_context(self) -> None:
        with patch.dict(os.environ, {"MAIN_DB_SCHEMA": " envschema "}):
            self.assertEqual(schema_prefix(), "envschema.")
        with patch.dict(os.environ, {"MAIN_DB_SCHEMA": ""}):
            self.assertEqual(schema_prefix(), "pdx.")


_BAD_SCHEMAS = ("pdx; DROP TABLE agreements", "pdx.x", "`pdx`", "pd x", "pdx-2", "pd\nx")


class SchemaNameValidationTests(unittest.TestCase):
    def test_plain_names_from_env_pass(self) -> None:
        for value, expected in (("pdx", "pdx"), (" pdx_2026 ", "pdx_2026"), ("", "pdx")):
            with patch.dict(os.environ, {"MAIN_DB_SCHEMA": value}):
                self.assertEqual(main_db_schema_from_env(), expected)

    def test_other_names_from_env_are_rejected(self) -> None:
        for value in _BAD_SCHEMAS:
            with self.subTest(value=value), patch.dict(os.environ, {"MAIN_DB_SCHEMA": value}):
                with self.assertRaises(RuntimeError):
                    _ = main_db_schema_from_env()

    def _configure(self, schema: object) -> Flask:
        app = Flask(__name__)
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite://"
        app.config["MAIN_DB_SCHEMA"] = schema
        configure_main_db(app)
        return app

    def test_configure_main_db_rejects_other_names(self) -> None:
        for value in _BAD_SCHEMAS:
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                _ = self._configure(value)

    def test_configure_main_db_skips_env_when_config_sets_the_schema(self) -> None:
        with patch.dict(os.environ, {"MAIN_DB_SCHEMA": "bad.env"}):
            app = self._configure("pdx")
        self.assertEqual(app.config["MAIN_DB_SCHEMA"], "pdx")

    def test_configure_main_db_keeps_plain_and_empty_names(self) -> None:
        for value in ("pdx", " serving ", ""):
            with self.subTest(value=value):
                app = self._configure(value)
                self.assertEqual(app.config["MAIN_DB_SCHEMA"], value)


if __name__ == "__main__":
    unittest.main()
