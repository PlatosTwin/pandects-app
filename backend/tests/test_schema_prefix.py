import os
import unittest
from unittest.mock import patch

os.environ.setdefault("SKIP_MAIN_DB_REFLECTION", "1")

from flask import Flask  # noqa: E402

from backend.models.main_db import schema_prefix  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
