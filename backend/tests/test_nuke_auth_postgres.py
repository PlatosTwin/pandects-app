import importlib.util
import unittest
from pathlib import Path
from types import ModuleType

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


if __name__ == "__main__":
    _ = unittest.main()
