"""The auth Alembic migrations build the schema the auth models describe.

backend.init_auth_db and backend/migrations/env.py call load_dotenv on
backend/.env, which can name the production auth database. The env guard
(imported first) disables dotenv and refuses non-SQLite connections, and each
test points AUTH_DATABASE_URI at its own scratch SQLite file before it imports
or runs either module.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from alembic.autogenerate import compare_metadata  # noqa: E402
from alembic.config import Config  # noqa: E402
from alembic.runtime.migration import MigrationContext  # noqa: E402
from alembic.script import ScriptDirectory  # noqa: E402
from sqlalchemy import create_engine, inspect  # noqa: E402

_ALEMBIC_INI = Path(__file__).resolve().parents[1] / "alembic.ini"


class AuthMigrationTests(unittest.TestCase):
    db_uri: str = ""

    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory(prefix="pandects_auth_migrations_")
        self.addCleanup(scratch.cleanup)
        self.db_uri = f"sqlite:///{Path(scratch.name) / 'auth.sqlite'}"
        env_patch = patch.dict(os.environ, {"AUTH_DATABASE_URI": self.db_uri, "DATABASE_URL": ""})
        _ = env_patch.start()
        self.addCleanup(env_patch.stop)

    def _upgrade(self) -> str:
        from backend import init_auth_db

        return init_auth_db.upgrade_auth_db()

    def test_migrations_have_one_head(self) -> None:
        script = ScriptDirectory.from_config(Config(str(_ALEMBIC_INI)))
        self.assertEqual(len(script.get_heads()), 1)

    def test_expected_tables_are_the_auth_model_tables(self) -> None:
        from backend import init_auth_db
        from backend.extensions import db

        self.assertEqual(init_auth_db.EXPECTED_TABLES, set(db.metadatas["auth"].tables))
        self.assertIn("auth_users", init_auth_db.EXPECTED_TABLES)

    def test_upgrade_creates_every_auth_table(self) -> None:
        from backend import init_auth_db

        self.assertEqual(self._upgrade(), self.db_uri)
        engine = create_engine(self.db_uri)
        self.addCleanup(engine.dispose)
        tables = set(inspect(engine).get_table_names())
        self.assertLessEqual(set(init_auth_db.EXPECTED_TABLES), tables)

    def test_upgrade_fails_when_a_model_table_has_no_migration(self) -> None:
        from backend import init_auth_db

        with patch.object(
            init_auth_db, "EXPECTED_TABLES", init_auth_db.EXPECTED_TABLES | {"not_migrated"}
        ):
            with self.assertRaisesRegex(RuntimeError, "not_migrated"):
                _ = self._upgrade()

    def test_migrated_schema_matches_the_models(self) -> None:
        from backend.extensions import db

        _ = self._upgrade()
        engine = create_engine(self.db_uri)
        self.addCleanup(engine.dispose)
        with engine.connect() as connection:
            context = MigrationContext.configure(connection)
            diffs = compare_metadata(context, db.metadatas["auth"])
        self.assertEqual(diffs, [])


if __name__ == "__main__":
    unittest.main()
