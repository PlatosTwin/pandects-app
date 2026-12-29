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

from alembic import command  # noqa: E402
from alembic.autogenerate import compare_metadata  # noqa: E402
from alembic.config import Config  # noqa: E402
from alembic.runtime.migration import MigrationContext  # noqa: E402
from alembic.script import ScriptDirectory  # noqa: E402
from sqlalchemy import BigInteger, create_engine, inspect, text  # noqa: E402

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

    def test_hourly_byte_totals_can_cross_two_gib_without_losing_existing_usage(self) -> None:
        command.upgrade(Config(str(_ALEMBIC_INI)), "0003")
        engine = create_engine(self.db_uri)
        self.addCleanup(engine.dispose)
        with engine.begin() as conn:
            _ = conn.execute(text(
                "INSERT INTO auth_users (id, email, created_at) VALUES ('u', 'u@example.test', CURRENT_TIMESTAMP)"
            ))
            _ = conn.execute(text(
                "INSERT INTO api_keys (id, user_id, prefix, key_hash, created_at) "
                "VALUES ('k', 'u', 'test', 'test', CURRENT_TIMESTAMP)"
            ))
            _ = conn.execute(text(
                "INSERT INTO api_usage_hourly (api_key_id, hour, route, method, status_class, "
                "count, total_ms, max_ms, request_bytes, response_bytes) "
                "VALUES ('k', CURRENT_TIMESTAMP, '/v1/agreements', 'GET', 2, 100, 300, 5, 250, 2100000000)"
            ))

        _ = self._upgrade()
        schema = inspect(engine)
        for table in ("api_usage_hourly", "web_usage_hourly", "mcp_usage_hourly"):
            columns = {col["name"]: col for col in schema.get_columns(table)}
            for name in ("request_bytes", "response_bytes"):
                # SQLite stores 64-bit values even in INTEGER. Check the declared type too.
                self.assertIsInstance(columns[name]["type"], BigInteger)
                self.assertFalse(columns[name]["nullable"])
            self.assertTrue(schema.get_unique_constraints(table))
        with engine.begin() as conn:
            _ = conn.execute(text(
                "UPDATE api_usage_hourly SET count = count + 1, response_bytes = response_bytes + 100000000"
            ))
            row = conn.execute(text("SELECT count, request_bytes, response_bytes FROM api_usage_hourly")).one()
            self.assertEqual(tuple(row), (101, 250, 2_200_000_000))


if __name__ == "__main__":
    unittest.main()
