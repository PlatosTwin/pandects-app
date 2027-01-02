import importlib.util
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.exc import NoSuchTableError, SAWarning
from sqlalchemy.pool import QueuePool

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
from backend.models.main_db import (
    REFLECTION_SOCKET_TIMEOUT_SECONDS,
    main_db_uri_from_env,
    reflection_connect_args,
)

_MAIN_DB_PATH = Path(__file__).resolve().parents[1] / "models" / "main_db.py"


def _load_main_db_module_isolated(module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, _MAIN_DB_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load backend/models/main_db.py for startup probe.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r"This declarative base already contains a class "
                r"with the same class name and module name as .*"
            ),
            category=SAWarning,
        )
        spec.loader.exec_module(module)
    _ = sys.modules.pop(module_name, None)
    return module


_TEMP_DB_PATHS: list[str] = []


def _sqlite_main_db_engine(*, include_section_text_search: bool):
    fallback = _load_main_db_module_isolated("_main_db_probe_fallback_schema")
    db_file = tempfile.NamedTemporaryFile(prefix="pandects_reflect_", suffix=".sqlite", delete=False)
    db_file.close()
    _TEMP_DB_PATHS.append(db_file.name)
    engine = create_engine(
        f"sqlite:///{db_file.name}",
        execution_options={"schema_translate_map": {fallback.MAIN_SCHEMA_TOKEN: None}},
    )
    tables = [
        table
        for table in fallback.metadata.sorted_tables
        if include_section_text_search or table.name != "section_text_search"
    ]
    fallback.metadata.create_all(engine, tables=tables)
    return engine


def _load_reflected_main_db(module_name: str, engine):
    with patch.dict(
        os.environ,
        {
            "ENABLE_MAIN_DB_REFLECTION": "1",
            "SKIP_MAIN_DB_REFLECTION": "0",
            "MAIN_DATABASE_URI": str(engine.url),
        },
        clear=False,
    ), patch("sqlalchemy.create_engine", return_value=engine):
        return _load_main_db_module_isolated(module_name)


class MainDbStartupTests(unittest.TestCase):
    def test_missing_section_text_search_table_boots_with_text_search_unavailable(self):
        engine = _sqlite_main_db_engine(include_section_text_search=False)
        module_name = "_main_db_probe_missing_text_search"

        with self.assertLogs(module_name, level="WARNING") as logs:
            mod = _load_reflected_main_db(module_name, engine)

        self.assertIs(mod.engine, engine)
        self.assertFalse(mod.SECTION_TEXT_SEARCH_AVAILABLE)
        self.assertIsNone(mod.SectionTextSearch)
        self.assertEqual(mod.LatestSectionsSearch.__table__.name, "latest_sections_search")
        self.assertEqual(mod.Sections.__table__.name, "sections")
        self.assertEqual(len(logs.output), 1)
        self.assertIn("section_text_search table is missing", logs.output[0])

    def test_empty_section_text_search_table_warns_but_stays_available(self):
        engine = _sqlite_main_db_engine(include_section_text_search=True)
        module_name = "_main_db_probe_empty_text_search"

        with self.assertLogs(module_name, level="WARNING") as logs:
            mod = _load_reflected_main_db(module_name, engine)

        self.assertTrue(mod.SECTION_TEXT_SEARCH_AVAILABLE)
        self.assertIsNotNone(mod.SectionTextSearch)
        self.assertEqual(mod.SectionTextSearch.__table__.name, "section_text_search")
        self.assertEqual(len(logs.output), 1)
        self.assertIn("section_text_search table is empty", logs.output[0])

    def test_static_fallback_always_exposes_section_text_search(self):
        mod = _load_main_db_module_isolated("_main_db_probe_fallback_text_search")
        self.assertTrue(mod.SECTION_TEXT_SEARCH_AVAILABLE)
        self.assertIsNotNone(mod.SectionTextSearch)

    def test_reflection_enabled_missing_env_vars_fails_fast(self):
        with patch.dict(
            os.environ,
            {
                "ENABLE_MAIN_DB_REFLECTION": "1",
                "SKIP_MAIN_DB_REFLECTION": "0",
                "MAIN_DATABASE_URI": "",
                "MARIADB_USER": "",
                "MARIADB_PASSWORD": "",
                "MARIADB_HOST": "",
                "MARIADB_DATABASE": "",
            },
            clear=False,
        ):
            with self.assertRaises(RuntimeError) as err:
                _ = _load_main_db_module_isolated("_main_db_probe_missing_env")
        message = str(err.exception)
        self.assertIn("MAIN_DATABASE_URI", message)
        self.assertIn("MARIADB_USER", message)
        self.assertIn("MARIADB_PASSWORD", message)
        self.assertIn("MARIADB_HOST", message)
        self.assertIn("MARIADB_DATABASE", message)

    def test_reflection_disabled_does_not_require_mariadb_env_on_import(self):
        with patch.dict(
            os.environ,
            {
                "ENABLE_MAIN_DB_REFLECTION": "0",
                "SKIP_MAIN_DB_REFLECTION": "1",
                "MAIN_DATABASE_URI": "",
                "MARIADB_USER": "",
                "MARIADB_PASSWORD": "",
                "MARIADB_HOST": "",
                "MARIADB_DATABASE": "",
            },
            clear=False,
        ):
            mod = _load_main_db_module_isolated("_main_db_probe_no_reflection")
            self.assertFalse(mod.ENABLE_MAIN_DB_REFLECTION)
            self.assertTrue(mod.SKIP_MAIN_DB_REFLECTION)
            self.assertIsNone(mod.engine)


    def test_reflection_closes_its_engine_pool(self):
        engine = _sqlite_main_db_engine(include_section_text_search=True)
        mod = _load_reflected_main_db("_main_db_probe_dispose", engine)
        self.assertIs(mod.engine, engine)
        pool = engine.pool
        assert isinstance(pool, QueuePool)
        self.assertEqual(pool.checkedin(), 0)

    def test_reflection_bounds_its_socket_waits_on_mariadb(self):
        # A machine that boots while the database is stalled must not wait in a
        # socket read forever (the 2026-12-21 stall left request threads that way).
        engine = _sqlite_main_db_engine(include_section_text_search=True)
        with patch.dict(
            os.environ,
            {
                "ENABLE_MAIN_DB_REFLECTION": "1",
                "SKIP_MAIN_DB_REFLECTION": "0",
                "MAIN_DATABASE_URI": "mysql+pymysql://reader:secret@db.invalid:3306/pdx",
            },
            clear=False,
        ), patch("sqlalchemy.create_engine", return_value=engine) as create:
            mod = _load_main_db_module_isolated("_main_db_probe_socket_timeouts")
        connect_args = create.call_args.kwargs["connect_args"]
        self.assertEqual(
            connect_args,
            {
                "read_timeout": mod.REFLECTION_SOCKET_TIMEOUT_SECONDS,
                "write_timeout": mod.REFLECTION_SOCKET_TIMEOUT_SECONDS,
            },
        )

    def test_reflection_socket_timeout_matches_the_request_engine(self):
        from backend.core import config as core_config

        self.assertEqual(
            reflection_connect_args("mariadb+pymysql://u:p@h/pdx")["read_timeout"],
            core_config._DB_SOCKET_TIMEOUT_SECONDS,
        )
        self.assertEqual(
            REFLECTION_SOCKET_TIMEOUT_SECONDS, core_config._DB_SOCKET_TIMEOUT_SECONDS
        )

    def test_reflection_passes_no_socket_timeouts_to_other_drivers(self):
        # sqlite3.connect rejects read_timeout and write_timeout.
        self.assertEqual(reflection_connect_args("sqlite:///:memory:"), {})

    def test_missing_required_table_fails_at_import(self):
        engine = _sqlite_main_db_engine(include_section_text_search=True)
        with engine.begin() as conn:
            _ = conn.exec_driver_sql("DROP TABLE clauses")
        with self.assertRaises(NoSuchTableError):
            _ = _load_reflected_main_db("_main_db_probe_missing_clauses", engine)

    def test_test_mode_tables_match_model_annotations(self):
        # The test-mode tables stand in for the reflected schema. Each model lists the
        # columns the code reads, so a stub column must be one of them and the reverse.
        mod = _load_main_db_module_isolated("_main_db_probe_stub_columns")
        models = [
            mod.Agreements,
            mod.AgreementCounsel,
            mod.Clauses,
            mod.Counsel,
            mod.LatestSectionsSearch,
            mod.LatestSectionsSearchStandardId,
            mod.NaicsSector,
            mod.NaicsSubSector,
            mod.ReaderIndex,
            mod.Sections,
            mod.SectionTextSearch,
            mod.TaxClauseAssignment,
            mod.TaxClauseTaxonomyL1,
            mod.TaxClauseTaxonomyL2,
            mod.TaxClauseTaxonomyL3,
            mod.TaxonomyL1,
            mod.TaxonomyL2,
            mod.TaxonomyL3,
            mod.XML,
        ]
        self.assertEqual(
            {model.__table__.name for model in models},
            {table.name for table in mod.metadata.tables.values()},
        )
        # Declarative models reserve the attribute name "metadata".
        unannotated = {"agreements": {"metadata"}}
        for model in models:
            table = model.__table__
            with self.subTest(table=table.name):
                self.assertEqual(
                    set(table.c.keys()) - unannotated.get(table.name, set()),
                    set(model.__dict__.get("__annotations__", {})),
                )


class MainDbUriTests(unittest.TestCase):
    def _uri(self, **env: str) -> str:
        values = {
            "MAIN_DATABASE_URI": "",
            "MARIADB_USER": "panda",
            "MARIADB_PASSWORD": "unused",
            "MARIADB_HOST": "db.invalid",
            "MARIADB_DATABASE": "pdx",
            "MARIADB_PORT": "",
        }
        values.update(env)
        with patch.dict(os.environ, values):
            return main_db_uri_from_env()

    def test_password_with_url_characters_round_trips(self):
        password = "p@ss:w/rd#?&="
        url = make_url(self._uri(MARIADB_PASSWORD=password))
        self.assertEqual(url.drivername, "mysql+pymysql")
        self.assertEqual(url.username, "panda")
        self.assertEqual(url.password, password)
        self.assertEqual(url.host, "db.invalid")
        self.assertEqual(url.port, 3306)
        self.assertEqual(url.database, "pdx")

    def test_percent_escapes_in_user_and_password_are_decoded_as_before(self):
        url = make_url(self._uri(MARIADB_USER="pan%64a", MARIADB_PASSWORD="a%40b"))
        self.assertEqual(url.username, "panda")
        self.assertEqual(url.password, "a@b")

    def test_non_numeric_port_names_the_variable(self):
        with self.assertRaisesRegex(ValueError, "MARIADB_PORT"):
            _ = self._uri(MARIADB_PORT="33o6")

    def test_plain_credentials_give_the_same_uri_as_before(self):
        self.assertEqual(
            self._uri(MARIADB_PASSWORD="secret"),
            "mysql+pymysql://panda:secret@db.invalid:3306/pdx",
        )

    def test_mariadb_port_is_honored(self):
        self.assertEqual(make_url(self._uri(MARIADB_PORT="3307")).port, 3307)

    def test_main_database_uri_without_pymysql_driver_uses_pymysql(self):
        query = "?charset=utf8mb4&ssl_ca=%2Fetc%2Fca.pem"
        cases = {
            f"mysql://u:p%40w@h:3307/pdx{query}": "mysql+pymysql",
            f"mysql+mysqldb://u:p%40w@h:3307/pdx{query}": "mysql+pymysql",
            f"mariadb://u:p%40w@h:3307/pdx{query}": "mariadb+pymysql",
            f"mariadb+mysqldb://u:p%40w@h:3307/pdx{query}": "mariadb+pymysql",
        }
        for raw, drivername in cases.items():
            with self.subTest(raw=raw):
                with self.assertLogs("backend.models.main_db", level="WARNING") as logs:
                    url = make_url(self._uri(MAIN_DATABASE_URI=raw))
                self.assertEqual(url.drivername, drivername)
                self.assertEqual(url.password, "p@w")
                self.assertEqual((url.host, url.port, url.database), ("h", 3307, "pdx"))
                self.assertEqual(dict(url.query), {"charset": "utf8mb4", "ssl_ca": "/etc/ca.pem"})
                self.assertNotIn("p@w", logs.output[0])
                self.assertNotIn("p%40w", logs.output[0])

    def test_main_database_uri_with_another_driver_is_unchanged(self):
        for raw in (
            "mysql+pymysql://u:p%40w@h:3307/pdx?charset=utf8mb4",
            "mariadb+pymysql://u:p@h/pdx",
            "sqlite:////tmp/main.sqlite",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self._uri(MAIN_DATABASE_URI=raw), raw)


def tearDownModule() -> None:
    while _TEMP_DB_PATHS:
        os.unlink(_TEMP_DB_PATHS.pop())


if __name__ == "__main__":
    unittest.main()
