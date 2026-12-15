# pyright: reportAny=false
import os
import sqlite3
import unittest
from collections.abc import Generator
from contextlib import contextmanager
from enum import Enum
from typing import Any, cast
from unittest.mock import patch

import dagster as dg
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import URL, Engine, make_url
from sqlalchemy.pool import QueuePool

from etl.defs.resources import (
    _restore_read_write_after_read_only_sessions,  # pyright: ignore[reportPrivateUsage]
    AIRepairAttemptPriority,
    DBResource,
    PipelineConfig,
    QueueRunMode,
    TaggingModel,
    TaxonomyMode,
    get_resources,
    load_pipeline_config,
)


@contextmanager
def _sqlite_create_engine() -> Generator[list[tuple[object, dict[str, object]]]]:
    """Record what `get_engine` passes to `create_engine` and return a sqlite engine.

    The tests then need no MariaDB driver, and the listeners attach to a real engine.
    """
    calls: list[tuple[object, dict[str, object]]] = []

    def fake_create_engine(url: object, **kwargs: object) -> Engine:
        calls.append((url, kwargs))
        return create_engine("sqlite://")

    with patch("etl.defs.resources.create_engine", side_effect=fake_create_engine):
        yield calls


def _no_listeners() -> Any:
    """Skip the event listeners, which a mocked engine cannot take."""
    return patch("etl.defs.resources._restore_read_write_after_read_only_sessions")


class DBResourceTests(unittest.TestCase):
    def _db(self, password: str = "password") -> DBResource:
        return DBResource(
            host="127.0.0.1",
            port="3306",
            user="user",
            password=password,
            database="pdx",
        )

    def test_get_engine_enables_stale_connection_protection(self) -> None:
        with patch("etl.defs.resources.create_engine") as mock_create_engine, _no_listeners():
            _ = self._db().get_engine()

        mock_create_engine.assert_called_once()
        self.assertEqual(
            mock_create_engine.call_args.kwargs,
            {"pool_pre_ping": True, "pool_recycle": 3600},
        )

    def test_get_engine_keeps_special_characters_in_password(self) -> None:
        with _sqlite_create_engine() as calls:
            _ = self._db(password="p@ss/w:rd%1").get_engine()

        self.assertEqual(len(calls), 1)
        url = cast(URL, calls[0][0])
        self.assertIsInstance(url, URL)
        self.assertEqual(url.drivername, "mariadb+mysqldb")
        self.assertEqual(url.username, "user")
        self.assertEqual(url.password, "p@ss/w:rd%1")
        self.assertEqual(url.host, "127.0.0.1")
        self.assertEqual(url.port, 3306)
        self.assertEqual(url.database, "pdx")
        # The rendered string parses back to the same password.
        reparsed = make_url(url.render_as_string(hide_password=False))
        self.assertEqual(reparsed.password, "p@ss/w:rd%1")
        self.assertEqual(reparsed.host, "127.0.0.1")
        self.assertEqual(reparsed.database, "pdx")

    def test_get_engine_returns_one_engine_per_resource(self) -> None:
        db = self._db()

        with patch("etl.defs.resources.create_engine") as mock_create_engine, _no_listeners():
            first = db.get_engine()
            second = db.get_engine()

        self.assertIs(first, second)
        mock_create_engine.assert_called_once()

    def test_get_engine_rejects_a_database_name_that_is_not_a_plain_sql_name(self) -> None:
        for database in ("pdx; DROP TABLE agreements", "pdx-staging", "", "1pdx"):
            with self.subTest(database=database):
                db = DBResource(host="127.0.0.1", port="3306", user="u", password="p", database=database)
                with patch("etl.defs.resources.create_engine") as mock_create_engine:
                    with self.assertRaisesRegex(ValueError, "Invalid schema name"):
                        _ = db.get_engine()
                mock_create_engine.assert_not_called()

    def _db_at(self, host: str) -> DBResource:
        return DBResource(host=host, port="3306", user="u", password="p", database="pdx")

    def test_get_engine_accepts_local_hosts_without_any_setting(self) -> None:
        for host in ("127.0.0.1", "localhost", "LOCALHOST", "::1", "[::1]", "localhost ."):
            with self.subTest(host=host):
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch("etl.defs.resources.create_engine") as mock_create_engine,
                    _no_listeners(),
                ):
                    _ = self._db_at(host).get_engine()
                mock_create_engine.assert_called_once()

    def test_get_engine_refuses_a_host_that_is_not_local(self) -> None:
        for host in ("db.example.com", "10.0.0.5", "pandects-db.fly.dev"):
            with self.subTest(host=host):
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch("etl.defs.resources.create_engine") as mock_create_engine,
                ):
                    with self.assertRaisesRegex(ValueError, "not local.*ETL_ALLOWED_DB_HOSTS"):
                        _ = self._db_at(host).get_engine()
                mock_create_engine.assert_not_called()

    def test_get_engine_accepts_a_host_listed_in_the_setting(self) -> None:
        with (
            patch.dict(os.environ, {"ETL_ALLOWED_DB_HOSTS": " other.example , db.Example.com "}, clear=True),
            patch("etl.defs.resources.create_engine") as mock_create_engine,
            _no_listeners(),
        ):
            _ = self._db_at("DB.example.com").get_engine()
        mock_create_engine.assert_called_once()

    def test_get_engine_always_refuses_fly_private_network_hosts(self) -> None:
        for host in ("pandects-db.flycast", "pandects-db.internal", "PANDECTS-DB.FLYCAST."):
            with self.subTest(host=host):
                with (
                    patch.dict(os.environ, {"ETL_ALLOWED_DB_HOSTS": host}, clear=True),
                    patch("etl.defs.resources.create_engine") as mock_create_engine,
                ):
                    with self.assertRaisesRegex(ValueError, "Fly private network"):
                        _ = self._db_at(host).get_engine()
                mock_create_engine.assert_not_called()

    def test_get_engine_logs_the_target_once(self) -> None:
        db = self._db()
        with (
            patch("etl.defs.resources.create_engine"),
            _no_listeners(),
            self.assertLogs("etl.defs.resources", level="WARNING") as logs,
        ):
            _ = db.get_engine()
            _ = db.get_engine()
        self.assertEqual(logs.output, ["WARNING:etl.defs.resources:ETL database: 127.0.0.1:3306/pdx"])

    def test_teardown_disposes_the_engine(self) -> None:
        db = self._db()

        with patch("etl.defs.resources.create_engine") as mock_create_engine, _no_listeners():
            db.get_engine()
            dispose = mock_create_engine.return_value.dispose
            db.teardown_after_execution(cast(dg.InitResourceContext, cast(object, None)))
            replacement = db.get_engine()

        dispose.assert_called_once_with()
        self.assertEqual(mock_create_engine.call_count, 2)
        self.assertIsNot(replacement, None)


class _SessionCursor:
    """A sqlite cursor that records MariaDB session statements instead of running them."""

    def __init__(self, conn: "_SessionConnection") -> None:
        self._conn: _SessionConnection = conn
        self._cursor: sqlite3.Cursor = conn.raw.cursor()

    def execute(self, statement: str, parameters: object = ()) -> object:
        if statement.startswith("SET SESSION TRANSACTION"):
            if self._conn.fail_set:
                raise sqlite3.OperationalError("server has gone away")
            self._conn.session_statements.append(statement)
            return self
        return self._cursor.execute(statement, cast(Any, parameters))

    def __getattr__(self, name: str) -> object:
        return getattr(self._cursor, name)


class _SessionConnection:
    def __init__(self) -> None:
        self.raw: sqlite3.Connection = sqlite3.connect(":memory:")
        self.session_statements: list[str] = []
        self.fail_set: bool = False

    def cursor(self) -> _SessionCursor:
        return _SessionCursor(self)

    def __getattr__(self, name: str) -> object:
        return getattr(self.raw, name)


class ReadOnlySessionResetTests(unittest.TestCase):
    def _engine(self) -> tuple[Engine, list[_SessionConnection]]:
        made: list[_SessionConnection] = []

        def creator() -> _SessionConnection:
            made.append(_SessionConnection())
            return made[-1]

        engine = create_engine("sqlite://", creator=creator, poolclass=QueuePool, pool_size=1)
        _restore_read_write_after_read_only_sessions(engine)
        return engine, made

    def test_read_only_session_is_reset_before_the_connection_is_reused(self) -> None:
        engine, made = self._engine()

        with engine.connect() as conn:
            _ = conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
        with engine.connect() as conn:
            _ = conn.execute(text("SELECT 1"))
        with engine.connect() as conn:
            _ = conn.execute(text("SELECT 1"))

        self.assertEqual(len(made), 1)
        self.assertEqual(
            made[0].session_statements,
            ["SET SESSION TRANSACTION READ ONLY", "SET SESSION TRANSACTION READ WRITE"],
        )

    def test_connection_without_read_only_is_not_touched(self) -> None:
        engine, made = self._engine()

        for _ in range(2):
            with engine.connect() as conn:
                _ = conn.execute(text("SELECT 1"))

        self.assertEqual(made[0].session_statements, [])

    def test_failed_reset_replaces_the_connection_without_raising(self) -> None:
        engine, made = self._engine()

        with engine.connect() as conn:
            _ = conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
        made[0].fail_set = True
        with engine.connect() as conn:
            self.assertEqual(conn.execute(text("SELECT 1")).scalar(), 1)
        with engine.connect() as conn:
            _ = conn.execute(text("SELECT 1"))

        self.assertEqual(len(made), 2)
        self.assertEqual(made[1].session_statements, [])

    def test_db_resource_engine_has_the_reset(self) -> None:
        db = DBResource(host="127.0.0.1", port="3306", user="u", password="p", database="pdx")

        with _sqlite_create_engine():
            engine = db.get_engine()

        self.assertTrue(event.contains(engine, "checkout", _checkout_listener(engine)))
        self.assertEqual(len(list(engine.dispatch.before_cursor_execute)), 1)


def _checkout_listener(engine: Engine) -> Any:
    listeners = list(engine.pool.dispatch.checkout)
    if len(listeners) != 1:
        raise AssertionError(f"expected one checkout listener, got {len(listeners)}")
    return listeners[0]


class TaggingModelTests(unittest.TestCase):
    def test_model_is_cached(self) -> None:
        model = TaggingModel()
        fake_inference = object()

        with patch("etl.defs.resources.NERInference", return_value=fake_inference) as inference_cls:
            first = model.model()
            second = model.model()

        self.assertIs(first, fake_inference)
        self.assertIs(second, fake_inference)
        inference_cls.assert_called_once()
        self.assertEqual(inference_cls.call_args.kwargs["review_threshold"], 0.80)


class PipelineConfigResourceTests(unittest.TestCase):
    def test_get_resources_accepts_new_queue_and_openai_batch_keys(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={
                "queue_run_mode": "drain",
                "resume_openai_batches": False,
                "xml_enable_llm_verification": True,
                "ai_repair_attempt_priority": "attempted_first",
                "enable_section_taxonomy": True,
                "taxonomy_mode": "ml",
                "taxonomy_section_title_regex": "^governing",
                "taxonomy_llm_model": "gpt-5.4-mini",
                "taxonomy_llm_sections_per_request": 7,
                "tax_module_agreement_batch_size": 11,
                "enable_tax_taxonomy": True,
                "tax_module_llm_model": "gpt-5.4-mini",
                "tax_module_llm_clauses_per_request": 3,
                "tax_module_relabel_on_model_change": True,
            },
        ):
            resources = get_resources()

        pipeline_config = cast(PipelineConfig, resources["pipeline_config"])
        self.assertEqual(pipeline_config.queue_run_mode, QueueRunMode.DRAIN)
        self.assertFalse(pipeline_config.resume_openai_batches)
        self.assertTrue(pipeline_config.xml_enable_llm_verification)
        self.assertEqual(
            pipeline_config.ai_repair_attempt_priority,
            AIRepairAttemptPriority.ATTEMPTED_FIRST,
        )
        self.assertTrue(pipeline_config.enable_section_taxonomy)
        self.assertEqual(pipeline_config.taxonomy_mode, TaxonomyMode.ML)
        self.assertEqual(pipeline_config.taxonomy_section_title_regex, "^governing")
        self.assertEqual(pipeline_config.taxonomy_llm_model, "gpt-5.4-mini")
        self.assertEqual(pipeline_config.taxonomy_llm_sections_per_request, 7)
        self.assertEqual(pipeline_config.tax_module_agreement_batch_size, 11)
        self.assertTrue(pipeline_config.enable_tax_taxonomy)
        self.assertEqual(pipeline_config.tax_module_llm_model, "gpt-5.4-mini")
        self.assertEqual(pipeline_config.tax_module_llm_clauses_per_request, 3)
        self.assertTrue(pipeline_config.tax_module_relabel_on_model_change)

    def test_pipeline_config_defaults_taxonomy_to_llm(self) -> None:
        config = PipelineConfig()
        self.assertFalse(config.xml_enable_llm_verification)
        self.assertTrue(config.enable_section_taxonomy)
        self.assertEqual(config.taxonomy_mode, TaxonomyMode.LLM)
        self.assertIsNone(config.taxonomy_section_title_regex)
        self.assertEqual(config.taxonomy_llm_model, "gpt-5.4-mini")
        self.assertEqual(config.taxonomy_llm_sections_per_request, 5)
        self.assertEqual(config.tax_module_agreement_batch_size, 25)
        self.assertFalse(config.enable_tax_taxonomy)
        self.assertEqual(config.tax_module_llm_model, "gpt-5.4-mini")
        self.assertEqual(config.tax_module_llm_clauses_per_request, 5)
        self.assertFalse(config.tax_module_relabel_on_model_change)

    def test_get_resources_accepts_repo_pipeline_config_yaml(self) -> None:
        # Loads the real etl/configs/pipeline_config.yaml — the exact path the
        # Dagster code server takes at startup. Catches yaml keys the parsing
        # layer does not accept before they can crash a running deployment.
        resources = get_resources()

        self.assertIsInstance(resources["pipeline_config"], PipelineConfig)

    def test_get_resources_supports_every_pipeline_config_field(self) -> None:
        defaults = PipelineConfig()
        yaml_like: dict[str, object] = {}
        for name in PipelineConfig.model_fields:
            value = getattr(defaults, name)
            yaml_like[name] = value.value if isinstance(value, Enum) else value

        with patch("etl.defs.resources._load_yaml_config", return_value=yaml_like):
            resources = get_resources()

        pipeline_config = cast(PipelineConfig, resources["pipeline_config"])
        for name in PipelineConfig.model_fields:
            self.assertEqual(getattr(pipeline_config, name), getattr(defaults, name), name)

    def test_get_resources_parses_web_search_verify_recent_pending(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={"tx_metadata_web_search_verify_recent_pending": True},
        ):
            resources = get_resources()

        pipeline_config = cast(PipelineConfig, resources["pipeline_config"])
        self.assertTrue(pipeline_config.tx_metadata_web_search_verify_recent_pending)

    def test_get_resources_rejects_legacy_scope_keys(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={
                "scope": "batched",
                "resume_open_batches": True,
            },
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Unknown keys in resources.pipeline_config.config: resume_open_batches, scope",
            ):
                _ = get_resources()

    def test_require_single_batch_rejects_drain_mode(self) -> None:
        PipelineConfig(queue_run_mode=QueueRunMode.SINGLE_BATCH).require_single_batch("tx_metadata_asset")

        with self.assertRaises(ValueError) as raised:
            PipelineConfig(queue_run_mode=QueueRunMode.DRAIN).require_single_batch("tx_metadata_asset")

        self.assertEqual(
            str(raised.exception),
            "tx_metadata_asset requires pipeline_config.queue_run_mode='single_batch'.",
        )


if __name__ == "__main__":
    _ = unittest.main()


class LoadPipelineConfigTests(unittest.TestCase):
    def test_overrides_win_over_the_yaml_defaults(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={"queue_run_mode": "single_batch", "xml_agreement_batch_size": 10},
        ):
            config = load_pipeline_config(queue_run_mode=QueueRunMode.DRAIN, refresh=False)

        self.assertEqual(config.queue_run_mode, QueueRunMode.DRAIN)
        self.assertEqual(config.xml_agreement_batch_size, 10)
        self.assertFalse(config.refresh)

    def test_an_unknown_override_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no_such_field"):
            _ = load_pipeline_config(no_such_field=1)
