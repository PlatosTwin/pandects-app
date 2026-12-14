# pyright: reportAny=false, reportPrivateUsage=false
import os
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import patch

from agent_fakes import AgentFakeDB
from fakes import FakeResult, RecordingConnection
from sqlalchemy.exc import OperationalError

from etl.agent import runtime
from etl.agent.runtime import (
    AgentContext,
    WriterBusyError,
    WriterLockLost,
    agent_pipeline_config,
    db_resource_from_env,
    is_retryable_lock_error,
    load_env_file,
    run_with_lock_retry,
    writer_lock,
)
from etl.defs.resources import DBResource
from etl.utils import post_asset_refresh

DB_KEYS = ("MARIADB_USER", "MARIADB_PASSWORD", "MARIADB_HOST", "MARIADB_PORT", "MARIADB_DATABASE")


def _lock_error(code: int) -> OperationalError:
    return OperationalError("UPDATE x", {}, Exception(code, "Lock wait timeout exceeded"))


class EnvTests(unittest.TestCase):
    def test_env_file_fills_missing_keys_and_keeps_set_ones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            _ = env_path.write_text('# comment\nMARIADB_USER="from_file"\nMARIADB_HOST=filehost\n\nnot a pair\n')
            with patch.dict(os.environ, {"MARIADB_HOST": "already"}, clear=True):
                self.assertEqual(load_env_file(env_path), env_path)
                self.assertEqual(os.environ["MARIADB_USER"], "from_file")
                self.assertEqual(os.environ["MARIADB_HOST"], "already")

    def test_a_named_env_file_that_is_missing_is_an_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            _ = load_env_file(Path("/nonexistent/etl.env"))

    def test_the_variable_names_the_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "main.env"
            _ = env_path.write_text("MARIADB_DATABASE=pdx_from_variable\n")
            with patch.dict(os.environ, {runtime.ENV_FILE_VARIABLE: str(env_path)}, clear=True):
                self.assertEqual(load_env_file(), env_path)
                self.assertEqual(os.environ["MARIADB_DATABASE"], "pdx_from_variable")

    def test_db_resource_needs_every_setting(self) -> None:
        with patch.dict(os.environ, {"MARIADB_USER": "u"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "MARIADB_PASSWORD.*--env-file"):
                _ = db_resource_from_env()

    def test_db_resource_reads_plain_strings(self) -> None:
        with patch.dict(os.environ, dict.fromkeys(DB_KEYS, "v"), clear=True):
            db = db_resource_from_env()
        self.assertEqual((db.user, db.database), ("v", "v"))


class ConfigAndContextTests(unittest.TestCase):
    def test_agent_config_never_waits_on_a_model_batch(self) -> None:
        config = agent_pipeline_config()
        self.assertFalse(config.xml_enable_llm_verification)
        self.assertFalse(config.resume_openai_batches)
        self.assertFalse(config.refresh)

    def test_context_never_triggers_the_end_of_job_refresh(self) -> None:
        context = AgentContext("sections")
        self.assertNotIn(context.asset_key.path[-1], post_asset_refresh._END_OF_JOB_REFRESH_ASSET_NAMES)
        self.assertTrue(callable(context.log.info))


class WriterLockTests(unittest.TestCase):
    def _db(self, got: int) -> tuple[DBResource, RecordingConnection]:
        conn = RecordingConnection(lambda sql, _params: FakeResult([(got,)]) if "GET_LOCK" in sql else FakeResult())
        return cast(DBResource, cast(object, AgentFakeDB(conn))), conn

    def test_lock_is_taken_and_released(self) -> None:
        db, conn = self._db(1)
        with writer_lock(db, holder="step tagging"):
            self.assertEqual(conn.executed[0][1], {"name": "pdx.etl_agent_writer", "wait": 0})
        self.assertIn("RELEASE_LOCK", conn.executed_sql[-1])

    def test_a_busy_lock_refuses_the_step(self) -> None:
        db, conn = self._db(0)
        with self.assertRaisesRegex(WriterBusyError, "one at a time"):
            with writer_lock(db, holder="step tagging"):
                self.fail("the body must not run")
        self.assertEqual(len(conn.executed), 1)

    def test_lock_is_released_when_the_step_raises(self) -> None:
        db, conn = self._db(1)
        with self.assertRaises(KeyError):
            with writer_lock(db, holder="step tagging"):
                raise KeyError("boom")
        self.assertIn("RELEASE_LOCK", conn.executed_sql[-1])

    def test_ensure_held_passes_while_this_connection_owns_the_lock(self) -> None:
        conn = RecordingConnection(lambda _sql, _params: FakeResult([(1,)]))
        db = cast(DBResource, cast(object, AgentFakeDB(conn)))
        with writer_lock(db, holder="step tagging") as lock:
            lock.ensure_held()
        self.assertIn("IS_USED_LOCK", conn.executed_sql[1])

    def test_ensure_held_raises_when_the_lock_is_gone_or_the_connection_fails(self) -> None:
        db, _ = self._db(1)  # every query but GET_LOCK answers with no row
        with writer_lock(db, holder="step tagging") as lock:
            with self.assertRaisesRegex(WriterLockLost, "no longer held"):
                lock.ensure_held()

        def broken(sql: str, _params: object) -> FakeResult:
            if "IS_USED_LOCK" in sql:
                raise OSError("server has gone away")
            return FakeResult([(1,)])

        failing = cast(DBResource, cast(object, AgentFakeDB(RecordingConnection(broken))))
        with writer_lock(failing, holder="step tagging") as lock:
            with self.assertRaisesRegex(WriterLockLost, "gone away"):
                lock.ensure_held()


class LockRetryTests(unittest.TestCase):
    def test_lock_timeout_and_deadlock_are_retryable(self) -> None:
        self.assertTrue(is_retryable_lock_error(_lock_error(1205)))
        self.assertTrue(is_retryable_lock_error(_lock_error(1213)))
        self.assertFalse(is_retryable_lock_error(_lock_error(1062)))
        self.assertFalse(is_retryable_lock_error(ValueError("bad")))

    def test_a_wrapped_lock_error_is_still_retryable(self) -> None:
        # The helpers re-raise as RuntimeError(e).
        self.assertTrue(is_retryable_lock_error(RuntimeError(_lock_error(1205))))

    def test_retries_then_succeeds(self) -> None:
        calls: list[int] = []
        sleeps: list[float] = []

        def flaky() -> str:
            calls.append(1)
            if len(calls) < 3:
                raise _lock_error(1205)
            return "ok"

        log = AgentContext("t").log
        with self.assertLogs(log, level="WARNING"):
            out = run_with_lock_retry(flaky, log=log, what="step", sleep=sleeps.append)
        self.assertEqual((out, len(calls), sleeps), ("ok", 3, [15.0, 30.0]))

    def test_other_errors_are_not_retried(self) -> None:
        calls: list[int] = []

        def broken() -> None:
            calls.append(1)
            raise ValueError("bad input")

        with self.assertRaises(ValueError):
            run_with_lock_retry(broken, log=AgentContext("t").log, what="step", sleep=lambda _s: None)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    _ = unittest.main()
