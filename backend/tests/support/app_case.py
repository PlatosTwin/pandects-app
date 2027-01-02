"""Test cases that run the Flask app on scratch SQLite databases."""

import os
import tempfile
import unittest
from collections.abc import Generator
from contextlib import contextmanager
from typing import ClassVar

from flask import Flask
from flask.testing import FlaskClient

from backend.tests.support.env import scoped_test_env

# backend.app reads the env at import, so the env guard above comes first.
import backend.app as backend_app
from backend.auth import mcp_runtime
from backend.mcp.metrics import get_mcp_metrics_registry
from backend.mcp.tools.handlers import common as mcp_common
from backend.routes.auth import zitadel_api
from backend.services import search_counts, taxonomy_service
from backend.app import create_test_app, db


def _scratch_sqlite_uri(case: type[unittest.TestCase]) -> str:
    handle = tempfile.NamedTemporaryFile(prefix="pandects_test_", suffix=".sqlite", delete=False)
    handle.close()
    case.addClassCleanup(os.unlink, handle.name)
    return f"sqlite:///{handle.name}"


def reset_runtime_state() -> None:
    """Empty the in-process stores that a request can fill."""
    backend_app._rate_limit_state.clear()
    backend_app._endpoint_rate_limit_state.clear()
    backend_app._account_login_failure_state.clear()
    search_counts.search_count_store.clear()
    taxonomy_service.clear_reference_caches()
    backend_app._api_key_last_used_touch_state.clear()
    mcp_common._search_rate_limit_state.clear()
    get_mcp_metrics_registry().reset()
    zitadel_api._TOKEN_CACHE.clear()
    # Both are filled lazily from the env, so a test that changes the MCP env
    # would otherwise see the provider or discovery document of an earlier test.
    mcp_runtime._mcp_identity_provider = None
    mcp_runtime._oidc_discovery_document.cache_clear()


def stop_background_workers(app: Flask) -> None:
    """Stop the app's usage buffer and async task threads, and wait for them.

    They flush on their own thread every second. Left running after their
    class ends, they write to scratch files that the class cleanup deletes,
    and the failed write rolls back the shared db.session from that thread.
    """
    for name in ("usage_buffer", "async_task_runner", "page_view_runner"):
        worker = app.extensions.pop(name, None)
        if worker is None:
            continue
        worker.stop()
        thread = getattr(worker, "_thread", None)
        if thread is not None:
            thread.join(timeout=5)


def wipe_auth_tables(app: Flask) -> None:
    with app.app_context():
        with db.engines["auth"].begin() as conn:
            for table in reversed(db.metadatas["auth"].sorted_tables):
                conn.execute(table.delete())


class AuthDbTestCase(unittest.TestCase):
    """The app on a scratch SQLite auth DB.

    Each test starts with the test env, empty runtime stores and empty auth
    tables. The main DB is the default URL, on the unreachable host
    db.invalid, which the env guard refuses. Use MainDbTestCase for a test
    that needs main-DB tables.
    """

    app: ClassVar[Flask]
    auth_db_uri: ClassVar[str]
    client: FlaskClient
    _with_main_db: ClassVar[bool] = False

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.auth_db_uri = _scratch_sqlite_uri(cls)
        config: dict[str, object] = {"SQLALCHEMY_BINDS": {"auth": cls.auth_db_uri}}
        if cls._with_main_db:
            cls.main_db_uri = _scratch_sqlite_uri(cls)
            config.update(MAIN_DB_SCHEMA="", SQLALCHEMY_DATABASE_URI=cls.main_db_uri)
        cls.enterClassContext(cls._test_env())
        cls.app = create_test_app(config_overrides=config)
        # Class cleanups run last-in, first-out, so this runs before the
        # scratch files are deleted.
        cls.addClassCleanup(stop_background_workers, cls.app)
        with cls.app.app_context():
            if cls._with_main_db:
                backend_app.metadata.create_all(db.engine)
            db.create_all(bind_key="auth")

    @classmethod
    @contextmanager
    def _test_env(cls) -> Generator[None]:
        with scoped_test_env():
            if cls._with_main_db:
                os.environ.update(MAIN_DATABASE_URI=cls.main_db_uri, MAIN_DB_SCHEMA="")
            yield

    def setUp(self) -> None:
        super().setUp()
        self.enterContext(self._test_env())
        reset_runtime_state()
        wipe_auth_tables(self.app)
        self.client = self.app.test_client()


class MainDbTestCase(AuthDbTestCase):
    """Adds a scratch SQLite main DB that has every main-DB table, empty."""

    app_module = backend_app
    main_db_uri: ClassVar[str]
    _with_main_db = True
