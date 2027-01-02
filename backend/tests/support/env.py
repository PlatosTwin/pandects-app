"""Process-wide test environment: no dotenv file and no real database.

Importing this module (``backend/tests/__init__.py`` does it first) makes the
test process safe on a developer machine whose ``backend/.env`` names
production services:

- ``PYTHON_DOTENV_DISABLED=1`` turns every ``load_dotenv`` call into a no-op,
  so ``backend.app``, ``backend.init_auth_db``, ``backend.migrations.env`` and
  ``backend.nuke_auth_postgres`` never read a ``.env`` file.
- Database settings inherited from the shell are removed, and the test
  defaults name SQLite only.
- Every SQLAlchemy engine refuses to open a connection to anything but SQLite.
  The refusal raises the driver's ``OperationalError``, the same error an
  unreachable server gives, so code that tolerates a missing database behaves
  as it does in CI.
- The public bulk host is never fetched: its serving marker reads as ``null``,
  so the dump version is unknown unless a test supplies one. The real reader
  stays in ``real_read_serving_version`` for the tests of the fetch itself.
- A failed sign-in and a sign-up answer at once. The tests of the wait set its length.
"""

import os
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from unittest.mock import patch

from sqlalchemy import event
from sqlalchemy.engine import Engine

# Modules that call load_dotenv at import. If one is already loaded, it may
# have read backend/.env before this guard ran.
_DOTENV_LOADERS = (
    "backend.app",
    "backend.init_auth_db",
    "backend.migrations.env",
    "backend.nuke_auth_postgres",
)

DATABASE_ENV_KEYS = (
    "AUTH_DATABASE_URI",
    "DATABASE_URL",
    "MAIN_DATABASE_URI",
    "MARIADB_USER",
    "MARIADB_PASSWORD",
    "MARIADB_HOST",
    "MARIADB_DATABASE",
)

# AUTH_DATABASE_URI is read once, when backend.auth.session_runtime is first
# imported; tests bind their own scratch file through SQLALCHEMY_BINDS. With
# MAIN_DATABASE_URI empty, the MARIADB_* values build the main-DB URL of apps
# that do not set one. That URL names a host that cannot exist (.invalid), so
# it never matches a real local server, and the engine guard below refuses it.
TEST_ENV = {
    "SKIP_MAIN_DB_REFLECTION": "1",
    "AUTH_DATABASE_URI": "sqlite://",
    "MAIN_DATABASE_URI": "",
    "MARIADB_USER": "test",
    "MARIADB_PASSWORD": "unused",
    "MARIADB_HOST": "db.invalid",
    "MARIADB_DATABASE": "pdx",
    "AUTH_SECRET_KEY": "test-auth-secret",
    "PUBLIC_API_BASE_URL": "http://localhost:5000",
    "PUBLIC_FRONTEND_BASE_URL": "http://localhost:8080",
    "GOOGLE_OAUTH_CLIENT_ID": "test-google-client-id",
    "GOOGLE_OAUTH_CLIENT_SECRET": "test-google-client-secret",
    "AUTH_SESSION_TRANSPORT": "bearer",
    "TURNSTILE_ENABLED": "0",
}

# Unset for every test: a value here would switch on production-only paths.
# With no Resend key, email sends log and skip instead of calling Resend.
TEST_ENV_UNSET = (
    "RESEND_API_KEY",
    "RESEND_FROM_EMAIL",
    "TURNSTILE_SITE_KEY",
    "TURNSTILE_SECRET_KEY",
    "FLY_APP_NAME",
    "FLY_REGION",
)


def _apply_test_env() -> None:
    os.environ.update(TEST_ENV)
    for key in TEST_ENV_UNSET:
        _ = os.environ.pop(key, None)


@contextmanager
def scoped_test_env() -> Generator[None]:
    """Apply TEST_ENV for the block, then restore the whole environment."""
    with patch.dict(os.environ):
        _apply_test_env()
        yield


def _refuse_non_sqlite(dialect, _connection_record, _cargs, cparams):
    if dialect.name == "sqlite":
        return None
    raise dialect.loaded_dbapi.OperationalError(
        f"backend tests never connect to a {dialect.name} server "
        f"(host {cparams.get('host')!r}); use a scratch SQLite database"
    )


real_read_serving_version: Callable[[], bytes] | None = None


def _no_bulk_host_manifest() -> bytes:
    return b"null"


def _stub_bulk_host() -> None:
    global real_read_serving_version
    from backend.services import dumps

    real_read_serving_version = dumps._read_serving_version
    dumps._read_serving_version = _no_bulk_host_manifest


def _do_not_hold_answers() -> None:
    from backend.auth import provider_calls

    provider_calls.HELD_ANSWER_SECONDS = (0.0, 0.0)


def _install() -> None:
    loaded = [name for name in _DOTENV_LOADERS if name in sys.modules]
    if loaded:
        raise RuntimeError(
            f"Imported before backend.tests.support.env, so they may have read "
            f"backend/.env: {', '.join(loaded)}. Run the tests as the package "
            "backend.tests (python -m unittest discover -s backend/tests -t .)."
        )
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    for key in DATABASE_ENV_KEYS:
        _ = os.environ.pop(key, None)
    _apply_test_env()
    event.listen(Engine, "do_connect", _refuse_non_sqlite)
    _stub_bulk_host()
    _do_not_hold_answers()


_install()
