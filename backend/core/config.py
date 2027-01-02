from __future__ import annotations

import os
import re
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Protocol, cast

from flask import Flask, Response
from flask_cors import CORS
from sqlalchemy import event
from sqlalchemy.engine import ExceptionContext

from backend.extensions import api, db
from backend.models.main_db import (
    main_db_schema_from_env,
    main_db_uri_from_env,
    schema_translate_map,
    validated_main_db_schema,
)


class _FlaskExtension(Protocol):
    def init_app(self, app: Flask) -> object:
        ...


# Always allowed regardless of the CORS_ORIGINS env var — these are the
# production hostnames that must never be accidentally dropped when the env
# var is set to a restricted list.
_ALWAYS_CORS_ORIGINS = (
    "https://pandects.org",
    "https://www.pandects.org",
    "https://docs.pandects.org",
    "https://www.docs.pandects.org",
)

# The API explorer there sends an API key that the reader types, and no cookies. So
# its pages get no access to the session of a signed-in visitor: an injected script
# in the docs must not be able to read the CSRF token and act as that person.
_CORS_ORIGINS_WITHOUT_COOKIES = frozenset(
    {
        "https://docs.pandects.org",
        "https://www.docs.pandects.org",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    }
)

_DEV_CORS_ORIGINS = (
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:3001",
    "http://127.0.0.1:3001",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


# Named in user-facing auth messages and used as the welcome email's reply-to.
SUPPORT_CONTACT_EMAIL = "nmbogdan@alumni.stanford.edu"
_DB_POOL_RECYCLE_SECONDS = 240
_DB_MAX_STATEMENT_SECONDS = 55
# How long a worker thread waits on the main database socket for one answer.
# max_statement_time is enforced by the server, so it bounds nothing when the
# server itself cannot run: on 2026-12-21 the database machine ran out of memory
# and stalled, six of an API machine's eight threads sat in a socket read with
# no limit, and /healthz (which shares those threads) failed for 14 minutes.
# Past the statement ceiling plus a margin for the reply to arrive, the read
# fails and the connection is discarded. The limit applies to each socket read,
# so one request can wait for several of them (pre-ping, reconnect, statement,
# lock release). It makes every wait end and lets the API recover as soon as the
# database does; it does not keep /healthz answering while a stall lasts, because
# new requests still hold the threads. Keeping the database from stalling is the
# job of its memory budget (db/fly.toml).
_DB_SOCKET_TIMEOUT_SECONDS = _DB_MAX_STATEMENT_SECONDS + 15
_MYSQL_DIALECT_NAMES = frozenset({"mysql", "mariadb"})
STATEMENT_TIMEOUT_OPTION = "max_statement_time"
# The longest time for a statement with that option in this request, when it is less
# than the option says (backend/core/fulltext_slots.py).
statement_seconds_cap: ContextVar[float | None] = ContextVar("statement_seconds_cap", default=None)


def _is_mysql_uri(database_uri: object) -> bool:
    if not isinstance(database_uri, str):
        return False
    dialect_name = database_uri.split(":", 1)[0].split("+", 1)[0].lower()
    return dialect_name in _MYSQL_DIALECT_NAMES


def bounded_statement(
    conn: object,
    cursor: object,
    statement: str,
    parameters: object,
    context: object,
    executemany: bool,
) -> tuple[str, object]:
    """Wrap statements that carry a `max_statement_time` execution option in a MariaDB
    statement-scoped timeout; other dialects and unbounded statements pass through."""
    execution_options = cast(
        dict[str, object], getattr(context, "execution_options", None) or {}
    )
    seconds = execution_options.get(STATEMENT_TIMEOUT_OPTION)
    dialect_name = cast(str, getattr(getattr(conn, "dialect", None), "name", ""))
    if not isinstance(seconds, (int, float)) or dialect_name not in _MYSQL_DIALECT_NAMES:
        return statement, parameters
    cap = statement_seconds_cap.get()
    if cap is not None:
        seconds = min(seconds, cap)
    return f"SET STATEMENT max_statement_time={seconds:g} FOR {statement}", parameters


def app_config_map(app: Flask) -> dict[str, object]:
    return cast(dict[str, object], app.config)


def _on_fly() -> bool:
    # session_runtime.is_running_on_fly does the same, but that module imports this one.
    return bool(os.environ.get("FLY_APP_NAME") or os.environ.get("FLY_REGION"))


def cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    # In production, a page on someone's own computer gets no access by default.
    local_origins = () if _on_fly() else _DEV_CORS_ORIGINS
    if not raw:
        return [*_ALWAYS_CORS_ORIGINS, *local_origins]
    extra = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    if "*" in extra:
        raise RuntimeError(
            "CORS_ORIGINS cannot include '*' when supports_credentials=True. "
            + "Specify explicit origins instead."
        )
    # Merge env var origins with always-allowed production origins so that
    # setting CORS_ORIGINS in production never silently drops the docs site.
    combined = list(dict.fromkeys([*_ALWAYS_CORS_ORIGINS, *(extra or local_origins)]))
    return combined


_PSYCOPG2_URI_PREFIX = "postgresql+psycopg2://"


def normalize_database_uri(uri: str) -> str:
    """Pin bare Postgres URIs to psycopg2 and add a connect timeout.

    SQLAlchemy 2.1 maps a bare ``postgresql://`` URI to psycopg 3, which is not
    installed; ``psycopg2-binary`` is. Fly supplies ``postgres://`` URIs.
    """
    normalized = uri.strip()
    for bare_prefix in ("postgres://", "postgresql://"):
        if normalized.startswith(bare_prefix):
            normalized = f"{_PSYCOPG2_URI_PREFIX}{normalized[len(bare_prefix):]}"
            break
    if normalized.startswith(_PSYCOPG2_URI_PREFIX) and "connect_timeout=" not in normalized:
        joiner = "&" if "?" in normalized else "?"
        normalized = f"{normalized}{joiner}connect_timeout=5"
    return normalized


def effective_auth_database_uri() -> str | None:
    auth_uri = os.environ.get("AUTH_DATABASE_URI")
    auth_uri = auth_uri.strip() if isinstance(auth_uri, str) else ""
    db_url = os.environ.get("DATABASE_URL")
    db_url = db_url.strip() if isinstance(db_url, str) else ""

    raw = auth_uri or db_url
    if not raw:
        return None
    return normalize_database_uri(raw)


def _default_auth_sqlite_uri() -> str:
    return f"sqlite:///{Path(__file__).resolve().parents[1] / 'auth_dev.sqlite'}"


def auth_database_uri_or_default() -> str:
    """The configured auth DB URI, or the implicit local dev SQLite file.

    Single source of truth shared by app configuration and the Alembic
    migration environment (backend/migrations/env.py).
    """
    return effective_auth_database_uri() or _default_auth_sqlite_uri()


def _resilient_engine_options(existing: dict[str, object]) -> dict[str, object]:
    options = dict(existing)
    _ = options.setdefault("pool_pre_ping", True)
    _ = options.setdefault("pool_recycle", _DB_POOL_RECYCLE_SECONDS)
    # The values of a failed statement can hold an email address, and the
    # error text goes to the server log.
    _ = options.setdefault("hide_parameters", True)
    return options


# A query that runs or waits longer than this fails, so that it gives its thread
# back. The lock limit is longer than any one call to ZITADEL or Google (10 s with
# its wait, backend/auth/provider_calls.py).
AUTH_DB_SESSION_LIMITS = {
    "statement_timeout": "30s",
    "lock_timeout": "20s",
    # A machine that Fly suspends in the middle of a request would keep its locks.
    "idle_in_transaction_session_timeout": "120s",
}
# Without these, a thread waits for many minutes when the database machine disappears.
_AUTH_DB_CONNECT_ARGS = {
    "keepalives": 1,
    "keepalives_idle": 30,
    "keepalives_interval": 10,
    "keepalives_count": 3,
    "tcp_user_timeout": 45_000,
}


def limit_auth_db_session(dbapi_connection: Any, _record: object) -> None:
    """Connect listener. The migrations use their own engine and have no limits."""
    autocommit = dbapi_connection.autocommit
    # In a transaction, the pool's rollback would undo the settings.
    dbapi_connection.autocommit = True
    try:
        with dbapi_connection.cursor() as cursor:
            for name, value in AUTH_DB_SESSION_LIMITS.items():
                cursor.execute(f"SET {name} = '{value}'")
    finally:
        dbapi_connection.autocommit = autocommit


class ConnectPause:
    """Refuses new connections for a few seconds after one of them failed.

    A connection to a machine that does not answer takes five seconds to fail, and
    most requests look up a session or an API key. Without the pause, each of them
    would wait, and the public pages would have no thread left.
    """

    SECONDS = 5.0

    def __init__(self) -> None:
        self._until = 0.0

    def connect(self, dialect: Any, _record: object, cargs: Any, cparams: Any) -> Any:
        """The do_connect listener."""
        driver_error = dialect.loaded_dbapi.OperationalError
        if time.monotonic() < self._until:
            raise driver_error("The database did not answer a moment ago.")
        try:
            return dialect.connect(*cargs, **cparams)
        except driver_error:
            self._until = time.monotonic() + self.SECONDS
            raise


def _auth_bind_config(database_uri: str) -> dict[str, object]:
    bind_config = _resilient_engine_options({})
    bind_config["url"] = database_uri
    if database_uri.startswith(_PSYCOPG2_URI_PREFIX):
        bind_config["connect_args"] = dict(_AUTH_DB_CONNECT_ARGS)
    return bind_config


def configure_auth_bind(target_app: Flask, *, auth_database_uri: str | None) -> None:
    config = app_config_map(target_app)
    if auth_database_uri is not None:
        config["SQLALCHEMY_BINDS"] = {"auth": _auth_bind_config(auth_database_uri)}
    else:
        config["SQLALCHEMY_BINDS"] = {"auth": _auth_bind_config(_default_auth_sqlite_uri())}


def configure_auth_bind_engine_options(target_app: Flask) -> None:
    config = app_config_map(target_app)
    raw_binds = config.get("SQLALCHEMY_BINDS")
    if not isinstance(raw_binds, dict):
        return
    binds = dict(cast(dict[str, object], raw_binds))
    raw_auth_bind = binds.get("auth")
    if isinstance(raw_auth_bind, str):
        binds["auth"] = _auth_bind_config(raw_auth_bind)
    elif isinstance(raw_auth_bind, dict):
        auth_bind = _resilient_engine_options(cast(dict[str, object], raw_auth_bind))
        binds["auth"] = auth_bind
    config["SQLALCHEMY_BINDS"] = binds


def max_content_length() -> int:
    raw = os.environ.get("MAX_CONTENT_LENGTH_BYTES", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError as exc:
            raise RuntimeError("MAX_CONTENT_LENGTH_BYTES must be an integer.") from exc
        if value <= 0:
            raise RuntimeError("MAX_CONTENT_LENGTH_BYTES must be positive.")
        return value
    return 1 * 1024 * 1024


def _expose_swagger_ui() -> bool:
    # Swagger UI pulls scripts from cdn.jsdelivr.net (not in our CSP) and
    # enumerates every authenticated endpoint with parameter schemas — useful
    # recon. Keep it on by default for local dev, opt-in on Fly.
    #
    raw = os.environ.get("EXPOSE_SWAGGER_UI", "").strip()
    if raw == "1":
        return True
    if raw == "0":
        return False
    return not _on_fly()


def configure_openapi(target_app: Flask) -> None:
    config = app_config_map(target_app)
    openapi_config: dict[str, object] = {
        "API_TITLE": "Pandects API",
        "API_VERSION": "v1",
        "OPENAPI_VERSION": "3.0.2",
        "API_SPEC_OPTIONS": {
            "servers": [
                {
                    "url": "https://api.pandects.org",
                    "description": "Production API",
                },
                {
                    "url": "http://localhost:5113",
                    "description": "Local development API",
                },
            ],
            # The empty requirement keeps a request without a key valid.
            "security": [{}, {"ApiKey": []}],
        },
        "OPENAPI_URL_PREFIX": "/",
        "MAX_CONTENT_LENGTH": None,
    }
    if _expose_swagger_ui():
        openapi_config["OPENAPI_SWAGGER_UI_PATH"] = "/swagger-ui"
        openapi_config["OPENAPI_SWAGGER_UI_URL"] = "https://cdn.jsdelivr.net/npm/swagger-ui-dist/"
    config.update(openapi_config)
    config["MAX_CONTENT_LENGTH"] = max_content_length()


def configure_main_db(target_app: Flask) -> None:
    config = app_config_map(target_app)
    if "SQLALCHEMY_DATABASE_URI" not in config:
        config["SQLALCHEMY_DATABASE_URI"] = main_db_uri_from_env()
    if "MAIN_DB_SCHEMA" not in config:
        config["MAIN_DB_SCHEMA"] = main_db_schema_from_env()
    schema = config["MAIN_DB_SCHEMA"]
    if isinstance(schema, str):
        _ = validated_main_db_schema(schema.strip())
    config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    configured_engine_options = config.get("SQLALCHEMY_ENGINE_OPTIONS", {})
    engine_options = (
        dict(cast(dict[str, object], configured_engine_options))
        if isinstance(configured_engine_options, dict)
        else {}
    )
    engine_options = _resilient_engine_options(engine_options)
    if _is_mysql_uri(config["SQLALCHEMY_DATABASE_URI"]):
        raw_connect_args = engine_options.get("connect_args", {})
        connect_args = (
            dict(cast(dict[str, object], raw_connect_args))
            if isinstance(raw_connect_args, dict)
            else {}
        )
        # The API only reads this database. Read-only sessions keep a mistake in a query,
        # or an injected one, from changing or deleting data.
        _ = connect_args.setdefault(
            "init_command",
            f"SET SESSION max_statement_time={_DB_MAX_STATEMENT_SECONDS}, SESSION tx_read_only=1",
        )
        _ = connect_args.setdefault("read_timeout", _DB_SOCKET_TIMEOUT_SECONDS)
        _ = connect_args.setdefault("write_timeout", _DB_SOCKET_TIMEOUT_SECONDS)
        engine_options["connect_args"] = connect_args
    raw_execution_options = engine_options.get("execution_options", {})
    execution_options = (
        dict(cast(dict[str, object], raw_execution_options))
        if isinstance(raw_execution_options, dict)
        else {}
    )
    _ = execution_options.setdefault(
        "schema_translate_map",
        schema_translate_map(cast(str | None, config.get("MAIN_DB_SCHEMA"))),
    )
    engine_options["execution_options"] = execution_options
    config["SQLALCHEMY_ENGINE_OPTIONS"] = engine_options
    configure_auth_bind_engine_options(target_app)


_QUOTED_VALUES_RE = re.compile(r"\n(?:DETAIL:|LINE \d+:).*", re.DOTALL)


def _drop_error_detail(context: ExceptionContext) -> None:
    """Cut the lines in which PostgreSQL quotes the row or the statement from an error.

    The driver writes the values into the statement, so its excerpt can hold them.
    """
    for error in (context.original_exception, context.sqlalchemy_exception):
        if error is not None:
            error.args = tuple(
                _QUOTED_VALUES_RE.sub("", arg) if isinstance(arg, str) else arg
                for arg in cast(tuple[object, ...], error.args)
            )


def configure_extensions(target_app: Flask) -> None:
    _ = cast(_FlaskExtension, cast(object, api)).init_app(target_app)
    if api.spec is None:
        raise RuntimeError("OpenAPI spec is unavailable.")
    # API_SPEC_OPTIONS could hold this too, but it would reorder the exported spec.
    _ = api.spec.components.security_scheme(
        "ApiKey",
        {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
            "description": (
                "Optional. An API key from your Pandects account raises the page size and rate "
                "limits and returns full agreement text."
            ),
        },
    )
    _ = cast(_FlaskExtension, cast(object, db)).init_app(target_app)
    with target_app.app_context():
        event.listen(db.engine, "before_cursor_execute", bounded_statement, retval=True)
        auth_engine = db.engines["auth"]
        event.listen(auth_engine, "handle_error", _drop_error_detail)
        if auth_engine.dialect.name == "postgresql":
            event.listen(auth_engine, "connect", limit_auth_db_session)
            event.listen(auth_engine, "do_connect", ConnectPause().connect)


# How long a browser may reuse a preflight answer. A browser can hold the old
# answer for this long after a deploy that allows a new method or header.
_CORS_PREFLIGHT_MAX_AGE_SECONDS = 3600


def _withhold_cookie_access(response: Response) -> Response:
    if response.headers.get("Access-Control-Allow-Origin") in _CORS_ORIGINS_WITHOUT_COOKIES:
        response.headers.pop("Access-Control-Allow-Credentials", None)
    return response


def configure_cors(target_app: Flask) -> None:
    # These functions run last to first, so this one sees the headers that CORS adds.
    _ = target_app.after_request(_withhold_cookie_access)
    _ = CORS(
        target_app,
        resources={r"/v1/*": {"origins": cors_origins()}},
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-CSRF-Token"],
        supports_credentials=True,
        max_age=_CORS_PREFLIGHT_MAX_AGE_SECONDS,
    )


def configure_app(
    target_app: Flask,
    *,
    auth_database_uri: str | None,
    config_overrides: dict[str, object] | None = None,
) -> None:
    configure_auth_bind(target_app, auth_database_uri=auth_database_uri)
    configure_openapi(target_app)
    if config_overrides:
        app_config_map(target_app).update(config_overrides)
    configure_main_db(target_app)
    configure_extensions(target_app)
    configure_cors(target_app)
