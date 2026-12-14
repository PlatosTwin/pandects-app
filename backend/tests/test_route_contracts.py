import json
import os
import tempfile
import unittest
from typing import cast

import yaml


def _set_default_env() -> None:
    os.environ.setdefault("SKIP_MAIN_DB_REFLECTION", "1")
    os.environ.setdefault("TEMPORARY_ACCESS_LOCKDOWN", "0")
    os.environ.setdefault("MARIADB_USER", "root")
    os.environ.setdefault("MARIADB_PASSWORD", "password")
    os.environ.setdefault("MARIADB_HOST", "127.0.0.1")
    os.environ.setdefault("MARIADB_DATABASE", "pdx")
    os.environ.setdefault("AUTH_SECRET_KEY", "test-auth-secret")
    os.environ.setdefault("PUBLIC_API_BASE_URL", "http://localhost:5000")
    os.environ.setdefault("PUBLIC_FRONTEND_BASE_URL", "http://localhost:8080")
    os.environ.setdefault("GOOGLE_OAUTH_CLIENT_ID", "test-google-client-id")
    os.environ.setdefault("GOOGLE_OAUTH_CLIENT_SECRET", "test-google-client-secret")
    os.environ.setdefault("AUTH_SESSION_TRANSPORT", "bearer")


# Env must be set before importing backend.app — module load triggers
# create_app(), which otherwise tries to connect to a real Postgres host.
_set_default_env()
_AUTH_DB_TEMP = tempfile.NamedTemporaryFile(
    prefix="pandects_auth_routes_",
    suffix=".sqlite",
    delete=False,
)
_AUTH_DB_TEMP.close()
os.environ.setdefault("AUTH_DATABASE_URI", f"sqlite:///{_AUTH_DB_TEMP.name}")

from backend.app import create_test_app, db  # noqa: E402
from backend.scripts.export_openapi import PUBLIC_SPEC_PATH, UI_SPEC_PATH, render_specs  # noqa: E402

_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})


def _operations(spec: dict[str, object]) -> set[tuple[str, str, str]]:
    paths = cast(dict[str, dict[str, object]], spec["paths"])
    return {
        (method, path, cast(dict[str, str], operation)["operationId"])
        for path, methods in paths.items()
        for method, operation in methods.items()
        if method in _HTTP_METHODS
    }


class RouteContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_test_app(
            config_overrides={
                "SQLALCHEMY_BINDS": {"auth": f"sqlite:///{_AUTH_DB_TEMP.name}"},
            }
        )
        with cls.app.app_context():
            db.create_all(bind_key="auth")

    def test_operations_match_committed_specs(self) -> None:
        """Every (method, path, operationId) the app serves matches the committed
        specs, so a renamed operationId or a dropped route fails here before the
        CI `export_openapi --check` step. Regenerate with
        `python -m backend.scripts.export_openapi` when the change is intended."""
        public_yaml, ui_json = render_specs(self.app)
        cases = (
            (PUBLIC_SPEC_PATH, yaml.safe_load(public_yaml), yaml.safe_load(PUBLIC_SPEC_PATH.read_text())),
            (UI_SPEC_PATH, json.loads(ui_json), json.loads(UI_SPEC_PATH.read_text())),
        )
        for path, rendered, committed in cases:
            with self.subTest(spec=path.name):
                rendered_ops = _operations(rendered)
                committed_ops = _operations(committed)
                self.assertGreater(len(committed_ops), 0)
                self.assertEqual(sorted(rendered_ops - committed_ops), [], "served but not committed")
                self.assertEqual(sorted(committed_ops - rendered_ops), [], "committed but not served")

def tearDownModule() -> None:
    os.unlink(_AUTH_DB_TEMP.name)


if __name__ == "__main__":
    unittest.main()
