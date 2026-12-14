import os
import tempfile
import unittest
from unittest.mock import patch

# backend.app builds an app at import, so the env must be set first.
for _key, _value in {
    "SKIP_MAIN_DB_REFLECTION": "1",
    "MARIADB_USER": "root",
    "MARIADB_PASSWORD": "password",
    "MARIADB_HOST": "127.0.0.1",
    "MARIADB_DATABASE": "pdx",
    "AUTH_SECRET_KEY": "test-auth-secret",
    "PUBLIC_API_BASE_URL": "http://localhost:5000",
    "PUBLIC_FRONTEND_BASE_URL": "http://localhost:8080",
}.items():
    os.environ.setdefault(_key, _value)
_AUTH_DB_TEMP = tempfile.NamedTemporaryFile(prefix="pandects_auth_deps_", suffix=".sqlite", delete=False)
_AUTH_DB_TEMP.close()
os.environ.setdefault("AUTH_DATABASE_URI", f"sqlite:///{_AUTH_DB_TEMP.name}")

import backend.app as backend_app  # noqa: E402


class AuthDependencyTests(unittest.TestCase):
    def test_auth_dep_wrappers_follow_runtime_monkeypatches(self) -> None:
        _search_deps, _agreements_deps, _reference_data_deps, _tax_clauses_deps, auth_deps = (
            backend_app._build_route_deps()
        )
        calls: list[str] = []
        with patch.object(backend_app, "_verify_turnstile_token", lambda *, token: calls.append(token)):
            auth_deps._verify_turnstile_token(token="abc")
        self.assertEqual(calls, ["abc"])


def tearDownModule() -> None:
    os.unlink(_AUTH_DB_TEMP.name)


if __name__ == "__main__":
    unittest.main()
