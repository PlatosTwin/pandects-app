import unittest
from unittest.mock import patch

# backend.app builds an app at import, so the test env guard comes first.
from backend.tests.support import env as env  # noqa: F401  (installs the env guard)
import backend.app as backend_app


class AuthDependencyTests(unittest.TestCase):
    def test_auth_dep_wrappers_follow_runtime_monkeypatches(self) -> None:
        _search_deps, _agreements_deps, _reference_data_deps, _tax_clauses_deps, auth_deps = (
            backend_app._build_route_deps()
        )
        calls: list[str] = []
        with patch.object(backend_app, "_verify_turnstile_token", lambda *, token: calls.append(token)):
            auth_deps._verify_turnstile_token(token="abc")
        self.assertEqual(calls, ["abc"])


if __name__ == "__main__":
    unittest.main()
