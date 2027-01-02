from __future__ import annotations

import unittest
from types import ModuleType
from typing import cast

from backend.tests.support.app_case import AuthDbTestCase


class McpOAuthRuntimeTests(AuthDbTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        import backend.auth.mcp_oauth_runtime as mcp_oauth_runtime

        cls.runtime: ModuleType = mcp_oauth_runtime

    def test_oauth_metadata_includes_required_oidc_arrays(self) -> None:
        payload = self.runtime.mcp_oauth_metadata()

        self.assertEqual(payload["issuer"], "http://localhost:5000/v1/auth/oauth")
        self.assertEqual(payload["subject_types_supported"], ["public"])
        self.assertEqual(payload["id_token_signing_alg_values_supported"], ["RS256"])

    def test_oauth_metadata_advertises_refresh_token_grant(self) -> None:
        payload = self.runtime.mcp_oauth_metadata()
        self.assertIn("refresh_token", payload["grant_types_supported"])

    def test_refresh_token_ttl_defaults_to_30_days(self) -> None:
        import os
        os.environ.pop("MCP_OAUTH_REFRESH_TOKEN_TTL_SECONDS", None)
        ttl = self.runtime.mcp_oauth_refresh_token_ttl_seconds()
        self.assertEqual(ttl, 2592000)

    def test_openid_configuration_endpoint_includes_required_oidc_arrays(self) -> None:
        client = self.app.test_client()

        response = client.get("/v1/auth/oauth/.well-known/openid-configuration")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        payload_obj = cast(object, response.get_json())
        self.assertIsInstance(payload_obj, dict)
        payload = cast(dict[str, object], payload_obj)
        self.assertEqual(payload["issuer"], "http://localhost:5000/v1/auth/oauth")
        self.assertEqual(payload["subject_types_supported"], ["public"])
        self.assertEqual(payload["id_token_signing_alg_values_supported"], ["RS256"])


if __name__ == "__main__":
    _ = unittest.main()
