"""The JSON and SSE tools/call paths share one error contract.

Each case sends the same call through both paths and compares the JSON-RPC
error (or result) that comes back. The fixture database and tokens are the
ones ``test_mcp.McpFixtureCase`` builds; its tests are not re-run here.
"""

from __future__ import annotations

import json
import unittest
from typing import cast
from unittest.mock import patch

from sqlalchemy.exc import SQLAlchemyError

import backend.tests.test_mcp as mcp_fixture

_ALL_SCOPES = "sections:search agreements:search agreements:read"


class McpDispatchPathTests(mcp_fixture.McpFixtureCase):
    def _request(self, name: str, arguments: dict[str, object], *, scope: str, sse: bool):
        params: dict[str, object] = {"name": name, "arguments": arguments}
        headers = {"Authorization": self._bearer(scope=scope)}
        if sse:
            params["_meta"] = {"progressToken": "dispatch-paths"}
            headers["Accept"] = "text/event-stream"
        else:
            headers["Accept"] = "application/json"
        return self.app.test_client().post(
            "/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": params},
        )

    def _json_body(self, name: str, arguments: dict[str, object], *, scope: str = _ALL_SCOPES):
        res = self._request(name, arguments, scope=scope, sse=False)
        self.assertIn("application/json", res.headers["Content-Type"])
        return res.status_code, cast(dict[str, object], res.get_json())

    def _sse_body(self, name: str, arguments: dict[str, object], *, scope: str = _ALL_SCOPES):
        res = self._request(name, arguments, scope=scope, sse=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/event-stream", res.headers["Content-Type"])
        events = [block for block in res.get_data(as_text=True).split("\n\n") if block.strip()]
        final = json.loads(events[-1].split("data: ", 1)[1])
        return cast(dict[str, object], final)

    def _assert_same_error(
        self,
        name: str,
        arguments: dict[str, object],
        *,
        code: int,
        scope: str = _ALL_SCOPES,
        json_status: int = 200,
    ) -> dict[str, object]:
        status, json_body = self._json_body(name, arguments, scope=scope)
        sse_body = self._sse_body(name, arguments, scope=scope)
        self.assertEqual(status, json_status)
        self.assertIn("error", json_body)
        json_error = cast(dict[str, object], json_body["error"])
        self.assertEqual(json_error["code"], code)
        self.assertEqual(sse_body["error"], json_error)
        self.assertEqual(sse_body["id"], json_body["id"])
        return json_error

    def test_unknown_tool(self):
        error = self._assert_same_error("no_such_tool", {}, code=-32601)
        self.assertEqual(error["message"], "Unknown tool: no_such_tool")

    def test_invalid_arguments(self):
        error = self._assert_same_error("search_agreements", {"page_size": "many"}, code=-32602)
        self.assertIn("page_size", cast(str, error["message"]))
        self.assertIn("page_size", cast(dict[str, object], error["data"]))

    def test_agent_visible_bad_request(self):
        error = self._assert_same_error("get_section", {"section_uuid": "not-a-uuid"}, code=-32602)
        self.assertEqual(error["message"], "Tool request was invalid. Invalid section_uuid.")

    def test_not_found(self):
        error = self._assert_same_error(
            "get_section", {"section_uuid": "00000000-0000-0000-0000-0000000000ff"}, code=-32002
        )
        self.assertEqual(error["data"], {"category": "not_found", "status_code": 404})

    def test_database_failure_ends_the_progress_stream_with_the_json_error(self):
        with (
            patch("backend.mcp.routes.call_tool", side_effect=SQLAlchemyError("private details")),
            patch("backend.mcp.routes.helpers.call_tool", side_effect=SQLAlchemyError("private details")),
            patch.object(self.app_module.db.session, "rollback") as rollback,
            self.assertLogs("backend.mcp.routes", level="ERROR"),
        ):
            error = self._assert_same_error("search_sections", {}, code=-32004, json_status=503)
        self.assertEqual(rollback.call_count, 2)
        self.assertEqual(error["message"], "Database is unavailable.")
        self.assertEqual(error["data"], {"category": "database", "status_code": 503, "retryable": True})

    def test_unexpected_tool_failure_returns_an_opaque_internal_error(self):
        with (
            patch("backend.mcp.routes.call_tool", side_effect=RuntimeError("private details")),
            patch("backend.mcp.routes.helpers.call_tool", side_effect=RuntimeError("private details")),
            self.assertLogs("backend.mcp.routes", level="ERROR"),
        ):
            error = self._assert_same_error("search_tax_clauses", {}, code=-32603)
        self.assertEqual(error, {"code": -32603, "message": "Internal server error."})

    def test_missing_scope_logs_and_maps_to_authorization_error(self):
        with self.assertLogs("backend.mcp.routes", level="WARNING") as json_logs:
            status, json_body = self._json_body(
                "get_agreement", {"agreement_uuid": "a1"}, scope="sections:search"
            )
        with self.assertLogs("backend.mcp.routes", level="WARNING") as sse_logs:
            sse_body = self._sse_body("get_agreement", {"agreement_uuid": "a1"}, scope="sections:search")
        self.assertEqual(status, 403)
        error = cast(dict[str, object], json_body["error"])
        self.assertEqual(error["code"], -32003)
        self.assertIn("agreements:read", str(error["message"]))
        self.assertEqual(
            error["data"], {"category": "authorization", "status_code": 403, "required_scope": "agreements:read"}
        )
        self.assertEqual(sse_body["error"], json_body["error"])
        for logs in (json_logs, sse_logs):
            self.assertTrue(any("mcp_tool_permission_denied" in line for line in logs.output))

    def test_output_contract_violation(self):
        from backend.mcp.tools import McpOutputValidationError

        failure = McpOutputValidationError({"structuredContent.results": "Missing required field."})
        with (
            patch("backend.mcp.routes.call_tool", side_effect=failure),
            patch("backend.mcp.routes.helpers.call_tool", side_effect=failure),
            self.assertLogs("backend.mcp.routes", level="ERROR") as logs,
        ):
            error = self._assert_same_error("search_agreements", {}, code=-32603)
        self.assertEqual(error["message"], "Tool result violated the advertised output contract.")
        self.assertEqual(error["data"], {"structuredContent.results": "Missing required field."})
        self.assertEqual(
            sum("mcp_tool_output_validation_failed" in line for line in logs.output), 2
        )

    def test_success_result_is_the_same(self):
        _, json_body = self._json_body("search_agreements", {"query": "Target"})
        sse_body = self._sse_body("search_agreements", {"query": "Target"})
        self.assertEqual(sse_body["result"], json_body["result"])

    def test_metrics_snapshot_counts_the_metrics_call_itself(self):
        from backend.mcp.metrics import get_mcp_metrics_registry

        for sse in (False, True):
            get_mcp_metrics_registry().reset()
            if sse:
                body = self._sse_body("get_server_metrics", {})
            else:
                body = self._json_body("get_server_metrics", {})[1]
            tool_calls = cast(
                dict[str, dict[str, object]],
                cast(dict[str, object], cast(dict[str, object], body["result"])["structuredContent"])[
                    "tool_calls"
                ],
            )
            self.assertEqual(tool_calls["get_server_metrics"]["calls"], 1, f"sse={sse}")


if __name__ == "__main__":
    unittest.main()
