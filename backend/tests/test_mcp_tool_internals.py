"""MCP tool registry internals: handler arguments, shared arg schemas, counsel catalog args."""

from __future__ import annotations

import unittest
from typing import ClassVar, cast

from flask import Flask

import backend.tests.test_mcp as mcp_fixture

# The routing call_tool used before it read handler signatures: which value each
# tool's handler received. Every tool also received principal.
_AGREEMENTS = {
    "search_agreements", "list_agreements", "get_agreement", "get_agreements_batch", "get_section",
    "get_section_snippet", "get_section_snippets_batch", "get_sections_batch",
    "get_agreement_tax_clauses", "get_section_tax_clauses", "list_filter_options",
    "get_agreements_summary", "get_agreement_trends",
}
_SECTIONS = {"search_sections", "list_agreement_sections", "list_agreement_sections_batch"}
_REFERENCE = {
    "get_clause_taxonomy", "get_tax_clause_taxonomy", "get_counsel_catalog", "get_naics_catalog",
    "suggest_clause_families",
}
_PAYLOAD = {
    "search_agreements", "search_sections", "search_tax_clauses", "list_agreements",
    "list_agreement_sections", "list_agreement_sections_batch", "get_agreement", "get_agreements_batch",
    "get_section", "get_section_snippet", "get_section_snippets_batch", "get_sections_batch",
    "get_agreement_tax_clauses", "get_section_tax_clauses", "list_filter_options",
    "suggest_clause_families", "get_counsel_catalog", "get_server_capabilities", "submit_feedback",
    "get_agreement_trends",
}


def _old_routing(name: str) -> dict[str, str]:
    routing = {"principal": "principal"}
    if name in _AGREEMENTS:
        routing["deps"] = "agreements_deps"
    if name in _SECTIONS:
        routing["deps"] = "sections_service_deps"
    if name == "search_tax_clauses":
        routing["deps"] = "tax_clauses_service_deps"
    if name == "search_sections":
        routing["agreements_deps"] = "agreements_deps"
    if name in _REFERENCE:
        routing["deps"] = "reference_data_deps"
    if name in _PAYLOAD:
        routing["payload"] = "payload"
    if name == "get_agreement_trends":
        routing["reference_data_deps"] = "reference_data_deps"
    if name == "submit_feedback":
        routing["known_tool_names"] = "known_tool_names"
    return routing


class HandlerArgumentTests(unittest.TestCase):
    def test_every_handler_gets_the_values_it_got_before(self):
        from backend.mcp.tools import _tool_specs
        from backend.mcp.tools.dispatch import handler_argument_sources

        specs = _tool_specs()
        self.assertEqual(len(specs), 25)
        for spec in specs:
            with self.subTest(tool=spec.name):
                self.assertEqual(dict(handler_argument_sources(spec.handler)), _old_routing(spec.name))

    def test_unknown_parameter_is_reported(self):
        from backend.mcp.tools.dispatch import handler_argument_sources

        def handler(*, principal: object, mystery: int) -> object:
            raise AssertionError

        with self.assertRaisesRegex(TypeError, "mystery"):
            _ = handler_argument_sources(handler)  # pyright: ignore[reportArgumentType]


class SharedArgSchemaTests(unittest.TestCase):
    def test_advertised_schemas_come_from_the_validated_classes(self):
        from backend.mcp.tools import _base_tool_specs
        from backend.mcp.tools import args_schemas
        from backend.mcp.tools.schema_utils import _schema_input_schema

        specs = {spec.name: spec for spec in _base_tool_specs()}
        for tool, schema_class in (
            ("suggest_clause_families", args_schemas.McpSuggestClauseFamiliesArgsSchema),
            ("get_section_snippet", args_schemas.McpSectionSnippetArgsSchema),
            ("get_section_snippets_batch", args_schemas.McpBatchSectionSnippetsArgsSchema),
            ("get_sections_batch", args_schemas.McpBatchSectionsArgsSchema),
        ):
            with self.subTest(tool=tool):
                advertised = cast(dict[str, object], specs[tool].input_schema["properties"])
                generated = cast(dict[str, object], _schema_input_schema(schema_class())["properties"])
                for field_name, field_schema in generated.items():
                    self.assertEqual(
                        {k: v for k, v in cast(dict[str, object], advertised[field_name]).items() if k != "description"},
                        {k: v for k, v in cast(dict[str, object], field_schema).items() if k != "description"},
                    )
                self.assertEqual(sorted(advertised), sorted(generated))

    def test_merged_agreement_schemas_are_built_once(self):
        from backend.mcp.tools.args_schemas import list_agreements_args_schema, search_agreements_args_schema

        self.assertIs(list_agreements_args_schema(), list_agreements_args_schema())
        self.assertIs(search_agreements_args_schema(), search_agreements_args_schema())


class CounselCatalogArgTests(unittest.TestCase):
    app: ClassVar[Flask]

    @classmethod
    def setUpClass(cls) -> None:
        mcp_fixture.McpTests.setUpClass.__func__(cls)  # pyright: ignore[reportFunctionMemberAccess]

    setUp = mcp_fixture.McpTests.setUp
    _bearer = mcp_fixture.McpTests._bearer
    _bearer_for_subject = mcp_fixture.McpTests._bearer_for_subject

    def _call(self, arguments: dict[str, object]) -> dict[str, object]:
        res = self.app.test_client().post(
            "/mcp",
            headers={"Authorization": self._bearer()},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_counsel_catalog", "arguments": arguments},
            },
        )
        return cast(dict[str, object], res.get_json())

    def test_invalid_limit_or_query_is_an_argument_error(self):
        for arguments in ({"limit": -1}, {"limit": 0}, {"limit": True}, {"limit": "5"}, {"query": 3}):
            with self.subTest(arguments=arguments):
                body = self._call(arguments)
                self.assertEqual(cast(dict[str, object], body["error"])["code"], -32602)

    def test_valid_arguments_keep_their_meaning(self):
        def names(arguments: dict[str, object]) -> list[str]:
            result = cast(dict[str, object], self._call(arguments)["result"])
            rows = cast(list[dict[str, object]], cast(dict[str, object], result["structuredContent"])["counsel"])
            return [cast(str, row["canonical_name"]) for row in rows]

        everything = names({})
        self.assertEqual(len(everything), 2)
        self.assertEqual(names({"limit": 1}), everything[:1])
        self.assertEqual(names({"query": "wachtell"}), ["Wachtell, Lipton, Rosen & Katz"])
        self.assertEqual(names({"query": None, "limit": None}), everything)
        self.assertEqual(names({"unexpected": 1}), everything)


if __name__ == "__main__":
    unittest.main()
