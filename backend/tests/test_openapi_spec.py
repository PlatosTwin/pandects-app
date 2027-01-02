"""The OpenAPI specs cover every `/v1` route.

`backend/scripts/export_openapi.py` writes the public spec (flask-smorest
resources) and the UI spec (public + `backend/schemas/ui_api.UI_OPERATIONS`).
These tests fail when a `/v1` Flask rule is documented in neither, or when a
UI operation names a route that no longer exists. CI separately runs the
exporter with `--check` so the committed files match.
"""

import json
import re
import unittest
from pathlib import Path
from typing import Any

import yaml

from backend.tests.support.app_case import AuthDbTestCase
from backend.models.agreement_values import AGREEMENT_ENUM_VALUES
from backend.scripts.export_openapi import render_specs
from backend.schemas.ui_api import UI_OPERATIONS

_PUBLISHED_SCHEMA = Path(__file__).resolve().parents[2] / "bulk" / "schema_docs" / "pandects.dbml"

# `/v1` rules the web client never calls as JSON APIs: the MCP OAuth
# authorization server (spec'd by RFC 8414 / OpenID discovery, not this API)
# and the Zitadel server-to-server notification webhook.
UNDOCUMENTED_V1_RULES = frozenset(
    {
        ("get", "/v1/auth/oauth/.well-known/oauth-authorization-server"),
        ("get", "/v1/auth/oauth/.well-known/openid-configuration"),
        ("get", "/v1/auth/oauth/jwks.json"),
        ("post", "/v1/auth/oauth/register"),
        ("post", "/v1/auth/oauth/token"),
        ("post", "/v1/auth/zitadel/notifications/email"),
    }
)

_CONVERTER_RE = re.compile(r"<(?:[a-z]+:)?([a-zA-Z_][a-zA-Z0-9_]*)>")


def _openapi_path(rule: str) -> str:
    return _CONVERTER_RE.sub(r"{\1}", rule)


class OpenApiSpecCoverageTests(AuthDbTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        public_yaml, ui_json = render_specs(cls.app)
        cls.public_spec = yaml.safe_load(public_yaml)
        cls.ui_spec = json.loads(ui_json)
        cls.v1_rules = {
            (method.lower(), _openapi_path(rule.rule))
            for rule in cls.app.url_map.iter_rules()
            if rule.rule.startswith("/v1/")
            for method in (rule.methods or set()) - {"HEAD", "OPTIONS"}
        }

    def _documented(self) -> set[tuple[str, str]]:
        paths: dict[str, dict[str, object]] = self.ui_spec["paths"]
        return {
            (method, path)
            for path, methods in paths.items()
            for method in methods
            if method in {"get", "post", "put", "patch", "delete"}
        }

    def test_every_v1_rule_is_documented(self) -> None:
        missing = sorted(self.v1_rules - self._documented() - UNDOCUMENTED_V1_RULES)
        self.assertEqual(
            missing,
            [],
            "Document these routes: add a flask-smorest @blp.response, or a UiOperation in "
            "backend/schemas/ui_api.py (ui_auth.py / ui_favorites.py), then run "
            "`python -m backend.scripts.export_openapi`.",
        )

    def test_every_ui_operation_matches_a_route(self) -> None:
        stale = sorted(
            (op.method, op.path)
            for op in UI_OPERATIONS
            if (op.method, op.path) not in self.v1_rules
        )
        self.assertEqual(stale, [], "UiOperation entries without a matching Flask rule")

    def test_undocumented_allowlist_is_current(self) -> None:
        self.assertEqual(sorted(UNDOCUMENTED_V1_RULES - self.v1_rules), [])

    def test_operation_ids_are_unique(self) -> None:
        ids = [
            operation["operationId"]
            for methods in self.ui_spec["paths"].values()
            for operation in methods.values()
            if isinstance(operation, dict) and "operationId" in operation
        ]
        duplicates = sorted({op_id for op_id in ids if ids.count(op_id) > 1})
        self.assertEqual(duplicates, [])

    def test_error_envelope_is_documented(self) -> None:
        error = self.ui_spec["components"]["schemas"]["Error"]
        self.assertEqual(sorted(error["properties"]), ["error", "message"])
        self.assertEqual(sorted(error["required"]), ["error", "message"])

    def test_agreement_search_omits_section_only_options(self) -> None:
        def parameters(path: str) -> set[str]:
            return {item["name"] for item in self.ui_spec["paths"][path]["get"]["parameters"]}

        sections = parameters("/v1/sections")
        agreements = parameters("/v1/search/agreements")
        self.assertEqual(sections - agreements, {"metadata", "include_xml"})
        self.assertTrue({"text_query", "standard_id", "sort_direction"} <= agreements)

    def _public_query_parameters(self) -> list[tuple[str, dict[str, Any]]]:
        return [
            (path, parameter)
            for path, methods in self.public_spec["paths"].items()
            for parameter in methods["get"].get("parameters", [])
        ]

    def test_every_query_parameter_has_a_description_or_a_list_of_values(self) -> None:
        bare = [
            f"{path} {parameter['name']}"
            for path, parameter in self._public_query_parameters()
            if not parameter.get("description")
            and "enum" not in {**parameter["schema"], **parameter["schema"].get("items", {})}
        ]
        self.assertEqual(bare, [])

    def test_price_filters_are_described(self) -> None:
        described = {
            parameter["name"]: parameter.get("description", "")
            for _, parameter in self._public_query_parameters()
            if parameter["name"].startswith("transaction_price_")
        }
        self.assertEqual(len(described), 6)
        for name, description in described.items():
            with self.subTest(parameter=name):
                self.assertIn("US dollars", description)

    def test_response_prices_are_numbers(self) -> None:
        prices = [
            (name, field, schema)
            for name, component in self.ui_spec["components"]["schemas"].items()
            for field, schema in component.get("properties", {}).items()
            if field.startswith("transaction_price_")
        ]
        self.assertIn("TaxClauseItem", {name for name, _, _ in prices})
        self.assertEqual([(name, field) for name, field, schema in prices if schema.get("type") != "number"], [])

    def test_deal_detail_filters_list_the_values_of_the_database(self) -> None:
        published = dict(re.findall(r"^Enum (\w+) \{\n(.*?)^\}", _PUBLISHED_SCHEMA.read_text(), re.M | re.S))
        for column, values in AGREEMENT_ENUM_VALUES.items():
            self.assertEqual(re.findall(r'"(.+)"', published[column]), list(values), column)
        seen = set()
        for path, parameter in self._public_query_parameters():
            name = parameter["name"]
            if name not in AGREEMENT_ENUM_VALUES:
                continue
            seen.add(name)
            with self.subTest(path=path, parameter=name):
                # The schema must not list them: the endpoint accepts an unknown value.
                self.assertNotIn("enum", parameter["schema"]["items"])
                for value in AGREEMENT_ENUM_VALUES[name]:
                    self.assertIn(f"`{value}`", parameter["description"])
        self.assertEqual(seen, set(AGREEMENT_ENUM_VALUES))

    def test_the_api_key_header_is_documented_and_optional(self) -> None:
        scheme = self.public_spec["components"]["securitySchemes"]["ApiKey"]
        self.assertEqual((scheme["type"], scheme["in"], scheme["name"]), ("apiKey", "header", "X-API-Key"))
        self.assertEqual(self.public_spec["security"], [{}, {"ApiKey": []}])
        # The web client signs in with a cookie, and the account routes refuse a key.
        self.assertNotIn("security", self.ui_spec)

    def test_filing_date_filters_use_calendar_dates(self) -> None:
        for path in ("/v1/sections", "/v1/search/agreements", "/v1/agreements"):
            parameters = self.ui_spec["paths"][path]["get"]["parameters"]
            schemas = {item["name"]: item["schema"] for item in parameters}
            for field in ("filed_after", "filed_before"):
                with self.subTest(path=path, field=field):
                    self.assertEqual(schemas[field]["format"], "date")

    def test_section_fields_with_missing_values_are_required_and_nullable(self) -> None:
        titles = ("article_title", "section_title")
        for name, fields in (
            ("SectionItem", (*titles, "target", "acquirer", "year")),
            ("SectionResponse", titles),
        ):
            schema = self.ui_spec["components"]["schemas"][name]
            for field in fields:
                with self.subTest(schema=name, field=field):
                    self.assertIn(field, schema["required"])
                    self.assertTrue(schema["properties"][field]["nullable"])


if __name__ == "__main__":
    unittest.main()
