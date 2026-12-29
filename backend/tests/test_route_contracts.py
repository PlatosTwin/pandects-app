import json
import unittest
from typing import cast

import yaml

from backend.tests.support.app_case import AuthDbTestCase
from backend.scripts.export_openapi import PUBLIC_SPEC_PATH, UI_SPEC_PATH, render_specs

_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})


def _operations(spec: dict[str, object]) -> set[tuple[str, str, str]]:
    paths = cast(dict[str, dict[str, object]], spec["paths"])
    return {
        (method, path, cast(dict[str, str], operation)["operationId"])
        for path, methods in paths.items()
        for method, operation in methods.items()
        if method in _HTTP_METHODS
    }


class RouteContractTests(AuthDbTestCase):
    def test_private_equity_filters_and_results_distinguish_the_two_roles(self) -> None:
        public_yaml, _ = render_specs(self.app)
        spec = yaml.safe_load(public_yaml)
        for path in ("/v1/agreements", "/v1/search/agreements", "/v1/sections", "/v1/tax-clauses"):
            with self.subTest(path=path):
                params = {p["name"]: p for p in spec["paths"][path]["get"]["parameters"]}
                self.assertIn("majority stake", params["target_pe"]["description"])
                self.assertIn("portfolio company", params["acquirer_pe"]["description"])
        for name in ("AgreementListItem", "AgreementResponse", "AgreementSearchResult", "SectionsResultMetadata"):
            with self.subTest(schema=name):
                fields = spec["components"]["schemas"][name]["properties"]
                self.assertIn("controls", fields["target_pe"]["description"])
                self.assertIn("acquisition vehicle", fields["acquirer_pe"]["description"])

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


if __name__ == "__main__":
    unittest.main()
