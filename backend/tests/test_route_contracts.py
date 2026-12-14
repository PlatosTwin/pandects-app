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
