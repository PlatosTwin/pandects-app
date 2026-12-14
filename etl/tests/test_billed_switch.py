# pyright: reportAny=false, reportPrivateUsage=false
"""The billed-provider switch: off by default, and the only place a billed client is built."""
import ast
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import dagster as dg

from etl.defs.resources import PipelineConfig, load_pipeline_config
from etl.utils import billed
from etl.utils.billed import BilledProvidersDisabled

ETL_SRC = Path(__file__).resolve().parents[1] / "src" / "etl"
BILLED_MODULE = ETL_SRC / "utils" / "billed.py"
BILLED_SDKS = {"openai", "anthropic", "voyageai"}
CLIENT_CLASSES = {"OpenAI", "AsyncOpenAI", "AzureOpenAI", "Anthropic", "AsyncAnthropic"}
ALL_KEYS = {"OPENAI_API_KEY": "k", "VOYAGE_API_KEY": "k", "ANTHROPIC_API_KEY": "k", "DEEPSEEK_API_KEY": "k"}

# Every function in the pipeline that hands out a billed client.
ASSET_CLIENT_FACTORIES = (
    ("etl.defs.f_xml_asset", "_oai_client"),
    ("etl.defs.d_ai_repair_asset", "_oai_client"),
    ("etl.defs.h_taxonomy_asset", "_oai_client"),
    ("etl.defs.i_tx_metadata_asset", "_oai_client"),
    ("etl.defs.k_tax_module_asset", "_oai_client"),
    ("etl.defs.f_xml_repair_cycle_asset", "_oai_client"),
    ("etl.defs.j_embed_sections_asset", "_voyage_client"),
)


def _env(**values: str):
    """The process environment without any switch or key, plus `values`."""
    clean = {k: v for k, v in os.environ.items() if k != "PANDECTS_ALLOW_BILLED_PROVIDERS" and k not in ALL_KEYS}
    return patch.dict(os.environ, {**clean, **values}, clear=True)


class _SwitchCase(unittest.TestCase):
    def setUp(self) -> None:
        billed.reset()
        self.addCleanup(billed.reset)


class SwitchOffTests(_SwitchCase):
    def test_the_switch_is_off_by_default(self) -> None:
        with _env():
            self.assertFalse(billed.billed_providers_allowed())
        self.assertFalse(PipelineConfig().allow_billed_providers)
        self.assertFalse(load_pipeline_config().allow_billed_providers)

    def test_no_billed_client_can_be_built_when_off_even_with_api_keys_set(self) -> None:
        sdk = MagicMock()
        with _env(**ALL_KEYS), patch.object(importlib, "import_module", return_value=sdk) as imported:
            for build in (
                lambda: billed.openai_client("test"),
                lambda: billed.deepseek_client("test", base_url="https://api.deepseek.com"),
                lambda: billed.voyage_client("test"),
                lambda: billed.anthropic_client("test"),
            ):
                with self.assertRaisesRegex(BilledProvidersDisabled, "billed providers are off"):
                    _ = build()
            imported.assert_not_called()
        sdk.OpenAI.assert_not_called()
        sdk.Client.assert_not_called()
        sdk.Anthropic.assert_not_called()

    def test_every_pipeline_client_factory_refuses_when_off(self) -> None:
        for module_name, factory_name in ASSET_CLIENT_FACTORIES:
            factory = getattr(importlib.import_module(module_name), factory_name)
            with self.subTest(module=module_name), _env(**ALL_KEYS):
                with self.assertRaises(BilledProvidersDisabled):
                    _ = factory()

    def test_a_config_that_says_off_turns_an_earlier_on_back_off(self) -> None:
        billed.configure(True)
        billed.configure(False)
        with _env():
            self.assertFalse(billed.billed_providers_allowed())


    def test_inside_a_run_the_config_wins_over_the_environment_variable(self) -> None:
        billed.configure(False)
        with _env(PANDECTS_ALLOW_BILLED_PROVIDERS="1"):
            self.assertFalse(billed.billed_providers_allowed())

    def test_a_step_with_no_work_passes_while_the_switch_is_off(self) -> None:
        from etl.defs import d_ai_repair_asset

        context = dg.build_asset_context()
        with _env(OPENAI_API_KEY="k"):
            polled = d_ai_repair_asset._poll_ai_repair_batches(  # pyright: ignore[reportPrivateUsage]
                context, _NoDb(), PipelineConfig(), [], log_prefix="t"  # pyright: ignore[reportArgumentType]
            )
        self.assertEqual(polled, [])


class _NoDb:
    database: str = "pdx"

    def get_engine(self) -> object:
        return object()


class SwitchOnTests(_SwitchCase):
    def test_the_environment_variable_turns_it_on(self) -> None:
        for value in ("1", "true", "YES", " on "):
            with _env(PANDECTS_ALLOW_BILLED_PROVIDERS=value):
                self.assertTrue(billed.billed_providers_allowed(), value)
        for value in ("", "0", "false", "no"):
            with _env(PANDECTS_ALLOW_BILLED_PROVIDERS=value):
                self.assertFalse(billed.billed_providers_allowed(), value)

    def test_clients_are_built_when_on(self) -> None:
        sdk = MagicMock()
        billed.configure(True)
        with _env(**ALL_KEYS), patch.object(importlib, "import_module", return_value=sdk):
            _ = billed.openai_client("test")
            _ = billed.deepseek_client("test", base_url="https://api.deepseek.com")
            _ = billed.voyage_client("test")
            _ = billed.anthropic_client("test")
        self.assertEqual(sdk.OpenAI.call_args_list[0].kwargs, {"api_key": "k"})
        self.assertEqual(sdk.OpenAI.call_args_list[1].kwargs, {"api_key": "k", "base_url": "https://api.deepseek.com"})
        sdk.Client.assert_called_once_with(api_key="k")
        sdk.Anthropic.assert_called_once_with(api_key="k")

    def test_a_missing_key_is_still_an_error_when_on(self) -> None:
        from etl.defs.f_xml_asset import _oai_client

        billed.configure(True)
        with _env(), self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is required for xml_verify_asset"):
            _ = _oai_client()

    def test_the_pipeline_config_of_a_run_sets_the_switch(self) -> None:
        seen: list[bool] = []

        @dg.asset
        def probe(pipeline_config: PipelineConfig) -> None:
            _ = pipeline_config
            seen.append(billed.billed_providers_allowed())

        with _env():
            for allow in (True, False):
                result = dg.materialize(
                    [probe], resources={"pipeline_config": PipelineConfig(allow_billed_providers=allow)}
                )
                self.assertTrue(result.success)
        self.assertEqual(seen, [True, False])

    def test_the_switch_is_forgotten_when_the_run_ends(self) -> None:
        @dg.asset
        def probe(pipeline_config: PipelineConfig) -> None:
            _ = pipeline_config

        with _env():
            _ = dg.materialize([probe], resources={"pipeline_config": PipelineConfig(allow_billed_providers=True)})
            self.assertFalse(billed.billed_providers_allowed())


def _runtime_nodes(tree: ast.Module) -> list[ast.AST]:
    """Every node of the module except the bodies of `if TYPE_CHECKING:` blocks."""
    nodes: list[ast.AST] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If):
            test = node.test
            name = test.id if isinstance(test, ast.Name) else test.attr if isinstance(test, ast.Attribute) else ""
            if name == "TYPE_CHECKING":
                for child in node.orelse:
                    visit(child)
                return
        nodes.append(node)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return nodes


def _billed_sdk_uses(path: Path) -> list[str]:
    found: list[str] = []
    for node in _runtime_nodes(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            found.extend(f"import {a.name}" for a in node.names if a.name.split(".")[0] in BILLED_SDKS)
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in BILLED_SDKS:
            # An SDK's exception classes cannot send a request, so a module may import
            # them to handle a provider error. Anything else must come through billed.
            if not all(a.name.endswith("Error") for a in node.names):
                found.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call):
            func = node.func
            called = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if called in CLIENT_CLASSES:
                found.append(f"{called}(...)")
            if called in {"import_module", "__import__"} and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and str(arg.value).split(".")[0] in BILLED_SDKS:
                    found.append(f"{called}({arg.value!r})")
    return found


PROVIDER_HOSTS = ("api.openai.com", "api.anthropic.com", "api.voyageai.com")


class OnePlaceTests(unittest.TestCase):
    def test_no_module_names_a_provider_host(self) -> None:
        # Catches a raw HTTP call that skips the SDK. DeepSeek's host is a base_url
        # passed to billed.deepseek_client, so it is not listed.
        offenders = {
            str(path.relative_to(ETL_SRC)): [host for host in PROVIDER_HOSTS if host in path.read_text()]
            for path in sorted(ETL_SRC.rglob("*.py"))
        }
        self.assertEqual({k: v for k, v in offenders.items() if v}, {})

    def test_only_the_billed_module_imports_a_billed_sdk_or_builds_a_client(self) -> None:
        offenders = {
            str(path.relative_to(ETL_SRC)): uses
            for path in sorted(ETL_SRC.rglob("*.py"))
            if path != BILLED_MODULE and (uses := _billed_sdk_uses(path))
        }
        self.assertEqual(offenders, {}, "build billed clients through etl.utils.billed")

    def test_the_scan_sees_the_billed_module_itself(self) -> None:
        self.assertEqual(
            sorted(set(_billed_sdk_uses(BILLED_MODULE))),
            [
                "Anthropic(...)",
                "OpenAI(...)",
                "import_module('anthropic')",
                "import_module('openai')",
                "import_module('voyageai')",
            ],
        )

    def test_the_scan_catches_each_kind_of_use_and_skips_type_only_imports(self) -> None:
        source = (
            "from openai import APIError, RateLimitError\n"
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from openai import OpenAI\n"
            "import anthropic\n"
            "def f():\n    from openai import OpenAI\n    return OpenAI(api_key='k')\n"
            "v = __import__('voyageai')\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.py"
            _ = path.write_text(source)
            self.assertEqual(
                sorted(_billed_sdk_uses(path)),
                ["OpenAI(...)", "__import__('voyageai')", "from openai import ...", "import anthropic"],
            )


if __name__ == "__main__":
    _ = unittest.main()
