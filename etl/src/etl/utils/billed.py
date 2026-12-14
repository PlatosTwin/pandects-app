"""The one place that builds a client for a billed model API.

Billed providers are OpenAI, Anthropic, Voyage and DeepSeek. Every client for
one of them is built by a function in this module, and each function first
calls `require_billed_providers`. The switch is off by default, so a job, an
asset, a script or an agent command that reaches a billed step stops with
`BilledProvidersDisabled` before any request is sent.

Turn the switch on in one of two ways:
- `allow_billed_providers: true` in the `pipeline_config` resource config
  (Dagster calls `configure` when it sets the resource up for a run);
- `PANDECTS_ALLOW_BILLED_PROVIDERS=1` in the environment, for code that runs
  outside a Dagster run (a script, the agent commands).

Inside a Dagster run the run's config alone decides: the environment variable
is ignored there, so a value left in a `.env` file cannot turn billing on for
a run whose config says off. Never put the variable in a `.env` file.

`tests/test_billed_switch.py` checks that no other module in `etl` imports a
billed SDK at run time or builds a client. TypeSafe (page classification) is
not behind this switch.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import importlib
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openai import OpenAI

_TRUTHY = {"1", "true", "yes", "on"}

# Set by `configure`; None until a pipeline config was set up in this process.
_config_allows: bool | None = None


class BilledProvidersDisabled(RuntimeError):
    """A billed client was asked for while the switch is off."""


def configure(allow: bool) -> None:
    """Record the `allow_billed_providers` value of the active pipeline config."""
    global _config_allows  # noqa: PLW0603 - one process-wide switch is the point
    _config_allows = bool(allow)


def reset() -> None:
    """Forget the pipeline config value: called when a run's resource is torn down, and by tests."""
    global _config_allows  # noqa: PLW0603
    _config_allows = None


def billed_providers_allowed() -> bool:
    # Inside a Dagster run the run's config decides, so a variable left in a .env
    # file cannot turn billing on for a run whose config says off.
    if _config_allows is not None:
        return _config_allows
    return os.environ.get("PANDECTS_ALLOW_BILLED_PROVIDERS", "").strip().lower() in _TRUTHY


def require_billed_providers(provider: str, purpose: str) -> None:
    if billed_providers_allowed():
        return
    raise BilledProvidersDisabled(
        f"{purpose} needs the billed {provider} API, and billed providers are off. "
        + "Use the agent contract for this step (see etl/ARCHITECTURE.md), or, with the "
        + "owner's go-ahead for the spend, set allow_billed_providers: true in the "
        + "pipeline_config resource config of the Dagster run, or, outside a Dagster run "
        + "(a script, the agent commands), PANDECTS_ALLOW_BILLED_PROVIDERS=1."
    )


def _api_key(env_name: str, value: str | None, purpose: str) -> str:
    if not value:
        raise ValueError(f"{env_name} is required for {purpose}.")
    return value


def openai_client(purpose: str) -> OpenAI:
    """An OpenAI client. `purpose` names the caller in the error messages."""
    require_billed_providers("OpenAI", purpose)
    api_key = _api_key("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY"), purpose)
    return importlib.import_module("openai").OpenAI(api_key=api_key)


def deepseek_client(purpose: str, *, base_url: str) -> OpenAI:
    """A DeepSeek client. DeepSeek speaks the OpenAI protocol, so the SDK is the same."""
    require_billed_providers("DeepSeek", purpose)
    api_key = _api_key("DEEPSEEK_API_KEY", os.environ.get("DEEPSEEK_API_KEY"), purpose)
    return importlib.import_module("openai").OpenAI(api_key=api_key, base_url=base_url)


def voyage_client(purpose: str) -> Any:
    require_billed_providers("Voyage", purpose)
    api_key = _api_key("VOYAGE_API_KEY", os.environ.get("VOYAGE_API_KEY"), purpose)
    return importlib.import_module("voyageai").Client(api_key=api_key)


def anthropic_client(purpose: str) -> Any:
    """No ETL step uses Anthropic today. A future one must build its client here."""
    require_billed_providers("Anthropic", purpose)
    api_key = _api_key("ANTHROPIC_API_KEY", os.environ.get("ANTHROPIC_API_KEY"), purpose)
    return importlib.import_module("anthropic").Anthropic(api_key=api_key)
