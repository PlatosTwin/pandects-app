"""The Claude and OpenAI plugin bundles ship the same skill and the same MCP server."""

import json
import unittest
from pathlib import Path
from typing import cast

_MARKETPLACE = Path(__file__).resolve().parents[2] / "marketplace"
_CLAUDE = _MARKETPLACE / "claude-plugin" / "pandects"
_OPENAI = _MARKETPLACE / "openai-plugin" / "pandects"
_SKILL = Path("skills") / "pandects-research" / "SKILL.md"


def _mcp_url(path: Path) -> str:
    config = cast(dict[str, dict[str, dict[str, str]]], json.loads(path.read_text()))
    return config["mcpServers"]["pandects"]["url"]


class MarketplaceBundleTests(unittest.TestCase):
    def test_both_bundles_ship_the_same_skill(self) -> None:
        self.assertEqual(
            (_CLAUDE / _SKILL).read_text(),
            (_OPENAI / _SKILL).read_text(),
            "Edit both copies of skills/pandects-research/SKILL.md under marketplace/ together",
        )

    def test_both_bundles_point_at_the_same_mcp_url(self) -> None:
        claude_url = _mcp_url(_CLAUDE / ".mcp.json")
        self.assertTrue(claude_url.startswith("https://"))
        self.assertEqual(claude_url, _mcp_url(_OPENAI / "mcp.json"))


if __name__ == "__main__":
    _ = unittest.main()
