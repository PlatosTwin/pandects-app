"""Every MCP tool is named in the public MCP technical docs."""

import unittest
from pathlib import Path

from backend.mcp.tools import _tool_specs

_TECHNICAL_DETAILS = Path(__file__).resolve().parents[2] / "docs" / "docs" / "mcp" / "technical-details.md"


class McpDocsCoverageTests(unittest.TestCase):
    def test_every_tool_is_named_in_technical_details(self) -> None:
        text = _TECHNICAL_DETAILS.read_text()
        specs = _tool_specs()
        self.assertGreater(len(specs), 0)
        missing = sorted(spec.name for spec in specs if f"`{spec.name}`" not in text)
        self.assertEqual(
            missing,
            [],
            f"Describe these MCP tools in {_TECHNICAL_DETAILS.relative_to(_TECHNICAL_DETAILS.parents[3])}",
        )


if __name__ == "__main__":
    unittest.main()
