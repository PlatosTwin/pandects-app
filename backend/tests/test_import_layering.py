"""Import layering guard for the backend packages.

Lower layers (services, core, models, auth, mcp) never import ``backend.app``
or the routes layer; they take deps types from ``backend.core.deps``. Core and
models also stay below services, mcp and auth. The allowlists name the only
exceptions; an entry that is no longer needed fails the test so it gets removed.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]

_LOWER_LAYERS = ("services", "core", "models", "auth", "mcp")
_NEVER_FROM_LOWER = ("backend.app", "backend.routes")
_BASE_LAYERS = ("core", "models")
_NEVER_FROM_BASE = ("backend.services", "backend.mcp", "backend.auth")

# backend/mcp/** cannot be edited yet; it still takes three deps types through
# the re-export in backend/routes/deps.py. Remove these when it imports
# backend.core.deps directly.
_ALLOWED: dict[str, set[str]] = {
    "mcp/routes/deps.py": {"backend.routes.deps"},
    "mcp/tools/__init__.py": {"backend.routes.deps"},
    "mcp/tools/handlers.py": {"backend.routes.deps"},
    "mcp/tools/shared.py": {"backend.routes.deps"},
    "core/rate_limit.py": {"backend.auth.session_runtime"},
}


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.lineno, node.module))
            # `from backend import app` names a module, not an attribute.
            found.extend((node.lineno, f"{node.module}.{alias.name}") for alias in node.names)
    return found


def _matches(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


class ImportLayeringTests(unittest.TestCase):
    def _violations(self) -> tuple[list[str], set[tuple[str, str]]]:
        violations: list[str] = []
        used_allowances: set[tuple[str, str]] = set()
        for layer in _LOWER_LAYERS:
            forbidden = _NEVER_FROM_LOWER + (_NEVER_FROM_BASE if layer in _BASE_LAYERS else ())
            for path in sorted((_BACKEND / layer).rglob("*.py")):
                rel = path.relative_to(_BACKEND).as_posix()
                allowed = _ALLOWED.get(rel, set())
                for line_no, module in _imported_modules(path):
                    if not any(_matches(module, prefix) for prefix in forbidden):
                        continue
                    allowance = next((a for a in allowed if _matches(module, a)), None)
                    if allowance is not None:
                        used_allowances.add((rel, allowance))
                        continue
                    violations.append(f"backend/{rel}:{line_no}: imports {module}")
        return violations, used_allowances

    def test_lower_layers_do_not_import_app_or_routes(self) -> None:
        violations, _ = self._violations()
        self.assertFalse(
            violations,
            "Import deps types from backend.core.deps, not from backend.app or "
            + "backend.routes; keep core and models below services, mcp and auth:\n"
            + "\n".join(sorted(set(violations))),
        )

    def test_allowlist_has_no_stale_entries(self) -> None:
        _, used = self._violations()
        stale = sorted(
            f"backend/{rel}: {module}"
            for rel, modules in _ALLOWED.items()
            for module in modules
            if (rel, module) not in used
        )
        self.assertFalse(stale, "Remove allowlist entries that are no longer needed:\n" + "\n".join(stale))

    def test_prefix_match_respects_module_boundaries(self) -> None:
        self.assertTrue(_matches("backend.app", "backend.app"))
        self.assertTrue(_matches("backend.routes.deps", "backend.routes"))
        self.assertFalse(_matches("backend.routes_extra", "backend.routes"))


if __name__ == "__main__":
    unittest.main()
