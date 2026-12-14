"""Every test file loads the env guard before code that reads backend/.env.

Run as a top-level module (``discover -s backend/tests -p test_x.py`` without
``-t .``, or ``cd backend/tests && python -m unittest test_x``), a test file is
not imported through the ``backend.tests`` package, so
``backend/tests/__init__.py`` runs only when the file itself imports something
under ``backend.tests``. A file that imports ``backend.app`` (or any module that
imports it) first reads ``backend/.env`` in those forms. This test reads every
test file with ``ast`` and checks the order of its module-level imports.
"""

import ast
import unittest
from collections.abc import Iterator
from pathlib import Path

from backend.tests.support import env as guard_env

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent.parent

# These files import a dotenv loader before any backend.tests module, so run
# alone as top-level modules they read backend/.env. Other open PRs edit them,
# so they were left unchanged:
# - test_auth.py and test_mcp.py import backend.app; PR 319 edits them.
# - test_database_uri.py imports backend.nuke_auth_postgres; PR 378 edits it.
# The exemption ends when each file imports backend.tests.support first: then
# remove it from this set (the test below fails while a listed file passes).
ALLOWLIST = frozenset({"test_auth.py", "test_mcp.py", "test_database_uri.py"})

GUARD_LINE = "from backend.tests.support import env as env  # noqa: F401  (installs the env guard)"


def _module_file(name: str) -> Path | None:
    base = REPO_ROOT.joinpath(*name.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _import_time_nodes(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Statements that run when the module is imported, in source order."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            yield from _import_time_nodes(node.orelse)
            continue
        yield node
        if isinstance(node, (ast.If, ast.While, ast.For)):
            yield from _import_time_nodes(node.body)
            yield from _import_time_nodes(node.orelse)
        elif isinstance(node, ast.Try):
            yield from _import_time_nodes(node.body)
            for handler in node.handlers:
                yield from _import_time_nodes(handler.body)
            yield from _import_time_nodes(node.orelse)
            yield from _import_time_nodes(node.finalbody)
        elif isinstance(node, ast.With):
            yield from _import_time_nodes(node.body)
        elif isinstance(node, ast.ClassDef):
            yield from _import_time_nodes(node.body)


def _imported_modules(node: ast.stmt, current: str) -> list[str]:
    """Modules an import statement loads, parent packages included."""
    names: list[str] = []
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            package = current.split(".")
            current_file = _module_file(current)
            if current_file is None or current_file.name != "__init__.py":
                package = package[:-1]
            package = package[: len(package) - (node.level - 1)]
            base = ".".join(package + ([node.module] if node.module else []))
        else:
            base = node.module or ""
        names = [base] + [f"{base}.{alias.name}" for alias in node.names]
    modules: list[str] = []
    for name in names:
        parts = name.split(".")
        for end in range(1, len(parts) + 1):
            prefix = ".".join(parts[:end])
            if prefix.startswith("backend") and prefix not in modules and _module_file(prefix) is not None:
                modules.append(prefix)
    return modules


def _calls_load_dotenv(tree: ast.Module) -> bool:
    for node in _import_time_nodes(tree.body):
        if isinstance(node, (ast.Expr, ast.Assign)):
            for call in ast.walk(node):
                if isinstance(call, ast.Call):
                    func = call.func
                    name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                    if name == "load_dotenv":
                        return True
    return False


class _ImportGraph:
    """Static, import-time view of the backend package."""

    def __init__(self) -> None:
        self._trees: dict[str, ast.Module] = {}
        self._reaches: dict[str, bool] = {}
        self._edges: dict[str, list[str]] = {}

    def tree(self, name: str) -> ast.Module:
        if name not in self._trees:
            path = _module_file(name)
            assert path is not None, name
            self._trees[name] = ast.parse(path.read_text(), filename=str(path))
        return self._trees[name]

    def loaders(self) -> set[str]:
        found = set()
        for path in REPO_ROOT.joinpath("backend").rglob("*.py"):
            rel = path.relative_to(REPO_ROOT).with_suffix("")
            parts = list(rel.parts)
            if "tests" in parts or "venv" in parts or ".venv" in parts:
                continue
            if parts[-1] == "__init__":
                parts = parts[:-1]
            name = ".".join(parts)
            if _calls_load_dotenv(self.tree(name)):
                found.add(name)
        return found

    def edges(self, name: str) -> list[str]:
        if name not in self._edges:
            self._edges[name] = [
                child
                for node in _import_time_nodes(self.tree(name).body)
                for child in _imported_modules(node, name)
                if not child.startswith("backend.tests")
            ]
        return self._edges[name]

    def reaches_loader(self, name: str, loaders: set[str]) -> bool:
        """True if importing ``name`` runs a module that calls load_dotenv."""
        if name.startswith("backend.tests"):
            return False
        if name not in self._reaches:
            seen = {name}
            queue = [name]
            while queue:
                current = queue.pop()
                if current in loaders:
                    break
                for child in self.edges(current):
                    if child not in seen:
                        seen.add(child)
                        queue.append(child)
            else:
                current = None
            self._reaches[name] = current is not None
        return self._reaches[name]


def first_unguarded_import(path: Path, graph: _ImportGraph, loaders: set[str]) -> int | None:
    """Line of the first import that reaches a dotenv loader before the guard."""
    current = f"backend.tests.{path.stem}"
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in _import_time_nodes(tree.body):
        modules = _imported_modules(node, current)
        if any(name.startswith("backend.tests") for name in modules):
            return None
        if any(graph.reaches_loader(name, loaders) for name in modules):
            return node.lineno
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = _imported_modules(node, current)
            if any(graph.reaches_loader(name, loaders) for name in modules):
                return node.lineno
    return None


class SupportImportOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph = _ImportGraph()
        cls.loaders = cls.graph.loaders()

    def test_env_guard_lists_every_dotenv_loader(self) -> None:
        # The guard refuses to start if one of these was imported before it.
        # A name left in its list after the module is gone does no harm.
        missing = sorted(self.loaders - set(guard_env._DOTENV_LOADERS))
        self.assertEqual(missing, [], f"Add to _DOTENV_LOADERS in support/env.py: {missing}")

    def test_every_test_file_imports_the_guard_before_backend_app(self) -> None:
        unguarded = {}
        for path in sorted(TESTS_DIR.glob("test*.py")):
            line = first_unguarded_import(path, self.graph, self.loaders)
            if line is not None:
                unguarded[path.name] = line
        problems = [
            f"{name}:{line} imports code that reads backend/.env before the test env guard. "
            f"Add this line above it: {GUARD_LINE}"
            for name, line in sorted(unguarded.items())
            if name not in ALLOWLIST
        ]
        problems += [
            f"{name} now loads the guard first; remove it from ALLOWLIST in {Path(__file__).name}."
            for name in sorted(ALLOWLIST - set(unguarded))
        ]
        self.assertEqual(problems, [], "\n".join(problems))


if __name__ == "__main__":
    unittest.main()
