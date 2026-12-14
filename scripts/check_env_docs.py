#!/usr/bin/env python3
"""Check that every environment variable the code reads is documented.

The script scans tracked, non-test source files in each area for reads of
environment variables. It fails when a name appears in neither
ENVIRONMENT.md nor that area's `.env.example`. A group written as
`PREFIX_*` in ENVIRONMENT.md covers every name with that prefix.

Run it from any folder inside the repository:

    python3 scripts/check_env_docs.py           # check, exit 1 on gaps
    python3 scripts/check_env_docs.py --list    # print every name found

It uses only the standard library.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

AREAS = ("backend", "frontend", "etl", "bulk", "emails", "docs", "db", "scripts")

# Variables that the platform or the tool chain sets. They need no entry.
PLATFORM_NAMES = {"PORT", "NODE_ENV", "TZ", "DEV", "PROD", "MODE", "SSR", "BASE_URL"}
PLATFORM_PREFIXES = ("FLY_", "SLURM_")

PY_ENV_FUNCS = {"getenv", "get", "setdefault", "pop", "EnvVar", "_require_env"}

JS_PATTERNS = (
    re.compile(r"import\.meta\.env\.([A-Z][A-Z0-9_]*)"),
    re.compile(r"process\.env\.([A-Z][A-Z0-9_]*)"),
    re.compile(r"process\.env\[\s*[\"']([A-Z][A-Z0-9_]*)[\"']"),
    # Vite config reads `env.X` from `loadEnv(...)`.
    re.compile(r"\benv\.(VITE_[A-Z0-9_]+)"),
)

TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|e2e)/|\.(spec|test)\.[cm]?[jt]sx?$|(^|/)test_[^/]*\.py$")
NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


def repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
    )
    return Path(out.stdout.strip())


def tracked_files(root: Path) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", *AREAS], cwd=root, capture_output=True, text=True, check=True
    )
    return [line for line in out.stdout.splitlines() if line]


def _is_environ(node: ast.AST) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "environ":
        return True
    return isinstance(node, ast.Name) and node.id == "environ"


def _string_value(node: ast.AST, constants: dict[str, str]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


def python_names(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    constants: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                isinstance(target, ast.Name)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                constants[target.id] = node.value.value
    found: set[str] = set()
    for node in ast.walk(tree):
        arg: ast.AST | None = None
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in PY_ENV_FUNCS:
                # os.getenv(...) or os.environ.get(...)
                if func.attr == "getenv" or _is_environ(func.value):
                    arg = node.args[0]
                # dg.EnvVar(...)
                elif func.attr == "EnvVar":
                    arg = node.args[0]
            elif isinstance(func, ast.Name) and func.id in PY_ENV_FUNCS - {"get", "pop", "setdefault"}:
                arg = node.args[0]
        # `os.environ["X"] = ...` sets a variable for a library; it is not a read.
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and _is_environ(node.value)
        ):
            arg = node.slice
        if arg is None:
            continue
        value = _string_value(arg, constants)
        if value and NAME.match(value):
            found.add(value)
    return found


def js_names(source: str) -> set[str]:
    found: set[str] = set()
    for pattern in JS_PATTERNS:
        found.update(pattern.findall(source))
    return found


def scan(root: Path) -> dict[str, dict[str, set[str]]]:
    """Return {area: {name: {file, ...}}} for non-test source files."""
    result: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for rel in tracked_files(root):
        if TEST_PATH.search(rel) or rel == "scripts/check_env_docs.py":
            continue
        path = root / rel
        if rel.endswith(".py"):
            names = python_names(path.read_text(encoding="utf-8", errors="replace"))
        elif re.search(r"\.[cm]?[jt]sx?$", rel) and not rel.endswith(".gen.ts"):
            names = js_names(path.read_text(encoding="utf-8", errors="replace"))
        else:
            continue
        area = rel.split("/", 1)[0]
        for name in names:
            result[area][name].add(rel)
    return result


def is_platform(name: str) -> bool:
    return name in PLATFORM_NAMES or name.startswith(PLATFORM_PREFIXES)


def documented_names(text: str) -> set[str]:
    return set(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", text))


def documented_prefixes(text: str) -> tuple[str, ...]:
    """A group such as `PAGE_CLASSIFIER_XGB_*` covers every name with that prefix."""
    return tuple(sorted(set(re.findall(r"`([A-Z][A-Z0-9_]*_)\*`", text))))


def example_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*#?\s*([A-Z][A-Z0-9_]*)\s*=", line)
        if match:
            names.add(match.group(1))
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="print every name found, by area")
    args = parser.parse_args()

    root = repo_root()
    found = scan(root)
    env_text = (root / "ENVIRONMENT.md").read_text(encoding="utf-8")
    env_doc = documented_names(env_text)
    env_prefixes = documented_prefixes(env_text)

    if args.list:
        for area in sorted(found):
            print(f"[{area}]")
            for name in sorted(found[area]):
                print(f"  {name}  ({', '.join(sorted(found[area][name]))})")
        return 0

    missing: list[tuple[str, str, str]] = []
    for area in sorted(found):
        known = env_doc | example_names(root / area / ".env.example")
        for name in sorted(found[area]):
            if is_platform(name) or name in known or name.startswith(env_prefixes):
                continue
            missing.append((area, name, sorted(found[area][name])[0]))

    if missing:
        print("Environment variables read by code but not documented:")
        for area, name, where in missing:
            print(f"  {area}: {name}  (read in {where})")
        print("Add each name to ENVIRONMENT.md or to the area's .env.example.")
        return 1
    total = sum(len(names) for names in found.values())
    print(f"OK: {total} variable names in {len(found)} areas are documented.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
