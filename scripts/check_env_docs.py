#!/usr/bin/env python3
"""Check that ENVIRONMENT.md and the code agree on environment variables.

Two checks, both over tracked files only (`git ls-files`):

1. Forward: every variable that non-test source reads is documented. A name
   is documented when it is in the first column of a table in ENVIRONMENT.md
   (as a backticked name), or in the area's `.env.example`. A first-column
   group written as `PREFIX_*` covers every name with that prefix.
2. Reverse: every name in the first column of an ENVIRONMENT.md table is read
   somewhere: by source, tests, shell scripts, Dockerfiles or workflow `env:`
   keys. EXTERNAL_READERS lists the few names that only an outside image or
   platform reads.

What counts as a read:

- Python (AST): `os.getenv(X)`, `os.environ.get/setdefault/pop(X)`,
  `os.environ[X]` (load only, not an assignment), `dg.EnvVar(X)`,
  `_require_env(X)`. `os.environ` bound to another name
  (`env = os.environ`, `from os import environ as E`) is followed. X may be a
  string literal or a name assigned a string literal anywhere in the module.
- JavaScript and TypeScript (regex): `import.meta.env.X`, `process.env.X`,
  `process.env["X"]`, Vite `env.VITE_X`.
- Shell (`*.sh`, `*.sbatch`, regex): an upper-case `$X` or `${X...}` that the
  file never assigns. A name the file assigns is shell-local, unless every
  assignment only gives it a default from itself (`X=${X:-v}`,
  `: "${X:=v}"`); those are environment reads.
- Dockerfiles: `ARG X` without a default is a read (a build argument that
  must come from outside). `ARG X=v` is a build setting and is skipped.
  `ENV X=...` sets a variable; it counts only for the reverse check.

Known misses: names built at run time (f-strings, string joins), names read
from a list or dict of names, reads in other languages, and workflow
`${{ secrets.X }}` values.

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
ROOT_FILES = ("update.sh",)

# Variables that the platform, the shell or the tool chain sets. They need no entry.
PLATFORM_NAMES = {
    "PORT", "NODE_ENV", "TZ", "DEV", "PROD", "MODE", "SSR", "BASE_URL",
    "HOME", "PATH", "PWD", "USER", "SHELL", "TMPDIR", "IFS", "RANDOM", "SECONDS",
    "LINENO", "BASH_SOURCE", "OSTYPE", "EUID", "UID", "CI", "RUNNER_TEMP",
    "CUDA_VISIBLE_DEVICES",
}
PLATFORM_PREFIXES = ("FLY_", "SLURM_", "GITHUB_", "BASH_")

# Documented names that only something outside this repo's code reads.
EXTERNAL_READERS = {
    "MARIADB_ROOT_PASSWORD": "read by the MariaDB image that db/fly.toml deploys",
}

PY_ENV_FUNCS = {"getenv", "get", "setdefault", "pop", "EnvVar", "_require_env"}

JS_PATTERNS = (
    re.compile(r"import\.meta\.env\.([A-Z][A-Z0-9_]*)"),
    re.compile(r"process\.env\.([A-Za-z_][A-Za-z0-9_]*)"),
    re.compile(r"process\.env\[\s*[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']"),
    # Vite config reads `env.X` from `loadEnv(...)`.
    re.compile(r"\benv\.(VITE_[A-Z0-9_]+)"),
)

SH_USE = re.compile(r"\$\{?([A-Z][A-Z0-9_]*)")
SH_ASSIGN = re.compile(
    r"^\s*(?:export\s+|local\s+|readonly\s+|declare\s+(?:-\w+\s+)*)?([A-Z][A-Z0-9_]*)\+?=(.*)$"
)
SH_LOOP = re.compile(r"\bfor\s+([A-Z][A-Z0-9_]*)\b")
SH_READ = re.compile(r"\bread((?:\s+-\w+)*(?:\s+[A-Za-z_][A-Za-z0-9_]*)+)")
SH_COLON_DEFAULT = re.compile(r"\$\{([A-Z][A-Z0-9_]*):?=")

TEST_PATH = re.compile(r"(^|/)(tests?|__tests__|e2e)/|\.(spec|test)\.[cm]?[jt]sx?$|(^|/)test_[^/]*\.py$")
NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


def repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
    )
    return Path(out.stdout.strip())


def tracked_files(root: Path, *paths: str) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", *paths], cwd=root, capture_output=True, text=True, check=True
    )
    return [line for line in out.stdout.splitlines() if line]


# -- Python ------------------------------------------------------------------


def _environ_aliases(tree: ast.AST) -> set[str]:
    """Names bound to os.environ: `env = os.environ`, `from os import environ as E`."""
    aliases = {"environ"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "os":
            for alias in node.names:
                if alias.name == "environ":
                    aliases.add(alias.asname or "environ")
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
            if (
                isinstance(target, ast.Name)
                and isinstance(value, ast.Attribute)
                and value.attr == "environ"
            ):
                aliases.add(target.id)
    return aliases


def _is_environ(node: ast.AST, aliases: set[str]) -> bool:
    if isinstance(node, ast.Attribute) and node.attr == "environ":
        return True
    return isinstance(node, ast.Name) and node.id in aliases


def _string_constants(tree: ast.AST) -> dict[str, str]:
    """Every `NAME = "literal"` in the module, at any level."""
    constants: dict[str, str] = {}
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for target in targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = value.value
    return constants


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
    constants = _string_constants(tree)
    aliases = _environ_aliases(tree)
    found: set[str] = set()
    for node in ast.walk(tree):
        arg: ast.AST | None = None
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in PY_ENV_FUNCS:
                # os.getenv(...), os.environ.get(...), E.get(...)
                if func.attr == "getenv" or _is_environ(func.value, aliases):
                    arg = node.args[0]
                # dg.EnvVar(...)
                elif func.attr == "EnvVar":
                    arg = node.args[0]
            elif isinstance(func, ast.Name) and func.id in {"getenv", "EnvVar", "_require_env"}:
                arg = node.args[0]
        # `os.environ["X"] = ...` sets a variable for a library; it is not a read.
        elif (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Load)
            and _is_environ(node.value, aliases)
        ):
            arg = node.slice
        if arg is None:
            continue
        value = _string_value(arg, constants)
        if value and NAME.match(value):
            found.add(value)
    return found


# -- JavaScript, shell, Dockerfile --------------------------------------------


def js_names(source: str) -> set[str]:
    found: set[str] = set()
    for pattern in JS_PATTERNS:
        found.update(pattern.findall(source))
    return found


def shell_names(source: str) -> set[str]:
    """Upper-case names the script uses but does not set (see the module doc)."""
    used: set[str] = set()
    local: set[str] = set()
    self_default: set[str] = set(SH_COLON_DEFAULT.findall(source))
    for raw in source.splitlines():
        line = raw.split(" #", 1)[0] if not raw.lstrip().startswith("#") else ""
        used.update(SH_USE.findall(line))
        local.update(SH_LOOP.findall(line))
        for group in SH_READ.findall(line):
            local.update(re.findall(r"\b[A-Z][A-Z0-9_]*\b", group))
        match = SH_ASSIGN.match(line)
        if match:
            name, value = match.groups()
            if re.match(r"""^["']?\$\{%s:?-""" % re.escape(name), value.strip()):
                self_default.add(name)
            else:
                local.add(name)
    return {name for name in used if name not in local or name in self_default - local}


def dockerfile_names(source: str) -> tuple[set[str], set[str]]:
    """Return (ARGs without a default, ENV names)."""
    args: set[str] = set()
    envs: set[str] = set()
    for line in source.splitlines():
        match = re.match(r"\s*ARG\s+([A-Z][A-Z0-9_]*)\s*$", line)
        if match:
            args.add(match.group(1))
        match = re.match(r"\s*ENV\s+([A-Z][A-Z0-9_]*)[=\s]", line)
        if match:
            envs.add(match.group(1))
    return args, envs


def workflow_env_names(root: Path) -> set[str]:
    """Keys under `env:` blocks in the workflows (they set variables for steps)."""
    names: set[str] = set()
    for rel in tracked_files(root, ".github/workflows"):
        in_env, indent = False, 0
        for line in (root / rel).read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            current = len(line) - len(line.lstrip())
            if in_env and current <= indent:
                in_env = False
            if stripped == "env:":
                in_env, indent = True, current
                continue
            match = re.match(r"([A-Z][A-Z0-9_]*)\s*:", stripped)
            if in_env and match:
                names.add(match.group(1))
    return names


def read_names(root: Path, rel: str) -> tuple[set[str], set[str]]:
    """Return (names read, names set) for one tracked file."""
    path = root / rel
    name = rel.rsplit("/", 1)[-1]
    if rel.endswith(".py"):
        return python_names(path.read_text(encoding="utf-8", errors="replace")), set()
    if re.search(r"\.[cm]?[jt]sx?$", rel) and not rel.endswith(".gen.ts"):
        return js_names(path.read_text(encoding="utf-8", errors="replace")), set()
    if rel.endswith((".sh", ".sbatch")):
        return shell_names(path.read_text(encoding="utf-8", errors="replace")), set()
    if name.startswith("Dockerfile"):
        return dockerfile_names(path.read_text(encoding="utf-8", errors="replace"))
    return set(), set()


def scan(root: Path) -> tuple[dict[str, dict[str, set[str]]], set[str]]:
    """Return ({area: {name: {file}}} for non-test reads, every name read or set anywhere)."""
    source: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    anywhere: set[str] = workflow_env_names(root)
    for rel in tracked_files(root, *AREAS, *ROOT_FILES):
        if rel == "scripts/check_env_docs.py":
            continue
        reads, sets = read_names(root, rel)
        anywhere |= reads | sets
        if TEST_PATH.search(rel):
            continue
        area = rel.split("/", 1)[0] if "/" in rel else "root"
        for name in reads:
            source[area][name].add(rel)
    return source, anywhere


# -- ENVIRONMENT.md ----------------------------------------------------------


def is_platform(name: str) -> bool:
    return name in PLATFORM_NAMES or name.startswith(PLATFORM_PREFIXES)


def documented(text: str) -> tuple[set[str], tuple[str, ...]]:
    """Backticked names and `PREFIX_*` groups in the first column of each table row."""
    names: set[str] = set()
    prefixes: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("|") or re.match(r"^\|[\s|:-]+$", line):
            continue
        first = line.split("|")[1]
        for token in re.findall(r"`([^`]+)`", first):
            if re.fullmatch(r"[A-Z][A-Z0-9_]*_\*", token):
                prefixes.add(token[:-1])
            elif NAME.fullmatch(token) or re.fullmatch(r"[a-z][a-z0-9_]*", token):
                names.add(token)
    return names, tuple(sorted(prefixes))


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
    found, anywhere = scan(root)
    env_names, env_prefixes = documented((root / "ENVIRONMENT.md").read_text(encoding="utf-8"))

    if args.list:
        for area in sorted(found):
            print(f"[{area}]")
            for name in sorted(found[area]):
                print(f"  {name}  ({', '.join(sorted(found[area][name]))})")
        return 0

    missing: list[tuple[str, str, str]] = []
    for area in sorted(found):
        known = env_names | example_names(root / area / ".env.example")
        for name in sorted(found[area]):
            if is_platform(name) or name in known or name.startswith(env_prefixes):
                continue
            missing.append((area, name, sorted(found[area][name])[0]))

    unread = sorted(
        name
        for name in env_names
        if name not in anywhere and name not in EXTERNAL_READERS and not is_platform(name)
    )
    unread += sorted(
        f"{prefix}*" for prefix in env_prefixes if not any(n.startswith(prefix) for n in anywhere)
    )

    if missing:
        print("Environment variables read by code but not documented:")
        for area, name, where in missing:
            print(f"  {area}: {name}  (read in {where})")
        print("Add each name to an ENVIRONMENT.md table or to the area's .env.example.")
    if unread:
        print("Documented in ENVIRONMENT.md but read by nothing in the repo:")
        for name in unread:
            print(f"  {name}")
        print("Remove the row, or add the name to EXTERNAL_READERS with a reason.")
    if missing or unread:
        return 1
    total = sum(len(names) for names in found.values())
    print(
        f"OK: {total} variable reads in {len(found)} areas are documented, "
        f"and all {len(env_names)} documented names are read."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
