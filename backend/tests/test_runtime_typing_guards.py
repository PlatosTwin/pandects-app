from pathlib import Path
import unittest


_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXCLUDED_TOP_LEVEL_DIRS = {"tests", "migrations", "venv"}
# Ratchet: lower this when an inline suppression is removed; never raise it.
_MAX_INLINE_SUPPRESSIONS = 1


def _runtime_files() -> list[Path]:
    backend_root = _REPO_ROOT / "backend"
    return sorted(
        path
        for path in backend_root.rglob("*.py")
        if path.relative_to(backend_root).parts[0] not in _EXCLUDED_TOP_LEVEL_DIRS
    )


class RuntimeTypingGuardTests(unittest.TestCase):
    def test_runtime_file_scan_finds_backend_modules(self) -> None:
        rel_paths = {path.relative_to(_REPO_ROOT).as_posix() for path in _runtime_files()}
        for expected in ("backend/app.py", "backend/routes/auth/__init__.py", "backend/services/usage.py"):
            self.assertIn(expected, rel_paths)
        self.assertFalse(any(p.startswith("backend/tests/") for p in rel_paths))

    def test_runtime_files_have_no_broad_pyright_file_suppression(self) -> None:
        failures: list[str] = []
        for path in _runtime_files():
            rel_path = path.relative_to(_REPO_ROOT).as_posix()
            for line_no, line in enumerate(path.read_text().splitlines(), start=1):
                stripped = line.strip()
                if not stripped.startswith("# pyright:"):
                    continue
                failures.append(f"{rel_path}:{line_no}: {stripped}")
        self.assertFalse(
            failures,
            "Remove broad file-level pyright suppressions:\n" + "\n".join(failures),
        )

    def test_runtime_inline_type_suppressions_do_not_grow(self) -> None:
        found: list[str] = []
        for path in _runtime_files():
            rel_path = path.relative_to(_REPO_ROOT).as_posix()
            for line_no, line in enumerate(path.read_text().splitlines(), start=1):
                if "type: ignore" in line or "pyright: ignore" in line:
                    found.append(f"{rel_path}:{line_no}: {line.strip()}")
        self.assertLessEqual(
            len(found),
            _MAX_INLINE_SUPPRESSIONS,
            "Fix the type error instead of adding a suppression:\n" + "\n".join(found),
        )

    def test_route_deps_avoid_broad_callable_any_contracts(self) -> None:
        deps_path = _REPO_ROOT / "backend/routes/deps.py"
        allowed_callable_any_fields = {
            "_agreement_year_expr",
            "_coalesced_section_standard_ids",
        }

        violations: list[str] = []
        for line_no, line in enumerate(deps_path.read_text().splitlines(), start=1):
            if "Callable[..., Any]" not in line:
                continue
            if not any(field in line for field in allowed_callable_any_fields):
                violations.append(f"backend/routes/deps.py:{line_no}: {line.strip()}")

        self.assertFalse(
            violations,
            "Use explicit callable return types in deps contracts:\n" + "\n".join(violations),
        )

if __name__ == "__main__":
    unittest.main()
