"""Every taxonomy id that the listings, the docs and the notebooks name must exist.

The packs in etl/taxonomy/ma and etl/taxonomy/tax hold the ids that the API
serves. The files in etl/taxonomy/legacy hold the retired ones.
"""

import re
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TAXONOMY = _REPO_ROOT / "etl" / "taxonomy"
_PUBLIC_FOLDERS = ("marketplace", "docs/docs", "examples")
_TEXT_SUFFIXES = {".ipynb", ".json", ".md", ".mdx", ".py"}
# The changelog names retired ids on purpose.
_SKIPPED = {_REPO_ROOT / "docs" / "docs" / "guides" / "changelog.md"}

_PACK_ID = re.compile(r"(?<![\w.])(?:ma|tax)(?:\.[a-z0-9_]+)+")
_HEX_ID = re.compile(r"\b[0-9a-f]{16}\b")


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _pack_ids() -> set[str]:
    ids: set[str] = set()
    for pack in ("ma", "tax"):
        for path in (_TAXONOMY / pack).glob("*.yaml"):
            document = _load(path)
            nodes = [document["branch"], *(document.get("groups") or []), *(document.get("concepts") or [])]
            ids.update(node["id"] for node in nodes)
    return ids


def _legacy_ids() -> set[str]:
    return {node["id"] for path in (_TAXONOMY / "legacy").glob("*.yaml") for node in _load(path)["nodes"]}


def _public_files() -> Iterator[Path]:
    for folder in _PUBLIC_FOLDERS:
        for path in sorted((_REPO_ROOT / folder).rglob("*")):
            if path.suffix in _TEXT_SUFFIXES and path.is_file() and path not in _SKIPPED:
                yield path


class PublicTaxonomyIdTests(unittest.TestCase):
    def test_every_named_id_is_in_the_packs(self) -> None:
        current, legacy = _pack_ids(), _legacy_ids()
        found = 0
        wrong: list[str] = []
        for path in _public_files():
            text = path.read_text(encoding="utf-8")
            pack_style = set(_PACK_ID.findall(text))
            retired = set(_HEX_ID.findall(text)) & legacy
            found += len(pack_style)
            wrong += [
                f"{path.relative_to(_REPO_ROOT)}: {taxonomy_id}"
                for taxonomy_id in sorted((pack_style - current) | retired)
            ]
        self.assertGreater(found, 0)
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
