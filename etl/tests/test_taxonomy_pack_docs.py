import importlib.util
import unittest
from pathlib import Path
from types import ModuleType

from etl.domain import taxonomy_pack

REPO_ROOT = Path(__file__).resolve().parents[2]
APPENDIX_DIR = REPO_ROOT / "docs" / "plans" / "full-taxonomy"


def _load_renderer() -> ModuleType:
    script = APPENDIX_DIR / "render_appendix.py"
    spec = importlib.util.spec_from_file_location("render_appendix", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {script}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TaxonomyPackDocsTests(unittest.TestCase):
    """The committed appendices must match what render_appendix.py writes from the packs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.renderer = _load_renderer()
        cls.taxonomy = taxonomy_pack.load()

    def test_tree_md_matches_packs(self) -> None:
        expected = (APPENDIX_DIR / "tree.md").read_text(encoding="utf-8")
        self.assertEqual(
            self.renderer.render_tree(self.taxonomy),
            expected,
            "tree.md is stale. Run: etl/.venv/bin/python docs/plans/full-taxonomy/render_appendix.py",
        )

    def test_crosswalk_md_matches_packs(self) -> None:
        expected = (APPENDIX_DIR / "crosswalk.md").read_text(encoding="utf-8")
        self.assertEqual(
            self.renderer.render_crosswalk(self.taxonomy),
            expected,
            "crosswalk.md is stale. Run: etl/.venv/bin/python docs/plans/full-taxonomy/render_appendix.py",
        )


if __name__ == "__main__":
    _ = unittest.main()
