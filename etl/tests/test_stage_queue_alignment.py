# pyright: reportAny=false
from pathlib import Path
import re
import unittest


class StageQueueAlignmentTests(unittest.TestCase):
    @staticmethod
    def _read(rel_path: str) -> str:
        root = Path(__file__).resolve().parents[1]
        return (root / rel_path).read_text()

    def test_pre_processing_uses_canonical_queue(self) -> None:
        src = self._read("src/etl/defs/b_pre_processing_asset.py")
        self.assertIn("canonical_pre_processing_queue_sql", src)

    def test_tagging_uses_canonical_queue(self) -> None:
        src = self._read("src/etl/defs/c_tagging_asset.py")
        self.assertIn("canonical_tagging_queue_sql", src)

    def test_xml_assets_use_canonical_queues(self) -> None:
        src = self._read("src/etl/defs/f_xml_asset.py")
        self.assertIn("canonical_fresh_xml_build_queue_sql", src)
        self.assertIn("canonical_fresh_xml_verify_queue_sql", src)
        self.assertIn("when coalesce(p.gold_label, p.source_page_type) = 'body' then", src.lower())
        self.assertIn("else p.processed_page_content", src.lower())

    def test_verify_assets_select_latest_xml_only(self) -> None:
        fresh_src = self._read("src/etl/defs/f_xml_asset.py")
        repair_src = self._read("src/etl/defs/f_xml_repair_cycle_asset.py")
        latest_pattern = re.compile(
            r"SELECT agreement_uuid, version, xml\s+FROM \{xml_table\}\s+WHERE agreement_uuid IN :auuids\s+AND latest = 1",
            re.MULTILINE,
        )
        # Every verify path, fresh and repair, reads rows through f_xml_asset._verify_xml_rows.
        self.assertRegex(fresh_src, latest_pattern)
        self.assertEqual(len(latest_pattern.findall(fresh_src)), 1)
        self.assertNotRegex(repair_src, latest_pattern)
        self.assertRegex(
            repair_src,
            re.compile(r"_verify_xml_rows\((?:(?!\n\s*\)\n).)*batch_scope=XML_VERIFY_BATCH_SCOPE_REPAIR", re.DOTALL),
        )
        self.assertRegex(
            repair_src,
            re.compile(r"_run_xml_verify\((?:(?!\n\s*\)\n).)*batch_scope=XML_VERIFY_BATCH_SCOPE_REPAIR", re.DOTALL),
        )

    def test_sections_use_canonical_queue(self) -> None:
        src = self._read("src/etl/defs/g_sections_asset.py")
        self.assertIn("canonical_fresh_sections_queue_sql", src)

    def test_repair_assets_use_canonical_queues(self) -> None:
        repair_src = self._read("src/etl/defs/d_ai_repair_asset.py")
        cycle_src = self._read("src/etl/defs/f_xml_repair_cycle_asset.py")
        self.assertIn("canonical_ai_repair_enqueue_queue_sql", repair_src)
        self.assertIn("canonical_post_repair_build_queue_sql", cycle_src)
        # The repair verify queue is chosen in f_xml_asset._fetch_xml_verify_queue.
        self.assertIn("canonical_post_repair_verify_queue_sql", self._read("src/etl/defs/f_xml_asset.py"))
        self.assertIn("when coalesce(p.gold_label, p.source_page_type) = 'body' then", cycle_src.lower())
        self.assertIn("else p.processed_page_content", cycle_src.lower())

    def test_run_scoped_xml_and_repair_assets_handle_scoped_batch_limits(self) -> None:
        fresh_src = self._read("src/etl/defs/f_xml_asset.py")
        repair_src = self._read("src/etl/defs/f_xml_repair_cycle_asset.py")
        sections_src = self._read("src/etl/defs/g_sections_asset.py")
        ai_repair_src = self._read("src/etl/defs/d_ai_repair_asset.py")
        self.assertIn("run-scoped XML verification accepts at most one upstream XML batch.", fresh_src)
        self.assertIn("scoped_limit = max(agreement_batch_size, len(target_agreement_uuids))", repair_src)
        self.assertIn("processing the full run-scoped repair set.", repair_src)
        self.assertIn("scoped_limit = max(agreement_batch_size, len(scoped_uuids))", sections_src)
        self.assertIn("processing the full run-scoped XML set.", sections_src)
        self.assertNotIn("ensure_batched_scope", fresh_src)
        self.assertNotIn("ensure_batched_scope", repair_src)
        self.assertNotIn("ensure_batched_scope", ai_repair_src)
        self.assertIn("agreement_version_batch_key", fresh_src)
        self.assertIn("agreement_version_batch_key", repair_src)


if __name__ == "__main__":
    _ = unittest.main()
