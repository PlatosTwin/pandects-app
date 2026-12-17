"""The legacy taxonomy is retired from the ETL (owner ruling, 2026-12-16).

Nothing in the ETL may write a new legacy label: `sections.section_standard_id`,
`sections.section_standard_id_gold_label`, the `taxonomy_l1`..`l3` tables, or the
legacy tax clause taxonomy (`tax_clause_assignments`, `tax_clause_taxonomy_*`).
The frozen labels stay readable. Deleting them together with their section or
agreement is not a new label, so DELETE statements are allowed.

Kept carry-over path, the one exception: `etl.utils.legacy_taxonomy_carryover`.
It copies an existing label from a stale section row to its safe match among the
rebuilt rows (one UPDATE of `sections`), and copies gold labels into the rebuilt
XML (`standardId` attributes, a write of `xml` only). It never makes a new label.
"""

import ast
import re
import unittest
from pathlib import Path

from fakes import FakeResult, RecordingConnection

from etl.utils.legacy_taxonomy_carryover import (
    BODY_MATCH_MIN_RATIO,
    SectionLabelRow,
    apply_standard_ids_to_xml,
    carry_legacy_gold_labels_into_xml,
    carry_legacy_labels_to_rebuilt_sections,
    plan_label_carry_over,
)

_SRC = Path(__file__).resolve().parents[1] / "src" / "etl"
_CARRY_OVER = Path("utils/legacy_taxonomy_carryover.py")
_LEGACY_TABLE = re.compile(r"tax_clause_assignments|tax_clause_taxonomy_|\btaxonomy_l[123]\b")
# `is_gold_label` is a column of tax_clause_assignments only.
_LEGACY_COLUMN = r"\b(?:section_standard_id(?:_gold_label)?|gold_label_model|alt_label_[abc]_prob|is_gold_label)\b"
_INSERT = re.compile(r"\b(?:INSERT|REPLACE)\s+(?:IGNORE\s+)?INTO\s+(\S*)\s*\(([^)]*)\)", re.IGNORECASE)
_UPDATE = re.compile(r"\bUPDATE\b(.*?)\bSET\b(.*?)(?:\bWHERE\b|$)", re.IGNORECASE)
_UPSERT = re.compile(r"ON DUPLICATE KEY UPDATE.*" + _LEGACY_COLUMN + r"\s*=", re.IGNORECASE)


def legacy_label_writes(literal: str) -> bool:
    """True when an SQL string writes a legacy label column or a legacy taxonomy table.

    An f-string loses its table names, so a write is judged by its columns as well.
    """
    sql = " ".join(literal.split())
    for target, columns in _INSERT.findall(sql):
        if _LEGACY_TABLE.search(target) or re.search(_LEGACY_COLUMN, columns):
            return True
    for target, assignments in _UPDATE.findall(sql):
        if _LEGACY_TABLE.search(target) or re.search(_LEGACY_COLUMN + r"\s*=", assignments):
            return True
    return bool(_UPSERT.search(sql))
_REMOVED = (
    "defs/h_taxonomy_asset.py",
    "defs/k_tax_module_asset.py",
    "domain/h_taxonomy.py",
    "domain/tax_module.py",
    "agent/review/taxonomy.py",
    "utils/taxonomy_tree_sql.py",
    "models/taxonomy",
)


def _string_constants(path: Path) -> list[str]:
    """Every string literal in a module, with each f-string joined from its literal parts."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            found.append("".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.append(node.value)
    return found


class NoLegacyLabelWritesTests(unittest.TestCase):
    def test_only_the_carry_over_writes_a_legacy_label_column(self) -> None:
        writes: dict[Path, list[str]] = {}
        for path in sorted(_SRC.rglob("*.py")):
            for literal in _string_constants(path):
                if legacy_label_writes(literal):
                    writes.setdefault(path.relative_to(_SRC), []).append(" ".join(literal.split()))
        self.assertEqual(sorted(writes), [_CARRY_OVER])
        (update,) = writes[_CARRY_OVER]
        # It copies onto a row that has no label yet; it never overwrites one.
        self.assertTrue(update.startswith("UPDATE .sections SET section_standard_id = :section_standard_id"))
        self.assertIn("AND (section_standard_id IS NULL OR", update)
        self.assertIn("AND (section_standard_id_gold_label IS NULL OR", update)

    def test_the_check_catches_the_writes_the_retired_code_made(self) -> None:
        for sql in (
            "UPDATE {sections_table} SET section_standard_id = :label, alt_label_a_prob = :a WHERE section_uuid = :s",
            "UPDATE sections SET section_standard_id_gold_label = :g, gold_label_model = :m WHERE section_uuid = :s",
            "INSERT INTO {assignments_table} (clause_uuid, standard_id) VALUES (:c, :s)".replace(
                "{assignments_table}", "pdx.tax_clause_assignments"
            ),
            "INSERT INTO pdx.sections (section_uuid, section_standard_id) VALUES (:u, :s)",
            "INSERT INTO {assignments_table} ( clause_uuid, standard_id, is_gold_label, model_name ) VALUES (:c)",
            "INSERT INTO x (a) VALUES (:a) ON DUPLICATE KEY UPDATE section_standard_id = VALUES(section_standard_id)",
        ):
            self.assertTrue(legacy_label_writes(sql), sql)
        for sql in (
            "DELETE FROM pdx.tax_clause_assignments WHERE clause_uuid IN (SELECT 1)",
            "INSERT INTO {t} (section_uuid, section_standard_ids) SELECT COALESCE(s.section_standard_id_gold_label, "
            + "s.section_standard_id) FROM sections s",
            "UPDATE pdx.xml SET xml = :xml WHERE agreement_uuid = :a",
        ):
            self.assertFalse(legacy_label_writes(sql), sql)

    def test_the_retired_modules_are_gone_and_nothing_imports_them(self) -> None:
        for name in _REMOVED:
            self.assertFalse((_SRC / name).exists(), name)
        pattern = re.compile(r"h_taxonomy|k_tax_module|models\.taxonomy|TaxonomyModel|TaxonomyMode|taxonomy_tree_sql")
        users = [
            str(path.relative_to(_SRC))
            for path in _SRC.rglob("*.py")
            if pattern.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual(users, [])

    def test_no_managed_job_has_a_legacy_taxonomy_stage(self) -> None:
        from etl.utils.logical_job_runs.stages import MANAGED_JOB_STAGE_SEQUENCE

        stages = [stage for sequence in MANAGED_JOB_STAGE_SEQUENCE.values() for stage in sequence]
        self.assertFalse([s for s in stages if "taxonomy" in s or "tax_module" in s])

    def test_no_review_contract_or_step_labels_the_legacy_taxonomy(self) -> None:
        from etl.agent.review import CONTRACTS
        from etl.agent.steps import STEPS

        self.assertNotIn("taxonomy", CONTRACTS)
        self.assertNotIn("taxonomy_gold_backfill", STEPS)


_XML = (
    '<document><body><article title="I" uuid="a1" order="1" standardId="&lt;placeholder&gt;">'
    '<section title="1.1" uuid="s1" order="1" standardId="&lt;placeholder&gt;"><text>x</text></section>'
    '<section title="1.2" uuid="s2" order="2" standardId="&lt;placeholder&gt;"><text>y</text></section>'
    "</article></body></document>"
)


class CarryOverTests(unittest.TestCase):
    def test_gold_labels_go_into_the_rebuilt_xml(self) -> None:
        new_xml = apply_standard_ids_to_xml(_XML, {"s1": '["abc"]'})
        assert new_xml is not None
        self.assertIn('uuid="s1" order="1" standardId="[&quot;abc&quot;]"', new_xml)
        self.assertIn('uuid="s2" order="2" standardId="&lt;placeholder&gt;"', new_xml)
        self.assertIsNone(apply_standard_ids_to_xml(new_xml, {"s1": '["abc"]'}))

    def test_the_carry_over_writes_only_the_xml_table(self) -> None:
        def respond(sql: str, _params: object) -> FakeResult | None:
            if "FROM pdx.sections s" in sql:
                return FakeResult(
                    [
                        {"agreement_uuid": "a", "section_uuid": "s1", "section_standard_id_gold_label": '["abc"]'},
                        {"agreement_uuid": "a", "section_uuid": "s2", "section_standard_id_gold_label": " [] "},
                    ]
                )
            if "FROM pdx.xml" in sql:
                return FakeResult([{"agreement_uuid": "a", "version": 4, "xml": _XML}])
            if sql.startswith("UPDATE pdx.xml"):
                return FakeResult(rowcount=1)
            return None

        conn = RecordingConnection(respond)
        self.assertEqual(carry_legacy_gold_labels_into_xml(conn, "pdx", ["a"]), 1)  # pyright: ignore[reportArgumentType]
        writes = [(sql, params) for sql, params in conn.executed if sql.startswith("UPDATE")]
        self.assertEqual(len(writes), 1)
        self.assertEqual((writes[0][1]["auuid"], writes[0][1]["version"]), ("a", 4))
        self.assertIn('uuid="s2" order="2" standardId="&lt;placeholder&gt;"', writes[0][1]["xml"])

    def test_no_gold_label_means_no_write(self) -> None:
        conn = RecordingConnection(lambda sql, _p: FakeResult([]) if "FROM pdx.sections s" in sql else None)
        self.assertEqual(carry_legacy_gold_labels_into_xml(conn, "pdx", ["a"]), 0)  # pyright: ignore[reportArgumentType]
        self.assertEqual(len(conn.executed), 1)

    def test_the_sections_step_moves_labels_before_the_stale_delete_and_the_xml_after(self) -> None:
        source = (_SRC / "defs" / "g_sections_asset.py").read_text(encoding="utf-8")
        order = [
            source.index("upsert_sections(staged"),
            source.index("carry_legacy_labels_to_rebuilt_sections(conn"),
            source.index("delete_stale_sections(agreement_versions"),
            source.index("carry_legacy_gold_labels_into_xml("),
        ]
        self.assertEqual(order, sorted(order))


_BODY = "<text>The Company shall deliver the certificate to Parent at the Closing, duly executed by an officer.</text>"
_OTHER = "<text>Each party shall bear its own costs and expenses in connection with this Agreement.</text>"
_GOLD = '["abc"]'


def _sec(
    uuid: str, title: str, article: int, section: int, body: str = _BODY, gold: str | None = None
) -> SectionLabelRow:
    return SectionLabelRow(
        section_uuid=uuid,
        section_title_normed=title,
        article_order=article,
        section_order=section,
        xml_content=body,
        section_standard_id=None,
        section_standard_id_gold_label=gold,
        gold_label_model="agent" if gold else None,
    )


class LabelMoveTests(unittest.TestCase):
    def _moves(self, stale: list[SectionLabelRow], new: list[SectionLabelRow]) -> list[tuple[str, str, str]]:
        return [(c.stale.section_uuid, c.new.section_uuid, c.rule) for c in plan_label_carry_over(stale, new)]

    def test_a_heading_fix_keeps_the_label_by_order_and_body(self) -> None:
        stale = [_sec("old", "conditons to closing", 7, 2, gold=_GOLD)]
        new = [_sec("new", "conditions to closing", 7, 2)]
        self.assertEqual(self._moves(stale, new), [("old", "new", "order_and_body")])

    def test_a_number_fix_keeps_the_label_by_title(self) -> None:
        stale = [_sec("old", "closing deliveries", 2, 4, gold=_GOLD), _sec("o2", "closing", 2, 3)]
        new = [_sec("new", "closing deliveries", 2, 3), _sec("n2", "closing", 2, 2)]
        self.assertEqual(self._moves(stale, new), [("old", "new", "title")])

    def test_an_inserted_section_moves_no_label_onto_it(self) -> None:
        stale = [_sec("s1", "", 3, 1, body=_BODY, gold=_GOLD), _sec("s2", "", 3, 2, body=_OTHER, gold='["x"]')]
        new = [
            _sec("n1", "", 3, 1, body="<text>Reserved for an inserted covenant with new words only.</text>"),
            _sec("n2", "", 3, 2, body=_BODY),
            _sec("n3", "", 3, 3, body=_OTHER),
        ]
        self.assertEqual(self._moves(stale, new), [])

    def test_two_candidates_with_the_same_title_match_nothing(self) -> None:
        stale = [_sec("old", "reserved", 5, 1, gold=_GOLD)]
        new = [_sec("n1", "reserved", 5, 2, body=_OTHER), _sec("n2", "reserved", 5, 3, body=_OTHER)]
        self.assertEqual(self._moves(stale, new), [])
        stale = [_sec("o1", "reserved", 5, 1, body=_OTHER, gold=_GOLD), _sec("o2", "reserved", 5, 2, body=_OTHER)]
        self.assertEqual(self._moves(stale, [_sec("new", "reserved", 6, 1, body=_OTHER)]), [])

    def test_a_new_row_that_has_a_label_keeps_it(self) -> None:
        stale = [_sec("old", "notices", 9, 1, gold=_GOLD)]
        new = [_sec("new", "notices", 9, 2, gold='["kept"]')]
        self.assertEqual(self._moves(stale, new), [])

    def test_the_body_threshold_is_strict(self) -> None:
        self.assertGreaterEqual(BODY_MATCH_MIN_RATIO, 0.95)
        changed = _BODY.replace("certificate", "notice").replace("officer", "director")
        stale = [_sec("old", "a", 1, 1, gold=_GOLD)]
        self.assertEqual(self._moves(stale, [_sec("new", "b", 1, 1, body=changed)]), [])

    def test_the_database_path_copies_only_planned_labels(self) -> None:
        def row(uuid: str, title: str, order: int, gold: str | None, is_new: int) -> dict[str, object]:
            return {
                "section_uuid": uuid, "section_title_normed": title, "article_order": 1, "section_order": order,
                "xml_content": _BODY, "section_standard_id": None, "section_standard_id_gold_label": gold,
                "gold_label_model": "gpt-5.4-mini" if gold else None, "is_new": is_new,
            }

        def respond(sql: str, _params: object) -> FakeResult | None:
            sql = sql.lstrip()
            if sql.startswith("SELECT section_uuid"):
                return FakeResult([row("old", "notices", 1, _GOLD, 0), row("new", "notices", 2, None, 1)])
            if sql.startswith("UPDATE pdx.sections"):
                return FakeResult(rowcount=1)
            return None

        conn = RecordingConnection(respond)
        self.assertEqual(carry_legacy_labels_to_rebuilt_sections(conn, "pdx", {"a": 7}), 1)  # pyright: ignore[reportArgumentType]
        (update,) = [p for sql, p in conn.executed if sql.lstrip().startswith("UPDATE")]
        self.assertEqual(
            (update["section_uuid"], update["section_standard_id_gold_label"], update["gold_label_model"], update["xml_version"]),
            ("new", _GOLD, "gpt-5.4-mini", 7),
        )


if __name__ == "__main__":
    _ = unittest.main()
