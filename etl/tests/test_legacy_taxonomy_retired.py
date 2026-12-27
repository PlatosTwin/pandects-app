"""Who may write the taxonomy columns and tables that the site reads.

The legacy taxonomy was retired from the ETL on 2026-12-16 and left the served
tables on 2026-12-26. `sections.section_standard_id*`, `taxonomy_l1`..`l3` and
the `tax_clause_*` tables now hold the taxonomy packs. Only
`etl.utils.served_taxonomy` (the ids and the tax clauses, from the label rows)
and `etl.agent.taxonomy_publish` (the level tables, from `taxonomy_nodes`)
write them, so no other step can bring an old id back. DELETE statements are
allowed: a row can go together with its section or agreement.
"""

import ast
import re
import unittest
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src" / "etl"
_WRITERS = [Path("agent/taxonomy_publish.py"), Path("utils/served_taxonomy.py")]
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


class ServedTaxonomyWritersTests(unittest.TestCase):
    def test_only_the_two_writers_write_a_served_taxonomy_column(self) -> None:
        writes: dict[Path, list[str]] = {}
        for path in sorted(_SRC.rglob("*.py")):
            for literal in _string_constants(path):
                if legacy_label_writes(literal):
                    writes.setdefault(path.relative_to(_SRC), []).append(" ".join(literal.split()))
        self.assertEqual([p for p in sorted(writes) if p not in _WRITERS], [])
        # The one UPDATE of `sections` takes its ids from the labels and clears the gold columns.
        (update,) = [sql for sql in writes[_WRITERS[1]] if sql.startswith("UPDATE .sections")]
        self.assertIn("SET s.section_standard_id = t.standard_ids", update)
        self.assertIn("s.section_standard_id_gold_label = NULL", update)

    def test_no_step_reads_the_retired_gold_columns(self) -> None:
        readers = [
            str(path.relative_to(_SRC))
            for path in _SRC.rglob("*.py")
            if "section_standard_id_gold_label" in path.read_text(encoding="utf-8")
            and path.relative_to(_SRC) not in _WRITERS
        ]
        self.assertEqual(readers, [])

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
            "INSERT INTO {t} (section_uuid, section_standard_ids) SELECT s.section_uuid, s.section_standard_id "
            + "FROM sections s",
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



if __name__ == "__main__":
    _ = unittest.main()
