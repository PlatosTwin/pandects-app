"""The served taxonomy tables, derived from the label rows (`etl.utils.served_taxonomy`)."""

import html
import json
import unittest
from pathlib import Path

from fakes import FakeResult, RecordingConnection

from etl.utils.served_taxonomy import (
    BODY_MATCH_MIN_RATIO,
    PLACEHOLDER,
    SectionLabelRow,
    backup_xml_standard_ids,
    move_labels_to_rebuilt_sections,
    plan_label_carry_over,
    refresh_section_and_search_ids,
    refresh_section_standard_ids,
    refresh_tax_clauses,
    refresh_xml_standard_ids,
    set_section_standard_ids,
)

_SRC = Path(__file__).resolve().parents[1] / "src" / "etl"
_IDS = '["ma.notices", "ma.governing_law"]'
_XML = (
    '<?xml version="1.0" ?>\n<document uuid="d"><body>'
    '<article title="I" uuid="a1" order="1" standardId="&lt;placeholder&gt;">'
    '<section title="1.1 A > B" uuid="s1" order="1" standardId="[&quot;0023564e1a34f3f3&quot;]" pageUUID="p">'
    "<text>x &amp; y</text></section>"
    '<section title="1.2" uuid="s2" order="2" standardId="&lt;placeholder&gt;"><text>y</text></section>'
    '<section title="1.3" uuid="s3" order="3"/>'
    "</article></body></document>"
)


class XmlAttributeTests(unittest.TestCase):
    def test_labels_replace_old_ids_and_every_other_byte_stays(self) -> None:
        new_xml, before = set_section_standard_ids(_XML, {"s2": _IDS})
        escaped = html.escape(_IDS)
        self.assertEqual(
            new_xml,
            _XML.replace("[&quot;0023564e1a34f3f3&quot;]", "&lt;placeholder&gt;")
            .replace('order="2" standardId="&lt;placeholder&gt;"', f'order="2" standardId="{escaped}"')
            .replace('order="3"/>', 'order="3" standardId="&lt;placeholder&gt;"/>'),
        )
        self.assertEqual(before, {"s1": '["0023564e1a34f3f3"]', "s3": None})

    def test_an_article_with_text_of_its_own_gets_its_ids(self) -> None:
        new_xml, _ = set_section_standard_ids(_XML, {"a1": '["ma.notices"]'})
        self.assertIn('uuid="a1" order="1" standardId="[&quot;ma.notices&quot;]"', new_xml)

    def test_a_second_pass_changes_nothing_and_the_old_map_restores(self) -> None:
        new_xml, before = set_section_standard_ids(_XML, {"s2": _IDS})
        self.assertEqual(set_section_standard_ids(new_xml, {"s2": _IDS})[0], new_xml)
        restored, _ = set_section_standard_ids(new_xml, before)
        self.assertEqual(restored, _XML.replace('order="3"/>', f'order="3" standardId="{html.escape(PLACEHOLDER)}"/>'))

    def test_only_a_changed_xml_row_is_written(self) -> None:
        done, _ = set_section_standard_ids(_XML, {"s2": _IDS})

        def respond(sql: str, _params: object) -> FakeResult | None:
            if "FROM pdx.sections" in sql:
                return FakeResult([
                    {"agreement_uuid": a, "section_uuid": "s2", "section_standard_id": _IDS} for a in ("a", "b")
                ])
            if "FROM pdx.xml" in sql:
                return FakeResult([
                    {"agreement_uuid": "a", "version": 4, "xml": _XML},
                    {"agreement_uuid": "b", "version": 1, "xml": done},
                ])
            if sql.startswith("UPDATE pdx.xml"):
                return FakeResult(rowcount=1)
            return None

        conn = RecordingConnection(respond)
        self.assertEqual(refresh_xml_standard_ids(conn, "pdx", ["a", "b"]), 1)  # pyright: ignore[reportArgumentType]
        (update,) = [p for sql, p in conn.executed if sql.startswith("UPDATE")]
        self.assertEqual(update, {"xml": done, "auuid": "a", "version": 4})

    def test_the_backup_keeps_a_compact_map_per_xml(self) -> None:
        def respond(sql: str, _params: object) -> FakeResult | None:
            if "FROM pdx.xml" in sql:
                return FakeResult([{"agreement_uuid": "a", "version": 4, "xml": _XML}])
            return FakeResult() if sql.startswith("INSERT INTO pdx.bak") else None

        conn = RecordingConnection(respond)
        self.assertEqual(backup_xml_standard_ids(conn, "pdx", ["a"], "bak"), 1)  # pyright: ignore[reportArgumentType]
        (row,) = conn.executed[-1][1]
        self.assertEqual(json.loads(row["standard_ids"]), {"s1": '["0023564e1a34f3f3"]', "s3": None})


class SectionIdTests(unittest.TestCase):
    def _run(self, *, search: bool) -> list[str]:
        conn = RecordingConnection(lambda _sql, _params: FakeResult(rowcount=2))
        run = refresh_section_and_search_ids if search else refresh_section_standard_ids
        counts = run(conn, "pdx", ["b", "a", "a"])  # pyright: ignore[reportArgumentType]
        self.assertEqual((counts.labeled_sections, counts.sections_changed), (2, 2))
        for sql, params in conn.executed:
            if ":auuids" in sql or "auuids" in sql:
                self.assertEqual(params, {"auuids": ("a", "b")})
        return [" ".join(sql.split()) for sql in conn.executed_sql]

    def test_ids_come_from_current_ma_labels_and_the_gold_columns_are_cleared(self) -> None:
        sql = self._run(search=False)
        (source,) = [s for s in sql if "FROM pdx.section_taxonomy_labels" in s]
        self.assertIn("n.pack = 'ma'", source)
        self.assertIn("l.superseded_by IS NULL", source)
        (update,) = [s for s in sql if s.startswith("UPDATE")]
        self.assertIn("LEFT JOIN", update)  # a section with no label loses its old ids
        self.assertIn("s.section_standard_id_gold_label = NULL, s.gold_label_model = NULL", update)
        self.assertFalse([s for s in sql if "latest_sections_search" in s])

    def test_the_search_tables_follow_and_only_differences_are_written(self) -> None:
        sql = self._run(search=True)
        self.assertEqual(
            [s.split()[0] for s in sql if "latest_sections_search" in s], ["UPDATE", "DELETE", "INSERT"]
        )
        self.assertTrue(all("<=>" in s for s in sql if s.startswith("UPDATE")))

    def test_no_agreements_runs_no_query(self) -> None:
        conn = RecordingConnection()
        _ = refresh_section_and_search_ids(conn, "pdx", [])  # pyright: ignore[reportArgumentType]
        _ = refresh_tax_clauses(conn, "pdx", [])  # pyright: ignore[reportArgumentType]
        self.assertEqual(conn.executed, [])


class _ClauseDb:
    """Answers the clause statements and keeps what was written, so a second run can read it."""

    def __init__(self) -> None:
        self.clauses: list[dict[str, object]] = [{
            "clause_uuid": "legacy", "xml_version": 1, "clause_order": 1, "anchor_label": None, "start_char": 0,
            "end_char": 9, "source_method": "paragraph_split", "context_type": "operative",
        }]
        self.pairs: list[dict[str, object]] = [{"clause_uuid": "legacy", "standard_id": "tax.1.1"}]
        self.writes: list[str] = []

    def __call__(self, sql: str, params: object) -> FakeResult | None:
        sql = " ".join(sql.split())
        if "FROM pdx.section_taxonomy_labels" in sql:
            return FakeResult([
                {"section_uuid": "s1", "node_id": "tax.def.tax", "quote": "any and all taxes"},
                {"section_uuid": "s1", "node_id": "tax.def.tax_return", "quote": "Taxes"},
            ])
        if "FROM pdx.sections s" in sql:
            return FakeResult([{
                "agreement_uuid": "a", "section_uuid": "s1", "xml_version": 3, "article_title": "DEFINITIONS",
                "xml_content": "<text>Other.</text><text>\u201cTaxes\u201d means any and all taxes.</text>",
            }])
        if sql.startswith("SELECT clause_uuid"):
            return FakeResult(list(self.clauses))
        if sql.startswith("SELECT a.clause_uuid"):
            return FakeResult(list(self.pairs))
        assert isinstance(params, list)
        rows: list[dict[str, object]] = params
        self.writes.append(" ".join(sql.split()[:3]))
        table = self.pairs if "tax_clause_assignments" in sql else self.clauses
        if sql.startswith("DELETE"):
            gone = [tuple(r.values()) for r in rows]
            table[:] = [r for r in table if tuple(r[k] for k in rows[0]) not in gone]
        else:
            table.extend(rows)
        return FakeResult(rowcount=len(rows))


class TaxClauseRefreshTests(unittest.TestCase):
    def test_old_clauses_go_new_ones_come_and_a_rerun_writes_nothing(self) -> None:
        db = _ClauseDb()
        conn = RecordingConnection(db)
        first = refresh_tax_clauses(conn, "pdx", ["a"])  # pyright: ignore[reportArgumentType]
        self.assertEqual((first.clauses, first.assignments, first.clauses_deleted), (1, 2, 1))
        self.assertEqual(
            db.writes,
            ["DELETE FROM pdx.tax_clause_assignments", "DELETE FROM pdx.clauses",
             "INSERT INTO pdx.clauses", "INSERT INTO pdx.tax_clause_assignments"],
        )
        self.assertEqual({p["standard_id"] for p in db.pairs}, {"tax.def.tax", "tax.def.tax_return"})
        db.writes.clear()
        second = refresh_tax_clauses(conn, "pdx", ["a"])  # pyright: ignore[reportArgumentType]
        self.assertEqual(db.writes, [])
        self.assertEqual((second.clauses, second.clauses_changed, second.assignments_changed), (1, 0, 0))

    def test_without_write_it_only_counts(self) -> None:
        db = _ClauseDb()
        counts = refresh_tax_clauses(RecordingConnection(db), "pdx", ["a"], write=False)  # pyright: ignore[reportArgumentType]
        self.assertEqual((counts.clauses, counts.assignments, db.writes), (1, 2, []))


class SectionsStepTests(unittest.TestCase):
    def test_labels_move_before_the_stale_delete_and_the_ids_before_the_search_refresh(self) -> None:
        source = (_SRC / "defs" / "g_sections_asset.py").read_text(encoding="utf-8")
        order = [
            source.index("upsert_sections(staged"),
            source.index("move_labels_to_rebuilt_sections(conn"),
            source.index("delete_stale_sections(agreement_versions"),
            source.index("refresh_section_standard_ids(conn"),
            source.index("refresh_tax_clauses(conn"),
            source.index("refresh_xml_standard_ids(conn"),
            source.index("refresh_latest_sections_search(conn"),
        ]
        self.assertEqual(order, sorted(order))


_BODY = "<text>The Company shall deliver the certificate to Parent at the Closing, duly executed by an officer.</text>"
_OTHER = "<text>Each party shall bear its own costs and expenses in connection with this Agreement.</text>"


def _sec(
    uuid: str, title: str, article: int, section: int, body: str = _BODY, labeled: bool = False
) -> SectionLabelRow:
    return SectionLabelRow(
        section_uuid=uuid,
        section_title_normed=title,
        article_order=article,
        section_order=section,
        xml_content=body,
        has_label=labeled,
    )


class LabelMoveTests(unittest.TestCase):
    def _moves(self, stale: list[SectionLabelRow], new: list[SectionLabelRow]) -> list[tuple[str, str, str]]:
        return [(c.stale.section_uuid, c.new.section_uuid, c.rule) for c in plan_label_carry_over(stale, new)]

    def test_a_heading_fix_keeps_the_label_by_order_and_body(self) -> None:
        stale = [_sec("old", "conditons to closing", 7, 2, labeled=True)]
        new = [_sec("new", "conditions to closing", 7, 2)]
        self.assertEqual(self._moves(stale, new), [("old", "new", "order_and_body")])

    def test_a_number_fix_keeps_the_label_by_title(self) -> None:
        stale = [_sec("old", "closing deliveries", 2, 4, labeled=True), _sec("o2", "closing", 2, 3)]
        new = [_sec("new", "closing deliveries", 2, 3), _sec("n2", "closing", 2, 2)]
        self.assertEqual(self._moves(stale, new), [("old", "new", "title")])

    def test_an_inserted_section_moves_no_label_onto_it(self) -> None:
        stale = [_sec("s1", "", 3, 1, body=_BODY, labeled=True), _sec("s2", "", 3, 2, body=_OTHER, labeled=True)]
        new = [
            _sec("n1", "", 3, 1, body="<text>Reserved for an inserted covenant with new words only.</text>"),
            _sec("n2", "", 3, 2, body=_BODY),
            _sec("n3", "", 3, 3, body=_OTHER),
        ]
        self.assertEqual(self._moves(stale, new), [])

    def test_two_candidates_with_the_same_title_match_nothing(self) -> None:
        stale = [_sec("old", "reserved", 5, 1, labeled=True)]
        new = [_sec("n1", "reserved", 5, 2, body=_OTHER), _sec("n2", "reserved", 5, 3, body=_OTHER)]
        self.assertEqual(self._moves(stale, new), [])
        stale = [_sec("o1", "reserved", 5, 1, body=_OTHER, labeled=True), _sec("o2", "reserved", 5, 2, body=_OTHER)]
        self.assertEqual(self._moves(stale, [_sec("new", "reserved", 6, 1, body=_OTHER)]), [])

    def test_a_new_row_that_has_a_label_keeps_it(self) -> None:
        stale = [_sec("old", "notices", 9, 1, labeled=True)]
        new = [_sec("new", "notices", 9, 2, labeled=True)]
        self.assertEqual(self._moves(stale, new), [])

    def test_the_body_threshold_is_strict(self) -> None:
        self.assertGreaterEqual(BODY_MATCH_MIN_RATIO, 0.95)
        changed = _BODY.replace("certificate", "notice").replace("officer", "director")
        stale = [_sec("old", "a", 1, 1, labeled=True)]
        self.assertEqual(self._moves(stale, [_sec("new", "b", 1, 1, body=changed)]), [])

    def test_the_database_path_moves_label_rows_to_the_new_uuid(self) -> None:
        def row(uuid: str, order: int, has_label: int, is_new: int) -> dict[str, object]:
            return {
                "section_uuid": uuid, "section_title_normed": "notices", "article_order": 1, "section_order": order,
                "xml_content": _BODY, "has_label": has_label, "is_new": is_new,
            }

        def respond(sql: str, _params: object) -> FakeResult | None:
            if sql.lstrip().startswith("SELECT s.section_uuid"):
                return FakeResult([row("old", 1, 1, 0), row("new", 2, 0, 1)])
            if sql.lstrip().startswith("UPDATE pdx.section_taxonomy_labels"):
                return FakeResult(rowcount=3)
            return None

        conn = RecordingConnection(respond)
        self.assertEqual(move_labels_to_rebuilt_sections(conn, "pdx", {"a": 7}), 1)  # pyright: ignore[reportArgumentType]
        (update,) = [p for sql, p in conn.executed if sql.lstrip().startswith("UPDATE")]
        self.assertEqual(update, {"agreement_uuid": "a", "old_uuid": "old", "new_uuid": "new"})


if __name__ == "__main__":
    _ = unittest.main()
