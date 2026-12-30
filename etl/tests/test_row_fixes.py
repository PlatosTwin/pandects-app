# pyright: reportAny=false, reportExplicitAny=false
"""etl.tools.row_fixes: the fix file, the refusals, and what a run logs and undoes."""

import json
import re
import unittest
from typing import Any, cast

from fakes import FakeResult, RecordingConnection

from etl.agent.review.base import ReviewLog
from etl.tools import row_fixes
from etl.tools.row_fixes import RowFixError, apply_fixes, parse_fixes, undo_run

_COLUMNS = {
    "deals": [("id", "char", "PRI", ""), ("agreement_uuid", "char", "", ""), ("name", "varchar", "", ""),
              ("score", "float", "", ""), ("size", "int", "", "STORED GENERATED"), ("raw", "longblob", "", "")],
    "notes": [("id", "char", "PRI", ""), ("body", "text", "", "")],
}


class _Db(RecordingConnection):
    """Holds rows by table and id, and answers the few statements the tool runs."""

    def __init__(self, *, cascades: int = 0) -> None:
        super().__init__()
        self.cascades: int = cascades
        self.log: list[dict[str, Any]] = []
        self.rows: dict[str, dict[str, dict[str, Any]]] = {
            "deals": {"d1": {"id": "d1", "agreement_uuid": "a1", "name": "Old", "score": 0.5, "raw": b"x"}},
            "notes": {"n1": {"id": "n1", "body": "text"}},
        }

    def respond(self, sql: str, params: object) -> FakeResult | None:
        p = cast(dict[str, Any], params)
        if "information_schema.columns" in sql:
            rows = _COLUMNS.get(p["name"], [])
            return FakeResult([dict(zip(("name", "type", "col_key", "extra"), r, strict=True)) for r in rows])
        if "referential_constraints" in sql:
            return FakeResult([(self.cascades,)])
        if "INSERT INTO pdx.agent_review_log" in sql:
            self.log.append(p)
            return FakeResult()
        if "FROM pdx.agent_review_log" in sql:
            return FakeResult([e for e in reversed(self.log) if e["run_tag"] == p["name"]])
        table = next(t for t in self.rows if f"`{t}`" in sql)
        if sql.startswith("SELECT"):
            row = self.rows[table].get(p["k0"])
            return FakeResult([row] if row else [])
        if sql.startswith("DELETE"):
            del self.rows[table][p["k0"]]
        elif sql.startswith("UPDATE"):
            names = re.findall(r"`(\w+)` = :v", sql)
            self.rows[table][p["k0"]].update({c: p[f"v{i}"] for i, c in enumerate(names)})
        else:
            names = re.findall(r"`(\w+)`", sql.split("(")[1])
            self.rows[table][p["v0"]] = {c: p[f"v{i}"] for i, c in enumerate(names)}
        return FakeResult()

    def run_log(self, tag: str) -> ReviewLog:
        return ReviewLog(cast(Any, self), "pdx", contract="row-fix", provider="agent", run_tag=tag, source_dir="")

    def apply(self, *fixes: dict[str, Any], tag: str = "r1") -> dict[str, int]:
        return dict(apply_fixes(cast(Any, self), "pdx", parse_fixes([json.dumps(f) for f in fixes]), self.run_log(tag)))

    def undo(self, tag: str = "r1") -> dict[str, int]:
        return dict(undo_run(cast(Any, self), "pdx", tag, self.run_log(f"undo:{tag}")))


def _set(**values: Any) -> dict[str, Any]:
    return {"table": "deals", "key": {"id": "d1"}, "set": values}


class ParseTests(unittest.TestCase):
    def test_refuses_a_bad_line(self) -> None:
        for line in (
            "not json", "[]", '{"table": "deals", "key": {}, "set": {"name": "x"}}',
            '{"table": "deals", "key": {"id": "d1"}}', '{"table": "deals", "key": {"id": "d1"}, "set": {}}',
            '{"table": "deals", "key": {"id": "d1"}, "set": {"name": "x"}, "delete": true}',
            '{"table": "deals", "key": {"id": "d1"}, "set": {"name": {"a": 1}}}',
            '{"table": "deals", "key": {"id": "d1"}, "sett": {"name": "x"}}',
        ):
            with self.subTest(line=line), self.assertRaises(RowFixError):
                _ = parse_fixes([line])

    def test_refuses_an_empty_file_and_a_repeated_row(self) -> None:
        with self.assertRaises(RowFixError):
            _ = parse_fixes(["", " "])
        with self.assertRaisesRegex(RowFixError, "twice"):
            _ = parse_fixes([json.dumps(_set(name="x")), json.dumps(_set(name="y"))])


class ApplyTests(unittest.TestCase):
    def test_logs_only_the_columns_that_changed(self) -> None:
        db = _Db()
        self.assertEqual(db.apply(_set(name="New", score=0.5)), {"update": 1})
        self.assertEqual(json.loads(db.log[0]["before_json"]), {"name": "Old"})
        self.assertEqual(json.loads(db.log[0]["after_json"]), {"name": "New"})
        self.assertEqual(db.log[0]["agreement_uuid"], "a1")
        self.assertEqual(db.apply(_set(name="New")), {"unchanged": 1})
        self.assertEqual(len(db.log), 1)

    def test_reads_a_float_at_full_precision(self) -> None:
        db = _Db()
        _ = db.apply(_set(score=0.25))
        self.assertTrue(any("CAST(`score` AS DOUBLE)" in sql for sql in db.executed_sql))

    def test_refuses_what_it_cannot_log_or_undo(self) -> None:
        for fix in (
            {"table": "deals", "key": {"name": "Old"}, "set": {"name": "x"}},
            {"table": "deals", "key": {"id": "none"}, "set": {"name": "x"}},
            {"table": "deals", "key": {"id": "d1"}, "delete": True},  # it has a blob column
            {"table": "notes", "key": {"id": "n1"}, "set": {"body": "x"}},  # no agreement
            {"table": "agent_review_log", "key": {"id": 1}, "set": {"action": "x"}},
            {"table": "missing", "key": {"id": 1}, "set": {"a": 1}},
            _set(id="d2"), _set(size=3), _set(raw="x"), _set(nothing=1),
        ):
            db = _Db()
            with self.subTest(fix=fix), self.assertRaises(RowFixError):
                _ = db.apply(fix)
            self.assertEqual(db.rows, _Db().rows)
            self.assertEqual(db.log, [])

    def test_refuses_a_delete_that_cascades(self) -> None:
        with self.assertRaisesRegex(RowFixError, "other tables"):
            _ = _Db(cascades=1).apply({"table": "notes", "key": {"id": "n1"}, "delete": True, "agreement_uuid": "a1"})


class UndoTests(unittest.TestCase):
    def test_puts_back_an_update_and_a_delete(self) -> None:
        db = _Db()
        _ = db.apply(_set(name="New"), {"table": "notes", "key": {"id": "n1"}, "delete": True, "agreement_uuid": "a1"})
        self.assertNotIn("n1", db.rows["notes"])
        self.assertEqual(db.undo(), {"undone": 2})
        self.assertEqual(db.rows, _Db().rows)
        self.assertEqual(db.undo(), {"already_undone": 2})

    def test_stops_when_the_row_changed_after_the_run(self) -> None:
        db = _Db()
        _ = db.apply(_set(name="New"))
        db.rows["deals"]["d1"]["name"] = "Newer"
        with self.assertRaisesRegex(RowFixError, "changed again"):
            _ = db.undo()
        self.assertEqual(db.rows["deals"]["d1"]["name"], "Newer")

    def test_refuses_an_unknown_run(self) -> None:
        with self.assertRaisesRegex(RowFixError, "no logged run"):
            _ = _Db().undo("nothing")


class NameTests(unittest.TestCase):
    def test_the_undo_name_still_fits_the_log_column(self) -> None:
        self.assertLessEqual(len(row_fixes.UNDO_PREFIX) + row_fixes.MAX_NAME, 64)
        with self.assertRaises(SystemExit):
            _ = row_fixes.parse_args(["undo", "--name", "x" * (row_fixes.MAX_NAME + 1)])


if __name__ == "__main__":
    _ = unittest.main()
