# pyright: reportAny=false, reportExplicitAny=false
"""etl.tools.row_fixes: the fix file, the refusals, and what a run logs and undoes."""

import ast
import json
import re
import unittest
from typing import Any, cast

from fakes import FakeResult, RecordingConnection

from etl.agent.review.base import ReviewLog
from etl.tools import row_fixes
from etl.tools.row_fixes import RowFixError, apply_fixes, parse_fixes, undo_run

_UUID = "0004a443-611b-5f95-af6a-e793d1731638"
_COLUMNS = {
    "agreements": [("agreement_uuid", "char", "PRI", ""), ("target_industry", "varchar", "", ""),
                   ("acquirer_industry", "varchar", "", "")],
    "deals": [("id", "char", "PRI", ""), ("agreement_uuid", "char", "", ""), ("name", "varchar", "", ""),
              ("day", "date", "", ""), ("touched", "datetime", "", ""), ("score", "float", "", ""), ("size", "int", "", "STORED GENERATED"), ("raw", "longblob", "", "")],
    "notes": [("id", "char", "PRI", ""), ("body", "text", "", "")],
}


class _Db(RecordingConnection):
    """Holds rows by table and id, and answers the few statements the tool runs."""

    def __init__(self, *, cascades: int = 0) -> None:
        super().__init__()
        self.cascades: int = cascades
        self.engine: str = "InnoDB"
        self.saved: str = ""
        self.log: list[dict[str, Any]] = []
        self.rows: dict[str, dict[str, dict[str, Any]]] = {
            "deals": {"d1": {"id": "d1", "agreement_uuid": "a1", "name": "Old", "day": "2020-01-02",
                             "touched": "t0", "score": 0.5, "raw": b"x"}},
            "notes": {"n1": {"id": "n1", "body": "text"}},
            "agreements": {_UUID: {"agreement_uuid": _UUID, "target_industry": "283", "acquirer_industry": None}},
        }

    def respond(self, sql: str, params: object) -> FakeResult | None:
        p = cast(dict[str, Any], params)
        if sql.startswith("SAVEPOINT"):
            self.saved = repr(self.rows)
            return FakeResult()
        if sql.startswith("ROLLBACK TO"):
            self.rows = ast.literal_eval(self.saved)
            return FakeResult()
        if "information_schema.tables" in sql:  # finds a name without case, as the local server does
            names = [*_COLUMNS, "agent_review_log"]
            return FakeResult([{"name": n, "engine": self.engine} for n in names if n == p["name"].lower()])
        if "information_schema.columns" in sql:
            rows = _COLUMNS.get(p["name"], [])
            return FakeResult([dict(zip(("name", "type", "col_key", "extra"), r, strict=True)) for r in rows])
        if "key_column_usage" in sql:
            return FakeResult([{"name": "name"}] if self.cascades else [])
        if "l.run_tag" in sql:
            tags = {e["run_tag"] for e in self.log}
            return FakeResult([
                (e["run_tag"],) for e in self.log
                if (e["target_table"], e["target_key"]) == (p["table"], p["key"]) and e["id"] > p["id"]
                and e["run_tag"] != p["name"] and not e["run_tag"].startswith("undo:")
                and f"undo:{e['run_tag']}" not in tags
            ])
        if "referential_constraints" in sql:
            return FakeResult([(self.cascades,)])
        if "INSERT INTO pdx.agent_review_log" in sql:
            self.log.append({**p, "id": len(self.log) + 1})
            return FakeResult()
        if "SELECT 1 FROM pdx.agent_review_log" in sql:
            return FakeResult([(1,)] if any(e["run_tag"].lower() == p["name"].lower() for e in self.log) else [])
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
            row = self.rows[table][p["k0"]]
            row.update({c: p[f"v{i}"] for i, c in enumerate(names)})
            if table == "deals":
                row["touched"] = "now"  # what a trigger does
        else:
            names = re.findall(r"`(\w+)`", sql.split("(")[1])
            self.rows[table][p["v0"]] = {c: p[f"v{i}"] for i, c in enumerate(names)}
        return FakeResult(rowcount=1)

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
            '{"table": "deals", "key": {"id": "d1"}, "delete": true, "agreement_uuid": "123"}',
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
        db.rows["deals"]["d1"]["touched"] = "t1"
        self.assertEqual(db.apply(_set(name="New"), tag="r2"), {"unchanged": 1})
        self.assertEqual(db.rows["deals"]["d1"]["touched"], "t1")
        self.assertEqual(len(db.log), 1)

    def test_refuses_a_column_that_a_trigger_sets(self) -> None:
        db = _Db()
        with self.assertRaisesRegex(RowFixError, "put back exactly"):
            _ = db.apply(_set(name="New", touched="later"))
        self.assertEqual(db.log, [])

    def test_refuses_a_table_that_cannot_roll_back(self) -> None:
        db = _Db()
        db.engine = "MyISAM"
        with self.assertRaisesRegex(RowFixError, "InnoDB"):
            _ = db.apply(_set(name="New"))
        self.assertEqual(db.rows, _Db().rows)

    def test_uses_a_run_name_once(self) -> None:
        db = _Db()
        _ = db.apply(_set(name="New"), tag="fix-x")
        with self.assertRaisesRegex(RowFixError, "in the log already"):
            _ = db.apply(_set(name="Newer"), tag="Fix-X")

    def test_reads_floats_and_dates_without_loss(self) -> None:
        db = _Db()
        _ = db.apply(_set(score=0.25, day="2020-05-01"))
        self.assertTrue(any("CAST(`score` AS DOUBLE)" in sql for sql in db.executed_sql))
        self.assertTrue(any("CAST(`day` AS CHAR)" in sql for sql in db.executed_sql))

    def test_refuses_what_it_cannot_log_or_undo(self) -> None:
        for fix in (
            {"table": "deals", "key": {"id": 1}, "set": {"name": "x"}},  # a number for a text key
            {"table": "deals", "key": {"id": True}, "set": {"name": "x"}},
            {"table": "DEALS", "key": {"id": "d1"}, "set": {"name": "x"}},
            {"table": "AGENT_REVIEW_LOG", "key": {"id": 1}, "set": {"action": "x"}},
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
            self.assertEqual(db.log, [])

    def test_an_industry_code_must_be_in_the_catalog(self) -> None:
        def fix(**values: Any) -> dict[str, Any]:
            return {"table": "agreements", "key": {"agreement_uuid": _UUID}, "set": values}

        db = _Db()
        for values in (
            {"target_industry": "737"},
            {"acquirer_industry": "283"},
            {"target_industry": "3254"},
            {"target_industry": " 325 "},
        ):
            with self.subTest(values=values), self.assertRaisesRegex(RowFixError, "NAICS"):
                _ = db.apply(fix(**values))
        self.assertEqual(db.log, [])
        self.assertEqual(db.apply(fix(target_industry="325", acquirer_industry=None)), {"update": 1})
        # The old code is not in the catalog, and undo still puts it back.
        self.assertEqual(db.undo(), {"undone": 1})
        self.assertEqual(db.rows["agreements"][_UUID]["target_industry"], "283")

    def test_refuses_a_delete_that_cascades(self) -> None:
        with self.assertRaisesRegex(RowFixError, "other tables"):
            _ = _Db(cascades=1).apply({"table": "notes", "key": {"id": "n1"}, "delete": True, "agreement_uuid": _UUID})


    def test_refuses_an_update_that_cascades(self) -> None:
        with self.assertRaisesRegex(RowFixError, "other tables"):
            _ = _Db(cascades=1).apply(_set(name="New"))


class UndoTests(unittest.TestCase):
    def test_undoes_later_runs_first(self) -> None:
        db = _Db()
        for tag, name in (("r1", "New"), ("r2", "Old"), ("r3", "New")):
            _ = db.apply(_set(name=name), tag=tag)
        with self.assertRaisesRegex(RowFixError, "undo that one first"):
            _ = db.undo("r1")
        for tag in ("r3", "r2", "r1"):
            self.assertEqual(db.undo(tag), {"undone": 1})
        self.assertEqual(db.rows["deals"]["d1"]["name"], "Old")

    def test_a_row_put_back_by_hand_counts_as_undone(self) -> None:
        db = _Db()
        _ = db.apply(_set(name="New"))
        db.rows["deals"]["d1"]["name"] = "Old"
        self.assertEqual(db.undo(), {"already_old": 1})
        _ = db.apply(_set(name="New"), tag="r2")
        with self.assertRaisesRegex(RowFixError, "undone already"):
            _ = db.undo()

    def test_puts_back_an_update_and_a_delete(self) -> None:
        db = _Db()
        _ = db.apply(_set(name="New"), {"table": "notes", "key": {"id": "n1"}, "delete": True, "agreement_uuid": _UUID})
        self.assertNotIn("n1", db.rows["notes"])
        self.assertEqual(db.undo(), {"undone": 2})
        db.rows["deals"]["d1"]["touched"] = "t0"
        self.assertEqual(db.rows, _Db().rows)

    def test_undoes_a_run_once(self) -> None:
        db = _Db()
        _ = db.apply(_set(name="New"))
        _ = db.undo()
        _ = db.apply(_set(name="New"), tag="r2")
        with self.assertRaisesRegex(RowFixError, "undone already"):
            _ = db.undo()
        self.assertEqual(db.rows["deals"]["d1"]["name"], "New")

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
        for name in ("UNDO:r1", "ùndo:r1", "", "r 1", "r1\n"):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                _ = row_fixes.parse_args(["undo", "--name", name])
        self.assertEqual(row_fixes.parse_args(["undo", "--name", "2026-12-30_fix.1"]).name, "2026-12-30_fix.1")


if __name__ == "__main__":
    _ = unittest.main()
