"""The taxonomy label loader (`python -m etl.agent taxonomy load`) and its migration."""

import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent_fakes import fake_runtime
from fakes import FakeResult, RecordingConnection
from sqlalchemy import create_engine, text

from etl.agent import cli
from etl.agent.taxonomy import (
    MIGRATION,
    MODEL_COLUMNS,
    MODEL_MIGRATION,
    TABLES,
    _fill_models,  # pyright: ignore[reportPrivateUsage]
    run_load,
)
from etl.domain import taxonomy_pack
from etl.domain.taxonomy_labels import (
    LABEL_FILE_SCHEMA,
    node_rows,
    pack_release,
    parse_label_file,
    sections_sha256,
)

_ETL_ROOT = Path(__file__).resolve().parents[1]
_PACKS = taxonomy_pack.load()
A1 = "00000000-0000-5000-8000-000000000001"
A2 = "00000000-0000-5000-8000-000000000002"
A3 = "00000000-0000-5000-8000-000000000003"
S1 = "10000000-0000-5000-8000-000000000001"
S2 = "10000000-0000-5000-8000-000000000002"
SHA = "a1c9003095abaf31f0ab4cddb11c8f13afc24f41"


def _label(section: str, concept: str = "ma.notices", **extra: Any) -> dict[str, Any]:
    return {
        "section_uuid": section,
        "sid": "A00.S001",
        "concept_id": concept,
        "pack": concept.split(".", 1)[0],
        "node_kind": "provision",
        "wave": 1,
        "party": None,
        "quote": "All notices shall be in writing and shall be deemed duly given",
        "quote_ok": True,
        "confidence": "high",
        "source": "first_read",
        "model": "claude-sonnet-5-6",
        "flags": [],
        **extra,
    }


def _file(uuid: str, sections: list[str], labels: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "schema": LABEL_FILE_SCHEMA,
        "agreement_uuid": uuid,
        "taxonomy": {"release": pack_release(), "sha": SHA},
        "run": {"set": "S001", "aid": "A00", "built_at": "2026-12-16T15:20:08"},
        "counts": {"sections": len(sections), "labels": len(labels)},
        "sections": [{"section_uuid": s, "sid": f"A00.S{i:03d}"} for i, s in enumerate(sections)],
        "labels": labels,
        "out_of_list": [],
        **extra,
    }


class _Db:
    """A responder for the loader's statements."""

    def __init__(
        self,
        *,
        tables: tuple[str, ...] = TABLES,
        agreements: tuple[str, ...] = (A1, A2),
        served: dict[str, list[str]] | None = None,
        loaded: dict[str, tuple[str, str]] | None = None,
        columns: tuple[str, ...] = MODEL_COLUMNS,
        without_model: list[dict[str, Any]] | None = None,
        lock_answers: list[int] | None = None,
        fill_rowcount: int = 1,
    ) -> None:
        self.lock_answers = lock_answers
        self.fill_rowcount = fill_rowcount
        self.columns = columns
        self.without_model = without_model or []
        self.tables = tables
        self.agreements = agreements
        self.served = served if served is not None else {A1: [S1, S2], A2: [S1]}
        self.loaded = loaded or {}

    def __call__(self, sql: str, _params: object) -> FakeResult | None:
        if "IS_USED_LOCK" in sql and self.lock_answers is not None:
            return FakeResult([(self.lock_answers.pop(0),)])
        if "GET_LOCK" in sql or "IS_USED_LOCK" in sql:
            return FakeResult([(1,)])
        if "RELEASE_LOCK" in sql or sql.lstrip().startswith(("INSERT", "DELETE")):
            return FakeResult()
        if sql.lstrip().startswith("UPDATE pdx.section_taxonomy_labels"):
            return FakeResult(rowcount=self.fill_rowcount)
        if "information_schema.COLUMNS" in sql:
            return FakeResult([(c,) for c in self.columns])
        if "FROM pdx.section_taxonomy_labels" in sql and "model IS NULL" in sql:
            return FakeResult(self.without_model)
        if "information_schema.TABLES" in sql:
            return FakeResult([(t,) for t in self.tables])
        if "FROM pdx.agreements" in sql:
            return FakeResult([(a,) for a in self.agreements])
        if "FROM pdx.sections s" in sql:
            return FakeResult(
                [
                    {"agreement_uuid": a, "section_uuid": s, "version": 3}
                    for a, sections in self.served.items()
                    for s in sections
                ]
            )
        if "FROM pdx.taxonomy_labeled_agreements" in sql:
            return FakeResult(
                [{"agreement_uuid": a, "file_sha256": f, "sections_sha256": h} for a, (f, h) in self.loaded.items()]
            )
        if "FROM pdx.taxonomy_nodes" in sql:
            return FakeResult([])
        return None


class _Folder(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, uuid: str, doc: dict[str, Any], subdir: str = "S001") -> Path:
        path = self.dir / subdir / f"{uuid}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(json.dumps(doc))
        return path


class ParseLabelFileTests(_Folder):
    def test_a_valid_file_keeps_superseded_labels_and_ignores_removed_fixes(self) -> None:
        doc = _file(
            A1,
            [S1, S2],
            [
                _label(S1),
                _label(S1, "ma.notices", party="target", quote="a second quote for the same concept"),
                _label(S2, "ma.notices", superseded="wave2"),
            ],
            fixes={"removed": [_label(S2, "not.a.concept")]},
        )
        file, errors = parse_label_file(self.write(A1, doc), _PACKS, pack_release())
        self.assertEqual(errors, [])
        assert file is not None
        self.assertEqual(len(file.labels), 3)
        self.assertEqual([lab.label_seq for lab in file.labels], [0, 1, 2])
        self.assertEqual(file.labels[1].party, "target")
        self.assertEqual(file.labels[2].superseded_by, "wave2")
        self.assertEqual(file.section_uuids, (S1, S2))

    def test_each_problem_is_named(self) -> None:
        doc = _file(
            A1,
            [S1],
            [
                _label(S1, "ma.no_such_concept"),
                _label(S1, party="acquirer"),
                _label(S2),
                _label(S1, "ma.nav.general"),
            ],
        )
        doc["schema"] = "pandects.taxonomy_labels/0"
        _, errors = parse_label_file(self.write(A1, doc), _PACKS, pack_release())
        joined = "\n".join(errors)
        self.assertIn("schema is 'pandects.taxonomy_labels/0'", joined)
        self.assertIn("ma.no_such_concept", joined)
        self.assertIn("party 'acquirer'", joined)
        self.assertIn(f"section_uuid {S2} is not in sections", joined)
        self.assertIn("ma.nav.general is a navigation node that is not assignable", joined)

    def test_each_label_keeps_its_model_and_its_reviewer(self) -> None:
        labels = [_label(S1), _label(S1, model="script"), _label(S1, model=None), _label(S1, fixed_by="claude-opus-5-6")]
        file, errors = parse_label_file(self.write(A1, _file(A1, [S1], labels)), _PACKS, pack_release())
        self.assertEqual(errors, [])
        assert file is not None
        self.assertEqual([lab.model for lab in file.labels], ["claude-sonnet-5-6", "script", None, "claude-sonnet-5-6"])
        self.assertEqual([lab.fixed_by for lab in file.labels], [None, None, None, "claude-opus-5-6"])

    def test_a_label_without_the_model_key_or_with_a_bad_model_rejects_the_file(self) -> None:
        silent = _label(S1)
        del silent["model"]
        labels = [silent, _label(S1, model=""), _label(S1, model="m" * 65), _label(S1, fixed_by=["x"])]
        file, errors = parse_label_file(self.write(A1, _file(A1, [S1], labels)), _PACKS, pack_release())
        self.assertIsNone(file)
        self.assertEqual(
            errors,
            [
                "labels[0]: model is missing (write null when it was not recorded)",
                "labels[1]: model is not a model id or null",
                "labels[2]: model is longer than 64 characters",
                "labels[3]: fixed_by is not a model id or null",
            ],
        )

    def test_values_wider_than_their_columns_reject_the_file(self) -> None:
        doc = _file(A1, [S1], [_label(S1, source="s" * 33), _label(S1, superseded="w" * 33)])
        doc["run"]["set"] = "R" * 33
        doc["run"]["built_at"] = "yesterday"
        file, errors = parse_label_file(self.write(A1, doc), _PACKS, pack_release())
        joined = "\n".join(errors)
        self.assertIsNone(file)
        self.assertIn("labels[0]: source is longer than 32 characters", joined)
        self.assertIn("labels[1]: superseded is longer than 32 characters", joined)
        self.assertIn("run.set is longer than 32 characters", joined)
        self.assertIn("run.built_at 'yesterday' is not an ISO date and time", joined)

    def test_built_at_is_stored_as_a_plain_datetime(self) -> None:
        doc = _file(A1, [S1], [_label(S1)])
        doc["run"]["built_at"] = "2026-12-16T15:20:08+00:00"
        file, _ = parse_label_file(self.write(A1, doc), _PACKS, pack_release())
        assert file is not None
        self.assertEqual(file.built_at, "2026-12-16 15:20:08")

    def test_the_file_name_must_be_the_agreement(self) -> None:
        _, errors = parse_label_file(self.write(A2, _file(A1, [S1], [_label(S1)])), _PACKS, pack_release())
        self.assertIn(f"agreement_uuid {A1} does not match the file name", errors)

    def test_the_section_hash_ignores_order_and_case(self) -> None:
        self.assertEqual(sections_sha256([S2, S1.upper()]), sections_sha256([S1, S2]))
        self.assertNotEqual(sections_sha256([S1]), sections_sha256([S1, S2]))


class NodeRowsTests(unittest.TestCase):
    def test_every_pack_node_becomes_one_row(self) -> None:
        taxonomy = _PACKS
        rows = node_rows(taxonomy, pack_release())
        self.assertEqual(len(rows), len(taxonomy.nodes))
        by_id = {r["node_id"]: r for r in rows}
        notices = by_id["ma.notices"]
        self.assertEqual((notices["pack"], notices["kind"], notices["wave"], notices["assignable"]), ("ma", "provision", 1, 1))
        self.assertEqual(notices["nav_parent"], "ma.nav.general.agreement")
        self.assertEqual(by_id["ma.nav.general"]["assignable"], 0)
        self.assertTrue(all(r["release"] == "2026.2" for r in rows))


class RunLoadTests(_Folder):
    def _run(self, db: _Db, *, dry_run: bool) -> tuple[dict[str, Any], bool, RecordingConnection, list[str]]:
        conn = RecordingConnection(db)
        lines: list[str] = []
        result, ok, aborted = run_load(fake_runtime(conn), self.dir, dry_run=dry_run, emit=lines.append)
        self.assertFalse(aborted)
        return result, ok, conn, lines

    def test_dry_run_sorts_every_file_and_writes_nothing(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1), _label(S2)]))
        _ = self.write(A2, _file(A2, [S1, S2], [_label(S1)]))  # the database serves only S1
        _ = self.write(A3, _file(A3, [S1], [_label(S1)]))  # not in the database
        _ = self.write("bad", {"schema": "x"})
        result, ok, conn, lines = self._run(_Db(), dry_run=True)
        self.assertFalse(ok)
        self.assertEqual(result["would_load"], [A1])
        self.assertIn("served sections differ", result["skipped"][A2])
        self.assertEqual(result["skipped"][A3], "the agreement is not in the database")
        self.assertIn("S001/bad.json", result["rejected"])
        self.assertEqual(result["would_load_labels"], 2)
        self.assertTrue(lines[0].startswith("PROGRESS taxonomy_load 0/3"))
        self.assertFalse(any(sql.lstrip().startswith(("INSERT", "DELETE", "UPDATE")) for sql in conn.executed_sql))

    def test_dry_run_without_the_tables_names_the_migration(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1)]))
        result, ok, _, _ = self._run(_Db(tables=()), dry_run=True)
        self.assertTrue(ok)
        self.assertIn(MIGRATION, result["message"])
        self.assertEqual(result["would_load"], [A1])

    def test_apply_without_the_tables_stops_before_any_write(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1)]))
        conn = RecordingConnection(_Db(tables=("taxonomy_nodes",)))
        with self.assertRaisesRegex(RuntimeError, re.escape(MIGRATION)):
            _ = run_load(fake_runtime(conn), self.dir, dry_run=False, emit=lambda _s: None)
        self.assertFalse(any(sql.lstrip().startswith(("INSERT", "DELETE")) for sql in conn.executed_sql))

    def test_apply_replaces_the_agreements_rows_and_records_the_run(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1), _label(S1, party="buyer"), _label(S2, superseded="wave2")]))
        result, ok, conn, _ = self._run(_Db(), dry_run=False)
        self.assertTrue(ok)
        self.assertEqual(result["loaded"], [A1])
        writes = [(sql, params) for sql, params in conn.executed if sql.lstrip().startswith(("INSERT", "DELETE"))]
        kinds = [re.sub(r"\s+", " ", sql.strip())[:80] for sql, _ in writes]
        self.assertTrue(kinds[0].startswith("INSERT INTO pdx.taxonomy_nodes"))
        self.assertTrue(kinds[1].startswith("DELETE FROM pdx.section_taxonomy_labels"))
        self.assertTrue(kinds[2].startswith("INSERT INTO pdx.section_taxonomy_labels"))
        self.assertTrue(kinds[3].startswith("INSERT INTO pdx.taxonomy_labeled_agreements"))
        labels = writes[2][1]
        self.assertEqual([row["label_seq"] for row in labels], [0, 1, 2])
        self.assertEqual(labels[2]["superseded_by"], "wave2")
        self.assertEqual([row["model"] for row in labels], ["claude-sonnet-5-6"] * 3)
        self.assertEqual([row["fixed_by"] for row in labels], [None] * 3)
        self.assertRegex(writes[2][0], r"superseded_by, model, fixed_by\s+\) VALUES")
        record = writes[3][1]
        self.assertEqual((record["run_set"], record["xml_version"], record["label_count"]), ("S001", 3, 3))
        self.assertEqual(record["sections_sha256"], sections_sha256([S1, S2]))

    def test_a_rerun_of_the_same_file_changes_nothing(self) -> None:
        path = self.write(A1, _file(A1, [S1, S2], [_label(S1)]))
        file, _ = parse_label_file(path, _PACKS, pack_release())
        assert file is not None
        db = _Db(loaded={A1: (file.file_sha256, sections_sha256([S1, S2]))})
        result, ok, conn, _ = self._run(db, dry_run=False)
        self.assertTrue(ok)
        self.assertEqual((result["unchanged"], result["loaded"]), ([A1], []))
        self.assertFalse(any("section_taxonomy_labels" in sql and "DELETE" in sql for sql in conn.executed_sql))

    def test_a_rerun_fills_the_models_of_labels_loaded_before_the_columns(self) -> None:
        labels = [_label(S1), _label(S2, model=None), _label(S2, fixed_by="claude-opus-5-6")]
        path = self.write(A1, _file(A1, [S1, S2], labels))
        file, _ = parse_label_file(path, _PACKS, pack_release())
        assert file is not None
        rows = [{"agreement_uuid": A1, "label_seq": i, "fixed_by": None} for i in range(3)]
        # The sections changed after the load: the agreement is skipped, but its loaded labels still get their models.
        for served in ([S1, S2], [S1]):
            with self.subTest(served=served):
                db = _Db(
                    loaded={A1: (file.file_sha256, sections_sha256([S1, S2]))},
                    served={A1: served},
                    without_model=rows,
                )
                result, _, conn, _ = self._run(db, dry_run=True)
                self.assertEqual(result["would_fill_models"], {"agreements": 1, "labels": 2})
                self.assertFalse(any(sql.lstrip().startswith("UPDATE") for sql in conn.executed_sql))
                result, _, conn, _ = self._run(db, dry_run=False)
                self.assertEqual((result["loaded"], result["filled_models"]["agreements"]), ([], 1))
                updates = [p for sql, p in conn.executed if sql.lstrip().startswith("UPDATE")]
                self.assertEqual(
                    [(p["model"], p["fixed_by"], p["seqs"], p["file_sha256"]) for p in updates],
                    [
                        ("claude-sonnet-5-6", None, (0,), file.file_sha256),
                        ("claude-sonnet-5-6", "claude-opus-5-6", (2,), file.file_sha256),
                    ],
                )
                self.assertFalse(any("DELETE FROM pdx.section_taxonomy_labels" in sql for sql in conn.executed_sql))

    def _one_gap(self, **db: Any) -> _Db:
        path = self.write(A1, _file(A1, [S1, S2], [_label(S1)]))
        file, _ = parse_label_file(path, _PACKS, pack_release())
        assert file is not None
        return _Db(
            loaded={A1: (file.file_sha256, sections_sha256([S1, S2]))},
            without_model=[{"agreement_uuid": A1, "label_seq": 0, "fixed_by": None}],
            **db,
        )

    def test_the_fill_stops_when_the_writer_lock_is_lost(self) -> None:
        # Held for the nodes, lost before the first fill.
        conn = RecordingConnection(self._one_gap(lock_answers=[1, 0]))
        result, ok, aborted = run_load(fake_runtime(conn), self.dir, dry_run=False, emit=lambda _s: None)
        self.assertEqual((ok, aborted, result["filled_models"]), (False, True, {"agreements": 0, "labels": 0}))
        self.assertFalse(any(sql.lstrip().startswith("UPDATE") for sql in conn.executed_sql))

    def test_only_agreements_whose_rows_changed_count_as_filled(self) -> None:
        result, _, conn, _ = self._run(self._one_gap(fill_rowcount=0), dry_run=False)
        self.assertTrue(any(sql.lstrip().startswith("UPDATE") for sql in conn.executed_sql))
        self.assertEqual(result["filled_models"], {"agreements": 0, "labels": 0})

    def test_the_fill_statement_writes_only_rows_without_a_model_of_the_loaded_file(self) -> None:
        path = self.write(A1, _file(A1, [S1], [_label(S1, fixed_by="claude-opus-5-6")] * 3))
        file, _ = parse_label_file(path, _PACKS, pack_release())
        assert file is not None
        for loaded_sha, changed in ((file.file_sha256, 1), ("0" * 64, 0)):
            with self.subTest(loaded_sha=loaded_sha), create_engine("sqlite://").connect() as conn:
                for sql in (
                    "ATTACH ':memory:' AS pdx",
                    "CREATE TABLE pdx.section_taxonomy_labels (agreement_uuid, label_seq, model, fixed_by)",
                    "CREATE TABLE pdx.taxonomy_labeled_agreements (agreement_uuid, file_sha256)",
                    f"INSERT INTO pdx.taxonomy_labeled_agreements VALUES ('{A1}', '{loaded_sha}')",
                    # Row 1 has a model already, row 2 is not in the list, and A2 is another agreement.
                    f"""INSERT INTO pdx.section_taxonomy_labels VALUES
                        ('{A1}', 0, NULL, NULL), ('{A1}', 1, 'earlier', NULL),
                        ('{A1}', 2, NULL, NULL), ('{A2}', 0, NULL, NULL)""",
                ):
                    _ = conn.execute(text(sql))
                gaps = {("claude-sonnet-5-6", "claude-opus-5-6"): [0, 1]}
                self.assertEqual(_fill_models(conn, "pdx", file, {**gaps}), changed)
                rows = conn.execute(
                    text("SELECT model, fixed_by FROM pdx.section_taxonomy_labels ORDER BY agreement_uuid, label_seq")
                ).fetchall()
                first = ("claude-sonnet-5-6", "claude-opus-5-6") if changed else (None, None)
                self.assertEqual([tuple(r) for r in rows], [first, ("earlier", None), (None, None), (None, None)])

    def test_a_changed_file_is_loaded_again_and_not_filled(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1)]))
        db = _Db(
            loaded={A1: ("0" * 64, sections_sha256([S1, S2]))},
            without_model=[{"agreement_uuid": A1, "label_seq": 0, "fixed_by": None}],
        )
        result, _, conn, _ = self._run(db, dry_run=False)
        self.assertEqual((result["loaded"], result["filled_models"]["agreements"]), ([A1], 0))
        self.assertFalse(any(sql.lstrip().startswith("UPDATE") for sql in conn.executed_sql))

    def test_the_load_needs_the_model_columns(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1)]))
        result, _, _, _ = self._run(_Db(columns=("model",)), dry_run=True)
        self.assertEqual(result["missing_columns"], ["fixed_by"])
        self.assertIn(MODEL_MIGRATION, result["message"])
        # Not 0, which means that the fill is finished.
        self.assertIsNone(result["would_fill_models"])
        conn = RecordingConnection(_Db(columns=()))
        with self.assertRaisesRegex(RuntimeError, re.escape(MODEL_MIGRATION)):
            _ = run_load(fake_runtime(conn), self.dir, dry_run=False, emit=lambda _s: None)
        self.assertFalse(any(sql.lstrip().startswith(("INSERT", "DELETE", "UPDATE")) for sql in conn.executed_sql))

    def test_two_files_for_one_agreement_are_both_rejected(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1)]), "S001")
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1)]), "S002")
        result, ok, _, _ = self._run(_Db(), dry_run=True)
        self.assertFalse(ok)
        self.assertEqual(len(result["rejected"]), 2)
        self.assertEqual(result["would_load"], [])


class CommandTests(_Folder):
    def test_the_command_is_a_dry_run_by_default(self) -> None:
        _ = self.write(A1, _file(A1, [S1, S2], [_label(S1)]))
        conn = RecordingConnection(_Db())
        out = io.StringIO()
        with patch.object(cli, "build_runtime", return_value=fake_runtime(conn)), redirect_stdout(out):
            code = cli.main(["taxonomy", "load", "--dir", str(self.dir)])
        self.assertEqual(code, cli.EXIT_OK)
        result = json.loads(out.getvalue().split("RESULT ", 1)[1])
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["counts"]["would_load"], 1)

    def test_a_missing_folder_is_a_usage_error(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            code = cli.main(["taxonomy", "load", "--dir", str(self.dir / "nope")])
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("is not a folder", err.getvalue())


class MigrationTests(unittest.TestCase):
    sql = (_ETL_ROOT / "sql" / "migrations" / "20261216_taxonomy_labels.sql").read_text()

    def test_it_creates_the_three_tables_idempotently_and_drops_nothing(self) -> None:
        for table in TABLES:
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table} (", self.sql)
        code = "\n".join(line for line in self.sql.splitlines() if not line.lstrip().startswith("--"))
        self.assertNotRegex(code.upper(), r"\b(DROP|TRUNCATE|DELETE|UPDATE|ALTER)\b")
        self.assertEqual(code.count("COLLATE=utf8mb4_unicode_ci"), 3)

    def test_uuid_columns_match_sections_and_a_concept_can_repeat_in_a_section(self) -> None:
        self.assertIn("section_uuid CHAR(36) NOT NULL", self.sql)
        self.assertIn("agreement_uuid CHAR(36) NOT NULL", self.sql)
        self.assertIn("label_id BIGINT NOT NULL AUTO_INCREMENT", self.sql)
        self.assertIn("UNIQUE KEY uq_section_taxonomy_labels_seq (agreement_uuid, label_seq)", self.sql)
        self.assertNotRegex(self.sql, r"UNIQUE KEY \w+ \([^)]*concept_id")
        self.assertIn("idx_section_taxonomy_labels_concept (concept_id", self.sql)
        for column in ("sections_sha256", "file_sha256", "xml_version", "run_set", "taxonomy_sha"):
            self.assertIn(column, self.sql)

    def test_the_model_migration_only_adds_the_two_nullable_columns(self) -> None:
        sql = (_ETL_ROOT.parent / MODEL_MIGRATION).read_text()
        code = " ".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
        self.assertEqual(
            re.sub(r"\s+", " ", code).strip(),
            "ALTER TABLE section_taxonomy_labels "
            + "ADD COLUMN IF NOT EXISTS model VARCHAR(64) NULL AFTER superseded_by, "
            + "ADD COLUMN IF NOT EXISTS fixed_by VARCHAR(64) NULL AFTER model;",
        )

    def test_the_loader_writes_only_columns_the_migration_creates(self) -> None:
        from etl.agent.taxonomy import NODE_COLUMNS

        nodes = self.sql.split("CREATE TABLE IF NOT EXISTS taxonomy_nodes (", 1)[1].split(") ENGINE", 1)[0]
        for column in NODE_COLUMNS:
            self.assertRegex(nodes, rf"\n\s+`?{column}`? ", column)


if __name__ == "__main__":
    _ = unittest.main()
