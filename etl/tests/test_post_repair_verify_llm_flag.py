"""Post-repair XML verification honors xml_enable_llm_verification, as the fresh path does."""
# pyright: reportAny=false, reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import sqlite3
import unittest
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from types import SimpleNamespace
from typing import cast
from unittest.mock import ANY, MagicMock, patch

from dagster import AssetExecutionContext
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from etl.defs.f_xml_repair_cycle_asset import (
    ingestion_cleanup_a_post_repair_verify_xml_asset,
    post_repair_build_xml_asset,
    ingestion_cleanup_b_post_repair_verify_xml_asset,
    post_repair_verify_xml_asset,
    regular_ingest_post_repair_verify_xml_asset,
)
from etl.defs.resources import DBResource, PipelineConfig

PASSES = "agr-passes"  # rebuilt XML that passes the hard rules
FAILS = "agr-fails"  # rebuilt XML that fails one hard rule
FRESH = "agr-fresh"  # status NULL but never repaired: not this stage's row
SCOPE = [FAILS, FRESH, PASSES]

_HARD_RULE = "hard_rule_test"

# (asset, job name or None for the unmanaged xml_repair_cycle_pipeline asset)
_ASSETS: tuple[tuple[object, str | None], ...] = (
    (post_repair_verify_xml_asset, None),
    (regular_ingest_post_repair_verify_xml_asset, "regular_ingest"),
    (ingestion_cleanup_a_post_repair_verify_xml_asset, "ingestion_cleanup_a"),
    (ingestion_cleanup_b_post_repair_verify_xml_asset, "ingestion_cleanup_b"),
)


class _FakeLog:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, msg: str, *args: object) -> None:
        self.messages.append(msg % args if args else msg)

    def warning(self, msg: str, *args: object) -> None:
        self.messages.append(msg % args if args else msg)


class _BatchSent(Exception):
    pass


def _year(value: object) -> int | None:
    return None if value is None else int(str(value)[:4])


def _mariadb_to_sqlite(
    _conn: object,
    _cursor: object,
    statement: str,
    parameters: object,
    _context: object,
    _executemany: bool,
) -> tuple[str, object]:
    return statement.replace("<=>", " IS "), parameters


def _engine() -> Engine:
    engine = create_engine("sqlite://", poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn: sqlite3.Connection, _record: object) -> None:
        dbapi_conn.create_function("YEAR", 1, _year)
        dbapi_conn.create_function("UTC_TIMESTAMP", 0, lambda: "2026-12-14 00:00:00")
        _ = dbapi_conn.execute("ATTACH DATABASE ':memory:' AS pdx")

    event.listen(engine, "before_cursor_execute", _mariadb_to_sqlite, retval=True)
    with engine.begin() as conn:
        for statement in (
            """CREATE TABLE pdx.agreements (
                agreement_uuid TEXT PRIMARY KEY, filing_date TEXT, source TEXT, status TEXT, paginated INTEGER)""",
            """CREATE TABLE pdx.pages (
                page_uuid TEXT PRIMARY KEY, agreement_uuid TEXT, gold_label TEXT, source_page_type TEXT,
                review_flag INTEGER)""",
            "CREATE TABLE pdx.tagged_outputs (page_uuid TEXT PRIMARY KEY, updated_date TEXT)",
            """CREATE TABLE pdx.xml (
                agreement_uuid TEXT, version INTEGER, created_date TEXT, status TEXT, status_source TEXT,
                status_reason_code TEXT, status_reason_detail TEXT, ai_repair_attempted INTEGER,
                latest INTEGER, xml TEXT, PRIMARY KEY (agreement_uuid, version))""",
            "CREATE TABLE pdx.sections (section_uuid TEXT PRIMARY KEY, agreement_uuid TEXT, xml_version INTEGER)",
            """CREATE TABLE pdx.xml_status_reasons (
                id INTEGER PRIMARY KEY, agreement_uuid TEXT, xml_version INTEGER, reason_code TEXT,
                reason_detail TEXT, page_uuid TEXT, created_at TEXT)""",
            """CREATE TABLE pdx.xml_verify_batches (
                batch_id TEXT PRIMARY KEY, status TEXT, input_file_id TEXT, output_file_id TEXT,
                error_file_id TEXT, completion_window TEXT, request_total INTEGER, batch_scope TEXT,
                batch_key TEXT, pulled INTEGER, pulled_at TEXT, created_at TEXT)""",
        ):
            _ = conn.execute(text(statement))
        for uuid, attempted in ((PASSES, 1), (FAILS, 1), (FRESH, 0)):
            _ = conn.execute(
                text("INSERT INTO pdx.agreements VALUES (:u, '2026-01-01', 'edgar', 'verified', 1)"),
                {"u": uuid},
            )
            _ = conn.execute(
                text(
                    "INSERT INTO pdx.xml (agreement_uuid, version, created_date, status, ai_repair_attempted, latest, xml) "
                    + "VALUES (:u, 2, '2026-12-01 00:00:00', NULL, :a, 1, :x)"
                ),
                {"u": uuid, "a": attempted, "x": f'<document id="{uuid}"/>'},
            )
    return engine


def _hard_rule_violations(root: ET.Element) -> list[SimpleNamespace]:
    if root.get("id") == FAILS:
        return [SimpleNamespace(reason_code=_HARD_RULE, reason_detail="test rule", page_uuids=["page-1"])]
    return []


def _xml_rows(engine: Engine) -> dict[str, tuple[object, ...]]:
    with engine.begin() as conn:
        rows = conn.execute(
            text("SELECT agreement_uuid, status, status_source, status_reason_code, ai_repair_attempted FROM pdx.xml")
        ).fetchall()
    return {str(row[0]): tuple(row[1:]) for row in rows}


def _reason_codes(engine: Engine, uuid: str) -> list[str]:
    with engine.begin() as conn:
        return [
            str(code)
            for code in conn.execute(
                text("SELECT reason_code FROM pdx.xml_status_reasons WHERE agreement_uuid = :u"), {"u": uuid}
            ).scalars()
        ]


def _run(asset: object, *, llm_on: bool, client: object) -> dict[str, object]:
    engine = _engine()
    db = SimpleNamespace(database="pdx", get_engine=lambda: engine)
    log = _FakeLog()
    config = PipelineConfig(xml_enable_llm_verification=llm_on, resume_openai_batches=True)
    module = "etl.defs.f_xml_repair_cycle_asset"
    # The unmanaged asset and the shared verify steps live in f_xml_asset.
    oai_client = MagicMock(return_value=client)
    stranded = MagicMock(return_value=None)
    with ExitStack() as stack:
        for shared_module in (module, "etl.defs.f_xml_asset"):
            _ = stack.enter_context(patch(f"{shared_module}._oai_client", new=oai_client))
            _ = stack.enter_context(patch(f"{shared_module}.assert_tables_exist", return_value=None))
            _ = stack.enter_context(patch(f"{shared_module}._fetch_unpulled_xml_verify_batch", new=stranded))
        _ = stack.enter_context(patch("etl.defs.xml_verify_flow.find_hard_rule_violations", side_effect=_hard_rule_violations))
        bypasses = stack.enter_context(
            patch(f"{module}.apply_source_text_bypasses_for_agreements", return_value=0)
        )
        _ = stack.enter_context(patch(f"{module}.should_skip_managed_stage", return_value=(False, None)))
        _ = stack.enter_context(patch(f"{module}.load_active_scope_for_job", return_value=SCOPE))
        _ = stack.enter_context(patch(f"{module}.load_active_logical_run", return_value=None))
        mark = stack.enter_context(patch(f"{module}.mark_logical_run_stage_completed"))
        decorated_fn = getattr(getattr(asset, "op").compute_fn, "decorated_fn")
        try:
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=log))),
                cast(DBResource, cast(object, db)),
                config,
                SCOPE,
            )
            batch_sent = False
        except _BatchSent:
            result = None
            batch_sent = True
    return {
        "result": result,
        "batch_sent": batch_sent,
        "xml": _xml_rows(engine),
        "fails_reasons": _reason_codes(engine, FAILS),
        "oai_client_calls": oai_client.call_count,
        "stranded_checks": stranded.call_count,
        "bypass_calls": bypasses.call_count,
        "mark_calls": [call.kwargs for call in mark.call_args_list],
        "log": log.messages,
    }


def _client_that_must_not_be_called() -> MagicMock:
    client = MagicMock()
    client.files.create.side_effect = AssertionError("flag off must not upload a batch file")
    client.batches.create.side_effect = AssertionError("flag off must not create a batch")
    return client


def _client_that_records_the_upload() -> MagicMock:
    client = MagicMock()
    client.files.create.side_effect = _BatchSent
    return client


class PostRepairVerifyLlmFlagTests(unittest.TestCase):
    def test_flag_off_hard_rules_decide_and_no_client_is_made(self) -> None:
        for asset, job_name in _ASSETS:
            with self.subTest(job=job_name or "xml_repair_cycle_pipeline"):
                client = _client_that_must_not_be_called()
                out = _run(asset, llm_on=False, client=client)

                self.assertFalse(out["batch_sent"])
                self.assertEqual(out["oai_client_calls"], 0)
                self.assertEqual(client.mock_calls, [])
                self.assertEqual(out["stranded_checks"], 0)
                xml = cast(dict[str, tuple[object, ...]], out["xml"])
                self.assertEqual(xml[PASSES], ("verified", "asset", None, 1))
                self.assertEqual(xml[FAILS][:3], ("invalid", "asset", _HARD_RULE))
                self.assertEqual(out["fails_reasons"], [_HARD_RULE])
                self.assertEqual(xml[FRESH], (None, None, None, 0))
                self.assertEqual(out["bypass_calls"], 1)
                if job_name is None:
                    self.assertEqual(out["result"], [FAILS, PASSES])
                    self.assertEqual(out["mark_calls"], [])
                else:
                    self.assertEqual(out["result"], [PASSES])
                    self.assertEqual(
                        out["mark_calls"],
                        [
                            {
                                "context": ANY,
                                "db": ANY,
                                "job_name": job_name,
                                "stage_name": f"{job_name}_post_repair_verify_xml",
                            }
                        ],
                    )
                self.assertTrue(
                    any("bypassed LLM verification by config; directly verified=1" in m for m in cast(list[str], out["log"]))
                )

    def test_flag_on_still_sends_the_batch_for_rows_that_pass_the_hard_rules(self) -> None:
        for asset, job_name in _ASSETS:
            with self.subTest(job=job_name or "xml_repair_cycle_pipeline"):
                client = _client_that_records_the_upload()
                out = _run(asset, llm_on=True, client=client)

                self.assertTrue(out["batch_sent"])
                self.assertEqual(out["oai_client_calls"], 1)
                xml = cast(dict[str, tuple[object, ...]], out["xml"])
                self.assertEqual(xml[PASSES], (None, None, None, 1))
                self.assertEqual(xml[FAILS][:3], ("invalid", "asset", _HARD_RULE))
                self.assertEqual(out["mark_calls"], [])
                expected_stranded_checks = 2 if job_name is None else 1
                self.assertEqual(out["stranded_checks"], expected_stranded_checks)

    def test_flag_off_leaves_a_stranded_batch_alone_in_the_unmanaged_asset(self) -> None:
        client = _client_that_must_not_be_called()
        out = _run(post_repair_verify_xml_asset, llm_on=False, client=client)

        self.assertEqual(out["stranded_checks"], 0)
        self.assertEqual(out["oai_client_calls"], 0)


_RUN_ID = "run-1"
_STAGE = "ingestion_cleanup_b_post_repair_verify_xml"


def _add_batch(engine: Engine, batch_id: str, *, scope: str, key: str) -> None:
    with engine.begin() as conn:
        _ = conn.execute(
            text(
                "INSERT INTO pdx.xml_verify_batches (batch_id, status, completion_window, request_total, "
                + "batch_scope, batch_key, pulled, created_at) "
                + "VALUES (:b, 'in_progress', '24h', 1, :s, :k, 0, '2026-12-13 00:00:00')"
            ),
            {"b": batch_id, "s": scope, "k": key},
        )


def _pulled(engine: Engine) -> dict[str, int]:
    with engine.begin() as conn:
        rows = conn.execute(text("SELECT batch_id, pulled FROM pdx.xml_verify_batches")).fetchall()
    return {str(row[0]): int(row[1]) for row in rows}


class LeftoverVerifyBatchTests(unittest.TestCase):
    def test_resumed_managed_run_with_setting_off_closes_its_own_unpulled_batch(self) -> None:
        engine = _engine()
        _add_batch(engine, "batch-own", scope="repair", key=f"{_RUN_ID}:{_STAGE}:abc123")
        _add_batch(engine, "batch-other-run", scope="repair", key=f"run-2:{_STAGE}:abc123")
        _add_batch(engine, "batch-other-stage", scope="repair", key=f"{_RUN_ID}:ingestion_cleanup_b_verify_xml:abc")
        _add_batch(engine, "batch-default", scope="default", key=f"{_RUN_ID}:{_STAGE}:abc123")
        db = SimpleNamespace(database="pdx", get_engine=lambda: engine)
        log = _FakeLog()
        module = "etl.defs.f_xml_repair_cycle_asset"
        with ExitStack() as stack:
            oai_client = stack.enter_context(
                patch(f"{module}._oai_client", side_effect=AssertionError("setting off must not make a client"))
            )
            _ = stack.enter_context(patch(f"{module}.assert_tables_exist", return_value=None))
            _ = stack.enter_context(patch("etl.defs.xml_verify_flow.find_hard_rule_violations", side_effect=_hard_rule_violations))
            _ = stack.enter_context(patch(f"{module}.apply_source_text_bypasses_for_agreements", return_value=0))
            _ = stack.enter_context(patch(f"{module}.should_skip_managed_stage", return_value=(False, None)))
            _ = stack.enter_context(patch(f"{module}.load_active_scope_for_job", return_value=SCOPE))
            _ = stack.enter_context(
                patch(f"{module}.load_active_logical_run", return_value={"logical_run_id": _RUN_ID})
            )
            mark = stack.enter_context(patch(f"{module}.mark_logical_run_stage_completed"))
            decorated_fn = getattr(ingestion_cleanup_b_post_repair_verify_xml_asset.op.compute_fn, "decorated_fn")
            result = decorated_fn(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=log))),
                cast(DBResource, cast(object, db)),
                PipelineConfig(xml_enable_llm_verification=False),
                SCOPE,
            )

        self.assertEqual(result, [PASSES])
        self.assertEqual(oai_client.call_count, 0)
        self.assertEqual(
            _pulled(engine),
            {"batch-own": 1, "batch-other-run": 0, "batch-other-stage": 0, "batch-default": 0},
        )
        xml = _xml_rows(engine)
        self.assertEqual(xml[PASSES][0], "verified")
        self.assertEqual(xml[FAILS][0], "invalid")
        self.assertEqual(mark.call_count, 1)
        self.assertTrue(
            any("batch-own pulled without applying its result, because LLM verification is off" in m for m in log.messages)
        )

    def _build(self, *, llm_on: bool) -> tuple[object, int]:
        engine = _engine()
        _add_batch(engine, "batch-leftover", scope="repair", key="abc123")
        db = SimpleNamespace(database="pdx", get_engine=lambda: engine)
        module = "etl.defs.f_xml_repair_cycle_asset"

        class _BuildQueueReached(Exception):
            pass

        with patch(f"{module}.canonical_post_repair_build_queue_sql", side_effect=_BuildQueueReached):
            decorated_fn = getattr(post_repair_build_xml_asset.op.compute_fn, "decorated_fn")
            try:
                result = decorated_fn(
                    cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_FakeLog()))),
                    cast(DBResource, cast(object, db)),
                    PipelineConfig(xml_enable_llm_verification=llm_on, resume_openai_batches=True),
                    [PASSES],
                )
            except _BuildQueueReached:
                result = "build queue reached"
        return result, _pulled(engine)["batch-leftover"]

    def test_unmanaged_build_ignores_a_leftover_repair_batch_with_the_setting_off(self) -> None:
        self.assertEqual(self._build(llm_on=False), ("build queue reached", 0))

    def test_unmanaged_build_still_defers_on_a_leftover_repair_batch_with_the_setting_on(self) -> None:
        self.assertEqual(self._build(llm_on=True), ([], 0))


if __name__ == "__main__":
    _ = unittest.main()
