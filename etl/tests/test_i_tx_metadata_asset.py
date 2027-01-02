# pyright: reportAny=false, reportPrivateUsage=false, reportAttributeAccessIssue=false, reportUnknownMemberType=false, reportUnknownVariableType=false
import importlib
import io
import json
import re
import threading
import unittest
from datetime import date
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from dagster import AssetExecutionContext, build_op_context
import openai
from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI
from sqlalchemy.engine import Connection

from etl.defs.resources import PipelineConfig, QueueRunMode
from etl.defs.i_tx_metadata_asset import (
    _apply_offline_batch_output,
    _build_offline_counsel_lines,
    _build_offline_metadata_lines,
    _create_offline_batch,
    _resume_and_apply_offline_batch,
    _run_offline_mode,
    _run_web_search_mode,
    _select_recent_pending_agreement_uuids_for_web_search,
    ingestion_cleanup_a_tx_metadata_offline_asset,
    ingestion_cleanup_a_tx_metadata_web_search_asset,
    regular_ingest_tx_metadata_web_search_asset,
    tx_metadata_asset,
)
from etl.utils.tx_metadata_sql import counsel_offline_update_sql, web_search_missing_core_metadata_sql
from etl.domain.i_tx_metadata_offline import (
    build_offline_counsel_update_params,
    parse_offline_counsel_response_text,
)
from fakes import FakeDB, FakeEngine, FakeLog, FakeOpenAIClient, FakeResult, RecordingConnection, result_spec


# The old hand-written result offered these methods. A result built from
# scalar values offers only the scalar methods, and one built from rows only
# the mapping methods, so neither returns the other's rows.
_OLD_RESULT_METHODS = ("mappings", "fetchall", "scalars", "all", "rowcount")


def _result(
    *,
    rowcount: int = 0,
    rows: list[dict[str, object]] | None = None,
    scalar_rows: list[object] | None = None,
) -> FakeResult:
    if scalar_rows:
        return FakeResult([(value,) for value in scalar_rows], rowcount=rowcount, spec=result_spec("scalars", "all", "rowcount"))
    if rows:
        return FakeResult(rows, rowcount=rowcount, spec=result_spec("mappings", "fetchall", "rowcount"))
    return FakeResult(rowcount=rowcount, spec=result_spec(*_OLD_RESULT_METHODS))


class _FakeOfflineConn(RecordingConnection):
    def __init__(self, rowcount: int, *, fail_on_execute: bool = False) -> None:
        super().__init__(require_params=True)
        self.rowcount = rowcount
        self.fail_on_execute = fail_on_execute

    def execute(self, statement: object, params: object = None) -> FakeResult:
        if self.fail_on_execute:
            raise RuntimeError("database write failed")
        return super().execute(statement, params)

    def respond(self, sql: str, params: object) -> FakeResult | None:
        return _result(rowcount=self.rowcount)


class _FakeWebConn(RecordingConnection):
    def __init__(
        self,
        *,
        fail_on_update: bool = False,
        select_rows: list[dict[str, object]] | None = None,
    ) -> None:
        super().__init__(require_params=True)
        self.last_update_params: dict[str, object] | None = None
        self.update_params_history: list[dict[str, object]] = []
        self.last_select_params: dict[str, object] | None = None
        self.last_select_rows: list[dict[str, object]] | None = None
        self.fail_on_update = fail_on_update
        self.failure_upserts = 0
        self.failure_clears = 0
        self.update_calls = 0
        today_iso = date.today().isoformat()
        self.select_rows = select_rows or [
            {
                "agreement_uuid": "agreement-1",
                "target": "Target A",
                "acquirer": "Acquirer A",
                "filing_date": today_iso,
                "url": "https://www.sec.gov/Archives/edgar/data/123/abc.htm",
                "failure_count": 0,
                "initial_metadata_pass": 1,
            }
        ]

    def respond(self, sql: str, params: object) -> FakeResult | None:
        values = cast(dict[str, object], params)
        if "FROM information_schema.tables" in sql:
            return _result(scalar_rows=["tx_metadata_web_failures"])
        if "SELECT" in sql and "FROM pdx.agreements a" in sql:
            self.last_select_params = dict(values)
            self.last_select_rows = self.select_rows
            return _result(rows=self.select_rows)
        if "INSERT INTO pdx.tx_metadata_web_failures" in sql:
            self.failure_upserts += 1
            return _result(rowcount=1)
        if "DELETE FROM pdx.tx_metadata_web_failures" in sql:
            self.failure_clears += 1
            return _result(rowcount=1)
        if "UPDATE pdx.agreements" in sql:
            if self.fail_on_update:
                raise RuntimeError("database update failed")
            self.last_update_params = dict(values)
            self.update_params_history.append(dict(values))
            self.update_calls += 1
            return _result(rowcount=1)
        return None


class _FakeCounselSelectionConn(RecordingConnection):
    """`selection_sql` and `params_history` leave out the taxonomy table check.

    Section rows come back as notices sections found by the frozen legacy label,
    unless a row sets its own source flags.
    """

    def __init__(
        self,
        *,
        candidate_rows: list[dict[str, object]],
        section_rows: list[dict[str, object]],
        taxonomy_tables: bool = False,
    ) -> None:
        super().__init__(require_params=True)
        self.candidate_rows = candidate_rows
        self.section_rows = section_rows
        self.taxonomy_tables = taxonomy_tables
        self.table_checks = 0
        self.selection_sql: list[str] = []
        self.last_params: dict[str, object] | None = None
        self.params_history: list[dict[str, object]] = []

    def respond(self, sql: str, params: object) -> FakeResult | None:
        values = cast(dict[str, object], params)
        if "information_schema.TABLES" in sql:
            self.table_checks += 1
            return FakeResult([(2 if self.taxonomy_tables else 0,)], spec=result_spec("scalar"))
        self.selection_sql.append(sql)
        self.last_params = dict(values)
        self.params_history.append(dict(values))
        if "AS is_title" in sql:
            return _result(
                rows=[
                    {
                        "section_title": "Notices",
                        "article_order": 1,
                        "section_order": index,
                        "is_taxonomy": 0,
                        "is_title": 1,
                        **row,
                    }
                    for index, row in enumerate(self.section_rows)
                ]
            )
        return _result(rows=self.candidate_rows)


class _FakeMetadataSelectionConn(RecordingConnection):
    def __init__(self, rows: list[dict[str, object]]) -> None:
        super().__init__(require_params=True)
        self.rows = rows
        self.last_params: dict[str, object] | None = None

    def respond(self, sql: str, params: object) -> FakeResult | None:
        self.last_params = dict(cast(dict[str, object], params))
        return _result(rows=self.rows)


class _NoopConn(RecordingConnection):
    def __init__(self, *, scalar_rows: list[object] | None = None) -> None:
        super().__init__()
        self.scalar_rows = scalar_rows or []
        self.params_history: list[dict[str, object]] = []

    def respond(self, sql: str, params: object) -> FakeResult | None:
        self.params_history.append(dict(cast(dict[str, object] | None, params) or {}))
        return _result(scalar_rows=self.scalar_rows)


def _noop_db() -> FakeDB[_NoopConn]:
    return FakeDB(_NoopConn())


def _offline_client(output_text: str) -> FakeOpenAIClient:
    return FakeOpenAIClient(output_text=output_text, text_as_method=True, offer=("files.content",))


def _fake_web_search_output(search_count: int) -> list[object]:
    return [
        SimpleNamespace(
            type="web_search_call",
            action=SimpleNamespace(type="search"),
        )
        for _ in range(search_count)
    ]


class _FakeResponsesClient:
    def __init__(
        self,
        *,
        response_text: str,
        usage: dict[str, int] | None = None,
        search_count: int = 1,
        answered_by: str | None = None,
    ) -> None:
        self._answered_by = answered_by
        self._response_text = response_text
        self._usage = usage or {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        self._search_count = search_count
        self.models: list[object] = []
        self.inputs: list[object] = []

    def create(self, **_kwargs: object) -> object:
        self.models.append(_kwargs.get("model"))
        self.inputs.append(_kwargs.get("input"))
        return SimpleNamespace(
            output_text=self._response_text,
            model=self._answered_by,
            usage=self._usage,
            output=_fake_web_search_output(self._search_count),
        )


class _RoutingResponsesClient:
    def __init__(
        self,
        responses_by_input_fragment: dict[str, object],
        *,
        usage: dict[str, int] | None = None,
        search_count: int = 1,
    ) -> None:
        self._responses_by_input_fragment = responses_by_input_fragment
        self._usage = usage or {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        self._search_count = search_count
        self.models: list[object] = []
        self.inputs: list[object] = []

    def create(self, **kwargs: object) -> object:
        self.models.append(kwargs.get("model"))
        input_text = kwargs.get("input")
        self.inputs.append(input_text)
        if not isinstance(input_text, str):
            raise TypeError("input must be a string in fake client.")
        for fragment, response in self._responses_by_input_fragment.items():
            if fragment not in input_text:
                continue
            if isinstance(response, Exception):
                raise response
            return SimpleNamespace(
                output_text=response,
                usage=self._usage,
                output=_fake_web_search_output(self._search_count),
            )
        raise RuntimeError(f"no fake response configured for input: {input_text}")


class _FlakyResponsesClient:
    def __init__(self, responses: list[object], *, search_count: int = 1) -> None:
        self._responses = responses
        self.calls = 0
        self._search_count = search_count
        self._lock = threading.Lock()

    def create(self, **_kwargs: object) -> object:
        with self._lock:
            if self.calls >= len(self._responses):
                raise RuntimeError("no more fake responses configured")
            value = self._responses[self.calls]
            self.calls += 1
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(
            output_text=value,
            usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            output=_fake_web_search_output(self._search_count),
        )


class _FakeWebClient:
    def __init__(
        self,
        *,
        response_text: str,
        usage: dict[str, int] | None = None,
        search_count: int = 1,
    ) -> None:
        self.responses = _FakeResponsesClient(
            response_text=response_text,
            usage=usage,
            search_count=search_count,
        )
        self.with_options_calls: list[dict[str, object]] = []

    def with_options(self, **options: object) -> "_FakeWebClient":
        self.with_options_calls.append(options)
        return self


class _RoutingWebClient:
    def __init__(
        self,
        responses_by_input_fragment: dict[str, object],
        *,
        usage: dict[str, int] | None = None,
        search_count: int = 1,
    ) -> None:
        self.responses = _RoutingResponsesClient(
            responses_by_input_fragment=responses_by_input_fragment,
            usage=usage,
            search_count=search_count,
        )
        self.with_options_calls: list[dict[str, object]] = []

    def with_options(self, **options: object) -> "_RoutingWebClient":
        self.with_options_calls.append(options)
        return self


class _FlakyWebClient:
    def __init__(self, responses: _FlakyResponsesClient) -> None:
        self.responses = responses
        self.with_options_calls: list[dict[str, object]] = []

    def with_options(self, **options: object) -> "_FlakyWebClient":
        self.with_options_calls.append(options)
        return self


def _fake_log() -> FakeLog:
    return FakeLog(allow=("info", "warning"))


# The SDK's own HTTP package: openai 3 sends requests through httpx2, openai 2 through
# httpx. The error's request and response must come from that package.
_http: Any = importlib.import_module("httpx2" if int(openai.__version__.split(".")[0]) >= 3 else "httpx")


def _responses_request() -> Any:
    return _http.Request("POST", "https://api.openai.test/v1/responses")


def _transient_api_error() -> APIConnectionError:
    return APIConnectionError(request=_responses_request())


class _FailureRecordingWebConn(_FakeWebConn):
    """Keeps the parameters of each failure-record insert."""

    def __init__(self) -> None:
        super().__init__()
        self.failure_params: list[dict[str, object]] = []

    def respond(self, sql: str, params: object) -> FakeResult | None:
        if "INSERT INTO pdx.tx_metadata_web_failures" in sql:
            self.failure_params.append(dict(cast(dict[str, object], params)))
        return super().respond(sql, params)


class TxMetadataProjectionRefreshTests(unittest.TestCase):
    def _agreement_row(
        self,
        agreement_uuid: str,
        *,
        failure_count: int = 0,
        initial_metadata_pass: int = 1,
        url: str | None = None,
        **overrides: object,
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "agreement_uuid": agreement_uuid,
            "target": f"Target {agreement_uuid}",
            "acquirer": f"Acquirer {agreement_uuid}",
            "filing_date": date.today().isoformat(),
            "url": url or f"https://www.sec.gov/Archives/edgar/data/{agreement_uuid}.htm",
            "transaction_consideration": "cash" if initial_metadata_pass == 0 else None,
            "transaction_price_cash": 100.0 if initial_metadata_pass == 0 else None,
            "transaction_price_stock": None,
            "transaction_price_assets": None,
            "transaction_price_rollover": None,
            "transaction_price_buyer_owned": None,
            "transaction_price_total": 100.0 if initial_metadata_pass == 0 else None,
            "target_type": "public" if initial_metadata_pass == 0 else None,
            "acquirer_type": "private" if initial_metadata_pass == 0 else None,
            "target_pe": None,
            "acquirer_pe": None,
            "target_industry": "311" if initial_metadata_pass == 0 else None,
            "acquirer_industry": "52" if initial_metadata_pass == 0 else None,
            "announce_date": "2024-01-01" if initial_metadata_pass == 0 else None,
            "close_date": None,
            "deal_status": "complete" if initial_metadata_pass == 0 else None,
            "attitude": "friendly" if initial_metadata_pass == 0 else None,
            "purpose": "strategic" if initial_metadata_pass == 0 else None,
            "metadata_sources": json.dumps(
                {
                    "metadata_sources": {
                        "citations": [
                            self._citation("consideration_type"),
                            self._citation("purchase_price.cash"),
                            self._citation("target_public"),
                            self._citation("acquirer_public"),
                            self._citation("target_industry"),
                            self._citation("acquirer_industry"),
                            self._citation("announce_date"),
                            self._citation("deal_status"),
                            self._citation("attitude"),
                            self._citation("purpose"),
                        ] if initial_metadata_pass == 0 else [],
                        "notes": None,
                    },
                    "metadata_run_stats": {"token_usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}, "search_count": 1},
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ) if initial_metadata_pass == 0 else None,
            "metadata_uncited_fields": json.dumps(["close_date"], ensure_ascii=False, separators=(",", ":")) if initial_metadata_pass == 0 else None,
            "failure_count": failure_count,
            "initial_metadata_pass": initial_metadata_pass,
        }
        row.update(overrides)
        return row

    def _valid_web_search_payload(self) -> str:
        return json.dumps(
            {
                "consideration_type": "all_cash",
                "purchase_price": {"cash": 100.0, "stock": 0.0, "assets": 0.0},
                "target_public": True,
                "acquirer_public": False,
                "target_pe": None,
                "acquirer_pe": None,
                "target_industry": "311",
                "acquirer_industry": "52",
                "announce_date": "2024-01-01",
                "close_date": None,
                "deal_status": "pending",
                "attitude": "friendly",
                "purpose": "strategic",
                "metadata_sources": {
                    "citations": [
                        self._citation("consideration_type"),
                        self._citation("purchase_price.cash"),
                        self._citation("purchase_price.stock"),
                        self._citation("purchase_price.assets"),
                        self._citation("target_public"),
                        self._citation("acquirer_public"),
                        self._citation("target_industry"),
                        self._citation("acquirer_industry"),
                        self._citation("announce_date"),
                        self._citation("deal_status"),
                        self._citation("attitude"),
                        self._citation("purpose"),
                    ],
                    "notes": None,
                },
            }
        )

    def _citation(self, field: str) -> dict[str, object]:
        return {
            "field": field,
            "url": "https://example.com/deal",
            "source_type": "company_press_release",
            "published_at": "2024-01-01",
            "locator": "press release",
            "excerpt": f"Support for {field}.",
        }

    def test_web_search_missing_core_metadata_sql_is_consideration_aware(self) -> None:
        sql = web_search_missing_core_metadata_sql(alias="a")

        self.assertIn("COALESCE(a.transaction_consideration, '') = 'cash'", sql)
        self.assertIn("NOT (a.transaction_price_cash IS NOT NULL AND TRIM(a.transaction_price_cash) <> '')", sql)
        self.assertIn("COALESCE(a.transaction_consideration, '') = 'stock'", sql)
        self.assertIn("NOT (a.transaction_price_stock IS NOT NULL AND TRIM(a.transaction_price_stock) <> '')", sql)
        self.assertIn("COALESCE(a.transaction_consideration, '') = 'mixed'", sql)
        self.assertIn("CASE WHEN a.transaction_price_cash IS NOT NULL AND TRIM(a.transaction_price_cash) <> '' THEN 1 ELSE 0 END", sql)
        self.assertIn("NOT (a.target_type IS NOT NULL AND TRIM(a.target_type) <> '')", sql)
        self.assertIn("NOT (a.acquirer_type IS NOT NULL AND TRIM(a.acquirer_type) <> '')", sql)

    def test_apply_offline_batch_output_refreshes_projection_for_updated_agreement(self) -> None:
        response_payload = {
            "custom_id": "agreement-1",
            "response": {
                "status_code": 200,
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "content": [{"text": '{"target":"Target A","acquirer":"Acquirer A","deal_type":"merger"}'}],
                        }
                    ]
                },
            },
        }
        client = _offline_client(json.dumps(response_payload))
        conn = _FakeOfflineConn(rowcount=1)
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search") as refresh:
            updated, parse_errors, refreshed_uuids, processed_uuids = _apply_offline_batch_output(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                client=cast(OpenAI, cast(object, client)),
                schema="pdx",
                agreements_table="pdx.agreements",
                batch=SimpleNamespace(output_file_id="file-1"),
            )

        self.assertEqual(updated, 1)
        self.assertEqual(parse_errors, 0)
        self.assertEqual(refreshed_uuids, ["agreement-1"])
        self.assertEqual(processed_uuids, ["agreement-1"])
        refresh.assert_called_once_with(conn, "pdx", ["agreement-1"])

    def test_an_ended_offline_batch_applies_its_finished_answers_and_is_closed(self) -> None:
        answer = {
            "custom_id": "agreement-1",
            "response": {
                "status_code": 200,
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "content": [{"text": '{"target":"Target A","acquirer":"Acquirer A","deal_type":"merger"}'}],
                        }
                    ]
                },
            },
        }
        for status, output_file_id, processed in (
            ("expired", "file-1", ["agreement-1"]),
            ("cancelled", "file-1", ["agreement-1"]),
            ("failed", None, []),
        ):
            with self.subTest(status=status):
                conn = _FakeOfflineConn(rowcount=1)
                batch = SimpleNamespace(id="batch-1", status=status, output_file_id=output_file_id)
                with (
                    patch("etl.defs.i_tx_metadata_asset.poll_batch_until_terminal", return_value=batch),
                    patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
                ):
                    result = _resume_and_apply_offline_batch(
                        context=cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_fake_log()))),
                        engine=FakeEngine(conn),
                        client=cast(OpenAI, cast(object, _offline_client(json.dumps(answer)))),
                        schema="pdx",
                        agreements_table="pdx.agreements",
                        batch_kind="metadata",
                        batch_row={
                            "batch_id": "batch-1",
                            "completion_window": "24h",
                            "request_total": 2,
                            "batch_key": "key-1",
                        },
                        update_sql=None,
                        parse_response_text=None,
                        build_update_params=None,
                        log_prefix="test",
                    )

                self.assertEqual(result["status"], status)
                self.assertEqual(result["updated"], len(processed))
                self.assertEqual(result["processed_uuids"], processed)
                closes = [sql for sql in conn.executed_sql if "SET applied = 1" in sql]
                self.assertEqual(len(closes), 1)

    def test_tx_metadata_asset_fails_fast_when_queue_run_mode_is_not_single_batch(self) -> None:
        context = SimpleNamespace(log=_fake_log())
        db = SimpleNamespace()
        pipeline_config = PipelineConfig(queue_run_mode=QueueRunMode.DRAIN)

        with patch("etl.defs.i_tx_metadata_asset.run_pre_asset_gating", return_value=None):
            with self.assertRaisesRegex(
                ValueError,
                "tx_metadata_asset requires pipeline_config.queue_run_mode='single_batch'",
            ):
                _ = tx_metadata_asset.node_def.compute_fn.decorated_fn(
                    cast(AssetExecutionContext, cast(object, context)),
                    cast(object, db),
                    pipeline_config,
                )

    def test_apply_offline_batch_output_raises_on_database_error(self) -> None:
        response_payload = {
            "custom_id": "agreement-1",
            "response": {
                "status_code": 200,
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "content": [{"text": '{"target":"Target A","acquirer":"Acquirer A","deal_type":"merger"}'}],
                        }
                    ]
                },
            },
        }
        client = _offline_client(json.dumps(response_payload))
        conn = _FakeOfflineConn(rowcount=1, fail_on_execute=True)
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with self.assertRaisesRegex(RuntimeError, "database write failed"):
            _ = _apply_offline_batch_output(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                client=cast(OpenAI, cast(object, client)),
                schema="pdx",
                agreements_table="pdx.agreements",
                batch=SimpleNamespace(output_file_id="file-1"),
            )

    def test_apply_offline_batch_output_supports_counsel_updates(self) -> None:
        response_payload = {
            "custom_id": "agreement-1",
            "response": {
                "status_code": 200,
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "text": (
                                        '{"target_counsel":"Wachtell, Lipton, Rosen & Katz",'
                                        '"acquirer_counsel":"Kirkland & Ellis LLP"}'
                                    )
                                }
                            ],
                        }
                    ]
                },
            },
        }
        client = _offline_client(json.dumps(response_payload))
        conn = _FakeOfflineConn(rowcount=1)
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search") as refresh:
            updated, parse_errors, refreshed_uuids, processed_uuids = _apply_offline_batch_output(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                client=cast(OpenAI, cast(object, client)),
                schema="pdx",
                agreements_table="pdx.agreements",
                batch=SimpleNamespace(output_file_id="file-1"),
                update_sql=counsel_offline_update_sql("pdx.agreements"),
                parse_response_text=parse_offline_counsel_response_text,
                build_update_params=build_offline_counsel_update_params,
                log_prefix="tx_metadata_asset (offline counsel)",
            )

        self.assertEqual(updated, 1)
        self.assertEqual(parse_errors, 0)
        self.assertEqual(refreshed_uuids, ["agreement-1"])
        self.assertEqual(processed_uuids, ["agreement-1"])
        refresh.assert_called_once_with(conn, "pdx", ["agreement-1"])

    def test_apply_offline_batch_output_does_not_count_noop_update_as_updated(self) -> None:
        response_payload = {
            "custom_id": "agreement-1",
            "response": {
                "status_code": 200,
                "body": {
                    "output": [
                        {
                            "type": "message",
                            "content": [{"text": '{"target":"Target A","acquirer":"Acquirer A","deal_type":"merger"}'}],
                        }
                    ]
                },
            },
        }
        client = _offline_client(json.dumps(response_payload))
        conn = _FakeOfflineConn(rowcount=0)
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search") as refresh:
            updated, parse_errors, refreshed_uuids, processed_uuids = _apply_offline_batch_output(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                client=cast(OpenAI, cast(object, client)),
                schema="pdx",
                agreements_table="pdx.agreements",
                batch=SimpleNamespace(output_file_id="file-1"),
            )

        self.assertEqual(updated, 0)
        self.assertEqual(parse_errors, 0)
        self.assertEqual(refreshed_uuids, [])
        self.assertEqual(processed_uuids, ["agreement-1"])
        refresh.assert_not_called()

    def test_run_offline_mode_starts_metadata_processing_while_counsel_is_preparing(self) -> None:
        context = SimpleNamespace(log=_fake_log())
        engine = FakeEngine(_NoopConn())
        creation_order: list[str] = []
        metadata_started = threading.Event()

        def fake_create_offline_batch(*, batch_kind: str, **_kwargs: object) -> dict[str, object]:
            creation_order.append(batch_kind)
            return {
                "batch_id": f"batch-{batch_kind}",
                "completion_window": "24h",
                "request_total": 1,
            }

        def fake_resume_and_apply(*, batch_kind: str, **_kwargs: object) -> dict[str, object]:
            if batch_kind == "metadata":
                metadata_started.set()
            return {
                "batch_id": f"batch-{batch_kind}",
                "batch_kind": batch_kind,
                "status": "completed",
                "updated": 0,
                "parse_errors": 0,
                "refreshed_uuids": [],
                "processed_uuids": [f"agreement-{batch_kind}"],
            }

        def fake_build_counsel_lines(**_kwargs: object) -> list[dict[str, object]]:
            if not metadata_started.wait(0.5):
                raise AssertionError("expected metadata processing to start before counsel prep finished")
            return [{"custom_id": "agreement-c"}]

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=SimpleNamespace()),
            patch("etl.defs.i_tx_metadata_asset.assert_tables_exist"),
            patch("etl.defs.i_tx_metadata_asset._load_existing_offline_batch", side_effect=[None, None]),
            patch("etl.defs.i_tx_metadata_asset._build_offline_metadata_lines", return_value=[{"custom_id": "agreement-m"}]),
            patch("etl.defs.i_tx_metadata_asset._build_offline_counsel_lines", side_effect=fake_build_counsel_lines),
            patch("etl.defs.i_tx_metadata_asset._create_offline_batch", side_effect=fake_create_offline_batch),
            patch("etl.defs.i_tx_metadata_asset._resume_and_apply_offline_batch", side_effect=fake_resume_and_apply),
            patch("etl.defs.i_tx_metadata_asset._sync_counsel_mappings") as sync_counsel,
        ):
            processed_uuids = _run_offline_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                pages_table="pdx.pages",
                tagged_outputs_table="pdx.tagged_outputs",
                batch_size=10,
            )

        self.assertEqual(creation_order, ["metadata", "counsel"])
        self.assertEqual(sync_counsel.call_count, 1)
        self.assertEqual(processed_uuids, ["agreement-counsel", "agreement-metadata"])

    def test_run_offline_mode_rechecks_counsel_after_metadata_updates(self) -> None:
        context = SimpleNamespace(log=_fake_log())
        engine = FakeEngine(_NoopConn())
        created_batch_kinds: list[str] = []

        def fake_create_offline_batch(*, batch_kind: str, **_kwargs: object) -> dict[str, object]:
            created_batch_kinds.append(batch_kind)
            return {
                "batch_id": f"batch-{batch_kind}-{len(created_batch_kinds)}",
                "completion_window": "24h",
                "request_total": 1,
            }

        def fake_resume_and_apply(*, batch_kind: str, **_kwargs: object) -> dict[str, object]:
            updated = 2 if batch_kind == "metadata" else 1
            return {
                "batch_id": f"batch-{batch_kind}",
                "batch_kind": batch_kind,
                "status": "completed",
                "updated": updated,
                "parse_errors": 0,
                "refreshed_uuids": [],
                "processed_uuids": [f"agreement-{batch_kind}"],
            }

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=SimpleNamespace()),
            patch("etl.defs.i_tx_metadata_asset.assert_tables_exist"),
            patch("etl.defs.i_tx_metadata_asset._load_existing_offline_batch", side_effect=[None, None, None]),
            patch("etl.defs.i_tx_metadata_asset._build_offline_metadata_lines", return_value=[{"custom_id": "agreement-m"}]),
            patch(
                "etl.defs.i_tx_metadata_asset._build_offline_counsel_lines",
                side_effect=[[], [{"custom_id": "agreement-c"}]],
            ) as build_counsel_lines,
            patch("etl.defs.i_tx_metadata_asset._create_offline_batch", side_effect=fake_create_offline_batch),
            patch("etl.defs.i_tx_metadata_asset._resume_and_apply_offline_batch", side_effect=fake_resume_and_apply),
            patch("etl.defs.i_tx_metadata_asset._sync_counsel_mappings") as sync_counsel,
        ):
            processed_uuids = _run_offline_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                pages_table="pdx.pages",
                tagged_outputs_table="pdx.tagged_outputs",
                batch_size=10,
            )

        self.assertEqual(created_batch_kinds, ["metadata", "counsel"])
        self.assertEqual(build_counsel_lines.call_count, 2)
        self.assertEqual(sync_counsel.call_count, 2)
        self.assertEqual(processed_uuids, ["agreement-counsel", "agreement-metadata"])

    def test_build_offline_counsel_lines_uses_matching_sections(self) -> None:
        conn = _FakeCounselSelectionConn(
            candidate_rows=[
                {
                    "agreement_uuid": "agreement-1",
                    "target": "Target A",
                    "acquirer": "Acquirer A",
                    "filing_date": date(2024, 1, 1),
                    "missing_all_counsel_fields": 1,
                }
            ],
            section_rows=[
                {
                    "agreement_uuid": "agreement-1",
                    "section_uuid": "section-1",
                    "xml_content": "<section>Target counsel is Wachtell, Lipton, Rosen &amp; Katz.</section>",
                },
                {
                    "agreement_uuid": "agreement-1",
                    "section_uuid": "section-2",
                    "xml_content": "<section>Acquirer counsel is Example Buyer Counsel LLP.</section>",
                },
            ],
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        lines = _build_offline_counsel_lines(
            context=cast(AssetExecutionContext, cast(object, context)),
            engine=engine,
            schema="pdx",
            agreements_table="pdx.agreements",
            batch_size=10,
        )

        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["custom_id"], "agreement-1")
        self.assertEqual(lines[0]["body"]["model"], "gpt-5.4-mini")
        self.assertIn("Target name: Target A", str(lines[0]["body"]["input"][0]["content"]))
        self.assertIn("Wachtell", str(lines[0]["body"]["input"]))
        self.assertIn("Example Buyer Counsel", str(lines[0]["body"]["input"]))
        candidate_sql = conn.selection_sql[0]
        # The notices section by title; no taxonomy table yet.
        self.assertNotIn("latest_sections_search_standard_ids", candidate_sql)
        self.assertIn("REGEXP :notices_title_re", candidate_sql)
        self.assertNotIn("section_taxonomy_labels", candidate_sql)
        self.assertTrue(str(conn.params_history[0]["notices_title_re"]).startswith("(?i)"))

    def test_build_offline_counsel_lines_reads_the_taxonomy_label_when_its_table_exists(self) -> None:
        conn = _FakeCounselSelectionConn(
            candidate_rows=[{"agreement_uuid": "agreement-1", "target": "T", "acquirer": "A"}],
            section_rows=[
                {"agreement_uuid": "agreement-1", "section_uuid": "s-title", "xml_content": "<p>title match</p>",
                 "is_title": 1},
                {"agreement_uuid": "agreement-1", "section_uuid": "s-new", "xml_content": "<p>Labeled counsel</p>",
                 "is_taxonomy": 1},
            ],
            taxonomy_tables=True,
        )
        lines = _build_offline_counsel_lines(
            context=cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_fake_log()))),
            engine=FakeEngine(conn),
            schema="pdx",
            agreements_table="pdx.agreements",
            batch_size=10,
        )
        self.assertIn("ntl.concept_id = 'ma.notices'", conn.selection_sql[0])
        # The taxonomy label wins over the title match.
        self.assertIn("Labeled counsel", str(lines[0]["body"]["input"]))
        self.assertNotIn("title match", str(lines[0]["body"]["input"]))

    def test_create_offline_batch_uploads_jsonl_and_records_a_24h_batch(self) -> None:
        client = FakeOpenAIClient(offer=("files.create", "batches.create"))
        conn = _NoopConn()
        lines: list[dict[str, object]] = [
            {"custom_id": "agreement-1", "body": {"model": "gpt-5.4-mini", "input": "Soci\u00e9t\u00e9"}},
            {"custom_id": "agreement-2", "body": {"model": "gpt-5.4-mini", "input": "x"}},
        ]
        row = _create_offline_batch(
            context=cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_fake_log()))),
            engine=FakeEngine(conn),
            client=cast(OpenAI, cast(object, client)),
            schema="pdx",
            batch_kind="counsel",
            lines=lines,
            request_filename="tx_metadata_offline_counsel_requests.jsonl",
            log_prefix="test",
            batch_key="key-1",
        )
        upload = client.files.created[0]
        self.assertEqual(upload["purpose"], "batch")
        upload_file = cast(io.BytesIO, upload["file"])
        self.assertEqual(upload_file.name, "tx_metadata_offline_counsel_requests.jsonl")
        self.assertEqual(
            upload_file.getvalue(),
            "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8"),
        )
        self.assertEqual(
            client.batches.created,
            [{"input_file_id": "file-1", "endpoint": "/v1/responses", "completion_window": "24h"}],
        )
        self.assertEqual(
            row,
            {"batch_id": "batch-1", "completion_window": "24h", "request_total": 2, "batch_key": "key-1"},
        )
        self.assertTrue(any(params.get("completion_window") == "24h" for params in conn.params_history))

    def test_build_offline_counsel_lines_prioritizes_missing_all_fields_then_oldest_filing_date(self) -> None:
        conn = _FakeCounselSelectionConn(
            candidate_rows=[
                {
                    "agreement_uuid": "agreement-older-missing-all",
                    "target": "Target A",
                    "acquirer": "Acquirer A",
                    "filing_date": date(2023, 1, 1),
                    "missing_all_counsel_fields": 1,
                },
                {
                    "agreement_uuid": "agreement-newer-missing-all",
                    "target": "Target B",
                    "acquirer": "Acquirer B",
                    "filing_date": date(2024, 1, 1),
                    "missing_all_counsel_fields": 1,
                },
                {
                    "agreement_uuid": "agreement-oldest-partial",
                    "target": "Target C",
                    "acquirer": "Acquirer C",
                    "filing_date": date(2022, 1, 1),
                    "missing_all_counsel_fields": 0,
                },
            ],
            section_rows=[
                {
                    "agreement_uuid": "agreement-older-missing-all",
                    "section_uuid": "section-1",
                    "xml_content": "<section>Target counsel is A.</section>",
                },
                {
                    "agreement_uuid": "agreement-newer-missing-all",
                    "section_uuid": "section-1",
                    "xml_content": "<section>Target counsel is B.</section>",
                },
                {
                    "agreement_uuid": "agreement-oldest-partial",
                    "section_uuid": "section-1",
                    "xml_content": "<section>Target counsel is C.</section>",
                },
            ],
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        lines = _build_offline_counsel_lines(
            context=cast(AssetExecutionContext, cast(object, context)),
            engine=engine,
            schema="pdx",
            agreements_table="pdx.agreements",
            batch_size=3,
        )

        self.assertEqual(
            [str(line["custom_id"]) for line in lines],
            [
                "agreement-older-missing-all",
                "agreement-newer-missing-all",
                "agreement-oldest-partial",
            ],
        )
        self.assertEqual({line["body"]["model"] for line in lines}, {"gpt-5.4-mini"})
        self.assertTrue(
            any("missing_all_counsel_fields DESC" in sql and "filing_date ASC" in sql for sql in conn.selection_sql)
        )

    def test_build_offline_counsel_lines_uses_full_explicit_scope_limit(self) -> None:
        conn = _FakeCounselSelectionConn(
            candidate_rows=[
                {
                    "agreement_uuid": "agreement-1",
                    "target": "Target A",
                    "acquirer": "Acquirer A",
                    "filing_date": date(2023, 1, 1),
                    "missing_all_counsel_fields": 1,
                }
            ],
            section_rows=[
                {
                    "agreement_uuid": "agreement-1",
                    "section_uuid": "section-1",
                    "xml_content": "<section>Target counsel is A.</section>",
                }
            ],
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        _ = _build_offline_counsel_lines(
            context=cast(AssetExecutionContext, cast(object, context)),
            engine=engine,
            schema="pdx",
            agreements_table="pdx.agreements",
            batch_size=10,
            target_agreement_uuids=[f"agreement-{idx}" for idx in range(12)],
        )

        self.assertTrue(conn.params_history)
        self.assertEqual(conn.params_history[0]["lim"], 12)

    def test_build_offline_metadata_lines_prioritizes_missing_all_fields_then_oldest_filing_date(self) -> None:
        conn = _FakeMetadataSelectionConn(
            [
                {
                    "agreement_uuid": "agreement-older-missing-all",
                    "page_order": 1,
                    "page_text": "Older missing all front matter",
                },
                {
                    "agreement_uuid": "agreement-newer-missing-all",
                    "page_order": 1,
                    "page_text": "Newer missing all front matter",
                },
                {
                    "agreement_uuid": "agreement-oldest-partial",
                    "page_order": 1,
                    "page_text": "Oldest partial front matter",
                },
            ]
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        lines = _build_offline_metadata_lines(
            context=cast(AssetExecutionContext, cast(object, context)),
            engine=engine,
            agreements_table="pdx.agreements",
            pages_table="pdx.pages",
            tagged_outputs_table="pdx.tagged_outputs",
            batch_size=3,
        )

        self.assertEqual(
            [str(line["custom_id"]) for line in lines],
            [
                "agreement-older-missing-all",
                "agreement-newer-missing-all",
                "agreement-oldest-partial",
            ],
        )
        self.assertEqual({line["body"]["model"] for line in lines}, {"gpt-5.4-mini"})
        self.assertTrue(
            any("missing_all_metadata_fields DESC" in sql and "filing_date ASC" in sql for sql in conn.executed_sql)
        )

    def test_build_offline_metadata_lines_uses_full_explicit_scope_limit(self) -> None:
        conn = _FakeMetadataSelectionConn(
            [
                {
                    "agreement_uuid": "agreement-1",
                    "page_order": 1,
                    "page_text": "Front matter",
                }
            ]
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        _ = _build_offline_metadata_lines(
            context=cast(AssetExecutionContext, cast(object, context)),
            engine=engine,
            agreements_table="pdx.agreements",
            pages_table="pdx.pages",
            tagged_outputs_table="pdx.tagged_outputs",
            batch_size=10,
            target_agreement_uuids=[f"agreement-{idx}" for idx in range(12)],
        )

        assert conn.last_params is not None
        self.assertEqual(conn.last_params["lim"], 12)

    def test_build_offline_counsel_update_params_only_emits_raw_counsel_fields(self) -> None:
        self.assertEqual(
            build_offline_counsel_update_params(
                agreement_uuid="agreement-1",
                parsed={
                    "target_counsel": "Wachtell, Lipton, Rosen & Katz",
                    "acquirer_counsel": "Kirkland & Ellis LLP",
                },
            ),
            {
                "uuid": "agreement-1",
                "target_counsel": "Wachtell, Lipton, Rosen & Katz",
                "acquirer_counsel": "Kirkland & Ellis LLP",
            },
        )

    def test_run_web_search_mode_refreshes_projection_for_updated_agreement(self) -> None:
        conn = _FakeWebConn()
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search") as refresh,
        ):
            summary = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )

        refresh.assert_called_once_with(conn, "pdx", ["agreement-1"])
        self.assertEqual(conn.last_select_params, {"lim": 10})
        assert conn.last_update_params is not None
        metadata_payload = json.loads(cast(str, conn.last_update_params["metadata_sources"]))
        self.assertEqual(
            metadata_payload["metadata_run_stats"]["token_usage"],
            {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
        self.assertEqual(metadata_payload["metadata_run_stats"]["search_count"], 1)
        self.assertEqual(conn.update_calls, 1)
        self.assertEqual(summary["processed_uuids"], ["agreement-1"])
        select_sql = next(sql for sql in conn.executed_sql if "FROM pdx.agreements a" in sql)
        self.assertIn("COALESCE(a.metadata, 0) = 0", select_sql)
        self.assertIn("COALESCE(a.metadata, 0) = 1", select_sql)
        # An agent's recorded null reasons end the retries of a searched agreement.
        self.assertIn("JSON_EXISTS(a.metadata_sources, '$.metadata_sources.null_reasons')", select_sql)
        self.assertIn("initial_metadata_pass DESC", select_sql)

    def test_run_web_search_mode_can_include_all_explicit_scope_agreements(self) -> None:
        conn = _FakeWebConn()
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
                target_agreement_uuids=["agreement-1"],
                include_all_scoped_agreements=True,
            )

        select_sql = next(sql for sql in conn.executed_sql if "FROM pdx.agreements a" in sql)
        self.assertIn("WHERE 1 = 1", select_sql)
        self.assertNotIn("WHERE (\n            COALESCE(a.metadata, 0) = 0", select_sql)

    def test_run_web_search_mode_uses_gpt_5_4_for_requeues_without_mixing_chunk_models(self) -> None:
        conn = _FakeWebConn(
            select_rows=[
                self._agreement_row("agreement-initial", initial_metadata_pass=1),
                self._agreement_row("agreement-requeue", initial_metadata_pass=0),
            ]
        )
        engine = FakeEngine(conn)
        fake_log = _fake_log()
        context = SimpleNamespace(log=fake_log)
        client = _RoutingWebClient(
            responses_by_input_fragment={
                "agreement-initial.htm": self._valid_web_search_payload(),
                "agreement-requeue.htm": self._valid_web_search_payload(),
            }
        )

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=client),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=2,
            )

        self.assertEqual(client.responses.models, ["gpt-5.4-mini", "gpt-5.4"])
        self.assertTrue(
            any(re.fullmatch(r"tx_metadata_asset \(web_search\): starting chunk \d+/\d+ with \d+ agreements using model gpt-5\.4-mini", m) for m in fake_log.infos)
        )
        self.assertTrue(
            any(re.fullmatch(r"tx_metadata_asset \(web_search\): starting chunk \d+/\d+ with \d+ agreements using model gpt-5\.4", m) for m in fake_log.infos)
        )

    def test_run_web_search_mode_records_the_model_that_answered(self) -> None:
        # The response names the exact model; without a name, the requested one is recorded.
        for answered_by, recorded in (("gpt-5.4-mini-2026-03-17", "gpt-5.4-mini-2026-03-17"), (None, "gpt-5.4-mini")):
            with self.subTest(answered_by=answered_by):
                conn = _FakeWebConn(select_rows=[self._agreement_row("agreement-initial", initial_metadata_pass=1)])
                client = _FakeWebClient(response_text=self._valid_web_search_payload())
                client.responses = _FakeResponsesClient(
                    response_text=self._valid_web_search_payload(), answered_by=answered_by
                )
                with (
                    patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=client),
                    patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
                ):
                    _ = _run_web_search_mode(
                        context=cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_fake_log()))),
                        engine=FakeEngine(conn),
                        schema="pdx",
                        agreements_table="pdx.agreements",
                        batch_size=1,
                    )
                assert conn.last_update_params is not None
                stored = json.loads(cast(str, conn.last_update_params["metadata_sources"]))
                models = {c["model"] for c in stored["metadata_sources"]["citations"]}
                self.assertEqual(models, {recorded})

    def test_run_web_search_mode_targets_retry_prompt_to_unresolved_fields(self) -> None:
        conn = _FakeWebConn(
            select_rows=[
                self._agreement_row("agreement-requeue", initial_metadata_pass=0),
            ]
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        client = _FakeWebClient(response_text=self._valid_web_search_payload())

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=client),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=1,
            )

        self.assertEqual(client.responses.models, ["gpt-5.4"])
        self.assertEqual(len(client.responses.inputs), 1)
        retry_input = cast(str, client.responses.inputs[0])
        self.assertIn("focus_fields: close_date, deal_status", retry_input)
        self.assertIn("known_trusted_metadata:", retry_input)
        self.assertIn("consideration_type: all_cash", retry_input)

    def test_run_web_search_mode_preserves_locked_fields_when_retry_returns_nulls(self) -> None:
        conn = _FakeWebConn(
            select_rows=[
                self._agreement_row("agreement-requeue", initial_metadata_pass=0),
            ]
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        retry_payload = json.dumps(
            {
                "consideration_type": "all_cash",
                "purchase_price": {"cash": None, "stock": None, "assets": None},
                "target_public": None,
                "acquirer_public": None,
                "target_pe": None,
                "acquirer_pe": None,
                "target_industry": None,
                "acquirer_industry": None,
                "announce_date": "2024-01-01",
                "close_date": "2024-02-01",
                "deal_status": "complete",
                "attitude": None,
                "purpose": None,
                "metadata_sources": {
                    "citations": [
                        self._citation("close_date"),
                        self._citation("deal_status"),
                    ],
                    "notes": "Retry focused on completion date only.",
                },
            }
        )

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=_FakeWebClient(response_text=retry_payload)),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=1,
            )

        assert conn.last_update_params is not None
        self.assertEqual(conn.last_update_params["price_cash"], 100.0)
        self.assertEqual(conn.last_update_params["target_type"], "public")
        self.assertEqual(conn.last_update_params["acquirer_type"], "private")
        self.assertEqual(conn.last_update_params["close_date"], "2024-02-01")

    def test_run_web_search_mode_records_retry_context_build_failure_without_crashing_run(self) -> None:
        conn = _FakeWebConn(
            select_rows=[
                self._agreement_row(
                    "agreement-bad-requeue",
                    initial_metadata_pass=0,
                    metadata_uncited_fields={"bad": "shape"},
                ),
            ]
        )
        engine = FakeEngine(conn)
        fake_log = _fake_log()
        context = SimpleNamespace(log=fake_log)

        with patch(
            "etl.defs.i_tx_metadata_asset._oai_client",
            return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
        ):
            summary = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=1,
            )

        self.assertEqual(conn.update_calls, 0)
        self.assertEqual(conn.failure_upserts, 1)
        self.assertEqual(summary["total_searches"], 0)
        self.assertTrue(
            any("failed for agreement-bad-requeue" in m for m in fake_log.warnings)
        )

    def test_run_web_search_mode_raises_on_database_update_error(self) -> None:
        conn = _FakeWebConn(fail_on_update=True)
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with patch(
            "etl.defs.i_tx_metadata_asset._oai_client",
            return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
        ):
            with self.assertRaisesRegex(RuntimeError, "database update failed"):
                _ = _run_web_search_mode(
                    context=cast(AssetExecutionContext, cast(object, context)),
                    engine=engine,
                    schema="pdx",
                    agreements_table="pdx.agreements",
                    batch_size=10,
                )

    def test_run_web_search_mode_retries_transient_response_error(self) -> None:
        conn = _FakeWebConn()
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        flaky_responses = _FlakyResponsesClient(
            responses=[
                _transient_api_error(),
                self._valid_web_search_payload(),
            ]
        )
        flaky_client = _FlakyWebClient(flaky_responses)

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=flaky_client),
            patch("etl.defs.i_tx_metadata_asset.time.sleep", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search") as refresh,
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )

        self.assertEqual(flaky_responses.calls, 2)
        refresh.assert_called_once_with(conn, "pdx", ["agreement-1"])
        self.assertEqual(conn.failure_upserts, 0)
        self.assertGreaterEqual(conn.failure_clears, 1)

    def test_run_web_search_mode_processes_url_only_agreement(self) -> None:
        conn = _FakeWebConn(
            select_rows=[
                {
                    "agreement_uuid": "agreement-url-only",
                    "target": None,
                    "acquirer": None,
                    "filing_date": date.today().isoformat(),
                    "url": "https://www.sec.gov/Archives/edgar/data/999/only-url.htm",
                    "failure_count": 0,
                }
            ]
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search") as refresh,
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )

        refresh.assert_called_once_with(conn, "pdx", ["agreement-url-only"])
        self.assertEqual(conn.failure_upserts, 0)
        self.assertGreaterEqual(conn.failure_clears, 1)

    def test_run_web_search_mode_nulls_old_pending_filing(self) -> None:
        conn = _FakeWebConn(
            select_rows=[
                {
                    "agreement_uuid": "agreement-old",
                    "target": "Target A",
                    "acquirer": "Acquirer A",
                    "filing_date": "2000-01-01",
                    "url": "https://www.sec.gov/Archives/edgar/data/999/old.htm",
                    "failure_count": 0,
                }
            ]
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())

        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search") as refresh,
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )

        refresh.assert_called_once_with(conn, "pdx", ["agreement-old"])
        self.assertIsNotNone(conn.last_update_params)
        assert conn.last_update_params is not None
        self.assertIsNone(conn.last_update_params["deal_status"])
        self.assertEqual(conn.failure_upserts, 0)
        self.assertGreaterEqual(conn.failure_clears, 1)

    def test_run_web_search_mode_records_request_failure(self) -> None:
        conn = _FakeWebConn()
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        flaky_responses = _FlakyResponsesClient(
            responses=[
                _transient_api_error(),
                _transient_api_error(),
                _transient_api_error(),
                self._valid_web_search_payload(),
            ]
        )
        flaky_client = _FlakyWebClient(flaky_responses)

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=flaky_client),
            patch("etl.defs.i_tx_metadata_asset.time.sleep", return_value=None),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )

        self.assertEqual(flaky_responses.calls, 3)
        self.assertEqual(conn.failure_upserts, 1)
        self.assertEqual(conn.failure_clears, 0)

    def _run_web_search_with(self, client_responses: _FlakyResponsesClient, conn: _FakeWebConn) -> FakeLog:
        fake_log = _fake_log()
        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FlakyWebClient(client_responses),
            ),
            patch("etl.defs.i_tx_metadata_asset.time.sleep", return_value=None),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, SimpleNamespace(log=fake_log))),
                engine=FakeEngine(conn),
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )
        return fake_log

    def test_run_web_search_mode_does_not_pay_again_for_an_answer_that_does_not_parse(self) -> None:
        conn = _FailureRecordingWebConn()
        flaky_responses = _FlakyResponsesClient(
            responses=["not json at all", self._valid_web_search_payload()]
        )

        fake_log = self._run_web_search_with(flaky_responses, conn)

        self.assertEqual(flaky_responses.calls, 1)
        self.assertEqual(conn.update_calls, 0)
        self.assertEqual(len(conn.failure_params), 1)
        self.assertEqual(conn.failure_params[0]["last_raw_payload"], "not json at all")
        self.assertEqual(conn.failure_params[0]["error_stage"], "request_or_parse")
        self.assertIn("did not parse", str(conn.failure_params[0]["failure_reason"]))
        self.assertTrue(any("did not parse" in m for m in fake_log.warnings))

    def test_run_web_search_mode_does_not_retry_a_timeout(self) -> None:
        conn = _FailureRecordingWebConn()
        timeout = APITimeoutError(request=_responses_request())
        flaky_responses = _FlakyResponsesClient(responses=[timeout, self._valid_web_search_payload()])

        _ = self._run_web_search_with(flaky_responses, conn)

        self.assertEqual(flaky_responses.calls, 1)
        self.assertEqual(len(conn.failure_params), 1)
        self.assertIn("timed out", str(conn.failure_params[0]["failure_reason"]))

    def test_run_web_search_mode_turns_off_the_sdk_retries(self) -> None:
        client = _FlakyWebClient(_FlakyResponsesClient(responses=[self._valid_web_search_payload()]))
        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=client),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, SimpleNamespace(log=_fake_log()))),
                engine=FakeEngine(_FakeWebConn()),
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )

        self.assertEqual(client.with_options_calls, [{"max_retries": 0}])
        self.assertEqual(client.responses.calls, 1)

    def test_run_web_search_mode_does_not_retry_a_rejected_request(self) -> None:
        conn = _FailureRecordingWebConn()
        rejected = BadRequestError(
            "bad request",
            response=_http.Response(400, request=_responses_request()),
            body=None,
        )
        flaky_responses = _FlakyResponsesClient(responses=[rejected, self._valid_web_search_payload()])

        _ = self._run_web_search_with(flaky_responses, conn)

        self.assertEqual(flaky_responses.calls, 1)
        self.assertEqual(len(conn.failure_params), 1)
        self.assertIsNone(conn.failure_params[0]["last_raw_payload"])

    def test_run_web_search_mode_checkpoints_each_chunk_of_ten(self) -> None:
        select_rows = [
            self._agreement_row(f"agreement-{index:02d}")
            for index in range(12)
        ]
        conn = _FakeWebConn(select_rows=select_rows)
        engine = FakeEngine(conn)
        fake_log = _fake_log()
        context = SimpleNamespace(log=fake_log)

        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=12,
            )

        self.assertEqual(conn.update_calls, 12)
        first_checkpoint = {cast(str, params["uuid"]) for params in conn.update_params_history[:10]}
        second_checkpoint = {cast(str, params["uuid"]) for params in conn.update_params_history[10:]}
        self.assertEqual(len(first_checkpoint), 10)
        self.assertEqual(len(second_checkpoint), 2)
        self.assertEqual(
            first_checkpoint | second_checkpoint,
            {f"agreement-{index:02d}" for index in range(12)},
        )
        self.assertTrue(
            any(
                m.startswith("tx_metadata_asset (web_search): finished chunk 1/2 attempted=10 request_failures=")
                for m in fake_log.infos
            )
        )
        self.assertTrue(
            any(
                m.startswith("tx_metadata_asset (web_search): finished chunk 2/2 attempted=2 request_failures=")
                for m in fake_log.infos
            )
        )

    def test_run_web_search_mode_commits_first_chunk_before_later_chunk_failure(self) -> None:
        select_rows = [
            self._agreement_row(f"agreement-{index:02d}")
            for index in range(12)
        ]
        conn = _FakeWebConn(select_rows=select_rows)
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        later_chunk_failures: dict[str, object] = {
            "agreement-10.htm": RuntimeError("later chunk failed"),
            "agreement-11.htm": RuntimeError("later chunk failed"),
        }
        responses_by_input_fragment: dict[str, object] = {
            f"agreement-{index:02d}.htm": self._valid_web_search_payload()
            for index in range(10)
        }
        responses_by_input_fragment.update(later_chunk_failures)
        flaky_client = _RoutingWebClient(
            responses_by_input_fragment=responses_by_input_fragment
        )

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=flaky_client),
            patch("etl.defs.i_tx_metadata_asset.time.sleep", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=12,
            )

        self.assertEqual(conn.update_calls, 10)
        self.assertEqual(conn.failure_upserts, 2)

    def test_run_web_search_mode_mixed_outcomes_track_metrics(self) -> None:
        select_rows = [
            self._agreement_row("agreement-success"),
            self._agreement_row("agreement-request-failure"),
            self._agreement_row("agreement-validation-failure"),
        ]
        conn = _FakeWebConn(select_rows=select_rows)
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        invalid_payload = json.dumps(
            {
                "consideration_type": "all_cash",
                "purchase_price": {"cash": 100.0, "stock": 0.0, "assets": 0.0},
                "target_public": True,
                "acquirer_public": False,
                "target_pe": None,
                "acquirer_pe": None,
                "target_industry": "311",
                "acquirer_industry": "52",
                "announce_date": "2024-01-01",
                "close_date": None,
                "deal_status": "pending",
                "attitude": "friendly",
                "purpose": "strategic",
                "metadata_sources": {"citations": [], "notes": None},
            }
        )
        flaky_client = _RoutingWebClient(
            responses_by_input_fragment={
                "agreement-success.htm": self._valid_web_search_payload(),
                "agreement-request-failure.htm": RuntimeError("request failed"),
                "agreement-validation-failure.htm": invalid_payload,
            },
            search_count=2,
        )

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=flaky_client),
            patch("etl.defs.i_tx_metadata_asset.time.sleep", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            summary = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=3,
            )

        self.assertEqual(conn.update_calls, 1)
        self.assertEqual(conn.failure_upserts, 2)
        self.assertEqual(summary["total_searches"], 4)
        self.assertEqual(summary["searches_by_agreement"]["agreement-success"], 2)
        self.assertEqual(summary["searches_by_agreement"]["agreement-validation-failure"], 2)

    def test_run_web_search_mode_prioritizes_lower_failure_count(self) -> None:
        conn = _FakeWebConn(
            select_rows=[
                {
                    "agreement_uuid": "agreement-clean",
                    "target": "Target A",
                    "acquirer": "Acquirer A",
                    "filing_date": date.today().isoformat(),
                    "url": "https://www.sec.gov/Archives/edgar/data/123/clean.htm",
                    "failure_count": 0,
                },
                {
                    "agreement_uuid": "agreement-retry",
                    "target": "Target B",
                    "acquirer": "Acquirer B",
                    "filing_date": date.today().isoformat(),
                    "url": "https://www.sec.gov/Archives/edgar/data/123/retry.htm",
                    "failure_count": 4,
                },
            ]
        )
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=2,
            )

        self.assertIsNotNone(conn.last_select_rows)
        assert conn.last_select_rows is not None
        self.assertEqual(conn.last_select_rows[0]["agreement_uuid"], "agreement-clean")
        self.assertEqual(conn.last_select_rows[1]["agreement_uuid"], "agreement-retry")

    def test_run_web_search_mode_uses_full_explicit_scope_limit(self) -> None:
        conn = _FakeWebConn()
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
                target_agreement_uuids=[f"agreement-{idx}" for idx in range(12)],
            )

        assert conn.last_select_params is not None
        self.assertEqual(conn.last_select_params["lim"], 12)

    def test_run_web_search_mode_expands_limit_for_forced_verification_uuids(self) -> None:
        conn = _FakeWebConn()
        engine = FakeEngine(conn)
        context = SimpleNamespace(log=_fake_log())
        with (
            patch(
                "etl.defs.i_tx_metadata_asset._oai_client",
                return_value=_FakeWebClient(response_text=self._valid_web_search_payload()),
            ),
            patch("etl.defs.i_tx_metadata_asset.refresh_latest_sections_search"),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=2,
                force_include_agreement_uuids=[f"agreement-{idx}" for idx in range(5)],
            )

        assert conn.last_select_params is not None
        self.assertEqual(conn.last_select_params["lim"], 5)
        self.assertEqual(
            conn.last_select_params["force_include_agreement_uuids"],
            tuple(f"agreement-{idx}" for idx in range(5)),
        )

    def test_run_web_search_mode_logs_failed_uuid_summary(self) -> None:
        conn = _FakeWebConn()
        engine = FakeEngine(conn)
        fake_log = _fake_log()
        context = SimpleNamespace(log=fake_log)
        flaky_responses = _FlakyResponsesClient(
            responses=[
                RuntimeError("transient web-search failure"),
                RuntimeError("still failing"),
                RuntimeError("final failure"),
            ]
        )
        flaky_client = _FlakyWebClient(flaky_responses)

        with (
            patch("etl.defs.i_tx_metadata_asset._oai_client", return_value=flaky_client),
            patch("etl.defs.i_tx_metadata_asset.time.sleep", return_value=None),
        ):
            _ = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=engine,
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
            )

        self.assertTrue(
            any("failed agreements by stage" in m for m in fake_log.warnings)
        )

    def test_run_offline_mode_noops_for_explicit_empty_scope(self) -> None:
        context = SimpleNamespace(log=_fake_log())
        with patch(
            "etl.defs.i_tx_metadata_asset._oai_client",
            side_effect=AssertionError("empty scoped run should not create tx metadata clients"),
        ):
            result = _run_offline_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=FakeEngine(_NoopConn()),
                schema="pdx",
                agreements_table="pdx.agreements",
                pages_table="pdx.pages",
                tagged_outputs_table="pdx.tagged_outputs",
                batch_size=10,
                target_agreement_uuids=[],
                log_prefix="ingestion_cleanup_a_tx_metadata_offline_asset",
            )

        self.assertEqual(result, [])

    def test_run_web_search_mode_noops_for_explicit_empty_scope(self) -> None:
        context = SimpleNamespace(log=_fake_log())
        with patch(
            "etl.defs.i_tx_metadata_asset.assert_tables_exist",
            side_effect=AssertionError("empty scoped run should not inspect web metadata tables"),
        ):
            result = _run_web_search_mode(
                context=cast(AssetExecutionContext, cast(object, context)),
                engine=FakeEngine(_NoopConn()),
                schema="pdx",
                agreements_table="pdx.agreements",
                batch_size=10,
                target_agreement_uuids=[],
                log_prefix="ingestion_cleanup_a_tx_metadata_web_search_asset",
            )

        self.assertEqual(result["processed_uuids"], [])
        self.assertEqual(result["total_searches"], 0)

    def test_cleanup_a_tx_metadata_offline_asset_skips_pre_gating_for_empty_scope(self) -> None:
        context = build_op_context()
        pipeline_config = PipelineConfig()

        with (
            patch.object(PipelineConfig, "require_single_batch", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.i_tx_metadata_asset.load_active_scope_for_job", return_value=[]),
            patch(
                "etl.defs.i_tx_metadata_asset.run_pre_asset_gating",
                side_effect=AssertionError("empty scoped run should not perform pre-asset gating"),
            ),
            patch("etl.defs.i_tx_metadata_asset.mark_logical_run_stage_completed", return_value=None) as mark_stage,
        ):
            decorated_fn = getattr(cast(object, ingestion_cleanup_a_tx_metadata_offline_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                context=cast(AssetExecutionContext, cast(object, context)),
                db=cast(object, _noop_db()),
                pipeline_config=pipeline_config,
                fresh_section_agreement_uuids=[],
                repair_section_agreement_uuids=[],
            )

        self.assertEqual(result, [])
        mark_stage.assert_called_once_with(
            context=unittest.mock.ANY,
            db=unittest.mock.ANY,
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_tx_metadata_offline",
        )

    def test_cleanup_a_tx_metadata_web_search_asset_skips_pre_gating_for_empty_scope(self) -> None:
        def _add_output_metadata(_metadata: object) -> None:
            return None

        context = build_op_context()
        context.add_output_metadata = _add_output_metadata  # type: ignore[method-assign]
        pipeline_config = PipelineConfig()

        with (
            patch.object(PipelineConfig, "require_single_batch", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.i_tx_metadata_asset.load_active_scope_for_job", return_value=[]),
            patch(
                "etl.defs.i_tx_metadata_asset.run_pre_asset_gating",
                side_effect=AssertionError("empty scoped run should not perform pre-asset gating"),
            ),
            patch("etl.defs.i_tx_metadata_asset.mark_logical_run_stage_completed", return_value=None) as mark_stage,
        ):
            decorated_fn = getattr(cast(object, ingestion_cleanup_a_tx_metadata_web_search_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                context=cast(AssetExecutionContext, cast(object, context)),
                db=cast(object, _noop_db()),
                pipeline_config=pipeline_config,
                agreement_uuids=[],
            )

        self.assertEqual(result, [])
        mark_stage.assert_called_once_with(
            context=unittest.mock.ANY,
            db=unittest.mock.ANY,
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_tx_metadata_web_search",
            complete_run=True,
        )

    def test_select_recent_pending_agreement_uuids_for_web_search_queries_recent_non_gated_pending(self) -> None:
        conn = _NoopConn(scalar_rows=["agreement-2", "agreement-1"])

        selected = _select_recent_pending_agreement_uuids_for_web_search(
            cast(Connection, cast(object, conn)),
            "pdx",
            lookback_years=1,
        )

        self.assertEqual(selected, ["agreement-2", "agreement-1"])
        self.assertTrue(conn.executed_sql)
        self.assertIn("COALESCE(a.gated, 0) = 0", conn.executed_sql[0])
        self.assertIn("COALESCE(a.deal_status, '') = 'pending'", conn.executed_sql[0])
        self.assertEqual(conn.params_history[0]["lookback_years"], 1)

    def test_regular_ingest_web_search_asset_adds_recent_pending_verification_scope(self) -> None:
        def _add_output_metadata(_metadata: object) -> None:
            return None

        context = SimpleNamespace(log=_fake_log(), add_output_metadata=_add_output_metadata)
        pipeline_config = PipelineConfig(tx_metadata_web_search_verify_recent_pending=True)
        fake_db = _noop_db()

        with (
            patch.object(PipelineConfig, "require_single_batch", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.i_tx_metadata_asset.load_active_scope_for_job", return_value=["scope-1"]),
            patch(
                "etl.defs.i_tx_metadata_asset._select_recent_pending_agreement_uuids_for_web_search",
                return_value=["pending-1", "pending-2"],
            ),
            patch("etl.defs.i_tx_metadata_asset.run_pre_asset_gating", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.run_post_asset_refresh", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.i_tx_metadata_asset._run_web_search_mode",
                return_value={"total_searches": 0, "searches_by_agreement": {}, "processed_uuids": ["scope-1", "pending-1"]},
            ) as run_web_search,
        ):
            decorated_fn = getattr(cast(object, regular_ingest_tx_metadata_web_search_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                context=cast(AssetExecutionContext, cast(object, context)),
                db=cast(object, fake_db),
                pipeline_config=pipeline_config,
                agreement_uuids=[],
            )

        self.assertEqual(result, ["pending-1", "scope-1"])
        run_web_search.assert_called_once()
        _, kwargs = run_web_search.call_args
        self.assertEqual(kwargs["target_agreement_uuids"], ["pending-1", "pending-2", "scope-1"])
        self.assertEqual(kwargs["force_include_agreement_uuids"], ["pending-1", "pending-2"])

    def test_regular_ingest_web_search_asset_skips_recent_pending_sweep_when_disabled(self) -> None:
        def _add_output_metadata(_metadata: object) -> None:
            return None

        context = SimpleNamespace(log=_fake_log(), add_output_metadata=_add_output_metadata)
        pipeline_config = PipelineConfig(tx_metadata_web_search_verify_recent_pending=False)
        fake_db = _noop_db()

        with (
            patch.object(PipelineConfig, "require_single_batch", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.should_skip_managed_stage", return_value=(False, None)),
            patch("etl.defs.i_tx_metadata_asset.load_active_scope_for_job", return_value=["scope-1"]),
            patch(
                "etl.defs.i_tx_metadata_asset._select_recent_pending_agreement_uuids_for_web_search",
                return_value=["pending-1", "pending-2"],
            ) as select_pending,
            patch("etl.defs.i_tx_metadata_asset.run_pre_asset_gating", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.run_post_asset_refresh", return_value=None),
            patch("etl.defs.i_tx_metadata_asset.mark_logical_run_stage_completed", return_value=None),
            patch(
                "etl.defs.i_tx_metadata_asset._run_web_search_mode",
                return_value={"total_searches": 0, "searches_by_agreement": {}, "processed_uuids": ["scope-1"]},
            ) as run_web_search,
        ):
            decorated_fn = getattr(cast(object, regular_ingest_tx_metadata_web_search_asset.op.compute_fn), "decorated_fn")
            result = decorated_fn(
                context=cast(AssetExecutionContext, cast(object, context)),
                db=cast(object, fake_db),
                pipeline_config=pipeline_config,
                agreement_uuids=[],
            )

        self.assertEqual(result, ["scope-1"])
        select_pending.assert_not_called()
        run_web_search.assert_called_once()
        _, kwargs = run_web_search.call_args
        self.assertEqual(kwargs["target_agreement_uuids"], ["scope-1"])
        self.assertEqual(kwargs["force_include_agreement_uuids"], [])


if __name__ == "__main__":
    _ = unittest.main()
