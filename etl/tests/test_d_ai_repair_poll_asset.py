# pyright: reportAny=false, reportPrivateUsage=false
import json
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext

from etl.defs.d_ai_repair_asset import ai_repair_poll_asset
from etl.defs.resources import DBResource, PipelineConfig
from fakes import FakeDB, FakeLog, FakeOpenAIClient, FakeResult, RecordingConnection, result_spec

def _poll_client(*, output_text: str, retrieved: list[object]) -> FakeOpenAIClient:
    # The old hand-written client offered only files.content() and
    # batches.retrieve(), and its file content had a text() method.
    return FakeOpenAIClient(
        output_text=output_text,
        retrieved=retrieved,
        offer=("files.content", "batches.retrieve"),
        text_as_method=True,
    )


_TWO_EXCERPT_REQUESTS = [("rid-1", "page-1", "excerpt"), ("rid-2", "page-2", "excerpt")]


class _PollConn(RecordingConnection):
    """One batch, `batch-1`, whose requests are `(request_id, page_uuid, mode)`."""

    def __init__(self, requests: list[tuple[str, str, str]] | None = None) -> None:
        super().__init__(result_spec=result_spec("mappings", "fetchall", "scalar_one"))
        self._requests = requests if requests is not None else _TWO_EXCERPT_REQUESTS
        self._list_batches_calls = 0
        self.rulings_insert_params: list[dict[str, object]] = []
        self.full_page_insert_params: list[dict[str, object]] = []
        self.usage_update_params: list[dict[str, object]] = []
        self.request_status: dict[str, str] = {}

    def respond(self, sql: str, params: object) -> FakeResult | None:
        safe_params = cast(dict[str, object], params or {})

        if "SELECT DISTINCT b.batch_id" in sql:
            self._list_batches_calls += 1
            if self._list_batches_calls == 1:
                return FakeResult([{"batch_id": "batch-1"}])
            return FakeResult()
        if "UPDATE pdx.ai_repair_batches" in sql:
            return FakeResult()
        if "FROM pdx.ai_repair_requests WHERE batch_id = :bid" in sql:
            return FakeResult(
                [
                    SimpleNamespace(request_id=rid, page_uuid=page, mode=mode, excerpt_start=0)
                    for rid, page, mode in self._requests
                ]
            )
        if "SELECT page_uuid, processed_page_content AS text" in sql:
            return FakeResult(
                [{"page_uuid": page, "text": f"text of {page}"} for _rid, page, _mode in self._requests]
            )
        if "UPDATE pdx.ai_repair_requests SET token_usage = :usage" in sql:
            self.usage_update_params.append(dict(safe_params))
            return FakeResult()
        if "INSERT INTO pdx.ai_repair_rulings" in sql:
            self.rulings_insert_params.append(dict(safe_params))
            return FakeResult()
        if "INSERT INTO pdx.ai_repair_full_pages" in sql:
            self.full_page_insert_params.append(dict(safe_params))
            return FakeResult()
        if "UPDATE pdx.ai_repair_requests SET status = " in sql:
            status = "completed" if "status = 'completed'" in sql else cast(str, safe_params["st"])
            for rid in cast(list[str], safe_params["ids"]):
                self.request_status[rid] = status
            return FakeResult()
        if "UPDATE pdx.ai_repair_processed_spans SET status = " in sql:
            return FakeResult()
        if "SELECT COUNT(*)" in sql and "r.status IN ('queued', 'running')" in sql:
            return FakeResult([{"open_requests": 0}])
        return None


def _output_line(request_id: str, model_output: dict[str, object]) -> str:
    return json.dumps(
        {
            "custom_id": request_id,
            "response": {
                "status_code": 200,
                "body": {
                    "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
                    "output": [
                        {"type": "message", "content": [{"text": json.dumps(model_output)}]}
                    ],
                },
            },
        }
    )


def _batch(status: str, *, total: int, failed: int) -> SimpleNamespace:
    return SimpleNamespace(
        status=status,
        output_file_id="output-file-1",
        error_file_id=None,
        request_counts=SimpleNamespace(total=total, failed=failed, completed=total - failed),
    )


def _run_poll(conn: _PollConn, client: FakeOpenAIClient) -> list[str]:
    poll_fn = getattr(ai_repair_poll_asset.op.compute_fn, "decorated_fn")
    with patch("etl.defs.d_ai_repair_asset._oai_client", return_value=client):
        return cast(
            list[str],
            poll_fn(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=FakeLog()))),
                cast(DBResource, cast(object, FakeDB(conn))),
                cast(PipelineConfig, cast(object, SimpleNamespace())),
                ["agreement-1"],
            ),
        )


_EXPIRED_BATCH = SimpleNamespace(
    status="expired",
    output_file_id="output-file-1",
    error_file_id=None,
    request_counts=SimpleNamespace(total=2, failed=1, completed=1),
)


class AIRepairPollAssetTests(unittest.TestCase):
    def test_expired_batch_keeps_parsed_results_and_only_fails_leftovers(self) -> None:
        output_line = {
            "custom_id": "rid-1",
            "response": {
                "status_code": 200,
                "body": {
                    "usage": {
                        "input_tokens": 7,
                        "output_tokens": 3,
                        "total_tokens": 10,
                    },
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "text": json.dumps(
                                        {
                                            "rulings": [
                                                {
                                                    "start_char": 0,
                                                    "end_char": 5,
                                                    "label": "page",
                                                }
                                            ],
                                            "warnings": [],
                                        }
                                    )
                                }
                            ],
                        }
                    ],
                },
            },
        }
        conn = _PollConn()
        db = FakeDB(conn)
        context = SimpleNamespace(log=FakeLog())
        pipeline_config = cast(PipelineConfig, cast(object, SimpleNamespace()))
        status_updates: list[tuple[set[str], str]] = []
        completed_updates: list[set[str]] = []

        def _capture_bulk_status(
            _conn: object, _schema: str, request_ids: set[str], status: str
        ) -> None:
            status_updates.append((set(request_ids), status))

        def _capture_mark_completed(
            _conn: object, _schema: str, request_ids: set[str]
        ) -> None:
            completed_updates.append(set(request_ids))

        with (
            patch(
                "etl.defs.d_ai_repair_asset._oai_client",
                return_value=_poll_client(
                    output_text=json.dumps(output_line), retrieved=[_EXPIRED_BATCH]
                ),
            ),
            patch(
                "etl.defs.d_ai_repair_asset._bulk_update_status",
                side_effect=_capture_bulk_status,
            ),
            patch(
                "etl.defs.d_ai_repair_asset._mark_completed",
                side_effect=_capture_mark_completed,
            ),
        ):
            poll_fn = getattr(ai_repair_poll_asset.op.compute_fn, "decorated_fn")
            with self.assertRaises(RuntimeError):
                _ = poll_fn(
                    cast(AssetExecutionContext, cast(object, context)),
                    cast(DBResource, cast(object, db)),
                    pipeline_config,
                    ["agreement-1"],
                )

        self.assertIn({"rid-1"}, completed_updates)
        self.assertIn(({"rid-2"}, "failed"), status_updates)
        self.assertNotIn(({"rid-1"}, "failed"), status_updates)
        self.assertEqual(
            conn.rulings_insert_params,
            [
                {
                    "rid": "rid-1",
                    "pid": "page-1",
                    "s": 0,
                    "e": 5,
                    "lab": "page",
                    "bid": "batch-1",
                }
            ],
        )


    def test_each_terminal_failed_status_stops_the_run_after_saving_parsed_output(self) -> None:
        excerpt_output = _output_line(
            "rid-1",
            {"rulings": [{"start_char": 0, "end_char": 4, "label": "page"}], "warnings": []},
        )
        for status in ("failed", "cancelled", "expired"):
            with self.subTest(status=status):
                conn = _PollConn()
                client = _poll_client(
                    output_text=excerpt_output,
                    retrieved=[_batch(status, total=2, failed=1)],
                )

                with self.assertRaises(RuntimeError) as raised:
                    _ = _run_poll(conn, client)

                self.assertIn(
                    "terminal failed/cancelled/expired batches detected", str(raised.exception)
                )
                self.assertIn(f"batch-1[{status} total=2 failed=1]", str(raised.exception))
                self.assertEqual([p["rid"] for p in conn.rulings_insert_params], ["rid-1"])
                self.assertEqual(conn.request_status, {"rid-1": "completed", "rid-2": "failed"})

    def test_completed_batch_returns_the_parsed_full_page_request_ids_sorted(self) -> None:
        request_ids = ["rid-5", "rid-2", "rid-6", "rid-1", "rid-4", "rid-3"]
        conn = _PollConn([(rid, f"page-{rid}", "full") for rid in request_ids])
        client = _poll_client(
            output_text="\n".join(
                _output_line(rid, {"spans": [], "warnings": []}) for rid in request_ids
            ),
            retrieved=[_batch("completed", total=6, failed=0)],
        )

        result = _run_poll(conn, client)

        self.assertEqual(result, sorted(request_ids))
        self.assertEqual(conn.request_status, {rid: "completed" for rid in request_ids})
        self.assertEqual(
            sorted(cast(str, p["rid"]) for p in conn.full_page_insert_params), sorted(request_ids)
        )


if __name__ == "__main__":
    _ = unittest.main()
