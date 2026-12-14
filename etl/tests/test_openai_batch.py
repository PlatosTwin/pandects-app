# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
import json
import re
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import httpx
from dagster import AssetExecutionContext
from openai import APITimeoutError, BadRequestError, InternalServerError, OpenAI

from etl.utils.openai_batch import (
    create_responses_batch_once,
    extract_output_text_from_batch_body,
    poll_batch_until_terminal,
    read_openai_file_text,
)
from fakes import FakeLog, FakeOpenAIClient


class OpenAIBatchUtilsTests(unittest.TestCase):
    def test_poll_batch_logs_progress_counts_when_available(self) -> None:
        context = SimpleNamespace(log=FakeLog())
        client = FakeOpenAIClient(
            offer=("batches.retrieve",),
            retrieved=[
                SimpleNamespace(
                    id="batch-1",
                    status="in_progress",
                    request_counts=SimpleNamespace(total=10, completed=2, failed=1),
                ),
                SimpleNamespace(
                    id="batch-1",
                    status="completed",
                    request_counts=SimpleNamespace(total=10, completed=8, failed=2),
                ),
            ]
        )

        with patch("etl.utils.openai_batch.time.sleep", return_value=None):
            final = poll_batch_until_terminal(
                context=cast(
                    AssetExecutionContext,
                    cast(object, SimpleNamespace(log=context.log)),
                ),
                client=cast(OpenAI, cast(object, SimpleNamespace(batches=client.batches))),
                batch_id="batch-1",
                log_prefix="xml_verify_asset",
            )

        self.assertEqual(final.status, "completed")
        self.assertTrue(
            any(
                "status=in_progress; progress=3/10 (30%), completed=2, failed=1; sleeping 5s"
                in msg
                for msg in context.log.infos
            )
        )
        self.assertTrue(
            any(
                "terminal status=completed; progress=10/10 (100%), completed=8, failed=2"
                in msg
                for msg in context.log.infos
            )
        )

    def test_poll_batch_logs_terminal_without_request_counts(self) -> None:
        context = SimpleNamespace(log=FakeLog())
        client = FakeOpenAIClient(
            offer=("batches.retrieve",),
            retrieved=[
                SimpleNamespace(id="batch-2", status="in_progress"),
                SimpleNamespace(id="batch-2", status="failed"),
            ]
        )

        with patch("etl.utils.openai_batch.time.sleep", return_value=None):
            final = poll_batch_until_terminal(
                context=cast(
                    AssetExecutionContext,
                    cast(object, SimpleNamespace(log=context.log)),
                ),
                client=cast(OpenAI, cast(object, SimpleNamespace(batches=client.batches))),
                batch_id="batch-2",
                log_prefix="tx_metadata_asset (offline)",
            )

        self.assertEqual(final.status, "failed")
        self.assertTrue(
            any("status=in_progress; sleeping 5s" in msg for msg in context.log.infos)
        )
        self.assertTrue(
            any("terminal status=failed" in msg for msg in context.log.infos)
        )


class ExtractOutputTextTests(unittest.TestCase):
    def test_returns_first_text_of_first_message_block(self) -> None:
        body: dict[str, object] = {
            "output": [
                {"type": "reasoning", "content": [{"text": "ignored"}]},
                {"type": "web_search_call", "content": [{"text": "ignored too"}]},
                {
                    "type": "message",
                    "content": [{"type": "refusal"}, {"text": "first"}, {"text": "second"}],
                },
                {"type": "message", "content": [{"text": "later block"}]},
            ]
        }
        self.assertEqual(extract_output_text_from_batch_body(body), "first")

    def test_output_must_be_a_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "body.output to be a list, got NoneType"):
            _ = extract_output_text_from_batch_body({})
        with self.assertRaisesRegex(ValueError, "got dict"):
            _ = extract_output_text_from_batch_body({"output": {}})

    def test_output_needs_a_message_block(self) -> None:
        with self.assertRaisesRegex(ValueError, "No assistant message block"):
            _ = extract_output_text_from_batch_body({"output": [{"type": "reasoning"}]})

    def test_message_content_must_be_a_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "content to be a list, got str"):
            _ = extract_output_text_from_batch_body(
                {"output": [{"type": "message", "content": "text"}]}
            )

    def test_message_needs_text_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "no text content"):
            _ = extract_output_text_from_batch_body(
                {"output": [{"type": "message", "content": ["text", {"type": "refusal"}]}]}
            )

    def test_text_must_be_a_string(self) -> None:
        with self.assertRaisesRegex(ValueError, "text to be a string, got int"):
            _ = extract_output_text_from_batch_body(
                {"output": [{"type": "message", "content": [{"text": 5}]}]}
            )


class _BytesReader:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def read(self) -> object:
        return self._payload


class ReadOpenAIFileTextTests(unittest.TestCase):
    def test_calls_text_when_it_is_a_method(self) -> None:
        resp = SimpleNamespace(text=lambda: "from method", content=b"ignored")
        self.assertEqual(read_openai_file_text(resp), "from method")

    def test_uses_text_when_it_is_a_string(self) -> None:
        resp = SimpleNamespace(text="from attribute", content=b"ignored")
        self.assertEqual(read_openai_file_text(resp), "from attribute")

    def test_decodes_content_bytes(self) -> None:
        resp = SimpleNamespace(content="caf\u00e9".encode("utf-8"))
        self.assertEqual(read_openai_file_text(resp), "caf\u00e9")

    def test_decodes_read_bytes(self) -> None:
        self.assertEqual(read_openai_file_text(_BytesReader(b"from read")), "from read")

    def test_read_must_return_bytes(self) -> None:
        with self.assertRaisesRegex(TypeError, "read\\(\\) did not return bytes"):
            _ = read_openai_file_text(_BytesReader("not bytes"))

    def test_requires_a_readable_interface(self) -> None:
        with self.assertRaisesRegex(TypeError, "no text/content/read interface"):
            _ = read_openai_file_text(SimpleNamespace(content="not bytes"))

    def test_text_method_must_return_a_string(self) -> None:
        with self.assertRaisesRegex(TypeError, "Batch output text is not a string"):
            _ = read_openai_file_text(SimpleNamespace(text=lambda: b"bytes"))


_BATCH_JSON = {
    "id": "batch_abc",
    "object": "batch",
    "endpoint": "/v1/responses",
    "input_file_id": "file-in",
    "completion_window": "24h",
    "status": "validating",
    "created_at": 1,
}


def _sdk_client(handler: Callable[[httpx.Request], httpx.Response]) -> tuple[OpenAI, list[httpx.Request]]:
    """A real `openai.OpenAI` whose HTTP calls go to `handler`, never to the network."""
    sent: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return handler(request)

    client = OpenAI(
        api_key="test-key",
        base_url="http://openai.test/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(record)),
    )
    return client, sent


def _read_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("no response", request=request)


class CreateResponsesBatchOnceTests(unittest.TestCase):
    def setUp(self) -> None:
        sleep_patch = patch("openai._base_client.time.sleep", return_value=None)
        _ = sleep_patch.start()
        self.addCleanup(sleep_patch.stop)

    def test_sdk_default_retries_a_timed_out_create_without_an_idempotency_key(self) -> None:
        # The defect the helper exists for: the plain SDK call sends the create
        # three times, and no request carries an idempotency key.
        client, sent = _sdk_client(_read_timeout)
        with self.assertRaises(APITimeoutError):
            _ = client.batches.create(
                input_file_id="file-in", endpoint="/v1/responses", completion_window="24h"
            )
        self.assertEqual(len(sent), 3)
        for request in sent:
            self.assertNotIn("idempotency-key", {k.lower() for k in request.headers})

    def test_timed_out_create_is_sent_once_and_names_the_input_file(self) -> None:
        client, sent = _sdk_client(_read_timeout)
        with self.assertRaises(APITimeoutError) as raised:
            _ = create_responses_batch_once(client, input_file_id="file-in", completion_window="24h")
        self.assertEqual(len(sent), 1)
        self.assertIn("input_file_id=file-in", "\n".join(getattr(raised.exception, "__notes__", [])))

    def test_server_error_on_create_is_sent_once(self) -> None:
        client, sent = _sdk_client(lambda _request: httpx.Response(500, json={"error": {"message": "boom"}}))
        with self.assertRaises(InternalServerError) as raised:
            _ = create_responses_batch_once(client, input_file_id="file-in", completion_window="24h")
        self.assertEqual(len(sent), 1)
        self.assertIn("input_file_id=file-in", "\n".join(getattr(raised.exception, "__notes__", [])))

    def test_rejected_create_carries_no_maybe_created_note(self) -> None:
        client, sent = _sdk_client(lambda _request: httpx.Response(400, json={"error": {"message": "bad"}}))
        with self.assertRaises(BadRequestError) as raised:
            _ = create_responses_batch_once(client, input_file_id="file-in", completion_window="24h")
        self.assertEqual(len(sent), 1)
        self.assertEqual(getattr(raised.exception, "__notes__", []), [])

    def test_success_sends_the_same_request_and_returns_the_batch(self) -> None:
        client, sent = _sdk_client(lambda _request: httpx.Response(200, json=_BATCH_JSON))
        batch = create_responses_batch_once(client, input_file_id="file-in", completion_window="24h")
        self.assertEqual(batch.id, "batch_abc")
        self.assertEqual(batch.status, "validating")
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].method, "POST")
        self.assertEqual(sent[0].url.path, "/v1/batches")
        self.assertEqual(
            json.loads(sent[0].content),
            {"input_file_id": "file-in", "endpoint": "/v1/responses", "completion_window": "24h"},
        )
        # The caller's client keeps its own retry setting for every other call.
        self.assertEqual(client.max_retries, 2)


class BatchCreateCallSiteTests(unittest.TestCase):
    def test_no_etl_code_calls_batches_create_directly(self) -> None:
        src = Path(__file__).resolve().parents[1] / "src" / "etl"
        helper = src / "utils" / "openai_batch.py"
        direct_calls: list[str] = []
        for path in sorted(src.rglob("*.py")):
            if path == helper:
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if re.search(r"batches\s*\.\s*create\s*\(", line):
                    direct_calls.append(f"{path.relative_to(src)}:{lineno}")
        self.assertEqual(
            direct_calls,
            [],
            "Create OpenAI batches through create_responses_batch_once, which turns off SDK retries.",
        )


if __name__ == "__main__":
    _ = unittest.main()
