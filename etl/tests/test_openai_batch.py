# pyright: reportAny=false, reportExplicitAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
import ast
import importlib
import json
import unittest
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import openai
from dagster import AssetExecutionContext
from openai import (
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    ConflictError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from etl.utils.openai_batch import (
    COMPLETION_WINDOW,
    create_responses_batch_once,
    extract_output_text_from_batch_body,
    poll_batch_until_terminal,
    read_openai_file_text,
    submit_jsonl_batch,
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


# The SDK's own HTTP package: openai 3 sends requests through httpx2, openai 2
# through httpx. The mock transport and responses must come from that package.
_http: Any = importlib.import_module("httpx2" if int(openai.__version__.split(".")[0]) >= 3 else "httpx")

_BATCH_JSON = {
    "id": "batch_abc",
    "object": "batch",
    "endpoint": "/v1/responses",
    "input_file_id": "file-in",
    "completion_window": "24h",
    "status": "validating",
    "created_at": 1,
}


def _sdk_client(handler: Callable[[Any], Any]) -> tuple[OpenAI, list[Any]]:
    """A real `openai.OpenAI` whose HTTP calls go to `handler`, never to the network."""
    sent: list[Any] = []

    def record(request: Any) -> Any:
        sent.append(request)
        return handler(request)

    client = OpenAI(
        api_key="test-key",
        base_url="http://openai.test/v1",
        http_client=_http.Client(transport=_http.MockTransport(record)),
    )
    return client, sent


def _read_timeout(request: Any) -> Any:
    raise _http.ReadTimeout("no response", request=request)


def _responses(*responses: Any) -> Callable[[Any], Any]:
    """Answer each request with the next response in order."""
    queue = list(responses)

    def handler(_request: Any) -> Any:
        if not queue:
            raise AssertionError("more batch create requests than the test expects")
        return queue.pop(0)

    return handler


def _error(status: int, headers: dict[str, str] | None = None) -> Any:
    return _http.Response(status, json={"error": {"message": "no"}}, headers=headers)


def _notes(exc: BaseException) -> str:
    return "\n".join(getattr(exc, "__notes__", []))


class CreateResponsesBatchOnceTests(unittest.TestCase):
    def setUp(self) -> None:
        # The SDK's own retry sleep; only the plain-SDK test below reaches it.
        sleep_patch = patch("openai._base_client.time.sleep", return_value=None)
        _ = sleep_patch.start()
        self.addCleanup(sleep_patch.stop)
        self.waits: list[float] = []

    def _create(self, client: OpenAI) -> object:
        return create_responses_batch_once(
            client, input_file_id="file-in", completion_window="24h", sleep=self.waits.append
        )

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
            _ = self._create(client)
        self.assertEqual(len(sent), 1)
        self.assertEqual(self.waits, [])
        self.assertIn("input_file_id=file-in", _notes(raised.exception))

    def test_server_error_on_create_is_sent_once(self) -> None:
        client, sent = _sdk_client(_responses(_error(500), _error(500)))
        with self.assertRaises(InternalServerError) as raised:
            _ = self._create(client)
        self.assertEqual(len(sent), 1)
        self.assertEqual(self.waits, [])
        self.assertIn("input_file_id=file-in", _notes(raised.exception))

    def test_request_timeout_status_on_create_is_sent_once(self) -> None:
        client, sent = _sdk_client(_responses(_error(408), _error(408)))
        with self.assertRaises(APIStatusError) as raised:
            _ = self._create(client)
        self.assertEqual(raised.exception.status_code, 408)
        self.assertEqual(len(sent), 1)
        self.assertEqual(self.waits, [])
        self.assertIn("input_file_id=file-in", _notes(raised.exception))

    def test_rejected_create_carries_no_maybe_created_note(self) -> None:
        client, sent = _sdk_client(_responses(_error(400), _error(400)))
        with self.assertRaises(BadRequestError) as raised:
            _ = self._create(client)
        self.assertEqual(len(sent), 1)
        self.assertEqual(_notes(raised.exception), "")

    def test_rate_limited_create_is_retried_and_returns_the_batch(self) -> None:
        client, sent = _sdk_client(
            _responses(_error(429, {"retry-after-ms": "1500"}), _http.Response(200, json=_BATCH_JSON))
        )
        batch = self._create(client)
        self.assertEqual(getattr(batch, "id"), "batch_abc")
        self.assertEqual(len(sent), 2)
        self.assertEqual(self.waits, [1.5])

    def test_rate_limited_create_raises_after_the_bounded_retries(self) -> None:
        client, sent = _sdk_client(_responses(*(_error(429) for _ in range(5))))
        with self.assertRaises(RateLimitError) as raised:
            _ = self._create(client)
        self.assertEqual(len(sent), 3)
        self.assertEqual(self.waits, [2.0, 4.0])
        self.assertEqual(_notes(raised.exception), "")

    def test_conflict_on_create_is_retried_like_a_rate_limit(self) -> None:
        client, sent = _sdk_client(
            _responses(_error(409, {"retry-after": "3"}), _http.Response(200, json=_BATCH_JSON))
        )
        _ = self._create(client)
        self.assertEqual(len(sent), 2)
        self.assertEqual(self.waits, [3.0])

        client, sent = _sdk_client(_responses(*(_error(409) for _ in range(5))))
        self.waits.clear()
        with self.assertRaises(ConflictError):
            _ = self._create(client)
        self.assertEqual(len(sent), 3)

    def test_retry_wait_is_capped(self) -> None:
        client, _sent = _sdk_client(
            _responses(_error(429, {"retry-after": "3600"}), _http.Response(200, json=_BATCH_JSON))
        )
        _ = self._create(client)
        self.assertEqual(self.waits, [60.0])

    def test_success_sends_the_same_request_and_returns_the_batch(self) -> None:
        client, sent = _sdk_client(_responses(_http.Response(200, json=_BATCH_JSON)))
        batch = self._create(client)
        self.assertEqual(getattr(batch, "id"), "batch_abc")
        self.assertEqual(getattr(batch, "status"), "validating")
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0].method, "POST")
        self.assertEqual(sent[0].url.path, "/v1/batches")
        self.assertEqual(
            json.loads(sent[0].content),
            {"input_file_id": "file-in", "endpoint": "/v1/responses", "completion_window": "24h"},
        )
        # The caller's client keeps its own retry setting for every other call.
        self.assertEqual(client.max_retries, 2)


_FILE_JSON = {
    "id": "file-in",
    "object": "file",
    "bytes": 1,
    "created_at": 1,
    "filename": "requests.jsonl",
    "purpose": "batch",
    "status": "processed",
}

_REQUEST_LINES = [
    {"custom_id": "a", "method": "POST", "url": "/v1/responses", "body": {"model": "m", "input": "café § 1"}},
    {"custom_id": "b", "method": "POST", "url": "/v1/responses", "body": {"model": "m", "input": "x"}},
]

# The upload body the assets built by hand before submit_jsonl_batch existed.
_EXPECTED_JSONL = (
    '{"custom_id": "a", "method": "POST", "url": "/v1/responses", "body": {"model": "m", "input": "café § 1"}}\n'
    + '{"custom_id": "b", "method": "POST", "url": "/v1/responses", "body": {"model": "m", "input": "x"}}\n'
).encode("utf-8")


class SubmitJsonlBatchTests(unittest.TestCase):
    def test_completion_window_is_24h(self) -> None:
        self.assertEqual(COMPLETION_WINDOW, "24h")

    def test_uploads_the_lines_as_utf8_jsonl_and_creates_one_batch(self) -> None:
        client = FakeOpenAIClient(offer=("files.create", "batches.create"))
        input_file, batch = submit_jsonl_batch(
            cast(OpenAI, cast(object, client)), _REQUEST_LINES, filename="requests.jsonl"
        )
        self.assertEqual(len(client.files.created), 1)
        upload = client.files.created[0]
        self.assertEqual(upload["purpose"], "batch")
        upload_file = cast(Any, upload["file"])
        self.assertEqual(upload_file.name, "requests.jsonl")
        self.assertEqual(upload_file.getvalue(), _EXPECTED_JSONL)
        self.assertEqual(
            client.batches.created,
            [{"input_file_id": "file-1", "endpoint": "/v1/responses", "completion_window": "24h"}],
        )
        self.assertEqual(client.with_options_calls, [{"max_retries": 0}])
        self.assertEqual(getattr(input_file, "id"), "file-1")
        self.assertEqual(getattr(batch, "id"), "batch-1")

    def test_sends_the_same_http_requests_as_before(self) -> None:
        client, sent = _sdk_client(
            _responses(_http.Response(200, json=_FILE_JSON), _http.Response(200, json=_BATCH_JSON))
        )
        input_file, batch = submit_jsonl_batch(client, _REQUEST_LINES, filename="requests.jsonl")
        self.assertEqual(getattr(input_file, "id"), "file-in")
        self.assertEqual(getattr(batch, "id"), "batch_abc")
        self.assertEqual([r.url.path for r in sent], ["/v1/files", "/v1/batches"])
        upload = sent[0].read()
        self.assertIn(b'filename="requests.jsonl"', upload)
        self.assertIn(b"\r\n\r\n" + _EXPECTED_JSONL + b"\r\n", upload)
        self.assertEqual(
            json.loads(sent[1].content),
            {"input_file_id": "file-in", "endpoint": "/v1/responses", "completion_window": "24h"},
        )

    def test_rejected_create_is_retried_through_the_given_sleep(self) -> None:
        client, sent = _sdk_client(
            _responses(
                _http.Response(200, json=_FILE_JSON),
                _error(429, {"retry-after": "2"}),
                _http.Response(200, json=_BATCH_JSON),
            )
        )
        waits: list[float] = []
        _, batch = submit_jsonl_batch(client, _REQUEST_LINES, filename="requests.jsonl", sleep=waits.append)
        self.assertEqual(getattr(batch, "id"), "batch_abc")
        self.assertEqual([r.url.path for r in sent], ["/v1/files", "/v1/batches", "/v1/batches"])
        self.assertEqual(waits, [2.0])


_RESPONSE_WRAPPERS = ("with_raw_response", "with_streaming_response")


def _direct_batch_create_lines(source: str) -> list[int]:
    """Lines that call `.create` on a `batches` resource or alias `.batches`."""
    found: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create":
            owner = node.func.value
            if isinstance(owner, ast.Attribute) and owner.attr in _RESPONSE_WRAPPERS:
                owner = owner.value
            if isinstance(owner, ast.Attribute) and owner.attr == "batches":
                found.append(node.lineno)
        value: ast.expr | None = None
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            value = node.value
        if isinstance(value, ast.Attribute) and value.attr == "batches":
            found.append(value.lineno)
    return sorted(found)


class BatchCreateCallSiteTests(unittest.TestCase):
    def test_scan_finds_each_form_of_direct_create(self) -> None:
        self.assertEqual(_direct_batch_create_lines("client.batches.create(input_file_id='f')\n"), [1])
        split = "batch = (\n    client.batches\n    .create(input_file_id='f')\n)\n"
        self.assertEqual(_direct_batch_create_lines(split), [2])
        self.assertEqual(_direct_batch_create_lines("b = client.batches\nb.create(input_file_id='f')\n"), [1])
        self.assertEqual(
            _direct_batch_create_lines("client.batches.with_raw_response.create(input_file_id='f')\n"), [1]
        )
        self.assertEqual(
            _direct_batch_create_lines("client.batches.with_streaming_response.create(input_file_id='f')\n"),
            [1],
        )
        self.assertEqual(_direct_batch_create_lines("client.files.create(purpose='batch', file=f)\n"), [])
        self.assertEqual(_direct_batch_create_lines("client.batches.retrieve('b')\n"), [])

    def test_no_etl_code_calls_batches_create_directly(self) -> None:
        src = Path(__file__).resolve().parents[1] / "src" / "etl"
        helper = src / "utils" / "openai_batch.py"
        direct_calls = [
            f"{path.relative_to(src)}:{lineno}"
            for path in sorted(src.rglob("*.py"))
            if path != helper
            for lineno in _direct_batch_create_lines(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual(
            direct_calls,
            [],
            "Create OpenAI batches through create_responses_batch_once, which controls retries.",
        )


if __name__ == "__main__":
    _ = unittest.main()
