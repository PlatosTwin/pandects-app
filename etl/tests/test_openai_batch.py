# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext
from openai import OpenAI

from etl.utils.openai_batch import (
    extract_output_text_from_batch_body,
    poll_batch_until_terminal,
    read_openai_file_text,
)


class _FakeLog:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, msg: str) -> None:
        self.messages.append(msg)


class _FakeContext:
    def __init__(self) -> None:
        self.log = _FakeLog()


class _FakeBatches:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = responses
        self._idx = 0

    def retrieve(self, _batch_id: str) -> SimpleNamespace:
        response = self._responses[self._idx]
        self._idx += 1
        return response


class _FakeClient:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.batches = _FakeBatches(responses)


class OpenAIBatchUtilsTests(unittest.TestCase):
    def test_poll_batch_logs_progress_counts_when_available(self) -> None:
        context = _FakeContext()
        client = _FakeClient(
            [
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
                for msg in context.log.messages
            )
        )
        self.assertTrue(
            any(
                "terminal status=completed; progress=10/10 (100%), completed=8, failed=2"
                in msg
                for msg in context.log.messages
            )
        )

    def test_poll_batch_logs_terminal_without_request_counts(self) -> None:
        context = _FakeContext()
        client = _FakeClient(
            [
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
            any("status=in_progress; sleeping 5s" in msg for msg in context.log.messages)
        )
        self.assertTrue(
            any("terminal status=failed" in msg for msg in context.log.messages)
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


if __name__ == "__main__":
    _ = unittest.main()
