import unittest

from etl.domain.c_tagging import TaggedOutput, TaggingRow, tag
from etl.domain.protocols import LoggerProtocol


class _Logger:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, msg: str) -> None:
        self.messages.append(msg)


class _Context:
    def __init__(self) -> None:
        self.logger: _Logger = _Logger()
        self.log: LoggerProtocol = self.logger


class _FakeModel:
    def __init__(self, drop_last: bool = False) -> None:
        self.drop_last: bool = drop_last

    def label(self, texts: list[str]) -> list[TaggedOutput]:
        outputs: list[TaggedOutput] = [
            {"tagged": f"<tagged>{text}</tagged>", "low_count": 0, "spans": [], "tokens": []}
            for text in texts
        ]
        return outputs[:-1] if self.drop_last else outputs


def _rows() -> list[TaggingRow]:
    return [
        {"page_uuid": "page-1", "processed_page_content": "first page"},
        {"page_uuid": "page-2", "processed_page_content": "second page"},
    ]


class TagTests(unittest.TestCase):
    def test_tag_pairs_each_page_with_its_model_output(self) -> None:
        result = tag(_rows(), _FakeModel(), _Context())

        self.assertEqual([r.page_uuid for r in result], ["page-1", "page-2"])
        self.assertEqual(result[1].tagged_text, "<tagged>second page</tagged>")

    def test_tag_raises_when_model_returns_fewer_outputs_than_pages(self) -> None:
        with self.assertRaises(ValueError):
            _ = tag(_rows(), _FakeModel(drop_last=True), _Context())

    def test_tag_skips_pages_over_the_word_limit(self) -> None:
        rows = _rows() + [
            {"page_uuid": "page-long", "processed_page_content": "word " * 4097}
        ]
        context = _Context()

        result = tag(rows, _FakeModel(), context)

        self.assertEqual([r.page_uuid for r in result], ["page-1", "page-2"])
        self.assertEqual(context.logger.messages, ["Skipping page page-long because it is too long"])


if __name__ == "__main__":
    _ = unittest.main()
