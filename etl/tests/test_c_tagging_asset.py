# pyright: reportAny=false
import unittest
from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast

from dagster import AssetExecutionContext
from fakes import FakeLog, FakeResult, RecordingConnection

from etl.defs.c_tagging_asset import _run_tagging_for_agreements
from etl.defs.resources import DBResource, PipelineConfig, QueueRunMode, TaggingModel
from etl.domain.c_tagging import TaggedOutput


class _UpsertFailed(Exception):
    pass


class _TaggingConnection(RecordingConnection):
    """Answers the tagging queue, the page read and the tag insert.

    `queue_batches` gives the agreement uuids of each queue read in order.
    `pages_by_agreement` gives the untagged body pages of each agreement.
    """

    def __init__(
        self,
        *,
        queue_batches: list[list[str]],
        pages_by_agreement: dict[str, list[str]],
        insert_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.queue_batches: list[list[str]] = list(queue_batches)
        self.pages_by_agreement: dict[str, list[str]] = pages_by_agreement
        self.insert_error: Exception | None = insert_error
        self.inserted: list[dict[str, object]] = []

    def respond(self, sql: str, params: object) -> FakeResult | None:
        if "GROUP BY a.agreement_uuid" in sql:
            batch = self.queue_batches.pop(0) if self.queue_batches else []
            return FakeResult([(uuid,) for uuid in batch])
        if "p.processed_page_content IS NOT NULL" in sql:
            uuids = cast(dict[str, list[str]], params)["uuids"]
            return FakeResult(
                [
                    {
                        "agreement_uuid": uuid,
                        "page_uuid": page_uuid,
                        "processed_page_content": f"text of {page_uuid}",
                    }
                    for uuid in uuids
                    for page_uuid in self.pages_by_agreement.get(uuid, [])
                ]
            )
        if "INSERT INTO pdx.tagged_outputs" in sql:
            if self.insert_error is not None:
                raise self.insert_error
            self.inserted.extend(cast(list[dict[str, object]], params))
            return FakeResult()
        return None


class _TrackingEngine:
    """An engine that records when each transaction opens and closes."""

    def __init__(self, conn: _TaggingConnection) -> None:
        self.conn: _TaggingConnection = conn
        self.open: bool = False
        self.events: list[str] = []

    @contextmanager
    def begin(self) -> Generator[_TaggingConnection]:
        self.open = True
        self.events.append("begin")
        try:
            yield self.conn
        finally:
            self.open = False
            self.events.append("end")


class _TrackingDB:
    database: str = "pdx"

    def __init__(self, engine: _TrackingEngine) -> None:
        self.engine: _TrackingEngine = engine

    def get_engine(self) -> _TrackingEngine:
        return self.engine


class _FakeTagger:
    """A NER model stand-in that records whether a transaction was open."""

    def __init__(self, engine: _TrackingEngine) -> None:
        self.engine: _TrackingEngine = engine
        self.calls: list[list[str]] = []
        self.open_during_label: list[bool] = []

    def label(self, texts: list[str]) -> list[TaggedOutput]:
        self.calls.append(list(texts))
        self.open_during_label.append(self.engine.open)
        self.engine.events.append("label")
        return [
            {"tagged": f"<tag>{t}</tag>", "low_count": 0, "spans": [], "tokens": []}
            for t in texts
        ]


class RunTaggingForAgreementsTests(unittest.TestCase):
    def _run(
        self,
        conn: _TaggingConnection,
        *,
        target_agreement_uuids: list[str] | None,
        queue_run_mode: QueueRunMode = QueueRunMode.SINGLE_BATCH,
        log: FakeLog | None = None,
    ) -> tuple[list[str], _TrackingEngine, _FakeTagger]:
        engine = _TrackingEngine(conn)
        tagger = _FakeTagger(engine)
        context = SimpleNamespace(log=log or FakeLog())
        tagging_model = SimpleNamespace(model=lambda: tagger)
        result = _run_tagging_for_agreements(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, _TrackingDB(engine))),
            tagging_model=cast(TaggingModel, cast(object, tagging_model)),
            pipeline_config=PipelineConfig(
                tagging_agreement_batch_size=2, queue_run_mode=queue_run_mode
            ),
            target_agreement_uuids=target_agreement_uuids,
            log_prefix="test",
        )
        return result, engine, tagger

    def test_inference_runs_between_two_short_transactions(self) -> None:
        conn = _TaggingConnection(
            queue_batches=[["a1", "a2"]],
            pages_by_agreement={"a1": ["p1", "p2"], "a2": ["p3"]},
        )

        result, engine, tagger = self._run(conn, target_agreement_uuids=["a2", "a1"])

        self.assertEqual(result, ["a1", "a2"])
        self.assertEqual(tagger.open_during_label, [False])
        self.assertEqual(engine.events, ["begin", "end", "label", "begin", "end"])
        self.assertEqual([row["page_uuid"] for row in conn.inserted], ["p1", "p2", "p3"])
        self.assertEqual(conn.inserted[0]["tagged_text"], "<tag>text of p1</tag>")

    def test_insert_error_keeps_its_type_and_is_logged(self) -> None:
        conn = _TaggingConnection(
            queue_batches=[["a1"]],
            pages_by_agreement={"a1": ["p1"]},
            insert_error=_UpsertFailed("duplicate key"),
        )
        log = FakeLog(allow=("info", "exception"))

        with self.assertRaises(_UpsertFailed):
            _ = self._run(conn, target_agreement_uuids=["a1"], log=log)

        self.assertEqual(log.errors, ["test: error upserting tags"])

    def test_unscoped_single_batch_skips_batches_without_pages(self) -> None:
        conn = _TaggingConnection(
            queue_batches=[["a1", "a2"], ["a3"], ["a4"]],
            pages_by_agreement={"a3": ["p3"], "a4": ["p4"]},
        )

        result, _, tagger = self._run(conn, target_agreement_uuids=None)

        self.assertEqual(result, ["a3"])
        self.assertEqual(tagger.calls, [["text of p3"]])
        queue_params = [
            cast(dict[str, object], params)
            for sql, params in conn.executed
            if "GROUP BY a.agreement_uuid" in sql
        ]
        self.assertEqual(
            [params["last_uuid"] for params in queue_params], ["", "a2"]
        )

    def test_unscoped_drain_runs_until_the_queue_is_empty(self) -> None:
        conn = _TaggingConnection(
            queue_batches=[["a1"], ["a2"]],
            pages_by_agreement={"a1": ["p1"], "a2": ["p2"]},
        )

        result, _, tagger = self._run(
            conn, target_agreement_uuids=None, queue_run_mode=QueueRunMode.DRAIN
        )

        self.assertEqual(result, ["a1", "a2"])
        self.assertEqual(tagger.open_during_label, [False, False])

    def test_explicit_empty_scope_reads_nothing(self) -> None:
        conn = _TaggingConnection(queue_batches=[], pages_by_agreement={})

        result, engine, tagger = self._run(conn, target_agreement_uuids=[])

        self.assertEqual(result, [])
        self.assertEqual(engine.events, [])
        self.assertEqual(tagger.calls, [])


if __name__ == "__main__":
    _ = unittest.main()
