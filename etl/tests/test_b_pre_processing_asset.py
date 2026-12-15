# pyright: reportPrivateUsage=false
import unittest
from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext
from sqlalchemy.exc import IntegrityError, OperationalError

from etl.defs.b_pre_processing_asset import (
    _run_pre_processing_from_scratch,
    pre_processing_asset,
)
from etl.defs.resources import (
    ClassifierModel,
    DBResource,
    PipelineConfig,
    PreProcessingMode,
    QueueRunMode,
    ReviewModel,
)
from etl.domain.b_pre_processing import PageMetadata
from fakes import FakeLog, FakeResult, RecordingConnection

_MODULE = "etl.defs.b_pre_processing_asset"


class _TxEngine:
    """An engine whose transactions share one connection and record when they open."""

    def __init__(self, conn: RecordingConnection) -> None:
        self.conn: RecordingConnection = conn
        self.in_transaction: bool = False
        self.transactions: int = 0

    @contextmanager
    def begin(self) -> Generator[RecordingConnection]:
        self.transactions += 1
        self.in_transaction = True
        try:
            yield self.conn
        finally:
            self.in_transaction = False


class _TxDB:
    def __init__(self, conn: RecordingConnection) -> None:
        self.database: str = "pdx"
        self.engine: _TxEngine = _TxEngine(conn)

    def get_engine(self) -> _TxEngine:
        return self.engine


def _models() -> tuple[ClassifierModel, ReviewModel]:
    classifier = SimpleNamespace(model=lambda: object())
    review = SimpleNamespace(model=lambda page_classifier: object())  # pyright: ignore[reportUnknownLambdaType]
    return (
        cast(ClassifierModel, cast(object, classifier)),
        cast(ReviewModel, cast(object, review)),
    )


def _from_scratch_conn() -> RecordingConnection:
    def respond(sql: str, _params: object) -> FakeResult | None:
        if "SELECT agreement_uuid, url" in sql:
            return FakeResult([("a1", "https://www.sec.gov/Archives/edgar/data/1/2/ex2.htm")])
        if "SET paginated" in sql:
            return FakeResult()
        if "agreement_uuid" in sql:
            # The pre-processing queue query.
            return FakeResult([("a1",)])
        return None

    return RecordingConnection(respond)


def _cleanup_conn() -> RecordingConnection:
    page_row = (
        "a1", "p1", "<p>Text</p>", 0, False, True, None, None, None,
        None, None, None, None, None, None, None, None,
    )
    calls = {"pages": 0}

    def respond(sql: str, _params: object) -> FakeResult | None:
        if "agreement_batch" in sql:
            calls["pages"] += 1
            return FakeResult([page_row] if calls["pages"] == 1 else [])
        return None

    return RecordingConnection(respond)


def _page(agreement_uuid: str = "a1") -> PageMetadata:
    return PageMetadata(agreement_uuid=agreement_uuid, page_order=0, page_uuid="p1")


class PreProcessingErrorTests(unittest.TestCase):
    def test_from_scratch_write_error_keeps_its_type(self) -> None:
        db = _TxDB(_from_scratch_conn())
        log = FakeLog(allow=("info", "exception"))
        classifier, review = _models()
        error = IntegrityError("INSERT INTO pdx.pages", {}, Exception("duplicate"))
        with (
            patch(f"{_MODULE}.pre_process", return_value=([_page()], {"a1": True})),
            patch(f"{_MODULE}.insert_or_update_pages_by_order", side_effect=error),
        ):
            with self.assertRaises(IntegrityError) as caught:
                _ = _run_pre_processing_from_scratch(
                    cast(AssetExecutionContext, cast(object, SimpleNamespace(log=log))),
                    db=cast(DBResource, cast(object, db)),
                    pipeline_config=PipelineConfig(),
                    classifier_model=classifier,
                    review_model=review,
                    target_agreement_uuids=["a1"],
                    log_prefix="test",
                )
        self.assertIs(caught.exception, error)
        self.assertEqual(log.errors, ["test: error upserting pages"])

    def test_cleanup_write_error_keeps_its_type(self) -> None:
        db = _TxDB(_cleanup_conn())
        log = FakeLog(allow=("info", "exception"))
        classifier, review = _models()
        error = OperationalError("UPDATE pdx.pages", {}, Exception("lock wait timeout"))
        decorated = getattr(cast(object, pre_processing_asset.op.compute_fn), "decorated_fn")
        with (
            patch(f"{_MODULE}.run_pre_asset_gating"),
            patch(f"{_MODULE}.cleanup", return_value=[_page()]),
            patch(f"{_MODULE}.update_pages_by_uuid", side_effect=error),
        ):
            with self.assertRaises(OperationalError) as caught:
                decorated(
                    cast(AssetExecutionContext, cast(object, SimpleNamespace(log=log))),
                    db=cast(DBResource, cast(object, db)),
                    classifier_model=classifier,
                    review_model=review,
                    pipeline_config=PipelineConfig(pre_processing_mode=PreProcessingMode.CLEANUP),
                )
        self.assertIs(caught.exception, error)
        self.assertEqual(log.errors, ["Error upserting pages"])


def _drain_conn(batches: list[list[str]]) -> tuple[RecordingConnection, list[object]]:
    """Answer the unscoped queue query with each batch in turn, then nothing."""
    cursors: list[object] = []

    def respond(sql: str, params: object) -> FakeResult | None:
        if "SELECT agreement_uuid, url" in sql:
            uuids = cast(dict[str, list[str]], params)["uuids"]
            return FakeResult([(uuid, f"https://www.sec.gov/{uuid}.htm") for uuid in uuids])
        if "SET paginated" in sql:
            return FakeResult()
        if "last_uuid" in sql:
            cursors.append(cast(dict[str, object], params)["last_uuid"])
            batch = batches.pop(0) if batches else []
            return FakeResult([(uuid,) for uuid in batch])
        return None

    return RecordingConnection(respond), cursors


class PreProcessingTransactionTests(unittest.TestCase):
    def _run_from_scratch(
        self, db: _TxDB, *, scope: list[str] | None, config: PipelineConfig
    ) -> tuple[list[str], list[bool], list[int]]:
        """Run the from-scratch helper; record, per pre_process call, whether a
        transaction was open and how many had begun."""
        open_during_compute: list[bool] = []
        transactions_before: list[int] = []

        def fake_pre_process(
            _context: object, agreements: list[dict[str, str]], *_models: object
        ) -> tuple[list[PageMetadata], dict[str, bool]]:
            open_during_compute.append(db.engine.in_transaction)
            transactions_before.append(db.engine.transactions)
            uuids = [agreement["agreement_uuid"] for agreement in agreements]
            return [_page(uuid) for uuid in uuids], {uuid: True for uuid in uuids}

        classifier, review = _models()
        with (
            patch(f"{_MODULE}.pre_process", side_effect=fake_pre_process),
            patch(f"{_MODULE}.insert_or_update_pages_by_order") as insert_pages,
        ):
            processed = _run_pre_processing_from_scratch(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=FakeLog()))),
                db=cast(DBResource, cast(object, db)),
                pipeline_config=config,
                classifier_model=classifier,
                review_model=review,
                target_agreement_uuids=scope,
                log_prefix="test",
            )
        self.assertEqual(insert_pages.call_count, len(open_during_compute))
        return processed, open_during_compute, transactions_before

    def test_scoped_run_fetches_and_classifies_outside_a_transaction(self) -> None:
        db = _TxDB(_from_scratch_conn())

        processed, open_during_compute, transactions_before = self._run_from_scratch(
            db, scope=["a1"], config=PipelineConfig()
        )

        self.assertEqual(processed, ["a1"])
        self.assertEqual(open_during_compute, [False])
        # One read transaction before the compute step, one write transaction after it.
        self.assertEqual(transactions_before, [1])
        self.assertEqual(db.engine.transactions, 2)
        self.assertTrue(any("SET paginated" in sql for sql in db.engine.conn.executed_sql))

    def test_drain_run_moves_the_cursor_and_stops_on_an_empty_queue(self) -> None:
        conn, cursors = _drain_conn([["a1", "a2"], ["a3"]])
        db = _TxDB(conn)

        processed, open_during_compute, _ = self._run_from_scratch(
            db, scope=None, config=PipelineConfig(queue_run_mode=QueueRunMode.DRAIN)
        )

        self.assertEqual(processed, ["a1", "a2", "a3"])
        self.assertEqual(open_during_compute, [False, False])
        self.assertEqual(cursors, ["", "a2", "a3"])
        # Two batches of read and write, then one read that finds the queue empty.
        self.assertEqual(db.engine.transactions, 5)

    def test_single_batch_run_stops_after_one_batch(self) -> None:
        conn, cursors = _drain_conn([["a1"], ["a2"]])
        db = _TxDB(conn)

        processed, _, _ = self._run_from_scratch(db, scope=None, config=PipelineConfig())

        self.assertEqual(processed, ["a1"])
        self.assertEqual(cursors, [""])

    def test_cleanup_classifies_outside_a_transaction(self) -> None:
        db = _TxDB(_cleanup_conn())
        classifier, review = _models()
        open_during_compute: list[bool] = []

        def fake_cleanup(*_args: object) -> list[PageMetadata]:
            open_during_compute.append(db.engine.in_transaction)
            return [_page()]

        decorated = getattr(cast(object, pre_processing_asset.op.compute_fn), "decorated_fn")
        with (
            patch(f"{_MODULE}.run_pre_asset_gating"),
            patch(f"{_MODULE}.cleanup", side_effect=fake_cleanup),
            patch(f"{_MODULE}.update_pages_by_uuid") as update_pages,
        ):
            decorated(
                cast(AssetExecutionContext, cast(object, SimpleNamespace(log=FakeLog()))),
                db=cast(DBResource, cast(object, db)),
                classifier_model=classifier,
                review_model=review,
                pipeline_config=PipelineConfig(
                    pre_processing_mode=PreProcessingMode.CLEANUP,
                    queue_run_mode=QueueRunMode.DRAIN,
                ),
            )

        self.assertEqual(open_during_compute, [False])
        update_pages.assert_called_once()
        # Read and write for the batch, then one read that finds no pages.
        self.assertEqual(db.engine.transactions, 3)


if __name__ == "__main__":
    _ = unittest.main()
