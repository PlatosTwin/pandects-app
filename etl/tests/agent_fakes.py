"""Fakes for the `etl.agent` tests: a runtime whose database is a `RecordingConnection`.

The file name does not match `test*.py`, so `unittest discover` does not collect it.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Generic, TypeVar, cast

from etl.agent.runtime import AgentContext, Runtime
from etl.defs.resources import DBResource, PipelineConfig

ConnT = TypeVar("ConnT")


class AgentFakeEngine(Generic[ConnT]):
    """An engine whose `connect()` and `begin()` both yield one connection."""

    def __init__(self, conn: ConnT) -> None:
        self.conn: ConnT = conn

    @contextmanager
    def connect(self) -> Generator[ConnT]:
        yield self.conn

    @contextmanager
    def begin(self) -> Generator[ConnT]:
        yield self.conn


class AgentFakeDB(Generic[ConnT]):
    def __init__(self, conn: ConnT, *, database: str = "pdx") -> None:
        self.database: str = database
        self._engine: AgentFakeEngine[ConnT] = AgentFakeEngine(conn)

    def get_engine(self) -> AgentFakeEngine[ConnT]:
        return self._engine


def fake_runtime(conn: object, *, name: str = "test") -> Runtime:
    """A runtime on a fake connection, with the repo's default pipeline config."""
    import logging

    log = logging.getLogger("etl.agent.test")
    log.addHandler(logging.NullHandler())
    log.propagate = False
    return Runtime(
        db=cast(DBResource, cast(object, AgentFakeDB(conn))),
        pipeline_config=PipelineConfig(),
        context=AgentContext(name, log=log),
    )
