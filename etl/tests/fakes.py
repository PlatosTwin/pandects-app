"""Fakes shared by the ETL unit tests: a SQLAlchemy connection, result, engine
and DB resource, a Dagster log, and the parts of the OpenAI client that the
batch assets use.

The file name does not match `test*.py`, so `unittest discover` does not
collect it. Test modules import it as `from fakes import ...`.
`tests/__init__.py` puts this folder on `sys.path` for runs such as
`python -m unittest tests.test_x`.
"""

from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Generic, Literal, TypeVar, cast


def _first_column(row: object) -> object:
    if isinstance(row, Mapping):
        return next(iter(cast(Mapping[object, object], row).values()), None)
    if isinstance(row, tuple):
        values = cast(tuple[object, ...], row)
        return values[0] if values else None
    raise AssertionError(f"scalar access needs a mapping or tuple row, got {row!r}")


@dataclass(frozen=True)
class ResultSpec:
    """The parts of a SQLAlchemy result that a test's fake offers.

    The spec is nested because some old hand-written fakes offered different
    methods on the object that `mappings()` or `scalars()` returned. The old
    f_xml verify fake had no `fetchall` on the result itself, and its
    `mappings()` returned an object with only `fetchall`; a flat set could not
    say both. The old ai_repair_targeting `scalars()` likewise offered only `all`.

    `methods` names the result methods the code under test may call, and
    "rowcount" or "lastrowid" if it may read those attributes. Any other access raises
    AssertionError, as the attribute would have been missing on a hand-written
    fake. `mappings` and `scalars` give the spec of the result those methods
    return; None means the same spec (the method returns an equivalent result).
    """

    methods: frozenset[str]
    mappings: "ResultSpec | None" = None
    scalars: "ResultSpec | None" = None


def result_spec(
    *methods: str, mappings: ResultSpec | None = None, scalars: ResultSpec | None = None
) -> ResultSpec:
    return ResultSpec(frozenset(methods), mappings=mappings, scalars=scalars)


class FakeResult:
    """Stands in for a SQLAlchemy `Result`: the rows a statement returns and its rowcount.

    `mappings()` returns a result with the same rows, so give mapping rows
    (dicts) when the code reads columns by name. The scalar methods read the
    first column of each row. With a `spec`, only the methods it names work.
    """

    def __init__(
        self,
        rows: Sequence[object] = (),
        *,
        rowcount: int = 0,
        lastrowid: int | None = None,
        spec: ResultSpec | None = None,
    ) -> None:
        self.rows: list[object] = list(rows)
        self._rowcount: int = rowcount
        self._lastrowid: int | None = lastrowid
        self.spec: ResultSpec | None = spec

    def _check(self, name: str) -> None:
        if self.spec is not None and name not in self.spec.methods:
            raise AssertionError(
                f"The code under test used result.{name}, which this test's fake does not offer"
            )

    def with_spec(self, spec: ResultSpec) -> "FakeResult":
        return FakeResult(self.rows, rowcount=self._rowcount, lastrowid=self._lastrowid, spec=spec)

    def _child_spec(self, child: ResultSpec | None) -> ResultSpec | None:
        return child if child is not None else self.spec

    @property
    def rowcount(self) -> int:
        self._check("rowcount")
        return self._rowcount

    @property
    def lastrowid(self) -> int | None:
        self._check("lastrowid")
        return self._lastrowid

    def mappings(self) -> "FakeResult":
        self._check("mappings")
        spec = self._child_spec(self.spec.mappings if self.spec else None)
        return FakeResult(self.rows, rowcount=self._rowcount, lastrowid=self._lastrowid, spec=spec)

    def fetchall(self) -> list[object]:
        self._check("fetchall")
        return list(self.rows)

    def all(self) -> list[object]:
        self._check("all")
        return list(self.rows)

    def first(self) -> object | None:
        self._check("first")
        return self.rows[0] if self.rows else None

    def scalars(self) -> "FakeResult":
        self._check("scalars")
        spec = self._child_spec(self.spec.scalars if self.spec else None)
        return FakeResult([_first_column(row) for row in self.rows], spec=spec)

    def scalar(self) -> object | None:
        self._check("scalar")
        return _first_column(self.rows[0]) if self.rows else None

    def scalar_one_or_none(self) -> object | None:
        self._check("scalar_one_or_none")
        if len(self.rows) > 1:
            raise AssertionError(f"scalar_one_or_none() needs at most one row, got {len(self.rows)}")
        return _first_column(self.rows[0]) if self.rows else None

    def scalar_one(self) -> object:
        self._check("scalar_one")
        if len(self.rows) != 1:
            raise AssertionError(f"scalar_one() needs exactly one row, got {len(self.rows)}")
        return _first_column(self.rows[0])


Responder = Callable[[str, object], FakeResult | None]


class RecordingConnection:
    """Records every statement and answers it with `respond(sql, params)`.

    Pass a responder function, or subclass and override `respond`. A
    responder that returns None marks the SQL as unexpected, and `execute`
    raises AssertionError. A test that accepts any other statement returns
    `FakeResult()` for it.

    `require_params=True` makes a statement run without params fail the
    test. `result_spec` limits every result that has no spec of its own to
    the methods the spec names.
    """

    def __init__(
        self,
        respond: Responder | None = None,
        *,
        require_params: bool = False,
        result_spec: ResultSpec | None = None,
    ) -> None:
        self._responder: Responder | None = respond
        self.require_params: bool = require_params
        self.result_spec: ResultSpec | None = result_spec
        # Params are a dict for one statement and a list of dicts for
        # executemany; tests index into them directly, so they stay untyped.
        self.executed: list[tuple[str, Any]] = []  # pyright: ignore[reportExplicitAny]

    def respond(self, sql: str, params: object) -> FakeResult | None:
        if self._responder is None:
            return None
        return self._responder(sql, params)

    def execute(self, statement: object, params: object = None) -> FakeResult:
        sql = str(statement)
        self.executed.append((sql, params))
        if self.require_params and params is None:
            raise AssertionError(f"Statement run without params in test: {sql}")
        result = self.respond(sql, params)
        if result is None:
            raise AssertionError(f"Unexpected SQL in test: {sql}")
        if result.spec is None and self.result_spec is not None:
            return result.with_spec(self.result_spec)
        return result

    @property
    def executed_sql(self) -> list[str]:
        return [entry[0] for entry in self.executed]


ConnT = TypeVar("ConnT")


class FakeEngine(Generic[ConnT]):
    """Stands in for a SQLAlchemy `Engine` whose transactions all use one connection."""

    def __init__(self, conn: ConnT) -> None:
        self.conn: ConnT = conn

    @contextmanager
    def begin(self) -> Generator[ConnT]:
        yield self.conn


class FakeDB(Generic[ConnT]):
    """Stands in for `DBResource`: a schema name and one engine."""

    def __init__(self, conn: ConnT, *, database: str = "pdx") -> None:
        self.database: str = database
        self._engine: FakeEngine[ConnT] = FakeEngine(conn)

    def get_engine(self) -> FakeEngine[ConnT]:
        return self._engine


LogLevel = Literal["debug", "info", "warning", "error", "exception"]


class FakeLog:
    """Stands in for a Dagster log. It records messages after %-formatting,
    by level and, in `messages`, all levels in call order.

    Only the levels in `allow` work; a call at any other level raises
    AssertionError, so an unexpected warning or error fails the test.
    """

    def __init__(self, *, allow: Collection[LogLevel] = ("info",)) -> None:
        self.allow: frozenset[str] = frozenset(allow)
        self.messages: list[str] = []
        self.debugs: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []

    def _record(self, level: LogLevel, into: list[str], msg: str, args: tuple[object, ...]) -> None:
        text = msg % args if args else msg
        if level not in self.allow:
            raise AssertionError(f"Unexpected log.{level} in test: {text}")
        into.append(text)
        self.messages.append(text)

    def debug(self, msg: str, *args: object) -> None:
        self._record("debug", self.debugs, msg, args)

    def info(self, msg: str, *args: object) -> None:
        self._record("info", self.infos, msg, args)

    def warning(self, msg: str, *args: object) -> None:
        self._record("warning", self.warnings, msg, args)

    def error(self, msg: str, *args: object) -> None:
        self._record("error", self.errors, msg, args)

    def exception(self, msg: str, *args: object) -> None:
        self._record("exception", self.errors, msg, args)


OpenAIMethod = Literal["files.create", "files.content", "batches.create", "batches.retrieve"]


def _check_offer(offer: frozenset[str] | None, name: str) -> None:
    if offer is not None and name not in offer:
        raise AssertionError(f"The code under test called client.{name}, which this test's fake does not offer")


class FakeOpenAIFiles:
    def __init__(
        self, output_text: str, *, offer: frozenset[str] | None = None, text_as_method: bool = False
    ) -> None:
        self.output_text: str = output_text
        self._offer: frozenset[str] | None = offer
        self._text_as_method: bool = text_as_method
        self.created: list[dict[str, object]] = []
        self.content_ids: list[str] = []

    def create(self, *, purpose: str, file: object) -> SimpleNamespace:
        _check_offer(self._offer, "files.create")
        self.created.append({"purpose": purpose, "file": file})
        return SimpleNamespace(id=f"file-{len(self.created)}")

    def content(self, file_id: str) -> SimpleNamespace:
        _check_offer(self._offer, "files.content")
        self.content_ids.append(file_id)
        if self._text_as_method:
            output_text = self.output_text
            return SimpleNamespace(text=lambda: output_text)
        return SimpleNamespace(text=self.output_text)


class FakeOpenAIBatches:
    def __init__(self, retrieved: Sequence[object], *, offer: frozenset[str] | None = None) -> None:
        self._retrieved: list[object] = list(retrieved)
        self._offer: frozenset[str] | None = offer
        self.created: list[dict[str, object]] = []
        self.retrieved_ids: list[str] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        _check_offer(self._offer, "batches.create")
        self.created.append(dict(kwargs))
        return SimpleNamespace(
            id=f"batch-{len(self.created)}",
            status="in_progress",
            input_file_id=kwargs.get("input_file_id"),
            output_file_id=f"file-out-{len(self.created)}",
            error_file_id=None,
        )

    def retrieve(self, batch_id: str) -> object:
        _check_offer(self._offer, "batches.retrieve")
        if len(self.retrieved_ids) >= len(self._retrieved):
            raise AssertionError(
                f"batches.retrieve({batch_id!r}) called more often than the test expects"
            )
        self.retrieved_ids.append(batch_id)
        return self._retrieved[len(self.retrieved_ids) - 1]


class FakeOpenAIShell:
    """Stands in for `openai.OpenAI` with a test's own `files` and `batches`
    fakes. `with_options()` records its options and returns the same object,
    as the batch create helper calls `client.with_options(max_retries=0)`.
    """

    def __init__(self, *, files: object, batches: object) -> None:
        self.files: object = files
        self.batches: object = batches
        self.with_options_calls: list[dict[str, object]] = []

    def with_options(self, **options: object) -> "FakeOpenAIShell":
        self.with_options_calls.append(dict(options))
        return self


class FakeOpenAIClient:
    """Stands in for `openai.OpenAI` in the batch assets.

    `files.content()` returns `output_text` for every file id, as a `text`
    attribute (the SDK's form) or, with `text_as_method=True`, a `text()`
    method. `batches.retrieve()` returns the `retrieved` objects in order,
    one per call, and raises AssertionError when they run out. With `offer`,
    only the named client methods work.
    """

    def __init__(
        self,
        *,
        output_text: str = "",
        retrieved: Sequence[object] = (),
        offer: Collection[OpenAIMethod] | None = None,
        text_as_method: bool = False,
    ) -> None:
        offered = frozenset(offer) if offer is not None else None
        self.files: FakeOpenAIFiles = FakeOpenAIFiles(
            output_text, offer=offered, text_as_method=text_as_method
        )
        self.batches: FakeOpenAIBatches = FakeOpenAIBatches(retrieved, offer=offered)
        self.with_options_calls: list[dict[str, object]] = []

    def with_options(self, **options: object) -> "FakeOpenAIClient":
        self.with_options_calls.append(dict(options))
        return self
