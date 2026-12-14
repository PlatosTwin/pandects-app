"""Fakes shared by the ETL unit tests: a SQLAlchemy connection, result, engine
and DB resource, a Dagster log, and the parts of the OpenAI client that the
batch assets use.

The file name does not match `test*.py`, so `unittest discover` does not
collect it. Test modules import it as `from fakes import ...`.
`tests/__init__.py` puts this folder on `sys.path` for runs such as
`python -m unittest tests.test_x`.
"""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Generic, TypeVar, cast


def _first_column(row: object) -> object:
    if isinstance(row, Mapping):
        return next(iter(cast(Mapping[object, object], row).values()), None)
    if isinstance(row, tuple):
        values = cast(tuple[object, ...], row)
        return values[0] if values else None
    raise AssertionError(f"scalar access needs a mapping or tuple row, got {row!r}")


class FakeResult:
    """Stands in for a SQLAlchemy `Result`: the rows a statement returns and its rowcount.

    `mappings()` returns the same result, so give mapping rows (dicts) when
    the code reads columns by name. The scalar methods read the first column
    of each row.
    """

    def __init__(self, rows: Sequence[object] = (), *, rowcount: int = 0) -> None:
        self.rows: list[object] = list(rows)
        self.rowcount: int = rowcount

    def mappings(self) -> "FakeResult":
        return self

    def fetchall(self) -> list[object]:
        return list(self.rows)

    def all(self) -> list[object]:
        return list(self.rows)

    def first(self) -> object | None:
        return self.rows[0] if self.rows else None

    def scalars(self) -> "FakeResult":
        return FakeResult([_first_column(row) for row in self.rows])

    def scalar(self) -> object | None:
        return _first_column(self.rows[0]) if self.rows else None

    def scalar_one(self) -> object:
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
    """

    def __init__(self, respond: Responder | None = None) -> None:
        self._responder: Responder | None = respond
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
        result = self.respond(sql, params)
        if result is None:
            raise AssertionError(f"Unexpected SQL in test: {sql}")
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


class FakeLog:
    """Stands in for a Dagster log. It records info and warning messages after
    %-formatting. It has no `error` method, so an error log fails the test.
    """

    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def info(self, msg: str, *args: object) -> None:
        self.infos.append(msg % args if args else msg)

    def warning(self, msg: str, *args: object) -> None:
        self.warnings.append(msg % args if args else msg)


class FakeOpenAIFiles:
    def __init__(self, output_text: str) -> None:
        self.output_text: str = output_text
        self.created: list[dict[str, object]] = []
        self.content_ids: list[str] = []

    def create(self, *, purpose: str, file: object) -> SimpleNamespace:
        self.created.append({"purpose": purpose, "file": file})
        return SimpleNamespace(id=f"file-{len(self.created)}")

    def content(self, file_id: str) -> SimpleNamespace:
        self.content_ids.append(file_id)
        return SimpleNamespace(text=self.output_text)


class FakeOpenAIBatches:
    def __init__(self, retrieved: Sequence[object]) -> None:
        self._retrieved: list[object] = list(retrieved)
        self.created: list[dict[str, object]] = []
        self.retrieved_ids: list[str] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.created.append(dict(kwargs))
        return SimpleNamespace(
            id=f"batch-{len(self.created)}",
            status="in_progress",
            input_file_id=kwargs.get("input_file_id"),
            output_file_id=f"file-out-{len(self.created)}",
            error_file_id=None,
        )

    def retrieve(self, batch_id: str) -> object:
        if len(self.retrieved_ids) >= len(self._retrieved):
            raise AssertionError(
                f"batches.retrieve({batch_id!r}) called more often than the test expects"
            )
        self.retrieved_ids.append(batch_id)
        return self._retrieved[len(self.retrieved_ids) - 1]


class FakeOpenAIClient:
    """Stands in for `openai.OpenAI` in the batch assets.

    `files.content()` returns `output_text` for every file id.
    `batches.retrieve()` returns the `retrieved` objects in order, one per
    call, and raises AssertionError when they run out.
    """

    def __init__(self, *, output_text: str = "", retrieved: Sequence[object] = ()) -> None:
        self.files: FakeOpenAIFiles = FakeOpenAIFiles(output_text)
        self.batches: FakeOpenAIBatches = FakeOpenAIBatches(retrieved)
