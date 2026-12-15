import json
import sqlite3
import unittest
from types import SimpleNamespace

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection

from etl.defs.j_embed_sections_asset import _embed_documents, _select_focus_sections


def _json_valid(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        _ = json.loads(value)
    except ValueError:
        return 0
    return 1


def _json_contains(doc: str | None, candidate: str | None) -> int | None:
    # MariaDB's JSON_CONTAINS for the shapes these columns hold: a scalar is
    # contained in an array that holds it, or in an equal scalar.
    if doc is None or candidate is None:
        return None
    try:
        parsed_doc = json.loads(doc)
    except ValueError:
        return None
    parsed_candidate = json.loads(candidate)
    if isinstance(parsed_doc, list):
        return int(parsed_candidate in parsed_doc)
    return int(parsed_doc == parsed_candidate)


def _add_mariadb_json_functions(dbapi_conn: sqlite3.Connection, _record: object) -> None:
    dbapi_conn.create_function("JSON_VALID", 1, _json_valid)
    dbapi_conn.create_function("JSON_CONTAINS", 2, _json_contains)
    dbapi_conn.create_function("JSON_QUOTE", 1, json.dumps)


class SelectFocusSectionsTests(unittest.TestCase):
    def setUp(self) -> None:
        engine = create_engine("sqlite://")
        event.listen(engine, "connect", _add_mariadb_json_functions)
        self.conn: Connection = engine.connect()
        self.addCleanup(self.conn.close)
        _ = self.conn.execute(
            text(
                """
                CREATE TABLE sections (
                    section_uuid TEXT, agreement_uuid TEXT, xml_content TEXT,
                    section_standard_id TEXT, section_standard_id_gold_label TEXT, embedding TEXT
                )
                """
            )
        )
        rows = [
            ("s-scalar", "a-1", None, "focus", None),
            ("s-list", "a-1", None, '["other", "focus"]', None),
            ("s-gold-list", "a-2", '["focus"]', "other", None),
            ("s-gold-overrides", "a-2", '["other"]', "focus", None),
            ("s-other-list", "a-3", None, '["other", "focusing"]', None),
            ("s-plain-other", "a-3", None, "other", None),
            ("s-embedded", "a-4", None, '["focus"]', "[0.1]"),
        ]
        for section_uuid, agreement_uuid, gold, predicted, embedding in rows:
            _ = self.conn.execute(
                text(
                    "INSERT INTO sections VALUES (:s, :a, :x, :predicted, :gold, :embedding)"
                ),
                {
                    "s": section_uuid,
                    "a": agreement_uuid,
                    "x": f"<section>{section_uuid}</section>",
                    "predicted": predicted,
                    "gold": gold,
                    "embedding": embedding,
                },
            )

    def test_selects_scalar_and_json_list_ids_without_embeddings(self) -> None:
        selected = _select_focus_sections(self.conn, "sections", "focus", 10)
        self.assertEqual(
            [row["section_uuid"] for row in selected],
            ["s-list", "s-scalar", "s-gold-list"],
        )

    def test_limit_applies(self) -> None:
        self.assertEqual(len(_select_focus_sections(self.conn, "sections", "focus", 2)), 2)


class EmbedDocumentsTests(unittest.TestCase):
    def test_sends_the_voyage_model_in_batches_of_128(self) -> None:
        calls: list[tuple[list[str], dict[str, object]]] = []

        def embed(batch: list[str], **kwargs: object) -> SimpleNamespace:
            calls.append((list(batch), kwargs))
            return SimpleNamespace(embeddings=[[float(len(doc))] for doc in batch])

        documents = [f"doc-{i}" for i in range(130)]
        embeddings = _embed_documents(SimpleNamespace(embed=embed), documents)

        self.assertEqual(len(embeddings), 130)
        self.assertEqual([len(batch) for batch, _ in calls], [128, 2])
        self.assertEqual(
            [kwargs for _, kwargs in calls],
            [{"model": "voyage-4-large", "input_type": "document"}] * 2,
        )


if __name__ == "__main__":
    _ = unittest.main()
