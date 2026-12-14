# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportArgumentType=false, reportAny=false
import unittest
from dataclasses import dataclass
from typing import cast

from etl.utils.db_utils import (
    insert_new_tags,
    insert_or_update_pages_by_order,
    update_pages_by_uuid,
    upsert_agreements,
)


class _FakeScalarResult:
    def __init__(self, values: list[str]) -> None:
        self._values = values

    def scalars(self) -> "_FakeScalarResult":
        return self

    def all(self) -> list[str]:
        return self._values


class _FakeConnection:
    def __init__(self, existing_uuids: list[str] | None = None) -> None:
        self.existing_uuids = set(existing_uuids or [])
        self.executions: list[tuple[str, object]] = []

    def execute(self, statement: object, params: object | None = None) -> _FakeScalarResult:
        sql = str(statement)
        self.executions.append((sql, params))
        if "SELECT agreement_uuid" in sql:
            query_params = cast(dict[str, object], params or {})
            uuids = cast(list[str], query_params.get("uuids", []))
            return _FakeScalarResult([uuid for uuid in uuids if uuid in self.existing_uuids])
        return _FakeScalarResult([])


@dataclass
class _AgreementRow:
    agreement_uuid: str
    url: str
    filing_date: object | None = None
    target: str | None = None
    acquirer: str | None = None
    announce_date: object | None = None
    prob_filing: float | None = None
    filing_company_name: str | None = None
    filing_company_cik: str | None = None
    form_type: str | None = None
    exhibit_type: str | None = None
    secondary_filing_url: str | None = None
    auto_status_verified: bool = False


@dataclass
class _TagRow:
    page_uuid: str
    tagged_text: str
    low_count: int
    spans: list[dict[str, object]]
    tokens: list[dict[str, object]]


class UpsertAgreementsTests(unittest.TestCase):
    def test_insert_qualifying_row_sets_valid_status(self) -> None:
        conn = _FakeConnection()
        filing = _AgreementRow(
            agreement_uuid="agreement-1",
            url="https://example.com/a.htm",
            auto_status_verified=True,
        )

        upsert_agreements(cast(object, [filing]), "pdx", cast(object, conn))  # type: ignore[arg-type]

        insert_sql, insert_params = conn.executions[1]
        insert_rows = cast(list[dict[str, object]], insert_params)
        self.assertIn("status", insert_sql)
        self.assertEqual(insert_rows[0]["status"], "verified")
        self.assertTrue(cast(bool, insert_rows[0]["auto_status_verified"]))

    def test_insert_non_qualifying_row_leaves_status_null(self) -> None:
        conn = _FakeConnection()
        filing = _AgreementRow(
            agreement_uuid="agreement-1",
            url="https://example.com/a.htm",
            auto_status_verified=False,
        )

        upsert_agreements(cast(object, [filing]), "pdx", cast(object, conn))  # type: ignore[arg-type]

        _, insert_params = conn.executions[1]
        insert_rows = cast(list[dict[str, object]], insert_params)
        self.assertIsNone(insert_rows[0]["status"])
        self.assertFalse(cast(bool, insert_rows[0]["auto_status_verified"]))

    def test_update_sql_only_fills_null_status_for_qualifying_rows(self) -> None:
        conn = _FakeConnection(existing_uuids=["agreement-1"])
        filing = _AgreementRow(
            agreement_uuid="agreement-1",
            url="https://example.com/a.htm",
            auto_status_verified=True,
        )

        upsert_agreements(cast(object, [filing]), "pdx", cast(object, conn))  # type: ignore[arg-type]

        update_sql, update_params = conn.executions[1]
        update_rows = cast(list[dict[str, object]], update_params)
        self.assertIn("WHEN status IS NULL AND :auto_status_verified THEN 'verified'", update_sql)
        self.assertIn("OR (status IS NULL AND :auto_status_verified)", update_sql)
        self.assertTrue(cast(bool, update_rows[0]["auto_status_verified"]))

    def test_update_non_qualifying_row_does_not_trigger_status_fill(self) -> None:
        conn = _FakeConnection(existing_uuids=["agreement-1"])
        filing = _AgreementRow(
            agreement_uuid="agreement-1",
            url="https://example.com/a.htm",
            auto_status_verified=False,
        )

        upsert_agreements(cast(object, [filing]), "pdx", cast(object, conn))  # type: ignore[arg-type]

        update_sql, update_params = conn.executions[1]
        update_rows = cast(list[dict[str, object]], update_params)
        self.assertFalse(cast(bool, update_rows[0]["auto_status_verified"]))
        self.assertIn("WHEN status IS NULL AND :auto_status_verified THEN 'verified'", update_sql)


class InsertNewTagsTests(unittest.TestCase):
    def test_insert_new_tags_skips_preflight_select(self) -> None:
        conn = _FakeConnection()
        tag = _TagRow(
            page_uuid="page-1",
            tagged_text="<section>Intro</section>",
            low_count=0,
            spans=[],
            tokens=[],
        )

        insert_new_tags(cast(object, [tag]), "pdx", cast(object, conn))  # type: ignore[arg-type]

        self.assertEqual(len(conn.executions), 1)
        insert_sql, insert_params = conn.executions[0]
        insert_rows = cast(list[dict[str, object]], insert_params)
        self.assertIn("INSERT INTO pdx.tagged_outputs", insert_sql)
        self.assertIn("ON DUPLICATE KEY UPDATE", insert_sql)
        self.assertNotIn("SELECT page_uuid", insert_sql)
        self.assertEqual(insert_rows[0]["page_uuid"], "page-1")
        self.assertEqual(insert_rows[0]["spans"], "[]")
        self.assertEqual(insert_rows[0]["tokens"], "[]")


class _FakeMappingsResult:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def mappings(self) -> "_FakeMappingsResult":
        return self

    def fetchall(self) -> list[dict[str, object]]:
        return self._rows


class _FakePagesConnection:
    def __init__(self, existing_keys: set[tuple[str, int]] | None = None) -> None:
        self.existing_keys = existing_keys or set()
        self.executions: list[tuple[str, object]] = []

    def execute(self, statement: object, params: object | None = None) -> _FakeMappingsResult:
        sql = str(statement)
        self.executions.append((sql, params))
        if "SELECT agreement_uuid, page_order" in sql:
            uuids = cast(list[str], cast(dict[str, object], params)["agreement_uuids"])
            return _FakeMappingsResult(
                [
                    {"agreement_uuid": uuid, "page_order": order}
                    for uuid, order in sorted(self.existing_keys)
                    if uuid in uuids
                ]
            )
        return _FakeMappingsResult([])

    def writes(self, prefix: str) -> list[list[dict[str, object]]]:
        return [
            cast(list[dict[str, object]], params)
            for sql, params in self.executions
            if sql.lstrip().startswith(prefix)
        ]


@dataclass
class _PageRow:
    agreement_uuid: str | None
    page_order: int | None
    page_uuid: str | None = None
    raw_page_content: str | None = "raw"
    processed_page_content: str | None = "processed"
    source_is_txt: bool | None = False
    source_is_html: bool | None = True
    source_page_type: str | None = "body"
    page_type_prob_front_matter: float | None = 0.0
    page_type_prob_toc: float | None = 0.0
    page_type_prob_body: float | None = 1.0
    page_type_prob_sig: float | None = 0.0
    page_type_prob_back_matter: float | None = 0.0
    postprocess_modified: bool | None = False
    review_flag: bool | None = False
    validation_priority: float | None = None


class InsertOrUpdatePagesByOrderTests(unittest.TestCase):
    def test_routes_rows_to_insert_or_update_by_agreement_and_page_order(self) -> None:
        conn = _FakePagesConnection(existing_keys={("agreement-1", 1)})
        pages = [
            _PageRow("agreement-1", 1, raw_page_content="existing page"),
            _PageRow("agreement-1", 2, raw_page_content="new page"),
            _PageRow("agreement-2", 1, raw_page_content="new agreement"),
        ]

        insert_or_update_pages_by_order(cast(object, pages), "pdx", cast(object, conn))  # type: ignore[arg-type]

        select_sql, select_params = conn.executions[0]
        self.assertIn("FROM pdx.pages", select_sql)
        self.assertEqual(select_params, {"agreement_uuids": ["agreement-1", "agreement-2"]})
        inserts = conn.writes("INSERT INTO pdx.pages")
        updates = conn.writes("UPDATE pdx.pages")
        self.assertEqual(len(inserts), 1)
        self.assertEqual(len(updates), 1)
        self.assertEqual(
            [row["raw_page_content"] for row in inserts[0]], ["new page", "new agreement"]
        )
        self.assertEqual([row["raw_page_content"] for row in updates[0]], ["existing page"])
        self.assertNotIn("page_uuid", inserts[0][0])
        update_sql = next(sql for sql, _ in conn.executions if sql.lstrip().startswith("UPDATE"))
        self.assertIn("WHERE agreement_uuid = :agreement_uuid", update_sql)
        self.assertIn("AND page_order = :page_order", update_sql)

    def test_keeps_the_last_row_for_a_duplicate_key_in_a_batch(self) -> None:
        conn = _FakePagesConnection()
        pages = [
            _PageRow("agreement-1", 1, raw_page_content="first"),
            _PageRow("agreement-1", 1, raw_page_content="second"),
        ]

        insert_or_update_pages_by_order(cast(object, pages), "pdx", cast(object, conn))  # type: ignore[arg-type]

        inserts = conn.writes("INSERT INTO pdx.pages")
        self.assertEqual([row["raw_page_content"] for row in inserts[0]], ["second"])

    def test_skips_a_batch_whose_rows_all_lack_an_agreement_uuid(self) -> None:
        conn = _FakePagesConnection()
        pages = [_PageRow(None, 1), _PageRow(None, 2)]

        insert_or_update_pages_by_order(cast(object, pages), "pdx", cast(object, conn))  # type: ignore[arg-type]

        self.assertEqual(conn.executions, [])

    def test_a_null_agreement_uuid_row_in_a_mixed_batch_goes_to_insert(self) -> None:
        conn = _FakePagesConnection()
        pages = [_PageRow("agreement-1", 1), _PageRow(None, 1)]

        insert_or_update_pages_by_order(cast(object, pages), "pdx", cast(object, conn))  # type: ignore[arg-type]

        _, select_params = conn.executions[0]
        self.assertEqual(select_params, {"agreement_uuids": ["agreement-1"]})
        inserts = conn.writes("INSERT INTO pdx.pages")
        self.assertEqual([row["agreement_uuid"] for row in inserts[0]], ["agreement-1", None])

    def test_writes_in_batches_of_250_rows(self) -> None:
        conn = _FakePagesConnection()
        pages = [_PageRow("agreement-1", order) for order in range(251)]

        insert_or_update_pages_by_order(cast(object, pages), "pdx", cast(object, conn))  # type: ignore[arg-type]

        inserts = conn.writes("INSERT INTO pdx.pages")
        self.assertEqual([len(batch) for batch in inserts], [250, 1])
        self.assertEqual(inserts[1][0]["page_order"], 250)


class UpdatePagesByUuidTests(unittest.TestCase):
    def test_updates_by_page_uuid_without_a_preflight_select(self) -> None:
        conn = _FakePagesConnection()
        pages = [_PageRow("agreement-1", 1, page_uuid="page-1", processed_page_content="new")]

        update_pages_by_uuid(cast(object, pages), "pdx", cast(object, conn))  # type: ignore[arg-type]

        self.assertEqual(len(conn.executions), 1)
        update_sql, update_params = conn.executions[0]
        self.assertIn("UPDATE pdx.pages", update_sql)
        self.assertIn("WHERE page_uuid = :page_uuid", update_sql)
        self.assertNotIn("raw_page_content", update_sql)
        self.assertNotIn("page_uuid = :page_uuid,", update_sql)
        rows = cast(list[dict[str, object]], update_params)
        self.assertEqual(rows[0]["page_uuid"], "page-1")
        self.assertEqual(rows[0]["processed_page_content"], "new")
        self.assertNotIn("agreement_uuid", rows[0])
        self.assertNotIn("raw_page_content", rows[0])

    def test_writes_in_batches_of_250_rows(self) -> None:
        conn = _FakePagesConnection()
        pages = [_PageRow("agreement-1", order, page_uuid=f"page-{order}") for order in range(501)]

        update_pages_by_uuid(cast(object, pages), "pdx", cast(object, conn))  # type: ignore[arg-type]

        self.assertEqual(
            [len(cast(list[object], params)) for _, params in conn.executions], [250, 250, 1]
        )


if __name__ == "__main__":
    _ = unittest.main()
