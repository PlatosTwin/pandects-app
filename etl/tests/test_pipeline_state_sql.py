# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownArgumentType=false
import sqlite3
import unittest

from sqlalchemy import bindparam, create_engine, event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.pool import StaticPool

from etl.utils.pipeline_state_sql import (
    canonical_ai_repair_enqueue_queue_sql,
    canonical_fresh_sections_queue_sql,
    canonical_fresh_xml_build_queue_sql,
    canonical_fresh_xml_verify_queue_sql,
    canonical_post_repair_build_queue_sql,
    canonical_post_repair_verify_queue_sql,
    canonical_pre_processing_queue_sql,
    canonical_stage_state_sql,
    canonical_tagging_queue_sql,
)


class PipelineStateSqlTests(unittest.TestCase):
    def test_stage_sql_has_required_xml_red_rules(self) -> None:
        sql = canonical_stage_state_sql("pdx")
        self.assertIn("WHEN latest_xml_status IS NULL THEN '3_xml'", sql)
        self.assertIn("WHEN latest_xml_status = 'invalid' THEN '3_xml'", sql)
        self.assertIn("WHEN latest_xml_status IS NULL THEN 'red'", sql)
        self.assertIn("WHEN latest_xml_status = 'invalid' THEN 'red'", sql)
        self.assertIn("WHERE COALESCE(LOWER(a.status), '') <> 'invalid'", sql)

    def test_stage_sql_marks_no_body_as_preproc_red(self) -> None:
        sql = canonical_stage_state_sql("pdx")
        self.assertIn(
            "WHEN body_page_count = 0 OR tagged_body_page_count < body_page_count THEN '1_pre_processing'",
            sql,
        )
        self.assertIn("WHEN body_page_count = 0 THEN 'red'", sql)

    def test_tagging_queue_uses_body_gap_and_non_gated(self) -> None:
        sql = canonical_tagging_queue_sql("pdx")
        self.assertIn("FROM pdx.agreements a", sql)
        self.assertIn("JOIN pdx.pages p", sql)
        self.assertIn("LEFT JOIN pdx.tagged_outputs t", sql)
        self.assertIn("AND a.paginated IS NOT FALSE", sql)
        self.assertIn("AND t.page_uuid IS NULL", sql)
        self.assertIn("MAX(", sql)
        self.assertIn("WHEN p.review_flag = 1 THEN 1", sql)
        self.assertIn("p.gold_label IS NULL OR TRIM(p.gold_label) = ''", sql)
        self.assertIn(") < 5", sql)
        self.assertNotIn("xml_latest AS", sql)
        self.assertNotIn("sections_latest AS", sql)

    def test_page_gating_requires_review_flag_or_too_few_body_pages(self) -> None:
        sql = canonical_stage_state_sql("pdx")
        self.assertIn("WHEN review_flag = 1 THEN 1", sql)
        self.assertIn("WHEN gold_label IS NULL OR TRIM(gold_label) = '' THEN 1", sql)
        self.assertIn(") = 1", sql)
        self.assertIn(") > 0", sql)
        self.assertIn(
            "WHEN COALESCE(gold_label, source_page_type) = 'body' THEN 1",
            sql,
        )
        self.assertIn(") < 5", sql)

    def test_fresh_xml_build_queue_handles_any_stale_latest_xml(self) -> None:
        sql = canonical_fresh_xml_build_queue_sql("pdx")
        self.assertIn("has_latest_xml = 0", sql)
        self.assertIn("has_latest_xml = 1", sql)
        self.assertIn("has_stale_body_tags = 1", sql)
        self.assertIn("latest_xml_status = 'verified'", sql)
        self.assertIn("latest_section_count = 0", sql)
        self.assertIn("latest_xml_status IS NULL", sql)
        self.assertIn("latest_xml_ai_repair_attempted = 0", sql)

    def test_ai_repair_queue_selects_latest_invalid_xml_rows(self) -> None:
        sql = canonical_ai_repair_enqueue_queue_sql("pdx")
        self.assertIn("SELECT", sql)
        self.assertIn("x.version AS xml_version", sql)
        self.assertIn("s.filing_date", sql)
        self.assertIn("s.latest_xml_ai_repair_attempted AS ai_repair_attempted", sql)
        self.assertIn("r.reason_code", sql)
        self.assertIn("r.page_uuid", sql)
        self.assertIn("x.latest = 1", sql)
        self.assertIn("latest_xml_status = 'invalid'", sql)
        self.assertIn("s.has_stale_body_tags = 0", sql)
        self.assertIn("JOIN pdx.xml_status_reasons r", sql)
        self.assertIn("r.reason_code IN :reason_codes", sql)
        self.assertIn("r.page_uuid IS NOT NULL", sql)
        self.assertIn("CHAR_LENGTH(REPLACE(COALESCE(x.xml, ''), '<article', ''))", sql)
        self.assertIn(") > 5", sql)


# The canonical queries are plain SQL apart from YEAR() and CHAR_LENGTH(), so
# they run unchanged on SQLite once those two functions are registered and
# a `pdx` database is attached.
_SCHEMA_DDL = (
    """CREATE TABLE pdx.agreements (
        agreement_uuid TEXT PRIMARY KEY, filing_date TEXT, source TEXT, status TEXT, paginated INTEGER
    )""",
    """CREATE TABLE pdx.pages (
        page_uuid TEXT PRIMARY KEY, agreement_uuid TEXT, gold_label TEXT, source_page_type TEXT,
        review_flag INTEGER
    )""",
    "CREATE TABLE pdx.tagged_outputs (page_uuid TEXT PRIMARY KEY, updated_date TEXT)",
    """CREATE TABLE pdx.xml (
        agreement_uuid TEXT, version INTEGER, created_date TEXT, status TEXT, status_source TEXT,
        status_reason_code TEXT, ai_repair_attempted INTEGER, latest INTEGER, xml TEXT
    )""",
    "CREATE TABLE pdx.sections (section_uuid TEXT PRIMARY KEY, agreement_uuid TEXT, xml_version INTEGER)",
    """CREATE TABLE pdx.xml_status_reasons (
        agreement_uuid TEXT, xml_version INTEGER, reason_code TEXT, page_uuid TEXT
    )""",
)

_TAGGED_BEFORE_XML = "2020-01-01 00:00:00"
_XML_CREATED = "2020-02-01 00:00:00"
_TAGGED_AFTER_XML = "2020-03-01 00:00:00"


def _year(value: object) -> int | None:
    return None if value is None else int(str(value)[:4])


def _char_length(value: object) -> int | None:
    return None if value is None else len(str(value))


def _sqlite_engine() -> Engine:
    engine = create_engine("sqlite://", poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn: sqlite3.Connection, _record: object) -> None:
        dbapi_conn.create_function("YEAR", 1, _year)
        dbapi_conn.create_function("CHAR_LENGTH", 1, _char_length)
        _ = dbapi_conn.execute("ATTACH DATABASE ':memory:' AS pdx")

    return engine


class _World:
    """Agreements seeded so that each branch of each gate has a row on both sides."""

    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        for ddl in _SCHEMA_DDL:
            _ = conn.execute(text(ddl))

    def agreement(
        self,
        uuid: str,
        *,
        status: str | None = "pending",
        source: str | None = None,
        paginated: int | None = 1,
        filing_date: str = "2021-06-30",
    ) -> None:
        _ = self.conn.execute(
            text("INSERT INTO pdx.agreements VALUES (:u, :fd, :src, :st, :pg)"),
            {"u": uuid, "fd": filing_date, "src": source, "st": status, "pg": paginated},
        )

    def pages(
        self,
        uuid: str,
        *,
        body: int,
        tagged: int,
        page_type: str = "body",
        review_flag_on_first: bool = False,
        tagged_at: str = _TAGGED_BEFORE_XML,
    ) -> None:
        for i in range(body):
            page_uuid = f"p-{uuid}-{i}"
            _ = self.conn.execute(
                text("INSERT INTO pdx.pages VALUES (:p, :u, NULL, :t, :rf)"),
                {"p": page_uuid, "u": uuid, "t": page_type, "rf": int(review_flag_on_first and i == 0)},
            )
            if i < tagged:
                _ = self.conn.execute(
                    text("INSERT INTO pdx.tagged_outputs VALUES (:p, :d)"), {"p": page_uuid, "d": tagged_at}
                )

    def page(
        self,
        uuid: str,
        page_uuid: str,
        *,
        source: str = "body",
        gold: str | None = None,
        review_flag: int = 0,
        tagged_at: str | None = _TAGGED_BEFORE_XML,
    ) -> None:
        """One page; `tagged_at=None` leaves it untagged."""
        _ = self.conn.execute(
            text("INSERT INTO pdx.pages VALUES (:p, :u, :g, :t, :rf)"),
            {"p": page_uuid, "u": uuid, "g": gold, "t": source, "rf": review_flag},
        )
        if tagged_at is not None:
            _ = self.conn.execute(
                text("INSERT INTO pdx.tagged_outputs VALUES (:p, :d)"), {"p": page_uuid, "d": tagged_at}
            )

    def xml(
        self,
        uuid: str,
        *,
        status: str | None,
        status_source: str | None = None,
        version: int = 1,
        latest: int = 1,
        ai_repair_attempted: int = 0,
        articles: int = 6,
    ) -> None:
        _ = self.conn.execute(
            text("INSERT INTO pdx.xml VALUES (:u, :v, :cd, :st, :src, NULL, :ai, :latest, :x)"),
            {
                "u": uuid,
                "v": version,
                "cd": _XML_CREATED,
                "st": status,
                "src": status_source,
                "ai": ai_repair_attempted,
                "latest": latest,
                "x": "<document>" + "<article/>" * articles + "</document>",
            },
        )

    def sections(self, uuid: str, *, version: int, count: int) -> None:
        for i in range(count):
            _ = self.conn.execute(
                text("INSERT INTO pdx.sections VALUES (:s, :u, :v)"),
                {"s": f"s-{uuid}-{version}-{i}", "u": uuid, "v": version},
            )

    def reason(self, uuid: str, *, version: int, code: str, page_uuid: str | None) -> None:
        _ = self.conn.execute(
            text("INSERT INTO pdx.xml_status_reasons VALUES (:u, :v, :c, :p)"),
            {"u": uuid, "v": version, "c": code, "p": page_uuid},
        )

    def fully_tagged(self, uuid: str, *, tagged_at: str = _TAGGED_BEFORE_XML) -> None:
        self.agreement(uuid)
        self.pages(uuid, body=6, tagged=6, tagged_at=tagged_at)


def _seed(world: _World) -> None:
    world.agreement("a01", paginated=0)
    world.agreement("a02", status=None)
    world.agreement("a03", filing_date="2019-07-04")
    world.agreement("a04", status=None, source="dma")
    world.agreement("a05")
    world.pages("a05", body=6, tagged=0, page_type="toc")
    world.agreement("a06")
    world.pages("a06", body=6, tagged=3)
    world.agreement("a07")
    world.pages("a07", body=6, tagged=3, review_flag_on_first=True)
    world.agreement("a08")
    world.pages("a08", body=4, tagged=1)
    world.fully_tagged("a09")
    world.fully_tagged("a10")
    world.xml("a10", status=None)
    world.fully_tagged("a11")
    world.xml("a11", status="invalid", version=0, latest=0)
    world.xml("a11", status="invalid")
    world.reason("a11", version=1, code="bad_code_a", page_uuid="p-a11-0")
    world.reason("a11", version=1, code="other_code", page_uuid="p-a11-1")
    world.reason("a11", version=1, code="bad_code_a", page_uuid=None)
    world.reason("a11", version=0, code="bad_code_a", page_uuid="p-a11-2")
    world.reason("a11", version=1, code="bad_code_b", page_uuid="p-a11-3")
    world.fully_tagged("a12")
    world.xml("a12", status="verified", version=1, latest=0)
    world.sections("a12", version=1, count=3)
    world.xml("a12", status="verified", version=2)
    world.fully_tagged("a13", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a13", status="verified")
    world.sections("a13", version=1, count=2)
    world.fully_tagged("a14")
    world.xml("a14", status="verified")
    world.sections("a14", version=1, count=2)
    world.fully_tagged("a15")
    world.xml("a15", status="unknown")
    world.agreement("a16", status="INVALID")
    world.pages("a16", body=6, tagged=0)
    world.agreement("a17", paginated=None)
    world.pages("a17", body=6, tagged=0)
    world.agreement("a18", paginated=0)
    world.pages("a18", body=6, tagged=0)
    world.fully_tagged("a20")
    world.xml("a20", status=None, ai_repair_attempted=1)
    world.fully_tagged("a21")
    world.xml("a21", status="invalid", articles=5)
    world.reason("a21", version=1, code="bad_code_a", page_uuid="p-a21-0")
    world.fully_tagged("a22", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a22", status="invalid")
    world.reason("a22", version=1, code="bad_code_a", page_uuid="p-a22-0")
    world.fully_tagged("a23", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a23", status="invalid", ai_repair_attempted=1)
    world.reason("a23", version=1, code="bad_code_a", page_uuid="p-a23-0")
    world.fully_tagged("a24", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a24", status="verified")
    world.fully_tagged("a25")
    world.xml("a25", status="invalid", ai_repair_attempted=1)
    # The gold label wins over the source page type, in both directions.
    world.agreement("a26")
    world.pages("a26", body=5, tagged=5)
    world.page("a26", "p-a26-toc", source="toc", gold="body", tagged_at=None)
    world.agreement("a27")
    world.pages("a27", body=5, tagged=5)
    world.page("a27", "p-a27-gold-toc", source="body", gold="toc", tagged_at=None)
    # A review-flagged page with a blank gold label gates the agreement; the
    # same page with a real label does not. COALESCE keeps the blank label, so
    # that page is not a body page.
    for uuid, first_gold in (("a28", ""), ("a29", "toc")):
        world.agreement(uuid)
        world.page(uuid, f"p-{uuid}-flagged", gold=first_gold, review_flag=1, tagged_at=None)
        world.page(uuid, f"p-{uuid}-untagged", gold="body", tagged_at=None)
        for i in range(4):
            world.page(uuid, f"p-{uuid}-{i}", gold="body")
    # Body tags updated at the same moment the XML was built are not stale.
    world.fully_tagged("a30", tagged_at=_XML_CREATED)
    world.xml("a30", status="verified")
    world.sections("a30", version=1, count=2)
    # Verified version 1 with no sections of its own (other agreements have
    # version 1 sections, so the sections join needs its agreement key).
    world.fully_tagged("a31")
    world.xml("a31", status="verified")
    # Non-body pages: untagged ones do not hold back the stage, and tags
    # updated on them after the XML do not make it stale.
    world.fully_tagged("a32")
    world.page("a32", "p-a32-toc", source="toc", tagged_at=None)
    world.fully_tagged("a33")
    world.page("a33", "p-a33-toc", source="toc", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a33", status="verified")
    world.sections("a33", version=1, count=2)
    # A status other than verified stays in 3_xml even with sections.
    world.fully_tagged("a34")
    world.xml("a34", status="unknown")
    world.sections("a34", version=1, count=2)
    # Four body pages plus two non-body pages: still too few body pages. The
    # tagged non-body page does not count toward the tagged body pages.
    world.agreement("a35")
    world.pages("a35", body=4, tagged=3)
    world.page("a35", "p-a35-toc-0", source="toc")
    world.page("a35", "p-a35-toc-1", source="toc", tagged_at=None)
    # Repaired XML awaiting verification, with stale body tags.
    world.fully_tagged("a36", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a36", status=None, ai_repair_attempted=1)
    # Repaired invalid XML whose body is no longer fully tagged.
    world.agreement("a37")
    world.pages("a37", body=6, tagged=5, tagged_at=_TAGGED_AFTER_XML)
    world.xml("a37", status="invalid", ai_repair_attempted=1)
    # XML that a person set invalid: no queue takes it, with or without newer tags.
    world.fully_tagged("a38", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a38", status="invalid", status_source="manual", ai_repair_attempted=1)
    world.fully_tagged("a39")
    world.xml("a39", status="invalid", status_source="manual")
    world.reason("a39", version=1, code="bad_code_a", page_uuid="p-a39-0")
    # A later verified version makes the agreement active again.
    world.fully_tagged("a40", tagged_at=_TAGGED_AFTER_XML)
    world.xml("a40", status="invalid", status_source="manual", version=1, latest=0)
    world.xml("a40", status="verified", status_source="asset", version=2)


class PipelineStateSqlOnSqliteTests(unittest.TestCase):
    """Runs the real queries on a seeded SQLite copy of the tables they read."""

    def setUp(self) -> None:
        self.engine = _sqlite_engine()
        self.conn = self.engine.connect()
        _seed(_World(self.conn))

    def tearDown(self) -> None:
        self.conn.close()
        self.engine.dispose()

    def _uuids(self, sql: str, **params: object) -> list[str]:
        statement = text(sql)
        if any(isinstance(value, list) for value in params.values()):
            statement = statement.bindparams(
                *(bindparam(name, expanding=True) for name, value in params.items() if isinstance(value, list))
            )
        return [str(row[0]) for row in self.conn.execute(statement, params)]

    def _paged(self, sql: str, limit_name: str) -> list[str]:
        return self._uuids(sql, last_uuid="", **{limit_name: 100})

    def test_stage_state_assigns_each_branch(self) -> None:
        rows = self.conn.execute(text(canonical_stage_state_sql("pdx"))).mappings().all()
        stages = {row["agreement_uuid"]: (row["current_stage"], row["color"]) for row in rows}
        self.assertEqual(
            stages,
            {
                "a01": ("1_pre_processing", "gray"),
                "a02": ("0_staging", "red"),
                "a03": ("0_staging", "yellow"),
                "a04": ("0_staging", "yellow"),
                "a05": ("1_pre_processing", "red"),
                "a06": ("1_pre_processing", "yellow"),
                "a07": ("1_pre_processing", "red"),
                "a08": ("1_pre_processing", "red"),
                "a09": ("2_tagging", "yellow"),
                "a10": ("3_xml", "red"),
                "a11": ("3_xml", "red"),
                "a12": ("3_xml", "yellow"),
                "a13": ("3_xml", "yellow"),
                "a14": ("processed", "green"),
                "a15": ("3_xml", "red"),
                "a17": ("1_pre_processing", "yellow"),
                "a18": ("1_pre_processing", "gray"),
                "a20": ("3_xml", "red"),
                "a21": ("3_xml", "red"),
                "a22": ("3_xml", "red"),
                "a23": ("3_xml", "red"),
                "a24": ("3_xml", "yellow"),
                "a25": ("3_xml", "red"),
                "a26": ("1_pre_processing", "yellow"),
                "a27": ("2_tagging", "yellow"),
                "a28": ("1_pre_processing", "red"),
                "a29": ("1_pre_processing", "yellow"),
                "a30": ("processed", "green"),
                "a31": ("3_xml", "yellow"),
                "a32": ("2_tagging", "yellow"),
                "a33": ("processed", "green"),
                "a34": ("3_xml", "red"),
                "a35": ("1_pre_processing", "red"),
                "a36": ("3_xml", "red"),
                "a37": ("1_pre_processing", "yellow"),
                "a38": ("3_xml", "red"),
                "a39": ("3_xml", "red"),
                "a40": ("3_xml", "yellow"),
            },
        )

    def test_stage_state_year_comes_from_the_filing_date(self) -> None:
        rows = self.conn.execute(text(canonical_stage_state_sql("pdx", include_year=True))).mappings().all()
        years = {row["agreement_uuid"]: row["year"] for row in rows}
        self.assertEqual(years["a03"], 2019)
        self.assertEqual(years["a14"], 2021)

    def test_pre_processing_queue(self) -> None:
        sql = canonical_pre_processing_queue_sql("pdx")
        self.assertEqual(self._paged(sql, "batch_size"), ["a03", "a04"])
        self.assertEqual(self._uuids(sql, last_uuid="a03", batch_size=100), ["a04"])
        self.assertEqual(self._uuids(sql, last_uuid="", batch_size=1), ["a03"])
        scoped = canonical_pre_processing_queue_sql("pdx", scoped=True)
        self.assertEqual(self._uuids(scoped, auuids=["a02", "a04"], batch_size=100), ["a04"])

    def test_tagging_queue(self) -> None:
        sql = canonical_tagging_queue_sql("pdx")
        self.assertEqual(self._paged(sql, "batch_size"), ["a06", "a17", "a26", "a29", "a37"])
        scoped = canonical_tagging_queue_sql("pdx", scoped=True)
        self.assertEqual(self._uuids(scoped, auuids=["a07", "a17"], batch_size=100), ["a17"])

    def test_fresh_xml_build_queue(self) -> None:
        sql = canonical_fresh_xml_build_queue_sql("pdx")
        self.assertEqual(
            self._paged(sql, "limit"),
            ["a09", "a10", "a12", "a13", "a22", "a23", "a24", "a27", "a31", "a32", "a36", "a40"],
        )
        scoped = canonical_fresh_xml_build_queue_sql("pdx", scoped=True)
        self.assertEqual(self._uuids(scoped, auuids=["a11", "a12"], limit=100), ["a12"])

    def test_fresh_xml_verify_queue(self) -> None:
        sql = canonical_fresh_xml_verify_queue_sql("pdx")
        self.assertEqual(self._paged(sql, "lim"), ["a10"])
        scoped = canonical_fresh_xml_verify_queue_sql("pdx", scoped=True)
        self.assertEqual(self._uuids(scoped, auuids=["a10", "a20"], lim=100), ["a10"])

    def test_fresh_sections_queue(self) -> None:
        sql = canonical_fresh_sections_queue_sql("pdx")
        self.assertEqual(self._paged(sql, "lim"), ["a12", "a31"])
        scoped = canonical_fresh_sections_queue_sql("pdx", scoped=True)
        self.assertEqual(self._uuids(scoped, auuids=["a12", "a13"], lim=100), ["a12"])

    def test_post_repair_build_queue(self) -> None:
        self.assertEqual(self._uuids(canonical_post_repair_build_queue_sql("pdx"), limit=100), ["a23"])
        scoped = canonical_post_repair_build_queue_sql("pdx", scoped=True)
        self.assertEqual(self._uuids(scoped, target_uuids=["a22", "a23"], limit=100), ["a23"])

    def test_post_repair_verify_queue(self) -> None:
        self.assertEqual(self._uuids(canonical_post_repair_verify_queue_sql("pdx"), lim=100), ["a20", "a36"])
        scoped = canonical_post_repair_verify_queue_sql("pdx", scoped=True)
        self.assertEqual(self._uuids(scoped, auuids=["a10", "a20"], lim=100), ["a20"])

    def test_ai_repair_enqueue_queue(self) -> None:
        sql = text(canonical_ai_repair_enqueue_queue_sql("pdx")).bindparams(
            bindparam("reason_codes", expanding=True)
        )
        rows = self.conn.execute(sql, {"reason_codes": ["bad_code_a", "bad_code_b"]}).mappings().all()
        self.assertEqual(
            [dict(row) for row in rows],
            [
                {
                    "agreement_uuid": "a11",
                    "xml_version": 1,
                    "filing_date": "2021-06-30",
                    "ai_repair_attempted": 0,
                    "reason_code": "bad_code_a",
                    "page_uuid": "p-a11-0",
                },
                {
                    "agreement_uuid": "a11",
                    "xml_version": 1,
                    "filing_date": "2021-06-30",
                    "ai_repair_attempted": 0,
                    "reason_code": "bad_code_b",
                    "page_uuid": "p-a11-3",
                },
            ],
        )


if __name__ == "__main__":
    _ = unittest.main()
