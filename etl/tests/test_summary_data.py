# pyright: reportAny=false, reportPrivateUsage=false
import re
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import cast
from unittest.mock import Mock

from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from etl.defs.resources import DBResource
from etl.utils.pipeline_state_sql import canonical_stage_state_sql
from etl.utils.summary_data import (
    _SUMMARY_TABLES,
    _coerce_float,
    _coerce_int,
    _quantile,
    _refresh_agreement_trends_summary_tables,
    refresh_summary_data,
)
from fakes import FakeResult, RecordingConnection, Responder, result_spec

# The old hand-written results offered only these methods.
_LOCK_RESULT = result_spec("scalar", "mappings", "all")
_TRENDS_RESULT = result_spec("mappings", "all")


_SUMMARY_TABLES_SQL = Path(__file__).resolve().parents[1] / "sql" / "migrations" / "20261215_summary_tables.sql"
_SCHEMA_CHECK_RESULT = result_spec("scalars", "all")
_OVERVIEW_ADDED_COLUMNS = ("metadata_covered_agreements", "taxonomy_covered_sections")


def _schema_answer(
    sql: str, *, tables: tuple[str, ...] = _SUMMARY_TABLES, columns: tuple[str, ...] = _OVERVIEW_ADDED_COLUMNS
) -> FakeResult | None:
    """Answer the summary schema check: which tables and added columns exist."""
    if "FROM information_schema.tables" in sql:
        return FakeResult([(name,) for name in tables], spec=_SCHEMA_CHECK_RESULT)
    if "FROM information_schema.columns" in sql:
        return FakeResult([(name,) for name in columns], spec=_SCHEMA_CHECK_RESULT)
    return None


def _lock_free(sql: str, _params: object) -> FakeResult:
    """GET_LOCK succeeds, the summary schema is complete, and every other statement returns no rows."""
    if "GET_LOCK" in sql:
        return FakeResult([{"got_lock": 1}])
    return _schema_answer(sql) or FakeResult()


class _TxnConnection(RecordingConnection):
    """A RecordingConnection that also logs COMMIT, ROLLBACK and BEGIN.

    Like a SQLAlchemy 2.0 Connection, the first statement after a commit or
    rollback opens a transaction, and `begin()` refuses to run inside one.
    """

    def __init__(self, respond: Responder) -> None:
        super().__init__(respond, result_spec=_LOCK_RESULT)
        self.events: list[str] = []
        self._in_transaction: bool = False

    def execute(self, statement: object, params: object = None) -> FakeResult:
        self.events.append(str(statement))
        self._in_transaction = True
        return super().execute(statement, params)

    def commit(self) -> None:
        self.events.append("COMMIT")
        self._in_transaction = False

    def rollback(self) -> None:
        self.events.append("ROLLBACK")
        self._in_transaction = False

    @contextmanager
    def begin(self) -> Iterator["_TxnConnection"]:
        if self._in_transaction:
            raise AssertionError("begin() called inside an open transaction")
        self.events.append("BEGIN")
        self._in_transaction = True
        try:
            yield self
        except BaseException:
            self.rollback()
            raise
        self.commit()


class _ConnectEngine:
    def __init__(self, conn: _TxnConnection) -> None:
        self.conn: _TxnConnection = conn

    @contextmanager
    def connect(self) -> Iterator[_TxnConnection]:
        yield self.conn


class _TxnDB:
    """Stands in for `DBResource` with an engine that offers `connect()`."""

    def __init__(self, conn: _TxnConnection) -> None:
        self.database: str = "pdx"
        self._engine: _ConnectEngine = _ConnectEngine(conn)

    def get_engine(self) -> _ConnectEngine:
        return self._engine


def _run_refresh(
    respond: Responder = _lock_free, context: Mock | None = None
) -> _TxnConnection:
    conn = _TxnConnection(respond)
    refresh_summary_data(context, cast(DBResource, cast(object, _TxnDB(conn))))
    return conn


# Statements that make MariaDB commit implicitly. CREATE and DROP TEMPORARY
# TABLE are the only DDL that does not.
_IMPLICIT_COMMIT = re.compile(
    r"^\s*(TRUNCATE|ALTER|RENAME|CREATE\s+(?!TEMPORARY\b)|DROP\s+(?!TEMPORARY\b))",
    re.IGNORECASE,
)


def _refresh_transaction(conn: _TxnConnection) -> list[str]:
    """The statements between the one BEGIN and the COMMIT or ROLLBACK after it."""
    begins = [index for index, event in enumerate(conn.events) if event == "BEGIN"]
    if len(begins) != 1:
        raise AssertionError(f"expected one BEGIN, got {len(begins)}")
    start = begins[0] + 1
    end = next(
        index
        for index in range(start, len(conn.events))
        if conn.events[index] in ("COMMIT", "ROLLBACK")
    )
    return conn.events[start:end]


class SummaryDataTests(unittest.TestCase):
    def test_summary_coercion_accepts_decimal_values(self) -> None:
        self.assertEqual(_coerce_int(Decimal("2024")), 2024)
        self.assertEqual(_coerce_float(Decimal("150000000.25")), 150000000.25)

    def test_coerce_int_shapes(self) -> None:
        cases: list[tuple[object, int | None]] = [
            (None, None),
            (True, 1),
            (7, 7),
            (Decimal("7.9"), 7),
            (Decimal("NaN"), None),
            (7.0, 7),
            (7.5, None),
            (" -12 ", -12),
            ("12.0", None),
            ("", None),
            (object(), None),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(_coerce_int(value), expected)

    def test_coerce_float_shapes(self) -> None:
        cases: list[tuple[object, float | None]] = [
            (None, None),
            (3, 3.0),
            (Decimal("2.5"), 2.5),
            (" 1e3 ", 1000.0),
            ("  ", None),
            ("abc", None),
            (object(), None),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(_coerce_float(value), expected)

    def test_refresh_summary_data_updates_deal_type_summary(self) -> None:
        conn = _run_refresh()

        self.assertTrue(
            any("DELETE FROM pdx.agreement_deal_type_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_overview_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_ownership_mix_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_ownership_deal_size_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_buyer_type_matrix_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_target_industry_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_industry_pairing_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_filter_option_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any(
                "DELETE FROM pdx.agreement_metadata_field_coverage_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any(
                "DELETE FROM pdx.agreement_counsel_leaderboard_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any("DELETE FROM pdx.agreement_index_summary" in sql for sql in conn.executed_sql)
        )
        summary_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.summary_data" in sql
        )
        sections_agg_sql = next(
            sql
            for sql in conn.executed_sql
            if "CREATE TEMPORARY TABLE tmp_sections_agg (PRIMARY KEY (agreement_uuid)) AS" in sql
        )
        self.assertIn("AND x.latest = 1", sections_agg_sql)
        self.assertIn("AND x.status = 'verified'", sections_agg_sql)
        self.assertIn("FROM pdx.agreements AS a", summary_insert_sql)
        self.assertIn("COALESCE(LOWER(a.status), '') <> 'invalid'", summary_insert_sql)
        self.assertIn(
            "NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)",
            summary_insert_sql,
        )
        status_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_status_summary" in sql
        )
        self.assertIn("COALESCE(LOWER(a.status), '') <> 'invalid'", status_insert_sql)
        self.assertIn(
            "NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)",
            status_insert_sql,
        )
        deal_type_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_deal_type_summary" in sql
        )
        self.assertIn("FROM tmp_xml_eligible x", deal_type_insert_sql)
        self.assertIn("COALESCE(a.deal_type, 'unknown')", deal_type_insert_sql)
        self.assertIn("COUNT(*) AS `count`", deal_type_insert_sql)
        self.assertIn("COALESCE(LOWER(a.status), '') <> 'invalid'", deal_type_insert_sql)
        self.assertIn(
            "NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)",
            deal_type_insert_sql,
        )
        overview_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_overview_summary" in sql
        )
        self.assertIn("COALESCE(a.metadata, 0) = 1", overview_insert_sql)
        self.assertIn("metadata_covered_agreements", overview_insert_sql)
        self.assertIn("taxonomy_covered_sections", overview_insert_sql)
        self.assertNotIn("section_standard_id_gold_label", overview_insert_sql)
        self.assertIn("TRIM(s.section_standard_id) <> '[]'", overview_insert_sql)
        self.assertIn("JOIN tmp_xml_latest x", overview_insert_sql)
        self.assertIn("AND x.status = 'verified'", overview_insert_sql)
        self.assertIn("TRIM(a3.filing_date) REGEXP '^[0-9]{4}-[0-9]{2}-[0-9]{2}'", overview_insert_sql)
        self.assertIn("SUBSTRING(TRIM(a3.filing_date), 1, 10)", overview_insert_sql)
        self.assertNotIn("a3.filing_date != ''", overview_insert_sql)
        self.assertIn(
            "NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)",
            overview_insert_sql,
        )
        # The overview table's DDL lives in the hand-run SQL file, not in the refresh.
        summary_tables_sql = _SUMMARY_TABLES_SQL.read_text(encoding="utf-8")
        self.assertIn("metadata_covered_agreements BIGINT NULL", summary_tables_sql)
        self.assertIn("taxonomy_covered_sections BIGINT NULL", summary_tables_sql)
        self.assertIn(
            "ADD COLUMN IF NOT EXISTS metadata_covered_agreements BIGINT NULL", summary_tables_sql
        )
        self.assertIn("ADD COLUMN IF NOT EXISTS taxonomy_covered_sections BIGINT NULL", summary_tables_sql)
        ownership_mix_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_ownership_mix_summary" in sql
        )
        self.assertIn("FROM tmp_agreement_trends_base", ownership_mix_insert_sql)
        self.assertIn("GROUP BY filing_year, target_bucket", ownership_mix_insert_sql)
        target_industry_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_target_industry_summary" in sql
        )
        self.assertIn("FROM tmp_agreement_trends_base", target_industry_insert_sql)
        self.assertIn("GROUP BY filing_year, target_industry", target_industry_insert_sql)
        pairing_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_industry_pairing_summary" in sql
        )
        self.assertIn("GROUP BY target_industry, acquirer_industry", pairing_insert_sql)
        filter_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_filter_option_summary" in sql
        )
        self.assertIn("FROM tmp_filter_option_base", filter_insert_sql)
        leaderboard_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_counsel_leaderboard_summary" in sql
        )
        self.assertIn("FROM pdx.agreement_counsel ac", leaderboard_insert_sql)
        self.assertIn("GROUP BY side, counsel_key, counsel, year", leaderboard_insert_sql)
        index_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_index_summary" in sql
        )
        self.assertIn("FROM tmp_agreement_index_base", index_insert_sql)
        coverage_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.agreement_metadata_field_coverage_summary" in sql
        )
        self.assertIn("processed_coverage_pct", coverage_insert_sql)
        self.assertTrue(
            any(
                "transaction_price_total_processed_covered_agreements" in sql
                for sql in conn.executed_sql
            )
        )
        for table in (
            "agreement_deal_type_summary",
            "agreement_overview_summary",
            "agreement_ownership_mix_summary",
            "agreement_ownership_deal_size_summary",
            "agreement_buyer_type_matrix_summary",
            "agreement_target_industry_summary",
            "agreement_industry_pairing_summary",
        ):
            self.assertIn(f"CREATE TABLE IF NOT EXISTS {table} (", summary_tables_sql)

    def test_refresh_summary_data_uses_canonical_stage_sql(self) -> None:
        conn = _run_refresh()

        stage_sql = next(
            sql for sql in conn.executed_sql if "CREATE TEMPORARY TABLE tmp_stage_state (PRIMARY KEY (agreement_uuid)) AS" in sql
        )
        # The stage query itself runs on SQLite in test_pipeline_state_sql; here
        # it must be embedded unchanged, so the summary cannot drift from it.
        self.assertEqual(
            " ".join(stage_sql.split()),
            " ".join(
                (
                    "CREATE TEMPORARY TABLE tmp_stage_state (PRIMARY KEY (agreement_uuid)) AS "
                    + canonical_stage_state_sql("pdx", include_year=True)
                ).split()
            ),
        )


class RefreshSummaryTablesTests(unittest.TestCase):
    def test_deletes_every_summary_table_once_in_order_inside_the_transaction(self) -> None:
        context = Mock()
        context.instance.get_runs = Mock(side_effect=AssertionError("should not inspect other runs"))

        conn = _run_refresh(context=context)

        context.instance.get_runs.assert_not_called()
        context.log.info.assert_called_once_with("summary_data refreshed.")
        transaction = _refresh_transaction(conn)
        deletes = [sql for sql in conn.executed_sql if sql.startswith("DELETE")]
        self.assertEqual(
            deletes,
            [
                "DELETE FROM pdx.summary_data",
                "DELETE FROM pdx.agreement_status_summary",
                "DELETE FROM pdx.agreement_deal_type_summary",
                "DELETE FROM pdx.agreement_overview_summary",
                "DELETE FROM pdx.agreement_ownership_mix_summary",
                "DELETE FROM pdx.agreement_ownership_deal_size_summary",
                "DELETE FROM pdx.agreement_buyer_type_matrix_summary",
                "DELETE FROM pdx.agreement_target_industry_summary",
                "DELETE FROM pdx.agreement_industry_pairing_summary",
                "DELETE FROM pdx.agreement_filter_option_summary",
                "DELETE FROM pdx.agreement_metadata_field_coverage_summary",
                "DELETE FROM pdx.agreement_counsel_leaderboard_summary",
                "DELETE FROM pdx.agreement_index_summary",
            ],
        )
        self.assertEqual(transaction[: len(deletes)], deletes)
        self.assertEqual(conn.events[conn.events.index(transaction[-1]) + 1], "COMMIT")

    def test_no_implicit_commit_statement_runs_inside_the_transaction(self) -> None:
        conn = _run_refresh()

        transaction = _refresh_transaction(conn)
        inserts = [sql for sql in transaction if "INSERT INTO pdx." in sql]
        self.assertGreaterEqual(len(inserts), 13)
        self.assertEqual(
            [sql for sql in transaction if _IMPLICIT_COMMIT.match(sql)], []
        )
        # ALTER commits even on a temporary table, so temp keys are declared inline.
        self.assertFalse(any("ALTER TABLE tmp_" in sql for sql in conn.executed_sql))
        self.assertFalse(any(sql.lstrip().startswith("TRUNCATE") for sql in conn.executed_sql))
        begin = conn.events.index("BEGIN")
        for index, sql in enumerate(conn.events):
            if "CREATE TABLE IF NOT EXISTS" in sql or "CREATE TEMPORARY TABLE" in sql:
                self.assertLess(index, begin, sql)

    def test_each_temp_table_commits_as_soon_as_it_is_built(self) -> None:
        conn = _run_refresh()

        temp_builds = [
            index
            for index, sql in enumerate(conn.events)
            if sql.lstrip().startswith("CREATE TEMPORARY TABLE")
        ]
        self.assertEqual(len(temp_builds), 9)
        for index in temp_builds:
            sql = conn.events[index]
            self.assertIn("(PRIMARY KEY (agreement_uuid)) AS", sql)
            self.assertEqual(conn.events[index + 1], "COMMIT", sql)

    def test_failure_rolls_back_the_transaction_and_releases_the_lock(self) -> None:
        def fail_on_index_insert(sql: str, params: object) -> FakeResult:
            if "INSERT INTO pdx.agreement_index_summary" in sql:
                raise RuntimeError("insert failed")
            return _lock_free(sql, params)

        conn = _TxnConnection(fail_on_index_insert)
        with self.assertRaisesRegex(RuntimeError, "insert failed"):
            refresh_summary_data(None, cast(DBResource, cast(object, _TxnDB(conn))))

        transaction = _refresh_transaction(conn)
        end = conn.events.index(transaction[-1]) + 1
        self.assertEqual(conn.events[end], "ROLLBACK")
        self.assertNotIn("COMMIT", conn.events[conn.events.index("BEGIN") : end])
        self.assertEqual(
            conn.events[-2:], ["SELECT RELEASE_LOCK(:lock_name)", "COMMIT"]
        )

    def test_refresh_runs_no_ddl_on_permanent_tables(self) -> None:
        conn = _run_refresh()

        ddl = [
            sql
            for sql in conn.executed_sql
            if re.match(r"^\s*(CREATE\s+TABLE|ALTER\s+TABLE)", sql, re.IGNORECASE)
        ]
        self.assertEqual(ddl, [])
        checks = [sql for sql in conn.executed_sql if "information_schema" in sql]
        self.assertEqual(len(checks), 2)
        first_delete = next(i for i, sql in enumerate(conn.executed_sql) if sql.startswith("DELETE"))
        self.assertLess(conn.executed_sql.index(checks[-1]), first_delete)

    def test_missing_summary_table_stops_before_any_change_and_releases_the_lock(self) -> None:
        def no_pairing_table(sql: str, params: object) -> FakeResult:
            tables = tuple(t for t in _SUMMARY_TABLES if t != "agreement_industry_pairing_summary")
            return _schema_answer(sql, tables=tables) or _lock_free(sql, params)

        conn = _TxnConnection(no_pairing_table)
        with self.assertRaisesRegex(RuntimeError, "agreement_industry_pairing_summary"):
            refresh_summary_data(None, cast(DBResource, cast(object, _TxnDB(conn))))

        self.assertFalse(any(sql.startswith(("DELETE", "INSERT", "CREATE")) for sql in conn.executed_sql))
        self.assertEqual(conn.events[-2:], ["SELECT RELEASE_LOCK(:lock_name)", "COMMIT"])

    def test_missing_overview_column_names_the_sql_file(self) -> None:
        def no_taxonomy_column(sql: str, params: object) -> FakeResult:
            return _schema_answer(sql, columns=("metadata_covered_agreements",)) or _lock_free(sql, params)

        conn = _TxnConnection(no_taxonomy_column)
        with self.assertRaisesRegex(
            RuntimeError, r"taxonomy_covered_sections\. Run etl/sql/migrations/20261215_summary_tables\.sql"
        ):
            refresh_summary_data(None, cast(DBResource, cast(object, _TxnDB(conn))))

        self.assertFalse(any(sql.startswith(("DELETE", "INSERT", "CREATE")) for sql in conn.executed_sql))

    def test_required_refresh_fails_when_the_lock_is_unavailable(self) -> None:
        for result in (0, None):
            with self.subTest(result=result):
                conn = _TxnConnection(lambda _sql, _params: FakeResult([{"got_lock": result}]))
                with self.assertRaisesRegex(RuntimeError, "Retry the summary refresh"):
                    refresh_summary_data(None, cast(DBResource, cast(object, _TxnDB(conn))))
                self.assertEqual(conn.executed_sql, ["SELECT GET_LOCK(:lock_name, :timeout_seconds) AS got_lock"])

    def test_lock_error_is_not_a_concurrent_writer(self) -> None:
        context = Mock()
        with self.assertRaisesRegex(RuntimeError, "Retry the summary refresh"):
            _run_refresh(lambda _sql, _params: FakeResult([{"got_lock": None}]), context=context)
        context.log.info.assert_not_called()

    def test_busy_lock_skips_the_refresh(self) -> None:
        context = Mock()

        conn = _run_refresh(
            lambda _sql, _params: FakeResult([{"got_lock": 0}]), context=context
        )

        self.assertEqual(
            conn.executed_sql, ["SELECT GET_LOCK(:lock_name, :timeout_seconds) AS got_lock"]
        )
        context.log.warning.assert_called_once_with(
            "Skipping summary_data refresh; lock busy (pdx.summary_data_refresh)."
        )
        context.log.info.assert_not_called()


class QuantileTests(unittest.TestCase):
    def test_empty_values_return_none(self) -> None:
        self.assertIsNone(_quantile([], 0.5))

    def test_single_value_returns_itself(self) -> None:
        for percentile in (0.25, 0.5, 0.75):
            self.assertEqual(_quantile([7.0], percentile), 7.0)

    def test_interpolates_between_neighbors(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(cast(float, _quantile(values, 0.25)), 1.75)
        self.assertAlmostEqual(cast(float, _quantile(values, 0.5)), 2.5)
        self.assertAlmostEqual(cast(float, _quantile(values, 0.75)), 3.25)

    def test_unsorted_input_gives_the_same_result(self) -> None:
        for percentile in (0.25, 0.5, 0.75):
            self.assertEqual(
                _quantile([4.0, 1.0, 3.0, 2.0], percentile),
                _quantile([1.0, 2.0, 3.0, 4.0], percentile),
            )


class _TrendsConn(RecordingConnection):
    """Answers the three SELECTs of the trends refresh and records every call."""

    def __init__(
        self,
        *,
        value_rows: list[dict[str, object]],
        ownership_count_rows: list[dict[str, object]],
        buyer_count_rows: list[dict[str, object]],
    ) -> None:
        super().__init__(result_spec=_TRENDS_RESULT)
        self._value_rows = value_rows
        self._ownership_count_rows = ownership_count_rows
        self._buyer_count_rows = buyer_count_rows

    def respond(self, sql: str, params: object) -> FakeResult:
        if "CAST(transaction_price_total AS DOUBLE)" in sql:
            return FakeResult(self._value_rows)
        if "FROM pdx.agreement_ownership_mix_summary" in sql:
            return FakeResult(self._ownership_count_rows)
        if "GROUP BY target_bucket, buyer_bucket" in sql:
            return FakeResult(self._buyer_count_rows)
        return FakeResult()

    def params_for(self, table: str) -> list[dict[str, object]]:
        matches = [params for sql, params in self.executed if f"INSERT INTO {table}" in sql]
        if len(matches) != 1:
            raise AssertionError(f"expected one INSERT into {table}, got {len(matches)}")
        return cast(list[dict[str, object]], matches[0])


class AgreementTrendsSummaryTests(unittest.TestCase):
    def test_undated_prices_count_only_toward_all_time_medians(self) -> None:
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        with engine.begin() as conn:
            _ = conn.exec_driver_sql("""
                CREATE TABLE tmp_agreement_trends_base (
                    filing_year, target_bucket, buyer_bucket, transaction_price_total,
                    target_industry, acquirer_industry
                )
            """)
            _ = conn.exec_driver_sql("""
                INSERT INTO tmp_agreement_trends_base VALUES
                    (2020, 'public', 'public_buyer', 100, 'x', 'y'),
                    (NULL, 'public', 'public_buyer', 900, 'x', 'y'),
                    (NULL, 'public', 'public_buyer',   0, 'x', 'y'),
                    (NULL, 'public', 'private_equity', 200, 'x', 'y')
            """)
            for table, columns in {
                "ownership_mix": "year, target_bucket, deal_count, total_transaction_value",
                "target_industry": "year, industry, deal_count, total_transaction_value",
                "industry_pairing": "target_industry, acquirer_industry, deal_count, total_transaction_value",
                "ownership_deal_size": (
                    "year, target_bucket, deal_count, p25_transaction_value, "
                    "median_transaction_value, p75_transaction_value"
                ),
                "buyer_type_matrix": "target_bucket, buyer_bucket, deal_count, median_transaction_value",
            }.items():
                _ = conn.exec_driver_sql(f"CREATE TABLE agreement_{table}_summary ({columns})")

            _refresh_agreement_trends_summary_tables(conn, schema="main")

            buyers = conn.exec_driver_sql("""
                SELECT buyer_bucket, deal_count, median_transaction_value
                FROM agreement_buyer_type_matrix_summary ORDER BY buyer_bucket
            """).all()
            self.assertEqual(buyers, [("private_equity", 1, 200), ("public_buyer", 3, 500)])
            annual = conn.exec_driver_sql("""
                SELECT year, deal_count, median_transaction_value
                FROM agreement_ownership_deal_size_summary
            """).all()
            self.assertEqual(annual, [(2020, 1, 100)])

    def _run(self) -> _TrendsConn:
        conn = _TrendsConn(
            value_rows=[
                {"filing_year": 2020, "target_bucket": "public", "buyer_bucket": "public_buyer", "transaction_price_total": 40.0},
                {"filing_year": Decimal("2020"), "target_bucket": "public", "buyer_bucket": "public_buyer", "transaction_price_total": "10"},
                {"filing_year": 2020, "target_bucket": "public", "buyer_bucket": "public_buyer", "transaction_price_total": Decimal("30")},
                {"filing_year": 2020, "target_bucket": "public", "buyer_bucket": "public_buyer", "transaction_price_total": 20},
                {"filing_year": 2020, "target_bucket": "private", "buyer_bucket": "private_equity", "transaction_price_total": 5.0},
            ],
            ownership_count_rows=[
                {"year": 2020, "target_bucket": "public", "deal_count": 4},
                {"year": 2020, "target_bucket": "private", "deal_count": Decimal("1")},
                {"year": 2021, "target_bucket": "public", "deal_count": 2},
            ],
            buyer_count_rows=[
                {"target_bucket": "public", "buyer_bucket": "public_buyer", "deal_count": 4},
                {"target_bucket": "private", "buyer_bucket": "private_equity", "deal_count": 1},
                {"target_bucket": "private", "buyer_bucket": None, "deal_count": 3},
            ],
        )
        _refresh_agreement_trends_summary_tables(
            cast(Connection, cast(object, conn)), schema="pdx"
        )
        return conn

    def test_deal_size_rows_carry_counts_and_quantiles(self) -> None:
        conn = self._run()
        rows = conn.params_for("pdx.agreement_ownership_deal_size_summary")
        self.assertEqual(
            rows,
            [
                {
                    "year": 2020,
                    "target_bucket": "public",
                    "deal_count": 4,
                    "p25_transaction_value": 17.5,
                    "median_transaction_value": 25.0,
                    "p75_transaction_value": 32.5,
                },
                {
                    "year": 2020,
                    "target_bucket": "private",
                    "deal_count": 1,
                    "p25_transaction_value": 5.0,
                    "median_transaction_value": 5.0,
                    "p75_transaction_value": 5.0,
                },
                {
                    "year": 2021,
                    "target_bucket": "public",
                    "deal_count": 2,
                    "p25_transaction_value": None,
                    "median_transaction_value": None,
                    "p75_transaction_value": None,
                },
            ],
        )

    def test_buyer_matrix_rows_carry_counts_and_medians(self) -> None:
        conn = self._run()
        rows = conn.params_for("pdx.agreement_buyer_type_matrix_summary")
        self.assertEqual(
            rows,
            [
                {
                    "target_bucket": "public",
                    "buyer_bucket": "public_buyer",
                    "deal_count": 4,
                    "median_transaction_value": 25.0,
                },
                {
                    "target_bucket": "private",
                    "buyer_bucket": "private_equity",
                    "deal_count": 1,
                    "median_transaction_value": 5.0,
                },
            ],
        )


if __name__ == "__main__":
    _ = unittest.main()
