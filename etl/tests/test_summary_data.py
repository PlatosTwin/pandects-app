# pyright: reportAny=false, reportPrivateUsage=false
import unittest
from decimal import Decimal
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

from sqlalchemy.engine import Connection

from etl.defs.resources import DBResource
from etl.utils.summary_data import (
    _coerce_float,
    _coerce_int,
    _quantile,
    _refresh_agreement_trends_summary_tables,
    refresh_summary_data,
)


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
        class _ScalarResult:
            def __init__(self, value: object):
                self._value = value

            def scalar(self) -> object:
                return self._value

            def mappings(self) -> "_ScalarResult":
                return self

            def all(self) -> list[object]:
                return []

        class _FakeConn:
            def __init__(self) -> None:
                self.executed_sql: list[str] = []

            def execute(self, statement: object, *_args: object, **_kwargs: object) -> _ScalarResult:
                sql = str(statement)
                self.executed_sql.append(sql)
                if "GET_LOCK" in sql:
                    return _ScalarResult(1)
                return _ScalarResult(None)

        class _BeginContext:
            def __init__(self, conn: _FakeConn):
                self._conn = conn

            def __enter__(self) -> _FakeConn:
                return self._conn

            def __exit__(self, *_exc: object) -> None:
                return None

        class _FakeEngine:
            def __init__(self, conn: _FakeConn):
                self._conn = conn

            def begin(self) -> _BeginContext:
                return _BeginContext(self._conn)

        conn = _FakeConn()
        engine = _FakeEngine(conn)
        db = SimpleNamespace(database="pdx", get_engine=lambda: engine)

        refresh_summary_data(None, cast(DBResource, cast(object, db)))

        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_deal_type_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_overview_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_ownership_mix_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_ownership_deal_size_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_buyer_type_matrix_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_target_industry_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_industry_pairing_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_filter_option_summary" in sql for sql in conn.executed_sql)
        )
        self.assertTrue(
            any(
                "TRUNCATE TABLE pdx.agreement_metadata_field_coverage_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any(
                "TRUNCATE TABLE pdx.agreement_counsel_leaderboard_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any("TRUNCATE TABLE pdx.agreement_index_summary" in sql for sql in conn.executed_sql)
        )
        summary_insert_sql = next(
            sql
            for sql in conn.executed_sql
            if "INSERT INTO pdx.summary_data" in sql
        )
        sections_agg_sql = next(
            sql
            for sql in conn.executed_sql
            if "CREATE TEMPORARY TABLE tmp_sections_agg AS" in sql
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
        self.assertIn("section_standard_id_gold_label", overview_insert_sql)
        self.assertIn("TRIM(s.section_standard_id) <> '[]'", overview_insert_sql)
        self.assertIn("TRIM(s.section_standard_id_gold_label) <> '[]'", overview_insert_sql)
        self.assertIn("JOIN tmp_xml_latest x", overview_insert_sql)
        self.assertIn("AND x.status = 'verified'", overview_insert_sql)
        self.assertIn("TRIM(a3.filing_date) REGEXP '^[0-9]{4}-[0-9]{2}-[0-9]{2}'", overview_insert_sql)
        self.assertIn("SUBSTRING(TRIM(a3.filing_date), 1, 10)", overview_insert_sql)
        self.assertNotIn("a3.filing_date != ''", overview_insert_sql)
        self.assertIn(
            "NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)",
            overview_insert_sql,
        )
        ensure_table_sql = next(
            sql
            for sql in conn.executed_sql
            if "CREATE TABLE IF NOT EXISTS pdx.agreement_overview_summary" in sql
        )
        self.assertIn("metadata_covered_agreements BIGINT NULL", ensure_table_sql)
        self.assertIn("taxonomy_covered_sections BIGINT NULL", ensure_table_sql)
        self.assertTrue(
            any(
                "ADD COLUMN IF NOT EXISTS metadata_covered_agreements BIGINT NULL" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any(
                "ADD COLUMN IF NOT EXISTS taxonomy_covered_sections BIGINT NULL" in sql
                for sql in conn.executed_sql
            )
        )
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
        self.assertTrue(
            any(
                "CREATE TABLE IF NOT EXISTS pdx.agreement_ownership_mix_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any(
                "CREATE TABLE IF NOT EXISTS pdx.agreement_ownership_deal_size_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any(
                "CREATE TABLE IF NOT EXISTS pdx.agreement_buyer_type_matrix_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any(
                "CREATE TABLE IF NOT EXISTS pdx.agreement_target_industry_summary" in sql
                for sql in conn.executed_sql
            )
        )
        self.assertTrue(
            any(
                "CREATE TABLE IF NOT EXISTS pdx.agreement_industry_pairing_summary" in sql
                for sql in conn.executed_sql
            )
        )

    def test_refresh_summary_data_uses_canonical_stage_sql(self) -> None:
        class _ScalarResult:
            def __init__(self, value: object):
                self._value = value

            def scalar(self) -> object:
                return self._value

            def mappings(self) -> "_ScalarResult":
                return self

            def all(self) -> list[object]:
                return []

        class _FakeConn:
            def __init__(self) -> None:
                self.executed_sql: list[str] = []

            def execute(self, statement: object, *_args: object, **_kwargs: object) -> _ScalarResult:
                sql = str(statement)
                self.executed_sql.append(sql)
                if "GET_LOCK" in sql:
                    return _ScalarResult(1)
                return _ScalarResult(None)

        class _BeginContext:
            def __init__(self, conn: _FakeConn):
                self._conn = conn

            def __enter__(self) -> _FakeConn:
                return self._conn

            def __exit__(self, *_exc: object) -> None:
                return None

        class _FakeEngine:
            def __init__(self, conn: _FakeConn):
                self._conn = conn

            def begin(self) -> _BeginContext:
                return _BeginContext(self._conn)

        conn = _FakeConn()
        engine = _FakeEngine(conn)
        db = SimpleNamespace(database="pdx", get_engine=lambda: engine)
        refresh_summary_data(None, cast(DBResource, cast(object, db)))

        stage_sql = next(
            sql for sql in conn.executed_sql if "CREATE TEMPORARY TABLE tmp_stage_state AS" in sql
        )
        self.assertIn("WITH page_counts AS", stage_sql)
        self.assertIn("WHEN latest_xml_status IS NULL THEN 'red'", stage_sql)
        self.assertIn("WHEN latest_xml_status = 'invalid' THEN 'red'", stage_sql)
        self.assertIn("WHEN body_page_count = 0 THEN 'red'", stage_sql)


class _RefreshResult:
    def __init__(self, scalar: object = None) -> None:
        self._scalar = scalar

    def scalar(self) -> object:
        return self._scalar

    def mappings(self) -> "_RefreshResult":
        return self

    def all(self) -> list[object]:
        return []


class _RefreshConn:
    def __init__(self) -> None:
        self.executed_sql: list[str] = []

    def execute(self, statement: object, *_args: object) -> _RefreshResult:
        sql = str(statement)
        self.executed_sql.append(sql)
        return _RefreshResult(1 if "GET_LOCK" in sql else None)

    def begin(self) -> "_RefreshConn":
        return self

    def __enter__(self) -> "_RefreshConn":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class RefreshSummaryTablesTests(unittest.TestCase):
    def test_truncates_every_summary_table_once_in_order(self) -> None:
        conn = _RefreshConn()
        db = SimpleNamespace(database="pdx", get_engine=lambda: conn)
        context = Mock()
        context.instance.get_runs = Mock(side_effect=AssertionError("should not inspect other runs"))

        refresh_summary_data(context, cast(DBResource, cast(object, db)))

        context.instance.get_runs.assert_not_called()
        context.log.info.assert_called_once_with("summary_data refreshed.")
        truncates = [sql for sql in conn.executed_sql if sql.startswith("TRUNCATE")]
        self.assertEqual(
            truncates,
            [
                "TRUNCATE TABLE pdx.summary_data",
                "TRUNCATE TABLE pdx.agreement_status_summary",
                "TRUNCATE TABLE pdx.agreement_deal_type_summary",
                "TRUNCATE TABLE pdx.agreement_overview_summary",
                "TRUNCATE TABLE pdx.agreement_ownership_mix_summary",
                "TRUNCATE TABLE pdx.agreement_ownership_deal_size_summary",
                "TRUNCATE TABLE pdx.agreement_buyer_type_matrix_summary",
                "TRUNCATE TABLE pdx.agreement_target_industry_summary",
                "TRUNCATE TABLE pdx.agreement_industry_pairing_summary",
                "TRUNCATE TABLE pdx.agreement_filter_option_summary",
                "TRUNCATE TABLE pdx.agreement_metadata_field_coverage_summary",
                "TRUNCATE TABLE pdx.agreement_counsel_leaderboard_summary",
                "TRUNCATE TABLE pdx.agreement_index_summary",
            ],
        )
        first_truncate = conn.executed_sql.index(truncates[0])
        last_ensure = max(
            index for index, sql in enumerate(conn.executed_sql) if "CREATE TABLE IF NOT EXISTS" in sql
        )
        first_temp_table = next(
            index for index, sql in enumerate(conn.executed_sql) if "CREATE TEMPORARY TABLE" in sql
        )
        self.assertLess(last_ensure, first_truncate)
        self.assertLess(conn.executed_sql.index(truncates[-1]), first_temp_table)

    def test_busy_lock_skips_the_refresh(self) -> None:
        class _BusyLockConn(_RefreshConn):
            def execute(self, statement: object, *_args: object) -> _RefreshResult:
                self.executed_sql.append(str(statement))
                return _RefreshResult(0)

        conn = _BusyLockConn()
        db = SimpleNamespace(database="pdx", get_engine=lambda: conn)
        context = Mock()

        refresh_summary_data(context, cast(DBResource, cast(object, db)))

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


class _TrendsResult:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def mappings(self) -> "_TrendsResult":
        return self

    def all(self) -> list[dict[str, object]]:
        return self._rows


class _TrendsConn:
    """Answers the three SELECTs of the trends refresh and records every call."""

    def __init__(
        self,
        *,
        value_rows: list[dict[str, object]],
        ownership_count_rows: list[dict[str, object]],
        buyer_count_rows: list[dict[str, object]],
    ) -> None:
        self._value_rows = value_rows
        self._ownership_count_rows = ownership_count_rows
        self._buyer_count_rows = buyer_count_rows
        self.calls: list[tuple[str, object]] = []

    def execute(self, statement: object, params: object | None = None) -> _TrendsResult:
        sql = str(statement)
        self.calls.append((sql, params))
        if "CAST(transaction_price_total AS DOUBLE)" in sql:
            return _TrendsResult(self._value_rows)
        if "FROM pdx.agreement_ownership_mix_summary" in sql:
            return _TrendsResult(self._ownership_count_rows)
        if "GROUP BY target_bucket, buyer_bucket" in sql:
            return _TrendsResult(self._buyer_count_rows)
        return _TrendsResult([])

    def params_for(self, table: str) -> list[dict[str, object]]:
        matches = [params for sql, params in self.calls if f"INSERT INTO {table}" in sql]
        if len(matches) != 1:
            raise AssertionError(f"expected one INSERT into {table}, got {len(matches)}")
        return cast(list[dict[str, object]], matches[0])


class AgreementTrendsSummaryTests(unittest.TestCase):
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
