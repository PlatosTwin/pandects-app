import unittest
from datetime import date
from decimal import Decimal
from typing import cast

from backend.services.counsel_leaderboards import build_counsel_leaderboards_from_summary_rows


def _dict_value(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload[key]
    if not isinstance(value, dict):
        raise AssertionError(f"Expected {key} to be an object.")
    return cast(dict[str, object], value)


def _list_of_dicts(payload: dict[str, object], key: str) -> list[dict[str, object]]:
    value = payload[key]
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise AssertionError(f"Expected {key} to be a list of objects.")
    return cast(list[dict[str, object]], value)


class CounselLeaderboardsFromSummaryRowsTests(unittest.TestCase):
    def test_aggregates_by_counsel_key_and_picks_most_common_display_name(self) -> None:
        payload = build_counsel_leaderboards_from_summary_rows(
            [
                {
                    "side": "buy_side",
                    "year": 2021,
                    "counsel_key": "wiggin dana",
                    "counsel": "Wiggin & Dana",
                    "deal_count": 2,
                    "total_transaction_value": Decimal("100"),
                },
                {
                    "side": "buy_side",
                    "year": "2022-03-01",
                    "counsel_key": "wiggin dana",
                    "counsel": "Wiggin and Dana LLP",
                    "deal_count": 1,
                    "total_transaction_value": "50.5",
                },
            ]
        )
        buy_side = _dict_value(payload, "buy_side")
        top_by_count = _list_of_dicts(buy_side, "top_by_count")
        self.assertEqual(
            top_by_count,
            [
                {
                    "counsel": "Wiggin & Dana",
                    "deal_count": 3,
                    "total_transaction_value": 150.5,
                    "years": [
                        {"year": 2021, "deal_count": 2, "total_transaction_value": 100.0},
                        {"year": 2022, "deal_count": 1, "total_transaction_value": 50.5},
                    ],
                }
            ],
        )
        annual = _list_of_dicts(buy_side, "annual")
        self.assertEqual([row["year"] for row in annual], [2022, 2021])
        self.assertEqual(
            _list_of_dicts(annual[0], "top_by_value"),
            [
                {
                    "counsel": "Wiggin & Dana",
                    "deal_count": 1,
                    "total_transaction_value": 50.5,
                    "years": [
                        {"year": 2022, "deal_count": 1, "total_transaction_value": 50.5}
                    ],
                }
            ],
        )
        sell_side = _dict_value(payload, "sell_side")
        self.assertEqual(sell_side, {"top_by_count": [], "top_by_value": [], "annual": []})

    def test_skips_rows_without_side_year_name_or_deals(self) -> None:
        valid = {
            "side": "sell_side",
            "year": date(2020, 5, 1),
            "counsel": "Goodwin Procter",
            "deal_count": 1,
            "total_transaction_value": None,
        }
        payload = build_counsel_leaderboards_from_summary_rows(
            [
                valid,
                {**valid, "side": "other"},
                {**valid, "year": None},
                {**valid, "year": "n/a"},
                {**valid, "counsel": "  "},
                {**valid, "deal_count": 0},
            ]
        )
        top_by_count = _list_of_dicts(_dict_value(payload, "sell_side"), "top_by_count")
        self.assertEqual(
            top_by_count,
            [
                {
                    "counsel": "Goodwin Procter",
                    "deal_count": 1,
                    "total_transaction_value": 0.0,
                    "years": [{"year": 2020, "deal_count": 1, "total_transaction_value": 0.0}],
                }
            ],
        )

    def test_orders_by_count_and_by_value_and_applies_limit(self) -> None:
        rows: list[dict[str, object]] = [
            {"side": "buy_side", "year": 2023, "counsel": "Alpha", "deal_count": 3, "total_transaction_value": 10},
            {"side": "buy_side", "year": 2023, "counsel": "Beta", "deal_count": 1, "total_transaction_value": 500},
            {"side": "buy_side", "year": 2023, "counsel": "Gamma", "deal_count": 2, "total_transaction_value": 20},
        ]
        payload = build_counsel_leaderboards_from_summary_rows(rows, limit=2)
        buy_side = _dict_value(payload, "buy_side")
        self.assertEqual(
            [row["counsel"] for row in _list_of_dicts(buy_side, "top_by_count")],
            ["Alpha", "Gamma"],
        )
        self.assertEqual(
            [row["counsel"] for row in _list_of_dicts(buy_side, "top_by_value")],
            ["Beta", "Gamma"],
        )


if __name__ == "__main__":
    unittest.main()
