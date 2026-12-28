"""live_filter_options returns what the old raw-SQL list_filter_options returned.

The reference query below is the SQL text MCP list_filter_options ran before the
query moved into ``services/agreements/filter_options.py``. The fixture adds rows
for each rule the query applies: gated and verified, gated and unverified,
gated with a NULL verified, no sections, XML that is not latest, XML that is not
verified, and empty or NULL values.
"""

from __future__ import annotations

import unittest
from typing import cast

from sqlalchemy import column, event, select, text
from sqlalchemy.dialects import mysql

import backend.tests.test_mcp as mcp_fixture
from backend.services.agreements.filter_options import (
    LIVE_AGREEMENT_OPTION_COLUMNS,
    LIVE_CATEGORY_COLUMNS,
    LIVE_COUNSEL_OPTION_SIDES,
    _category_aggregate,
    live_filter_options,
)

_ELIGIBLE = "NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)"
_HAS_SECTIONS = "EXISTS (SELECT 1 FROM sections s WHERE s.agreement_uuid = a.agreement_uuid)"
_XML_OK = (
    "EXISTS (SELECT 1 FROM xml x WHERE x.agreement_uuid = a.agreement_uuid "
    "AND x.latest = 1 AND x.status = 'verified')"
)


def _reference_sql(field_name: str) -> str:
    side = LIVE_COUNSEL_OPTION_SIDES.get(field_name)
    if side is not None:
        return f"""
            SELECT DISTINCT c.canonical_name
            FROM agreement_counsel ac
            JOIN counsel c ON c.counsel_id = ac.counsel_id
            JOIN agreements a ON a.agreement_uuid = ac.agreement_uuid
            WHERE ac.side = '{side}'
              AND c.canonical_name IS NOT NULL
              AND c.canonical_name <> ''
              AND {_ELIGIBLE} AND {_HAS_SECTIONS} AND {_XML_OK}
            ORDER BY c.canonical_name
        """
    column = LIVE_AGREEMENT_OPTION_COLUMNS[field_name]
    return f"""
        SELECT DISTINCT a.{column}
        FROM agreements a
        WHERE a.{column} IS NOT NULL
          AND a.{column} <> ''
          AND {_ELIGIBLE} AND {_HAS_SECTIONS} AND {_XML_OK}
        ORDER BY a.{column}
    """


# (uuid, target, gated, verified, has_section, xml_latest, xml_status)
_EDGE_ROWS: tuple[tuple[str, str, object, object, bool, int, str], ...] = (
    ("e1", "Gated Verified Co", 1, 1, True, 1, "verified"),
    ("e2", "Gated Unverified Co", 1, 0, True, 1, "verified"),
    ("e3", "Gated Null Verified Co", 1, None, True, 1, "verified"),
    ("e4", "No Sections Co", 0, 1, False, 1, "verified"),
    ("e5", "Old Xml Co", 0, 1, True, 0, "verified"),
    ("e6", "Invalid Xml Co", 0, 1, True, 1, "invalid"),
    ("e7", "", None, 1, True, 1, "verified"),
    ("e8", "Null Gated Co", None, None, True, 1, "verified"),
)


class LiveFilterOptionValuesTests(mcp_fixture.McpFixtureCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        app_module = cls.app_module
        with cls.app.app_context():
            with app_module.db.engine.begin() as conn:
                for index, (uuid, target, gated, verified, has_section, latest, status) in enumerate(_EDGE_ROWS):
                    conn.execute(
                        text(
                            "INSERT INTO agreements (agreement_uuid, filing_date, target, acquirer, "
                            "verified, gated, target_industry, purpose) VALUES "
                            "(:uuid, '2023-01-01', :target, :acquirer, :verified, :gated, :industry, NULL)"
                        ),
                        {
                            "uuid": uuid,
                            "target": target,
                            "acquirer": f"Buyer {uuid}",
                            "verified": verified,
                            "gated": gated,
                            "industry": f"{index}{index}",
                        },
                    )
                    conn.execute(
                        text(
                            "INSERT INTO xml (agreement_uuid, xml, version, status, latest) "
                            "VALUES (:uuid, '<document/>', 1, :status, :latest)"
                        ),
                        {"uuid": uuid, "status": status, "latest": latest},
                    )
                    if has_section:
                        conn.execute(
                            text(
                                "INSERT INTO sections (agreement_uuid, section_uuid, article_title, "
                                "section_title, xml_content, section_standard_id, xml_version) VALUES "
                                "(:uuid, :section_uuid, 'ARTICLE I', 'S', '<section/>', '[]', 1)"
                            ),
                            {"uuid": uuid, "section_uuid": f"00000000-0000-0000-0000-0000000e000{index}"},
                        )
                    conn.execute(
                        text(
                            "INSERT INTO agreement_counsel (agreement_uuid, side, position, raw_name, counsel_id) "
                            "VALUES (:uuid, 'target', 1, 'x', :counsel_id)"
                        ),
                        {"uuid": uuid, "counsel_id": 10 + index},
                    )
                    conn.execute(
                        text(
                            "INSERT INTO counsel (counsel_id, canonical_name, canonical_name_normalized) "
                            "VALUES (:counsel_id, :name, :name)"
                        ),
                        {"counsel_id": 10 + index, "name": f"Firm {uuid}" if uuid != "e7" else ""},
                    )

    def test_every_live_field_matches_the_reference_sql(self):
        app_module = self.app_module
        deps = app_module._build_route_deps()[1]
        fields = (*LIVE_AGREEMENT_OPTION_COLUMNS, *LIVE_COUNSEL_OPTION_SIDES)
        with self.app.app_context():
            actual = live_filter_options(deps, fields)
            self.assertEqual(set(actual), set(fields))
            for field_name in fields:
                with self.subTest(field=field_name):
                    expected = [
                        cast(str, row[0])
                        for row in app_module.db.session.execute(text(_reference_sql(field_name))).fetchall()
                    ]
                    self.assertEqual(actual[field_name], expected)

    def test_categories_share_one_query_and_do_not_fetch_names(self):
        app_module = self.app_module
        deps = app_module._build_route_deps()[1]
        with self.app.app_context():
            queries: list[str] = []

            def record(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
                queries.append(statement)

            engine = app_module.db.engine
            event.listen(engine, "before_cursor_execute", record)
            try:
                self.assertEqual(live_filter_options(deps, ()), {})
                actual = live_filter_options(deps, tuple(LIVE_CATEGORY_COLUMNS))
            finally:
                event.remove(engine, "before_cursor_execute", record)
            self.assertEqual(set(actual), set(LIVE_CATEGORY_COLUMNS))
            self.assertEqual(len(queries), 1)
            self.assertNotIn("counsel", queries[0])

    def test_mariadb_preserves_enum_order_inside_each_aggregate(self):
        stmt = select(_category_aggregate(column("deal_type"), sqlite=False))
        sql = str(stmt.compile(dialect=mysql.dialect()))
        self.assertIn("json_arrayagg(DISTINCT deal_type ORDER BY deal_type)", sql)

    def test_fixture_reaches_each_rule(self):
        app_module = self.app_module
        with self.app.app_context():
            targets = [
                cast(str, row[0])
                for row in app_module.db.session.execute(text(_reference_sql("targets"))).fetchall()
            ]
        self.assertIn("Gated Verified Co", targets)
        self.assertIn("Null Gated Co", targets)
        for excluded in (
            "Gated Unverified Co",
            "Gated Null Verified Co",
            "No Sections Co",
            "Old Xml Co",
            "Invalid Xml Co",
            "",
        ):
            self.assertNotIn(excluded, targets)


if __name__ == "__main__":
    unittest.main()
