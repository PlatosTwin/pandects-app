"""Read a three-level taxonomy tree (l1 -> l2 -> l3) for an LLM prompt."""
# pyright: reportAny=false, reportExplicitAny=false

from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection


def fetch_taxonomy_json(
    conn: Connection, schema: str, *, l1: str, l2: str, l3: str
) -> list[dict[str, Any]]:
    """One row per path through the tree, ordered by standard id.

    `l1`, `l2` and `l3` name the level tables. Each has `standard_id` and
    `label`, and the l2 and l3 tables have `parent_id`. The LEFT JOINs keep a
    node that has no children, with NULL in the lower levels.
    """
    rows = conn.execute(
        text(
            f"""
            SELECT
                l1.standard_id AS l1_standard_id,
                l1.label AS l1_label,
                l2.standard_id AS l2_standard_id,
                l2.label AS l2_label,
                l3.standard_id AS l3_standard_id,
                l3.label AS l3_label
            FROM {schema}.{l1} l1
            LEFT JOIN {schema}.{l2} l2
                ON l1.standard_id = l2.parent_id
            LEFT JOIN {schema}.{l3} l3
                ON l2.standard_id = l3.parent_id
            ORDER BY l1.standard_id, l2.standard_id, l3.standard_id
            """
        )
    ).mappings().fetchall()
    return [dict(row) for row in rows]
