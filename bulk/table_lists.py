"""Readers for the bulk table lists and the dump row filter file.

public_tables.txt, private_restore_tables.txt and dump_row_filters.txt share
one format: everything after # is a comment, and blank lines are skipped.
bulk/push_to_r2.sh also reads these files in bash (read_table_file and the
row filter loop), with the same comment and blank-line rules. It differs in
two ways. The bash row filter loop stops the push when a line names a table
but no condition, while read_row_filters skips that line. The bash
read_table_file deletes all whitespace in a line, so "foo bar" becomes
"foobar", while read_table_list keeps inner whitespace.
backend/tests/test_bulk_sync_metadata.py checks that the table readers agree
on a fixture without inner whitespace.
"""

from __future__ import annotations

from pathlib import Path


def read_table_list(path: Path) -> list[str]:
    """Table names, one per line, in file order."""
    tables: list[str] = []
    for raw_line in path.read_text().splitlines():
        table = raw_line.split("#", 1)[0].strip()
        if table:
            tables.append(table)
    return tables


def read_row_filters(path: Path) -> dict[str, str]:
    """Table -> WHERE condition, from "<table> <WHERE condition>" lines."""
    filters: dict[str, str] = {}
    for raw_line in path.read_text().splitlines():
        parts = raw_line.split("#", 1)[0].strip().split(None, 1)
        if len(parts) == 2:
            filters[parts[0]] = parts[1].strip()
    return filters
