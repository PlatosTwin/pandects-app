"""Check the hot read endpoints against a real MariaDB: statements and pages read.

Production runs on a 1-vCPU MariaDB with a 448MB buffer pool, so a query that
touches a few million InnoDB pages answers in a second on a laptop with the
whole corpus cached and times out in production. Wall time on a warm local
database hides that; the number of buffer-pool pages a request touches
(logical reads) does not. Logical reads are a proxy. The script also prints the pages
that came from disk, which decide the time in production. They depend on what the
pool already holds, so restart the database first to see the cold number.
Both come from ``information_schema.TABLE_STATISTICS``: MariaDB 11.8 no longer counts
in ``Innodb_buffer_pool_read_requests``. The script turns ``userstat`` on for that, so
the database user needs the right to set a global variable.
This script calls each hot endpoint in-process and fails when its first call
(before the in-process count and reference caches hold it) issues more
statements or reads more pages than its budget; a second call is reported for
reference.

Usage, from the repository root, with ``backend/.env`` pointing at a MariaDB
holding a production-sized ``pdx`` (run it with nothing else using that
database; page reads are server-wide counters):

    backend/venv/bin/python -m backend.scripts.query_budget
    backend/venv/bin/python -m backend.scripts.query_budget --only sections
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from urllib.parse import urlencode

# Page budgets sit above what these requests read on a corpus of 1.2M latest sections,
# up to 650,000 pages for the broadest clause type. Its count reads almost all of them.
_PAGE_BUDGET_SMALL = 100_000
_PAGE_BUDGET_CLAUSE = 1_000_000
# A page far from the start of all tax clauses joins and sorts every one. These pages run
# one at a time.
_PAGE_BUDGET_DEEP = 2_000_000


@dataclass(frozen=True)
class Probe:
    path: str
    max_statements: int
    max_pages: int


def _probes(broadest: str, mid_size: list[str], agreement_uuid: str, firm: str) -> list[Probe]:
    clause = f"standard_id={broadest}"
    sections = "/v1/sections?page=1&page_size=25"
    tax_clauses = "/v1/tax-clauses?page=1&page_size=25"
    # MariaDB picks another plan for a type with a few thousand sections than for the
    # broadest one, and a year or a law firm changes the plan again.
    page_probes = [
        *(f"{sections}&standard_id={value}" for value in mid_size),
        *(f"{sections}&standard_id={value}&year=2021" for value in (broadest, *mid_size[:1])),
        f"{sections}&{clause}&deal_type=merger",
        f"{sections}&deal_type=merger",
        f"{sections}&{urlencode({'target_counsel': firm})}",
        f"{sections}&sort_by=target",
        f"{sections}&sort_by=target&year=2021",
        tax_clauses,
        f"{tax_clauses}&tax_standard_id=tax.nav.reps",
        f"{tax_clauses}&sort_by=target",
    ]
    return [
        *(Probe(path, 15, _PAGE_BUDGET_CLAUSE) for path in page_probes),
        Probe("/v1/sections?page=8000&page_size=25&deal_type=merger", 15, _PAGE_BUDGET_DEEP),
        Probe("/v1/tax-clauses?page=2000&page_size=25&include_rep_warranty=true", 15, _PAGE_BUDGET_DEEP),
        # Statement budgets count a first call: it also pays one-time lookups
        # (taxonomy expansion, the ineligible-agreement probe) that later calls skip.
        Probe(sections, 7, _PAGE_BUDGET_SMALL),
        Probe(f"{sections}&{clause}", 9, _PAGE_BUDGET_CLAUSE),
        Probe("/v1/search/agreements?page=1&page_size=25", 2, _PAGE_BUDGET_SMALL),
        Probe(f"/v1/search/agreements?page=1&page_size=25&{clause}", 4, _PAGE_BUDGET_CLAUSE),
        Probe("/v1/agreements-index?page=1&page_size=25", 3, _PAGE_BUDGET_SMALL),
        Probe(f"/v1/agreements/{agreement_uuid}", 1, _PAGE_BUDGET_SMALL),
        Probe(f"/v1/agreements/{agreement_uuid}/sections", 2, _PAGE_BUDGET_SMALL),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check hot read endpoints against MariaDB statement and page budgets."
    )
    _ = parser.add_argument("--only", help="run only probes whose path contains this text")
    args = parser.parse_args(argv)

    from sqlalchemy import event, text
    from sqlalchemy.engine import Engine

    from backend.app import app
    from backend.extensions import db
    from backend.services import taxonomy_service

    statements: list[str] = []

    def _record(_conn, _cursor, statement, _params, _context, _executemany) -> None:
        statements.append(statement)

    def _pages_read() -> tuple[int, int]:
        """The pages read so far, and those of them that came from disk."""
        with db.engine.connect() as conn:
            row = conn.execute(text(
                "SELECT COALESCE(SUM(PAGES_ACCESSED), 0), COALESCE(SUM(PAGES_READ_FROM_DISK), 0) "
                "FROM information_schema.TABLE_STATISTICS"
            )).one()
        return int(row[0]), int(row[1])

    with app.app_context():
        with db.engine.connect() as conn:
            userstat = conn.execute(text("SELECT @@GLOBAL.userstat")).scalar_one()
            _ = conn.execute(text("SET GLOBAL userstat = 1"))
        # The broadest top-level clause type, as a user picking it in Search sends it.
        counts = taxonomy_service.taxonomy_section_counts()
        top_level = [str(v) for (v,) in db.session.execute(text("SELECT standard_id FROM taxonomy_l1"))]
        by_size = sorted(top_level, key=lambda value: counts.get(value, 0), reverse=True)
        agreement_uuid = db.session.execute(
            text(
                "SELECT agreement_uuid FROM latest_sections_search "
                "GROUP BY agreement_uuid ORDER BY COUNT(*) DESC LIMIT 1"
            )
        ).scalar_one()
        firm = db.session.execute(
            text(
                "SELECT c.canonical_name FROM agreement_counsel a JOIN counsel c USING (counsel_id) "
                "WHERE a.side = 'target' GROUP BY c.canonical_name ORDER BY COUNT(*) DESC LIMIT 1"
            )
        ).scalar_one()
        db.session.remove()
        # The counts are for choosing the probes. A first call of a new worker has none.
        taxonomy_service.clear_reference_caches()
        probes = _probes(by_size[0], by_size[2:7:2], str(agreement_uuid), str(firm))

    if args.only:
        probes = [probe for probe in probes if args.only in probe.path]
    client = app.test_client()
    # One-time process work (dump version, table reflection) lands here, not on a probe.
    _ = client.get("/v1/agreements?page_size=1")
    failures = 0
    event.listen(Engine, "before_cursor_execute", _record)
    try:
        for probe in probes:
            for label in ("first", "again"):
                with app.app_context():
                    before, disk_before = _pages_read()
                statements.clear()
                started = time.perf_counter()
                response = client.get(probe.path)
                elapsed_ms = (time.perf_counter() - started) * 1000
                issued = len(statements)
                with app.app_context():
                    after, disk_after = _pages_read()
                pages = after - before
                over: list[str] = []
                if response.status_code != 200:
                    over.append(f"status {response.status_code}")
                elif label == "first":
                    if issued > probe.max_statements:
                        over.append(f"statements {issued} > {probe.max_statements}")
                    if pages > probe.max_pages:
                        over.append(f"pages {pages:,} > {probe.max_pages:,}")
                failures += bool(over)
                verdict = "FAIL " + "; ".join(over) if over else "ok"
                print(
                    f"{label:5s} {elapsed_ms:7.0f}ms statements={issued:2d} "
                    f"pages={pages:>10,d} disk={disk_after - disk_before:>7,d}  {verdict:30s} {probe.path[:110]}"
                )
    finally:
        event.remove(Engine, "before_cursor_execute", _record)
        with app.app_context(), db.engine.connect() as conn:
            _ = conn.execute(text("SET GLOBAL userstat = :value"), {"value": userstat})
    print(f"{failures} probe(s) over budget" if failures else "all probes within budget")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
