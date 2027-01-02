"""Command line for the agent commands: `python -m etl.agent <command>`.

Output contract, the same for every command:
- stdout carries `PROGRESS <name> n/total ...` lines while the command works and
  one final `RESULT <json>` line (`status` also prints `STATUS` summary lines);
- stderr carries the log;
- `--result PATH` also writes the full result as JSON;
- a command that writes does nothing without `--apply` (a dry run is the default);
- exit code 0 = finished clean, 1 = some agreements failed, 2 = usage or setup
  error, 3 = another step holds the writer lock, 4 = the command stopped early
  (the RESULT line says what did not run).
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import text

from etl.agent.runtime import (
    Runtime,
    WriterBusyError,
    WriterLock,
    WriterLockLost,
    build_runtime,
    run_with_lock_retry,
    writer_lock,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_BUSY = 3
EXIT_ABORTED = 4

# Agreements per transaction when `refresh` rebuilds search rows (about 100 rows each).
SEARCH_REFRESH_BATCH = 50

Printer = Callable[[str], None]


def _emit(line: str) -> None:
    print(line, flush=True)


def read_uuid_file(path: Path) -> list[str]:
    """One uuid per line, or a JSON list. Blank lines and `#` comments are skipped."""
    raw = path.read_text().strip()
    if raw.startswith("["):
        loaded = json.loads(raw)
        if not isinstance(loaded, list) or not all(isinstance(item, str) for item in loaded):
            raise ValueError(f"{path}: a JSON uuid file must hold a list of strings")
        return [item.strip().lower() for item in loaded if item.strip()]
    return [
        line.split("#", 1)[0].strip().lower()
        for line in raw.splitlines()
        if line.split("#", 1)[0].strip()
    ]


def uuids_ingested_since(runtime: Runtime, since: date) -> list[str]:
    with runtime.db.get_engine().connect() as conn:
        rows = conn.execute(
            text(
                f"""
                SELECT agreement_uuid
                FROM {runtime.db.database}.agreements
                WHERE ingested_date >= :since
                ORDER BY agreement_uuid
                """
            ),
            {"since": since},
        ).scalars().all()
        return [str(u) for u in rows]


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    _ = parser.add_argument("--env-file", type=Path, help="etl/.env to read database settings from")
    _ = parser.add_argument("--result", type=Path, help="also write the full result JSON to this file")
    _ = parser.add_argument("--quiet", action="store_true", help="log warnings and errors only")


def add_scope_arguments(
    parser: argparse.ArgumentParser, *, allow_queue: bool = False, allow_all: bool = False
) -> None:
    scope = parser.add_mutually_exclusive_group(required=True)
    _ = scope.add_argument("--uuids", help="comma-separated agreement uuids")
    _ = scope.add_argument("--uuids-file", type=Path, help="file with one uuid per line, or a JSON list")
    _ = scope.add_argument(
        "--since", type=date.fromisoformat, help="every agreement with ingested_date on or after YYYY-MM-DD"
    )
    if allow_all:
        _ = scope.add_argument("--all", action="store_true", help="every agreement in the table")
    if allow_queue:
        _ = scope.add_argument(
            "--all-queued",
            action="store_true",
            help="the stage's whole queue, old backlog included; never the default",
        )


def resolve_scope(args: argparse.Namespace, runtime: Runtime) -> list[str] | None:
    """The uuid list a command was given. None means `--all-queued` or `--all`."""
    if getattr(args, "all_queued", False) or getattr(args, "all", False):
        return None
    if args.uuids:
        return sorted({u.strip().lower() for u in str(args.uuids).split(",") if u.strip()})
    if args.uuids_file:
        return sorted(set(read_uuid_file(args.uuids_file)))
    return uuids_ingested_since(runtime, args.since)


def finish(result: dict[str, Any], *, result_path: Path | None, ok: bool, emit: Printer = _emit) -> int:
    """Print the RESULT line, write the result file, and return the exit code."""
    if result_path is not None:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        _ = result_path.write_text(json.dumps(result, indent=1, default=str) + "\n")
        summary = {k: v for k, v in result.items() if not isinstance(v, (list, dict)) or k == "counts"}
        summary["result_file"] = str(result_path)
        emit("RESULT " + json.dumps(summary, default=str))
    else:
        emit("RESULT " + json.dumps(result, default=str))
    return EXIT_OK if ok else EXIT_FAILED


def _cmd_steps(_args: argparse.Namespace) -> int:
    from etl.agent.steps import STEPS

    _emit("RESULT " + json.dumps({"steps": {name: spec.summary for name, spec in STEPS.items()}}))
    return EXIT_OK


def _cmd_step(args: argparse.Namespace) -> int:
    from etl.agent.steps import queued_uuids, run_step

    runtime = build_runtime(args.name, env_file=args.env_file, quiet=args.quiet)
    scope = resolve_scope(args, runtime)
    if scope is None:
        scope = queued_uuids(runtime, args.name)
    result = run_step(
        runtime,
        args.name,
        scope,
        dry_run=not args.apply,
        chunk_size=args.chunk_size,
        wait_lock_seconds=args.wait_lock,
        emit=_emit,
    )
    code = finish(result.to_json(), result_path=args.result, ok=result.ok)
    return EXIT_ABORTED if result.aborted else code


def _cmd_status(args: argparse.Namespace) -> int:
    """Read-only: positions, gates and reasons for the agreements in scope."""
    from etl.agent.status import build_status, status_lines

    runtime = build_runtime("status", env_file=args.env_file, quiet=args.quiet)
    scope = resolve_scope(args, runtime)
    out_of_scope = set(read_uuid_file(args.out_of_scope_file)) if args.out_of_scope_file else set()
    with runtime.db.get_engine().connect() as conn:
        _ = conn.execute(text("SET SESSION TRANSACTION READ ONLY"))
        status = build_status(conn, runtime.db.database, scope, _emit, out_of_scope=out_of_scope)
    for line in status_lines(status):
        _emit(line)
    return finish(status, result_path=args.result, ok=True)


def _cmd_refresh(args: argparse.Namespace) -> int:
    """Table-wide gating flags, out-of-date search rows and summary data. The one command with no uuid scope."""
    from etl.domain.gating import apply_gating
    from etl.utils.latest_sections_search import find_search_row_drift, find_unlisted_industry_codes
    from etl.utils.summary_data import refresh_summary_data

    runtime = build_runtime("refresh", env_file=args.env_file, quiet=args.quiet)
    if not args.apply:
        _emit("PROGRESS refresh 0/3 dry_run=1")
        with runtime.db.get_engine().connect() as conn:
            drift = find_search_row_drift(conn, runtime.db.database)
            unlisted = find_unlisted_industry_codes(conn, runtime.db.database)
        return finish(
            {
                "command": "refresh",
                "dry_run": True,
                "would_run": ["gating", "search_rows", "summary_data"],
                "search_agreements_differ": len(drift),
                "search_columns_differ": _count_columns(drift),
                "unlisted_industry_codes": unlisted,
            },
            result_path=args.result,
            ok=True,
        )
    with writer_lock(runtime.db, holder="refresh", wait_seconds=args.wait_lock) as lock:
        _emit("PROGRESS refresh 0/3")
        with runtime.db.get_engine().begin() as conn:
            counts = apply_gating(conn, runtime.db.database)
        _emit("PROGRESS refresh 1/3 gating")
        try:
            drift, left = _refresh_search_rows(runtime, lock)
        except WriterLockLost as exc:
            _ = finish(
                {
                    "command": "refresh",
                    "dry_run": False,
                    "aborted": str(exc),
                    "not_finished": ["search_rows", "summary_data"],
                },
                result_path=args.result,
                ok=False,
            )
            return EXIT_ABORTED
        _emit("PROGRESS refresh 2/3 search_rows")
        refresh_summary_data(None, runtime.db)
        _emit("PROGRESS refresh 3/3 summary_data")
        with runtime.db.get_engine().connect() as conn:
            unlisted = find_unlisted_industry_codes(conn, runtime.db.database)
    return finish(
        {
            "command": "refresh",
            "dry_run": False,
            "gating_rows_changed": {
                "agreements": counts.agreements_gated,
                "pages": counts.pages_gated,
                "tagged_outputs": counts.tagged_outputs_gated,
                "xml": counts.xml_gated,
            },
            "search_agreements_differ": len(drift),
            "search_columns_differ": _count_columns(drift),
            "search_agreements_left": len(left),
            "search_rows_left": left,
            "unlisted_industry_codes": unlisted,
        },
        result_path=args.result,
        ok=not left and not unlisted,
    )


def _refresh_search_rows(
    runtime: Runtime, lock: WriterLock
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Rebuild the search rows that differ. Returns what differed before and after."""
    from etl.utils.latest_sections_search import (
        MISSING_ROWS,
        WRONG_AGREEMENT,
        delete_wrong_agreement_rows,
        find_search_row_drift,
        refresh_latest_sections_search,
    )
    from etl.utils.section_text_search import refresh_section_text_search

    engine, schema = runtime.db.get_engine(), runtime.db.database
    with engine.connect() as conn:
        drift = find_search_row_drift(conn, schema)
    if not drift:
        return {}, {}
    uuids = list(drift)
    # A section that had no search row can have no text row either.
    need_text = {uuid for uuid, reasons in drift.items() if {MISSING_ROWS, WRONG_AGREEMENT} & set(reasons)}

    def refresh(batch: list[str]) -> None:
        with engine.begin() as conn:
            _ = refresh_latest_sections_search(conn, schema, batch)
            _ = refresh_section_text_search(conn, schema, [uuid for uuid in batch if uuid in need_text])

    def delete_wrong_rows() -> int:
        with engine.begin() as conn:
            return delete_wrong_agreement_rows(conn, schema)

    if drift:  # A misfiled label row alone is not in the drift, but it would fail the insert.
        lock.ensure_held()
        _ = run_with_lock_retry(delete_wrong_rows, log=runtime.context.log, what="delete misfiled search rows")

    for start in range(0, len(uuids), SEARCH_REFRESH_BATCH):
        batch = uuids[start : start + SEARCH_REFRESH_BATCH]
        lock.ensure_held()
        run_with_lock_retry(lambda: refresh(batch), log=runtime.context.log, what="refresh search rows")
        _emit(f"PROGRESS search_rows {start + len(batch)}/{len(uuids)}")
    with engine.connect() as conn:
        return drift, find_search_row_drift(conn, schema)


def _count_columns(drift: dict[str, list[str]]) -> dict[str, int]:
    """How many agreements differ in each column, most first."""
    return dict(Counter(column for differing in drift.values() for column in differing).most_common())


def _cmd_review(args: argparse.Namespace) -> int:
    """One action of a review contract: prepare, validate, judge or apply."""
    from etl.agent.review import CONTRACTS
    from etl.agent.review import base as review

    if args.contract == "list":
        listing = {
            name: {
                "summary": contract.summary,
                "gate": contract.gate,
                "next_steps": list(contract.next_steps),
                "billed_provider": contract.has_billed_provider,
            }
            for name, contract in CONTRACTS.items()
        }
        _emit("RESULT " + json.dumps({"contracts": listing}))
        return EXIT_OK
    if args.contract not in CONTRACTS:
        raise ValueError(f"unknown review contract {args.contract!r}; choose from {', '.join(sorted(CONTRACTS))}")
    if args.action is None or args.dir is None:
        raise ValueError("review needs an action (prepare, validate, judge or apply) and --dir DIR")
    contract = CONTRACTS[args.contract]
    rdir = review.ReviewDir(args.dir.expanduser().resolve())

    if args.reopen and args.action != "prepare":
        raise ValueError("--reopen is a prepare option")
    if args.action == "validate":
        result, ok = review.run_validate(contract, rdir, emit=_emit)
        return finish(result, result_path=args.result, ok=ok)

    runtime = build_runtime(f"review_{contract.name}", env_file=args.env_file, quiet=args.quiet)
    if args.action == "prepare":
        if not (args.uuids or args.uuids_file or args.since or args.all_waiting):
            raise ValueError("review prepare needs a scope: --uuids, --uuids-file, --since or --all-waiting")
        if args.reopen and not (args.uuids or args.uuids_file):
            raise ValueError("review prepare --reopen needs --uuids or --uuids-file")
        scope = None if args.all_waiting else resolve_scope(args, runtime)
        result = review.run_prepare(
            contract, runtime, scope, rdir, dry_run=not args.apply, reopen=args.reopen, emit=_emit
        )
        return finish(result, result_path=args.result, ok=True)
    if args.action == "judge":
        result = review.run_judge(contract, runtime, rdir, emit=_emit)
        return finish(result, result_path=args.result, ok=True)
    if args.since or args.all_waiting:
        raise ValueError("review apply takes --uuids or --uuids-file to apply part of a folder; no other scope")
    only = None
    if args.uuids or args.uuids_file:
        only = resolve_scope(args, runtime)
    result, ok = review.run_apply(
        contract,
        runtime,
        rdir,
        dry_run=not args.apply,
        run_tag=args.run_tag or date.today().strftime("%Y%m%d"),
        only=only,
        wait_lock_seconds=args.wait_lock,
        emit=_emit,
    )
    return finish(result, result_path=args.result, ok=ok)


def _cmd_scan(args: argparse.Namespace) -> int:
    """Read-only: look for XML defects that pass the hard rules."""
    from etl.agent.scans import SCANS, run_scans

    if args.list:
        _emit("RESULT " + json.dumps({"scans": {name: scan.summary for name, scan in SCANS.items()}}))
        return EXIT_OK
    if not (args.uuids or args.uuids_file or args.since):
        raise ValueError("scan needs a scope: --uuids, --uuids-file or --since")
    names = [n.strip() for n in str(args.scans).split(",") if n.strip()] if args.scans is not None else None
    if names == []:
        raise ValueError("--scans names no scan; leave it out to run all, or see scan --list")
    runtime = build_runtime("scan", env_file=args.env_file, quiet=args.quiet)
    scope = resolve_scope(args, runtime) or []
    if not scope:
        # Zero findings on zero agreements would read as "all clean".
        raise ValueError("the scan scope resolves to no agreements")
    result = run_scans(runtime, scope, scans=names, emit=_emit)
    # A finding is work for a reviewer, not a failed command.
    return finish(result, result_path=args.result, ok=True)


def _taxonomy_publish(args: argparse.Namespace) -> int:
    from etl.agent.taxonomy_publish import run_publish

    if args.dir is not None:
        raise ValueError("--dir belongs to taxonomy load; publish reads the loaded labels")
    runtime = build_runtime("taxonomy_publish", env_file=args.env_file, quiet=args.quiet)
    result, ok, aborted = run_publish(
        runtime,
        dry_run=not args.apply,
        limit_agreements=args.limit_agreements,
        wait_lock_seconds=args.wait_lock,
        emit=_emit,
    )
    code = finish(result, result_path=args.result, ok=ok)
    return EXIT_ABORTED if aborted else code


def _cmd_taxonomy(args: argparse.Namespace) -> int:
    """Load taxonomy label files, or publish the loaded labels to the tables that the site reads."""
    if args.action == "publish":
        return _taxonomy_publish(args)
    from etl.agent.taxonomy import run_load

    if args.limit_agreements is not None:
        raise ValueError("--limit-agreements belongs to taxonomy publish")
    if args.dir is None:
        raise ValueError("taxonomy load needs --dir DIR (a folder of <uuid>.json label files)")
    directory = args.dir.expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"{directory} is not a folder")
    runtime = build_runtime("taxonomy_load", env_file=args.env_file, quiet=args.quiet)
    result, ok, aborted = run_load(
        runtime, directory, dry_run=not args.apply, wait_lock_seconds=args.wait_lock, emit=_emit
    )
    code = finish(result, result_path=args.result, ok=ok)
    return EXIT_ABORTED if aborted else code


def _cmd_companies(args: argparse.Namespace) -> int:
    """Recompute the company tables from the agreements."""
    from etl.agent.companies import run_load

    runtime = build_runtime("companies_load", env_file=args.env_file, quiet=args.quiet)
    result = run_load(runtime, dry_run=not args.apply, wait_lock_seconds=args.wait_lock, emit=_emit)
    return finish(result, result_path=args.result, ok=True)


def build_parser() -> argparse.ArgumentParser:
    from etl.agent.steps import STEPS

    parser = argparse.ArgumentParser(
        prog="python -m etl.agent",
        description="Run the Pandects ETL one step at a time on an explicit list of agreements.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    steps = commands.add_parser("steps", help="list the steps `step` can run")
    steps.set_defaults(handler=_cmd_steps)

    step = commands.add_parser(
        "step",
        help="run one pipeline step on a list of agreements",
        description="Run one pipeline step. Without --apply the command only reports "
        + "which agreements the step would take and why it would skip the others.",
    )
    _ = step.add_argument("name", choices=sorted(STEPS))
    add_scope_arguments(step, allow_queue=True)
    _ = step.add_argument("--apply", action="store_true", help="run the step; the default is a dry run")
    _ = step.add_argument("--chunk-size", type=int, help="agreements per transaction")
    _ = step.add_argument("--wait-lock", type=int, default=0, help="seconds to wait for the writer lock")
    add_common_arguments(step)
    step.set_defaults(handler=_cmd_step)

    status = commands.add_parser(
        "status",
        help="read-only: what waits at each gate, and why",
        description="Read-only report of where each agreement stands: one position per agreement, "
        + "and for each gate (validity, pagination, page review, invalid XML, deal details, duplicates) the "
        + "agreements it holds and the reason, and the processed agreements still owed taxonomy labels.",
    )
    add_scope_arguments(status, allow_all=True)
    _ = status.add_argument(
        "--out-of-scope-file",
        type=Path,
        help="uuids the taxonomy does not cover (non-US agreements), one per line: reported as "
        + "out of scope instead of owed taxonomy labels",
    )
    add_common_arguments(status)
    status.set_defaults(handler=_cmd_status)

    scan = commands.add_parser(
        "scan",
        help="read-only: XML defects that pass the hard rules",
        description="Read-only scans of the latest XML and page text: a skipped article number, an "
        + "untagged section heading after the last section of an article, a section heading on a "
        + "signature page. Each finding names the agreement, the place and the page for a reviewer.",
    )
    _ = scan.add_argument("--list", action="store_true", help="name the scans and stop")
    _ = scan.add_argument("--scans", help="comma-separated scan names; the default is all of them")
    scan_scope = scan.add_mutually_exclusive_group()
    _ = scan_scope.add_argument("--uuids", help="comma-separated agreement uuids")
    _ = scan_scope.add_argument("--uuids-file", type=Path, help="file with one uuid per line, or a JSON list")
    _ = scan_scope.add_argument(
        "--since", type=date.fromisoformat, help="every agreement with ingested_date on or after YYYY-MM-DD"
    )
    add_common_arguments(scan)
    scan.set_defaults(handler=_cmd_scan)

    review = commands.add_parser(
        "review",
        help="a judgment step as files: prepare inputs, validate outputs, apply them",
        description="Review contracts. `review list` names them. For one contract: `prepare` writes the "
        + "input files and the brief into --dir, the judge (an agent, or `judge` with a billed provider) "
        + "writes the output files, `validate` checks them, and `apply` writes them to the database "
        + "with a backup and a log. `prepare` and `apply` are dry runs without --apply.",
    )
    _ = review.add_argument("contract", help="contract name, or `list`")
    _ = review.add_argument("action", nargs="?", choices=["prepare", "validate", "judge", "apply"])
    _ = review.add_argument("--dir", type=Path, help="the review folder (keep it outside the repository)")
    review_scope = review.add_mutually_exclusive_group()
    _ = review_scope.add_argument("--uuids", help="comma-separated agreement uuids")
    _ = review_scope.add_argument("--uuids-file", type=Path, help="file with one uuid per line, or a JSON list")
    _ = review_scope.add_argument(
        "--since", type=date.fromisoformat, help="prepare: agreements with ingested_date on or after YYYY-MM-DD"
    )
    _ = review_scope.add_argument(
        "--all-waiting", action="store_true", help="prepare: every agreement that waits for this judgment"
    )
    _ = review.add_argument("--apply", action="store_true", help="write; the default is a dry run")
    _ = review.add_argument(
        "--reopen",
        action="store_true",
        help="prepare: also take the listed agreements that count as settled (deal-details: fields "
        + "with a recorded null reason; xml-repair: a verified XML with a defect that `scan` reported)",
    )
    _ = review.add_argument("--run-tag", help="label for the log rows of this apply; default is today's date")
    _ = review.add_argument("--wait-lock", type=int, default=0, help="seconds to wait for the writer lock")
    add_common_arguments(review)
    review.set_defaults(handler=_cmd_review, all_queued=False)

    taxonomy = commands.add_parser(
        "taxonomy",
        help="load taxonomy label files into the database, and publish them to the served tables",
        description="`taxonomy load --dir DIR` syncs taxonomy_nodes from the packs in etl/taxonomy, "
        + "checks each <uuid>.json label file (pandects.taxonomy_labels/1) against the packs and the "
        + "agreement's served sections, and replaces the agreement's labels in one transaction. "
        + "An agreement whose sections changed is skipped with the reason. "
        + "`taxonomy publish` then fills the tables that the site reads (the level tables, the section "
        + "ids, the search tables, the tax clauses, the XML attributes and the summaries) from the loaded "
        + "labels, for every agreement. Both are a dry run without --apply.",
    )
    _ = taxonomy.add_argument("action", choices=["load", "publish"])
    _ = taxonomy.add_argument("--dir", type=Path, help="load: folder of label files; read recursively")
    _ = taxonomy.add_argument(
        "--limit-agreements", type=int, help="publish: only the first N agreements, for a trial"
    )
    _ = taxonomy.add_argument("--apply", action="store_true", help="write; the default is a dry run")
    _ = taxonomy.add_argument("--wait-lock", type=int, default=0, help="seconds to wait for the writer lock")
    add_common_arguments(taxonomy)
    taxonomy.set_defaults(handler=_cmd_taxonomy)

    companies = commands.add_parser(
        "companies",
        help="link each agreement's target and acquirer to a standard company",
        description="`companies load` recomputes the company and agreement_company tables from the "
        + "agreements, using the filer's SEC CIK where its name is a party's name. It is a dry run "
        + "without --apply.",
    )
    _ = companies.add_argument("action", choices=["load"])
    _ = companies.add_argument("--apply", action="store_true", help="write; the default is a dry run")
    _ = companies.add_argument("--wait-lock", type=int, default=0, help="seconds to wait for the writer lock")
    add_common_arguments(companies)
    companies.set_defaults(handler=_cmd_companies)

    refresh = commands.add_parser(
        "refresh", help="recompute the gating flags, out-of-date search rows and summary data (table-wide)"
    )
    _ = refresh.add_argument("--apply", action="store_true", help="write; the default is a dry run")
    _ = refresh.add_argument("--wait-lock", type=int, default=0, help="seconds to wait for the writer lock")
    add_common_arguments(refresh)
    refresh.set_defaults(handler=_cmd_refresh)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except WriterBusyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BUSY
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
