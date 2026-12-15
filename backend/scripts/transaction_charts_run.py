"""Offline harness for transaction structure charts.

Charts are written by Claude Code subagents, one agent per agreement, from a
text packet this script prepares. No command here calls a model API or writes to
a database. See ``backend/transaction_charts/RUNBOOK.md``.

Commands (run from the repo root with the backend Python):

    python -m backend.scripts.transaction_charts_run prepare --run-dir DIR UUID...
    python -m backend.scripts.transaction_charts_run next --run-dir DIR [--n 10]
    python -m backend.scripts.transaction_charts_run ingest --run-dir DIR
    python -m backend.scripts.transaction_charts_run status --run-dir DIR
    python -m backend.scripts.transaction_charts_run validate FILE_OR_DIR...

Run folder layout: ``packets/<uuid>.md`` (agent input), ``outline/<uuid>.json``
(the agreement's section UUIDs), ``out/<uuid>.json`` (agent output),
``valid/<uuid>.json`` (accepted charts), ``failed/<uuid>.<n>.json`` and
``failed/<uuid>.<n>.errors.txt`` (rejected output and why), ``state.json``.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from backend.core.ids import LOWER_UUID_RE
from backend.services.transaction_chart_schema import validate_chart

REPO_ROOT = Path(__file__).resolve().parents[2]
BRIEF_PATH = REPO_ROOT / "backend" / "transaction_charts" / "BRIEF.md"
FORMAT_PATH = REPO_ROOT / "backend" / "transaction_charts" / "CHART_FORMAT.md"
EXAMPLES_DIR = REPO_ROOT / "backend" / "transaction_charts" / "examples"
BRIEF_VERSION = "2026-12-13"

MAX_PACKET_CHARS = 160_000
MAX_SECTION_CHARS = 30_000
MAX_SCORED_SECTIONS = 24
MAX_ATTEMPTS = 3

# Section titles that describe the mechanics of the deal. A strong match scores
# 3 and a weak match 1. The highest-scoring sections go into the packet in full.
_STRONG_TITLE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bthe\s+(mergers?|offer|transactions?|arrangement|domestication)\b",
        r"\beffective\s+time\b",
        r"\bsurviving\s+(corporation|entity|company|companies|entities)\b",
        r"\bmerger\s+considerations?\b",
        r"\bexchange\s+ratio\b",
        r"\beffects?\s+(of|on)\b",
        r"\bconversion\s+of\b",
        r"\bconsideration\b",
        r"\bpurchase\s+and\s+sale\b",
        r"\bpurchase\s+price\b",
        r"\b(purchased|acquired|excluded)\s+assets\b",
        r"\bassumed\s+liabilities\b",
        r"\btender\s+offer\b",
        r"\bcontributions?\b",
        r"\brollover\b",
        r"\bequity\s+(commitment|financing)\b",
        r"\bpre-?closing\s+(reorganization|restructuring)\b",
        r"\bdomestication\b",
    )
)
_WEAK_TITLE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bmergers?\b",
        r"\btransactions?\b",
        r"\bstructure\b",
        r"\bexchange\b",
        r"\bclosing\b",
        r"\bpayment\b",
        r"\b(options?|rsus?|warrants?|equity\s+awards?)\b",
        r"\bcapital\s+stock\b",
        r"\bcapitalization\b",
        r"\bdistributions?\b",
        r"\bspin-?off\b",
        r"\bsubscription\b",
        r"\bfinancing\b",
        r"\borganization\b",
        r"\btax\s+(treatment|matters)\b",
        r"\bdefinitions?\b",
    )
)


def _strip_xml(xml_content: str) -> str:
    """Section XML as plain text, with paragraph breaks kept."""
    with_breaks = re.sub(r"</(text|p|section|article|definition|page)>", "\n", xml_content or "")
    no_tags = re.sub(r"<[^>]+>", " ", with_breaks)
    decoded = html.unescape(no_tags)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in decoded.split("\n")]
    return "\n".join(line for line in lines if line)


def relevance_score(article_title: str | None, section_title: str | None) -> int:
    haystack = f"{article_title or ''}\n{section_title or ''}"
    score = sum(3 for pattern in _STRONG_TITLE_PATTERNS if pattern.search(haystack))
    score += sum(1 for pattern in _WEAK_TITLE_PATTERNS if pattern.search(haystack))
    return score


_OPENING_RE = re.compile(
    r"^((THIS|This)\s+)?[A-Z][^\n]{0,240}?(AGREEMENT|Agreement|DEED|Deed|PLAN|Plan)[^\n]{0,240}?"
    r"(is made|is entered|is dated|dated as of|made and entered|\(th(is|e) [\"\u201c])",
    re.MULTILINE,
)
_BODY_START_RE = re.compile(
    r"^\s*(ARTICLE\s+(I|1|ONE)\b|Section\s+1\.0?1\b|1\.0?1\s|1\.\s+Definitions)", re.MULTILINE
)


def extract_front_matter(full_text: str) -> str:
    """The parties and recitals: from the opening sentence to the first article.

    The table of contents comes before the opening sentence and is skipped.
    """
    opening = _OPENING_RE.search(full_text)
    if opening is None:
        return full_text[:6_000].strip()
    rest = full_text[opening.start() :]
    body = _BODY_START_RE.search(rest, 200)
    end = body.start() if body is not None else 14_000
    return rest[: min(end, 20_000)].strip()


# ── Database (read-only) ───────────────────────────────────────────────────


def _load_env_file() -> None:
    env_path = Path(os.environ.get("TRANSACTION_CHARTS_ENV_FILE", REPO_ROOT / "backend" / ".env"))
    if not env_path.is_file():
        return
    from dotenv import dotenv_values  # local import: only ``prepare`` reads the env file

    for key, value in dotenv_values(env_path, interpolate=False).items():
        if key.startswith("MARIADB_") and value is not None and key not in os.environ:
            os.environ[key] = value


def _connect() -> Any:
    import pymysql  # local import: only ``prepare`` needs a database

    _load_env_file()
    missing = [k for k in ("MARIADB_USER", "MARIADB_PASSWORD", "MARIADB_HOST", "MARIADB_DATABASE") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} (backend/.env).")
    connection = pymysql.connect(
        host=os.environ["MARIADB_HOST"],
        port=int(os.environ.get("MARIADB_PORT", "3306")),
        user=os.environ["MARIADB_USER"],
        password=os.environ["MARIADB_PASSWORD"],
        database=os.environ["MARIADB_DATABASE"],
        charset="utf8mb4",
    )
    with connection.cursor() as cursor:
        # The harness only reads. The session refuses any write.
        cursor.execute("SET SESSION TRANSACTION READ ONLY")
    return connection


def _fetch_agreement(connection: Any, agreement_uuid: str) -> dict[str, object] | None:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT a.target, a.acquirer, a.filing_date, a.deal_type, a.transaction_consideration, "
            "a.target_type, a.acquirer_type, a.url, x.xml, x.version "
            "FROM agreements a JOIN xml x ON x.agreement_uuid = a.agreement_uuid AND x.latest = 1 "
            # Same rule as the served XML (xml_latest_ok_filter in backend/models/main_db.py).
            "AND x.status = 'verified' "
            "WHERE a.agreement_uuid = %s",
            (agreement_uuid,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        cursor.execute(
            "SELECT section_uuid, article_title, section_title, xml_content FROM sections "
            "WHERE agreement_uuid = %s AND xml_version = %s ORDER BY article_order, section_order",
            (agreement_uuid, row[9]),
        )
        sections = [
            {
                "section_uuid": r[0],
                "article_title": r[1] or "",
                "section_title": r[2] or "",
                "text": _strip_xml(r[3] or ""),
            }
            for r in cursor.fetchall()
        ]
    return {
        "target": row[0],
        "acquirer": row[1],
        "filing_date": str(row[2]) if row[2] else None,
        "deal_type": row[3],
        "transaction_consideration": row[4],
        "target_type": row[5],
        "acquirer_type": row[6],
        "url": row[7],
        "front_matter": extract_front_matter(_strip_xml(row[8] or "")),
        "sections": sections,
    }


# ── Packets ────────────────────────────────────────────────────────────────


def build_packet(agreement_uuid: str, agreement: dict[str, object]) -> str:
    sections = cast(list[dict[str, str]], agreement["sections"])
    scored = sorted(
        (
            (relevance_score(s["article_title"], s["section_title"]), index)
            for index, s in enumerate(sections)
            if s["text"]
        ),
        key=lambda pair: (-pair[0], pair[1]),
    )
    chosen = sorted(index for score, index in scored[:MAX_SCORED_SECTIONS] if score > 0)
    if not chosen:
        chosen = [index for _, index in scored[:MAX_SCORED_SECTIONS]]
        chosen.sort()

    parts: list[str] = [
        f"# Agreement packet {agreement_uuid}",
        "",
        "Database metadata (a hint only; the agreement text governs):",
        "",
    ]
    for key in ("target", "acquirer", "filing_date", "deal_type", "transaction_consideration", "target_type", "acquirer_type", "url"):
        parts.append(f"- {key}: {agreement.get(key)}")
    parts += ["", "## Parties and recitals", "", cast(str, agreement["front_matter"]) or "(not found)", ""]
    parts += ["## Section outline", "", "Every section of the agreement. Cite steps with these section UUIDs.", ""]
    for index, section in enumerate(sections):
        mark = " [text below]" if index in chosen else ""
        title = section["section_title"] or section["article_title"] or "(untitled)"
        parts.append(f"- {section['section_uuid']} | {section['article_title'][:70]} | {title[:90]}{mark}")
    parts += ["", "## Section text", ""]
    used = sum(len(p) + 1 for p in parts)
    for index in chosen:
        section = sections[index]
        body = section["text"]
        if len(body) > MAX_SECTION_CHARS:
            body = body[:MAX_SECTION_CHARS] + "\n[section cut here]"
        block = (
            f"### {section['section_title'] or section['article_title']}\n"
            f"section_uuid: {section['section_uuid']}\n"
            f"article: {section['article_title']}\n\n{body}\n"
        )
        if used + len(block) > MAX_PACKET_CHARS:
            parts.append(f"[packet limit reached; {section['section_uuid']} and later sections are not shown]")
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts) + "\n"


# ── Run state ──────────────────────────────────────────────────────────────


def _state_path(run_dir: Path) -> Path:
    return run_dir / "state.json"


def _load_state(run_dir: Path) -> dict[str, dict[str, object]]:
    path = _state_path(run_dir)
    if not path.is_file():
        return {}
    return cast(dict[str, dict[str, object]], json.loads(path.read_text(encoding="utf-8")))


def _save_state(run_dir: Path, state: dict[str, dict[str, object]]) -> None:
    path = _state_path(run_dir)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _progress(state: dict[str, dict[str, object]]) -> str:
    done = sum(1 for task in state.values() if task["status"] == "done")
    stuck = sum(1 for task in state.values() if task["status"] == "stuck")
    return f"PROGRESS charts {done}/{len(state)} done, {stuck} stuck"


def cmd_prepare(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    for name in ("packets", "outline", "out", "valid", "failed"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    state = _load_state(run_dir)
    connection = _connect()
    try:
        total = len(args.uuids)
        for position, agreement_uuid in enumerate(args.uuids, start=1):
            if not LOWER_UUID_RE.match(agreement_uuid):
                print(f"SKIP {agreement_uuid}: not a UUID")
                continue
            agreement = _fetch_agreement(connection, agreement_uuid)
            if agreement is None or not agreement["sections"]:
                print(f"SKIP {agreement_uuid}: no agreement or no sections")
                continue
            (run_dir / "packets" / f"{agreement_uuid}.md").write_text(
                build_packet(agreement_uuid, agreement), encoding="utf-8"
            )
            outline = [s["section_uuid"] for s in cast(list[dict[str, str]], agreement["sections"])]
            (run_dir / "outline" / f"{agreement_uuid}.json").write_text(json.dumps(outline), encoding="utf-8")
            state.setdefault(agreement_uuid, {"status": "pending", "attempts": 0})
            print(f"PROGRESS prepare {position}/{total}")
    finally:
        connection.close()
    _save_state(run_dir, state)
    print(_progress(state))
    return 0


def _agent_prompt(run_dir: Path, agreement_uuid: str, attempt: int) -> str:
    prompt = (
        f"Read the file {BRIEF_PATH} and do exactly what it says. "
        f"Packet: {run_dir / 'packets' / (agreement_uuid + '.md')}. "
        f"Write the chart to: {run_dir / 'out' / (agreement_uuid + '.json')}. "
        f"Check it with: cd {REPO_ROOT} && {sys.executable} -m backend.scripts.transaction_charts_run "
        f"validate --run-dir {run_dir} {run_dir / 'out' / (agreement_uuid + '.json')}"
    )
    if attempt > 0:
        errors = run_dir / "failed" / f"{agreement_uuid}.{attempt}.errors.txt"
        prompt += f" An earlier chart for this agreement failed validation; read {errors} first."
    return prompt


def cmd_next(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    state = _load_state(run_dir)
    issued = [u for u, task in state.items() if task["status"] == "issued"]
    if issued and not args.force:
        print(f"{len(issued)} task(s) are still issued. Run ingest first, or pass --force.")
        return 1
    pending = sorted(u for u, task in state.items() if task["status"] == "pending")[: args.n]
    if not pending:
        print("RUN COMPLETE" if all(t["status"] == "done" for t in state.values()) else "Nothing pending.")
        print(_progress(state))
        return 0
    print(f"LAUNCH {len(pending)} agents")
    for agreement_uuid in pending:
        task = state[agreement_uuid]
        task["status"] = "issued"
        print(f"task={agreement_uuid} model=opus")
        print(f"prompt: {_agent_prompt(run_dir, agreement_uuid, cast(int, task['attempts']))}")
    _save_state(run_dir, state)
    return 0


def _validate_file(path: Path, *, agreement_uuid: str | None, known: set[str] | None) -> tuple[dict[str, object] | None, list[str], list[str]]:
    try:
        raw = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        # ValueError covers both bad JSON and bytes that are not UTF-8.
        return None, [f"not readable JSON: {exc}"], []
    result = validate_chart(raw, agreement_uuid=agreement_uuid, known_section_uuids=known)
    return result.chart, result.errors, result.warnings


def _known_sections(run_dir: Path | None, agreement_uuid: str) -> set[str] | None:
    if run_dir is None:
        return None
    outline = run_dir / "outline" / f"{agreement_uuid}.json"
    if not outline.is_file():
        return None
    return set(cast(list[str], json.loads(outline.read_text(encoding="utf-8"))))


def cmd_ingest(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve()
    state = _load_state(run_dir)
    for agreement_uuid, task in sorted(state.items()):
        if task["status"] != "issued":
            continue
        out_path = run_dir / "out" / f"{agreement_uuid}.json"
        if not out_path.is_file():
            # The agent wrote nothing: no attempt is counted.
            task["status"] = "pending"
            print(f"REQUEUE {agreement_uuid}: no output")
            continue
        chart, errors, warnings = _validate_file(
            out_path, agreement_uuid=agreement_uuid, known=_known_sections(run_dir, agreement_uuid)
        )
        if chart is not None:
            chart["provenance"] = {
                "generator": cast(dict[str, object], chart.get("provenance") or {}).get("generator")
                or "claude-code-subagent",
                "brief_version": BRIEF_VERSION,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            }
            (run_dir / "valid" / f"{agreement_uuid}.json").write_text(
                json.dumps(chart, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            out_path.unlink()
            task["status"] = "done"
            task["warnings"] = warnings
            print(f"OK {agreement_uuid}" + (f" ({len(warnings)} warning(s))" if warnings else ""))
            continue
        attempts = cast(int, task["attempts"]) + 1
        task["attempts"] = attempts
        os.replace(out_path, run_dir / "failed" / f"{agreement_uuid}.{attempts}.json")
        (run_dir / "failed" / f"{agreement_uuid}.{attempts}.errors.txt").write_text(
            "\n".join(errors) + "\n", encoding="utf-8"
        )
        task["status"] = "stuck" if attempts >= MAX_ATTEMPTS else "pending"
        print(f"FAIL {agreement_uuid} attempt {attempts}: {errors[0]}")
    _save_state(run_dir, state)
    print(_progress(state))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = _load_state(Path(args.run_dir).resolve())
    counts: dict[str, int] = {}
    for task in state.values():
        counts[cast(str, task["status"])] = counts.get(cast(str, task["status"]), 0) + 1
    print(_progress(state))
    print(", ".join(f"{name}: {count}" for name, count in sorted(counts.items())) or "no tasks")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).resolve() if args.run_dir else None
    files: list[Path] = []
    for item in args.paths:
        path = Path(item)
        files += sorted(path.glob("*.json")) if path.is_dir() else [path]
    failures = 0
    for path in files:
        stem = path.stem
        agreement_uuid = stem if LOWER_UUID_RE.match(stem) else None
        known = _known_sections(run_dir, agreement_uuid) if agreement_uuid else None
        chart, errors, warnings = _validate_file(path, agreement_uuid=agreement_uuid, known=known)
        if chart is None:
            failures += 1
            print(f"FAIL {path}")
            for error in errors:
                print(f"  error: {error}")
        else:
            print(f"OK {path}")
        for warning in warnings:
            print(f"  warning: {warning}")
    print(f"{len(files) - failures}/{len(files)} valid")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="write agent packets for agreements (reads the local database)")
    prepare.add_argument("--run-dir", required=True)
    prepare.add_argument("uuids", nargs="+")
    prepare.set_defaults(func=cmd_prepare)

    nxt = sub.add_parser("next", help="issue the next wave of agent tasks")
    nxt.add_argument("--run-dir", required=True)
    nxt.add_argument("--n", type=int, default=10)
    nxt.add_argument("--force", action="store_true")
    nxt.set_defaults(func=cmd_next)

    ingest = sub.add_parser("ingest", help="validate agent output and accept or requeue it")
    ingest.add_argument("--run-dir", required=True)
    ingest.set_defaults(func=cmd_ingest)

    status = sub.add_parser("status", help="print progress")
    status.add_argument("--run-dir", required=True)
    status.set_defaults(func=cmd_status)

    validate = sub.add_parser("validate", help="validate chart files or folders")
    validate.add_argument("--run-dir", help="a run folder, to check cited sections against the agreement")
    validate.add_argument("paths", nargs="+")
    validate.set_defaults(func=cmd_validate)

    args = parser.parse_args(argv)
    return cast(int, args.func(args))


if __name__ == "__main__":
    sys.exit(main())
