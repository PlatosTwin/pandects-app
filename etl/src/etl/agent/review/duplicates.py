"""Review contract `duplicates`: open pairs of the dedupe guard.

Staging writes a row to `agreement_dedupe_review` when a new agreement looks
like an existing one but the guard could not decide (`resolved = 0`). The pair
holds nothing back: both agreements keep moving through the pipeline. The judge
says, for each pair, whether the two are the same document, two versions of
the same deal, or different deals, and which side to keep.

Input   in/<new uuid>.md    every open pair of one new agreement: both sides'
                            URL, filing date, stored parties, the guard's
                            numbers and reason, and the first pages of each
                            side when it has pages
Output  out/<new uuid>.json {"pairs": [{"review_id": N, "verdict":
                            "same_document"|"same_deal_new_version"|"different",
                            "keep": "new"|"existing"|"both", "reason": "..."}]}
                            with every open review_id of that agreement once
Apply   sets `agreement_dedupe_review.resolved = 1` on each judged pair, and logs the
        verdict, keep, other uuid and reason with it. A pair whose kept side is gone or
        invalid is not applied. For a
        `same_document` pair that keeps the existing agreement, sets the new
        agreement's `status` to `invalid` while it is still NULL and has no
        pages. Everything else that would retire an agreement (a verified or
        paged copy, a superseded version, an existing copy) is only named in
        the outcome and in `owner_actions.json` of the review folder: a
        permanent delete is the owner's decision. Nothing is ever deleted.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.review.base import (
    Contract,
    Printer,
    ReviewDir,
    ReviewLog,
    SkipApply,
    now_utc,
    problems,
    write_json,
)
from etl.agent.runtime import Runtime
from etl.agent.state import chunked

REVIEW_TABLE = "agreement_dedupe_review"
OWNER_ACTIONS_FILE = "owner_actions.json"
VERDICTS = ("same_document", "same_deal_new_version", "different")
KEEPS = ("new", "existing", "both")
PAIR_KEYS = frozenset({"review_id", "verdict", "keep", "reason"})
EXCERPT_PAGES = 3
EXCERPT_CHARS = 3000


# --- read helpers, shared with the validity contract ---------------------------------------


def _in_query(sql: str) -> Any:
    return text(sql).bindparams(bindparam("auuids", expanding=True))


def open_pairs(conn: Connection, schema: str, agreement_uuids: Sequence[str], *, side: str = "either") -> list[dict[str, Any]]:
    """Open dedupe pairs that touch the given agreements.

    `side` is `new` (the uuid is the new agreement), `existing`, or `either`.
    """
    where = {
        "new": "new_agreement_uuid IN :auuids",
        "existing": "existing_agreement_uuid IN :auuids",
        "either": "(new_agreement_uuid IN :auuids OR existing_agreement_uuid IN :auuids)",
    }[side]
    query = _in_query(
        f"""
        SELECT review_id, created_at, new_agreement_uuid, new_url, existing_agreement_uuid, existing_url,
               jaccard, containment, fingerprint_match, reason
        FROM {schema}.{REVIEW_TABLE}
        WHERE resolved = 0
          AND {where}
        ORDER BY review_id
        """
    )
    seen: set[int] = set()
    pairs: list[dict[str, Any]] = []
    for chunk in chunked(sorted({u.lower() for u in agreement_uuids})):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            pair = dict(row)
            pair["new_agreement_uuid"] = str(pair["new_agreement_uuid"]).lower()
            pair["existing_agreement_uuid"] = str(pair["existing_agreement_uuid"]).lower()
            if int(pair["review_id"]) not in seen:
                seen.add(int(pair["review_id"]))
                pairs.append(pair)
    return sorted(pairs, key=lambda p: int(p["review_id"]))


def agreement_rows(conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The stored facts of each agreement that exists, by lowercase uuid."""
    query = _in_query(
        f"""
        SELECT a.agreement_uuid, a.url, a.secondary_filing_url, a.filing_date, a.form_type, a.exhibit_type,
               a.filing_company_name, a.target, a.acquirer, a.status, a.source, a.paginated,
               (SELECT COUNT(*) FROM {schema}.pages p WHERE p.agreement_uuid = a.agreement_uuid) AS page_count
        FROM {schema}.agreements a
        WHERE a.agreement_uuid IN :auuids
        """
    )
    rows: dict[str, dict[str, Any]] = {}
    for chunk in chunked(sorted({u.lower() for u in agreement_uuids})):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            rows[str(row["agreement_uuid"]).lower()] = dict(row)
    return rows


def first_pages(conn: Connection, schema: str, agreement_uuid: str, *, pages: int = EXCERPT_PAGES) -> list[str]:
    """The text of the first pages of an agreement, each cut to `EXCERPT_CHARS`."""
    rows = conn.execute(
        text(
            f"""
            SELECT LEFT(processed_page_content, :chars) AS content
            FROM {schema}.pages
            WHERE agreement_uuid = :uuid
            ORDER BY page_order
            LIMIT :n
            """
        ),
        {"uuid": agreement_uuid, "chars": EXCERPT_CHARS, "n": pages},
    ).mappings().fetchall()
    return [str(r["content"] or "") for r in rows]


def _value(value: Any) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "(not stored)"
    return str(value)


def record_owner_actions(
    folder: Path, *, contract: str, agreement_uuid: str, lines: Sequence[str], run_tag: str
) -> int:
    """Append owner decisions to `owner_actions.json` in the review folder; return how many were new.

    A line already in the file for the same agreement is not added again, so a retried
    transaction does not write it twice.
    """
    if not lines:
        return 0
    path = folder / OWNER_ACTIONS_FILE
    entries: list[dict[str, Any]] = json.loads(path.read_text()) if path.is_file() else []
    known = {(e.get("agreement_uuid"), e.get("action")) for e in entries}
    added = 0
    for line in lines:
        if (agreement_uuid, line) in known:
            continue
        entries.append(
            {"contract": contract, "agreement_uuid": agreement_uuid, "action": line, "run_tag": run_tag,
             "recorded_at": now_utc()}
        )
        known.add((agreement_uuid, line))
        added += 1
    if added:
        write_json(path, entries)
    return added


def _number(value: Any) -> str:
    return "(none)" if value is None else f"{float(value):.3f}"


def describe_agreement(
    label: str, agreement_uuid: str, row: dict[str, Any] | None, *, pair_url: str | None = None
) -> list[str]:
    """Markdown lines with the stored facts of one agreement.

    `pair_url` is the URL the dedupe pair stored for this side: the only fact left when the
    agreements row is gone.
    """
    lines = [f"### {label}: {agreement_uuid}"]
    if row is None:
        return lines + [
            f"- URL (from the dedupe pair): {_value(pair_url)}",
            "- no agreements row: the agreement was deleted. Judge this side from its URL.",
        ]
    lines += [
        f"- URL: {_value(row.get('url'))}",
        f"- Filing date: {_value(row.get('filing_date'))}",
        f"- Form type: {_value(row.get('form_type'))}; exhibit: {_value(row.get('exhibit_type'))}",
        f"- Filer: {_value(row.get('filing_company_name'))}",
        f"- Stored target: {_value(row.get('target'))}",
        f"- Stored acquirer: {_value(row.get('acquirer'))}",
        f"- Status: {_value(row.get('status'))}; pages: {int(row.get('page_count') or 0)}",
    ]
    if row.get("secondary_filing_url"):
        lines.append(f"- Secondary URL: {row['secondary_filing_url']}")
    return lines


def excerpt_lines(conn: Connection, schema: str, label: str, agreement_uuid: str, row: dict[str, Any] | None) -> list[str]:
    """The first pages of one side, or a line that says it has none."""
    if row is None or int(row.get("page_count") or 0) == 0:
        return [f"#### {label}: first pages", "", "This agreement has no pages in the database. Judge it from the facts above."]
    lines = [f"#### {label}: first pages (each cut to {EXCERPT_CHARS} characters)"]
    for n, content in enumerate(first_pages(conn, schema, agreement_uuid), 1):
        lines += ["", f"----- page {n} -----", content.strip()]
    return lines


def pair_lines(pair: dict[str, Any]) -> list[str]:
    return [
        f"- review_id: {int(pair['review_id'])}",
        f"- guard reason: {pair['reason']}",
        f"- jaccard: {_number(pair.get('jaccard'))}; containment: {_number(pair.get('containment'))}; "
        + f"fingerprint match: {'yes' if pair.get('fingerprint_match') else 'no'}",
        f"- flagged at: {_value(pair.get('created_at'))}",
    ]


def _mentioned(pairs: list[Any]) -> set[str]:
    """Review ids the output names, judged or not; a bad entry is reported once, not also as missing."""
    ids: set[str] = set()
    for entry in pairs:
        if isinstance(entry, dict):
            review_id = cast("dict[str, Any]", entry).get("review_id")
            if isinstance(review_id, int) and not isinstance(review_id, bool):
                ids.add(str(review_id))
    return ids


# --- the contract --------------------------------------------------------------------------

BRIEF = """# Brief: decide the open duplicate pairs of the dedupe guard

You stand in for a person who reviews `agreement_dedupe_review`. When staging found a new agreement that
looks like one already in the corpus, and its rules could not decide, it wrote a pair. You decide each pair.
The corpus is a scholarly collection of public US M&A agreements. It must hold one canonical document per deal.

## Files
- `in/<new uuid>.md`: one file per new agreement. It lists every open pair of that agreement. For each pair
  you get both sides' URL, filing date, filer, the parties stored at staging (these can be wrong or empty),
  the guard's reason and numbers (jaccard, containment, fingerprint match), and the first pages of each side
  when that side has pages. A side with no pages says so: judge it from its facts and its URL.

## What to write
For each input file, write `out/<new uuid>.json`:

    {"pairs": [{"review_id": 47, "verdict": "different", "keep": "both", "reason": "..."}]}

- Give every review_id of the input file exactly once, and no other.
- `verdict`:
  - `same_document`: the two are the same agreement (same parties, same date, same text). A copy filed twice,
    for example by each party or again with a later filing, is the same document.
  - `same_deal_new_version`: the same deal, but one is a later version, for example an amended and restated
    agreement that replaces the original.
  - `different`: different deals. Serial acquirers and law firms reuse templates, so similar text with
    different parties, targets or dates is different deals.
- `keep`:
  - for `different`: always `both`;
  - for `same_document`: the side to keep, `new` or `existing`. Keep the existing one unless the new copy is
    clearly better (for example the existing copy is incomplete);
  - for `same_deal_new_version`: the side that holds the version to serve, `new` or `existing`. Serve the
    version in force at closing (for example the executed amended and restated agreement). If the deal did not
    close, serve the latest version before termination.
- The pairs of one file must agree: if one `same_document` or `same_deal_new_version` pair keeps `existing`,
  none may keep `new`, and the reverse. Decide which single copy or version stays.
- `reason`: one or two sentences with the deciding facts you read: the parties and dates of each side.
- Compare parties and dates, not only text. Blank or bracketed dates do not make an agreement invalid.
- Decide each pair by reading, as a lawyer would. Do not write a script that decides from the numbers.
- Check your work with `python -m etl.agent review duplicates validate --dir <this folder>`.

## What apply does with your answer
- Every pair you judge is marked resolved.
- `same_document` with keep `existing`: the new agreement is set invalid when no one has judged it yet and it
  has no pages. Otherwise it is named for the owner.
- Every other agreement that should leave the corpus (a superseded version, an existing copy) is only named
  for the owner. Code never deletes or retires an agreement.
"""


class DuplicatesContract(Contract):
    name = "duplicates"
    summary = "Open dedupe-guard pairs: same document, new version of the same deal, or different deals."
    gate = "duplicates"
    next_steps = ()
    has_billed_provider = False

    def backlog(self, conn: Connection, schema: str) -> list[str]:
        rows = conn.execute(
            text(f"SELECT DISTINCT new_agreement_uuid FROM {schema}.{REVIEW_TABLE} WHERE resolved = 0")
        ).fetchall()
        return sorted({str(r[0]).lower() for r in rows})

    def eligible(self, conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        uuids = sorted({u.lower() for u in (agreement_uuids or ())})
        if not uuids:
            return {}
        pairs = open_pairs(conn, schema, uuids)
        as_new = {p["new_agreement_uuid"] for p in pairs}
        new_of_existing: dict[str, set[str]] = {}
        for p in pairs:
            new_of_existing.setdefault(p["existing_agreement_uuid"], set()).add(p["new_agreement_uuid"])
        skipped: dict[str, str] = {}
        for u in uuids:
            if u in as_new:
                continue
            if u in new_of_existing:
                others = ", ".join(sorted(new_of_existing[u]))
                skipped[u] = f"only the existing side of open pairs: prepare the new agreement instead ({others})"
            else:
                skipped[u] = "no open duplicate pairs"
        return skipped

    def prepare(
        self, runtime: Runtime, conn: Connection, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        schema = runtime.db.database
        _ = rdir.brief_path.write_text(BRIEF)
        pairs = open_pairs(conn, schema, agreement_uuids, side="new")
        by_new: dict[str, list[dict[str, Any]]] = {}
        for p in pairs:
            by_new.setdefault(p["new_agreement_uuid"], []).append(p)
        involved = {p["new_agreement_uuid"] for p in pairs} | {p["existing_agreement_uuid"] for p in pairs}
        rows = agreement_rows(conn, schema, sorted(involved))
        items: dict[str, Any] = {}
        total = len(by_new)
        emit(f"PROGRESS review_duplicates_prepare 0/{total}")
        for index, (new_uuid, new_pairs) in enumerate(sorted(by_new.items()), start=1):
            new_row = rows.get(new_uuid)
            lines = [f"# New agreement {new_uuid}: {len(new_pairs)} open pairs", ""]
            lines += describe_agreement("New agreement", new_uuid, new_row, pair_url=str(new_pairs[0]["new_url"]))
            lines += [""] + excerpt_lines(conn, schema, "New agreement", new_uuid, new_row)
            for pair in new_pairs:
                existing_uuid = pair["existing_agreement_uuid"]
                existing_row = rows.get(existing_uuid)
                lines += ["", f"## Pair {int(pair['review_id'])}", ""]
                lines += pair_lines(pair)
                lines += [""] + describe_agreement(
                    "Existing agreement", existing_uuid, existing_row, pair_url=str(pair["existing_url"])
                )
                lines += [""] + excerpt_lines(conn, schema, "Existing agreement", existing_uuid, existing_row)
            _ = rdir.input_path(new_uuid).write_text("\n".join(lines) + "\n")
            items[new_uuid] = {
                "pairs": {str(int(p["review_id"])): p["existing_agreement_uuid"] for p in new_pairs},
            }
            emit(f"PROGRESS review_duplicates_prepare {index}/{total}")
        return {"items": items}

    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        expected: dict[str, str] = manifest["items"][agreement_uuid]["pairs"]
        if not isinstance(output, dict) or set(output) != {"pairs"} or not isinstance(output["pairs"], list):
            raise problems(['the file must hold one JSON object with one key, "pairs": a list of pair objects'])
        errors: list[str] = []
        judged: dict[str, dict[str, str]] = {}
        entries = cast("list[Any]", output["pairs"])
        for index, entry in enumerate(entries):
            where = f"pairs[{index}]"
            if not isinstance(entry, dict):
                errors.append(f"{where}: must be an object")
                continue
            pair = cast("dict[str, Any]", entry)
            if extra := sorted(set(pair) - PAIR_KEYS):
                errors.append(f"{where}: unknown keys {', '.join(map(str, extra))}")
            if missing := sorted(PAIR_KEYS - set(pair)):
                errors.append(f"{where}: missing keys {', '.join(missing)}")
                continue
            review_id = pair["review_id"]
            if isinstance(review_id, bool) or not isinstance(review_id, int):
                errors.append(f"{where}: review_id must be an integer")
                continue
            key = str(review_id)
            where = f"review_id {key}"
            if key not in expected:
                errors.append(f"{where}: not an open pair of this agreement")
                continue
            if key in judged:
                errors.append(f"{where}: given more than once")
                continue
            verdict, keep, reason = pair["verdict"], pair["keep"], pair["reason"]
            if verdict not in VERDICTS:
                errors.append(f"{where}: verdict must be one of {', '.join(VERDICTS)}")
                continue
            if keep not in KEEPS:
                errors.append(f"{where}: keep must be one of {', '.join(KEEPS)}")
                continue
            if verdict == "different" and keep != "both":
                errors.append(f"{where}: a 'different' verdict keeps both")
                continue
            if verdict != "different" and keep == "both":
                errors.append(f"{where}: a '{verdict}' verdict keeps one side, 'new' or 'existing'")
                continue
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"{where}: reason must be a non-empty string")
                continue
            judged[key] = {"verdict": verdict, "keep": keep, "reason": reason.strip()}
        if missing_ids := sorted(set(expected) - set(judged) - _mentioned(entries), key=int):
            errors.append(f"{len(missing_ids)} open pairs have no entry: review_id {', '.join(missing_ids)}")
        keeps = {key: j["keep"] for key, j in judged.items() if j["verdict"] != "different"}
        if {"new", "existing"} <= set(keeps.values()):
            keeps_new = ", ".join(sorted((k for k, v in keeps.items() if v == "new"), key=int))
            keeps_existing = ", ".join(sorted((k for k, v in keeps.items() if v == "existing"), key=int))
            errors.append(
                f"the pairs contradict each other: review_id {keeps_new} keep the new agreement, "
                + f"review_id {keeps_existing} keep the existing one. Decide which single copy or version stays."
            )
        if errors:
            raise problems(errors)
        judgment = [
            {"review_id": int(key), "existing_uuid": expected[key], **judged[key]}
            for key in sorted(judged, key=int)
        ]
        return judgment, []

    def _plan(
        self, conn: Connection, schema: str, agreement_uuid: str, judgment: list[dict[str, Any]], *, lock: bool
    ) -> dict[str, Any]:
        """What apply would do: the pairs still open, and what happens to the new agreement."""
        suffix = " FOR UPDATE" if lock else ""
        ids = [int(p["review_id"]) for p in judgment]
        rows = conn.execute(
            text(
                f"""
                SELECT review_id, new_agreement_uuid, existing_agreement_uuid, resolved
                FROM {schema}.{REVIEW_TABLE}
                WHERE review_id IN :ids{suffix}
                """
            ).bindparams(bindparam("ids", expanding=True)),
            {"ids": tuple(ids)},
        ).mappings().fetchall()
        current = {int(r["review_id"]): dict(r) for r in rows}
        todo: list[dict[str, Any]] = []
        already = 0
        for pair in judgment:
            row = current.get(int(pair["review_id"]))
            if row is None:
                raise SkipApply(f"pair {pair['review_id']} no longer exists in {REVIEW_TABLE}")
            if (
                str(row["new_agreement_uuid"]).lower() != agreement_uuid
                or str(row["existing_agreement_uuid"]).lower() != pair["existing_uuid"]
            ):
                raise SkipApply(f"pair {pair['review_id']} now names other agreements than the ones reviewed")
            if int(row["resolved"]):
                already += 1
            else:
                todo.append(pair)
        if not todo:
            raise SkipApply(f"all {len(judgment)} pairs are already resolved")

        sides = sorted({agreement_uuid} | {p["existing_uuid"] for p in todo})
        status_rows = conn.execute(
            _in_query(
                f"""
                SELECT a.agreement_uuid, a.status,
                       (SELECT COUNT(*) FROM {schema}.pages p WHERE p.agreement_uuid = a.agreement_uuid) AS page_count
                FROM {schema}.agreements a
                WHERE a.agreement_uuid IN :auuids{suffix}
                """
            ),
            {"auuids": tuple(sides)},
        ).mappings().fetchall()
        states = {str(r["agreement_uuid"]).lower(): dict(r) for r in status_rows}
        for p in todo:
            if p["verdict"] == "different":
                continue
            kept = agreement_uuid if p["keep"] == "new" else p["existing_uuid"]
            side = "new" if p["keep"] == "new" else "existing"
            if kept not in states:
                raise SkipApply(f"pair {p['review_id']}: the kept {side} side {kept} no longer exists: needs a second review")
            if states[kept]["status"] == "invalid":
                raise SkipApply(f"pair {p['review_id']}: the kept {side} side {kept} is invalid: needs a second review")

        copy_of = [p for p in todo if p["verdict"] == "same_document" and p["keep"] == "existing"]
        set_invalid = False
        new_status: str | None = None
        owner: list[str] = []
        if copy_of:
            existing_list = ", ".join(sorted({p["existing_uuid"] for p in copy_of}))
            row = states.get(agreement_uuid)
            if row is None:
                owner.append(f"owner: new agreement {agreement_uuid} no longer exists (copy of {existing_list})")
            else:
                new_status = row["status"]
                pages = int(row["page_count"] or 0)
                unverified = sorted(
                    {p["existing_uuid"] for p in copy_of if states[p["existing_uuid"]]["status"] != "verified"}
                )
                if new_status is None and pages == 0 and unverified:
                    # Never retire a copy in favor of one that has not passed the validity gate:
                    # if that one is rejected later, the deal has no valid copy left.
                    raise SkipApply(
                        f"the kept existing side {', '.join(unverified)} is not verified yet: "
                        + "judge its validity first, then apply this pair"
                    )
                if new_status is None and pages == 0:
                    set_invalid = True
                elif new_status != "invalid":
                    state = f"status {new_status!r}" if new_status is not None else "status NULL"
                    owner.append(
                        f"owner: retire {agreement_uuid}, a copy of {existing_list} "
                        + f"({state}, {pages} pages; left unchanged)"
                    )
        for p in todo:
            if p["verdict"] == "same_document" and p["keep"] == "new":
                owner.append(f"owner: retire {p['existing_uuid']}, a copy of the new agreement {agreement_uuid}")
            elif p["verdict"] == "same_deal_new_version":
                old, kept = (
                    (p["existing_uuid"], agreement_uuid) if p["keep"] == "new" else (agreement_uuid, p["existing_uuid"])
                )
                owner.append(f"owner: {old} is superseded by {kept} (same deal, version to serve)")
        return {"todo": todo, "already": already, "set_invalid": set_invalid, "new_status": new_status, "owner": owner}

    @staticmethod
    def _outcome(plan: dict[str, Any], *, dry_run: bool) -> str:
        verb = "would resolve" if dry_run else "resolved"
        counts: dict[str, int] = {}
        for p in plan["todo"]:
            counts[p["verdict"]] = counts.get(p["verdict"], 0) + 1
        parts = [f"{verb} {len(plan['todo'])} pairs (" + ", ".join(f"{v} {n}" for v, n in sorted(counts.items())) + ")"]
        if plan["already"]:
            parts.append(f"{plan['already']} already resolved")
        if plan["set_invalid"]:
            parts.append(("would set" if dry_run else "set") + " the new agreement's status to invalid")
        parts += plan["owner"]
        return "; ".join(parts)

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        plan = self._plan(conn, runtime.db.database, agreement_uuid, judgment, lock=False)
        return self._outcome(plan, dry_run=True)

    def apply_one(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        log: ReviewLog,
    ) -> str:
        """Write inside the open transaction; then append the owner lines to `owner_actions.json`.

        The framework passes no folder path to `apply_one`. `log.source_dir` holds the review
        folder (cut to 512 characters by `ReviewLog`), so the owner file is written there.
        """
        schema = runtime.db.database
        plan = self._plan(conn, schema, agreement_uuid, judgment, lock=True)
        resolve = text(f"UPDATE {schema}.{REVIEW_TABLE} SET resolved = 1 WHERE review_id = :review_id AND resolved = 0")
        for pair in plan["todo"]:
            log.record(
                agreement_uuid=agreement_uuid,
                target_table=REVIEW_TABLE,
                target_key=str(pair["review_id"]),
                action="resolve",
                before={"resolved": 0},
                after={
                    "resolved": 1,
                    "verdict": pair["verdict"],
                    "keep": pair["keep"],
                    "other_uuid": pair["existing_uuid"],
                    "reason": pair["reason"],
                },
            )
            result = conn.execute(resolve, {"review_id": pair["review_id"]})
            if result.rowcount != 1:
                raise SkipApply(f"pair {pair['review_id']} changed during apply")
        if plan["set_invalid"]:
            log.record(
                agreement_uuid=agreement_uuid,
                target_table="agreements",
                target_key=agreement_uuid,
                action="set_status",
                before={"status": None},
                after={"status": "invalid"},
            )
            result = conn.execute(
                text(
                    f"UPDATE {schema}.agreements SET status = 'invalid' "
                    + "WHERE agreement_uuid = :uuid AND status IS NULL"
                ),
                {"uuid": agreement_uuid},
            )
            if result.rowcount != 1:
                raise SkipApply(f"the status of {agreement_uuid} changed during apply")
        _ = record_owner_actions(
            Path(log.source_dir), contract=self.name, agreement_uuid=agreement_uuid, lines=plan["owner"],
            run_tag=log.run_tag,
        )
        return self._outcome(plan, dry_run=False)

CONTRACT = DuplicatesContract()

__all__ = [
    "CONTRACT",
    "DuplicatesContract",
    "agreement_rows",
    "describe_agreement",
    "excerpt_lines",
    "open_pairs",
    "pair_lines",
    "record_owner_actions",
]
