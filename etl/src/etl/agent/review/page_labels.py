"""Review contract `page-labels`: a gold label for every page of an agreement held at the page gate.

The page gate (`page_gating_agreements` in `etl.utils.pipeline_state_sql`)
holds an agreement when a page has `review_flag = 1` and some page has no
`gold_label`, or when fewer than 5 pages are labeled body
(`COALESCE(gold_label, source_page_type) = 'body'`). Tagging does not run on a
held agreement. The judge reads every page and gives each one a label.

The pipeline's own judge for page labels is the page classifier (a CRF that
uses TypeSafe Jev page judgments as features). It runs in pre-processing, is
not behind the billed-provider switch, and is not a step of its own, so this
contract has no billed provider: an agent writes `out/`.

Input   in/<uuid>.md          header (parties, filing date, URL, page count) and one
                              block per page: order, page uuid, model label and its five
                              probabilities, existing gold label, review flag, length,
                              and the start and end of the page text
        in/<uuid>.pages.json  the full `processed_page_content` of every page, keyed by
                              page order (a string)
Output  out/<uuid>.json       {"usable": true, "runs": [{"from": 0, "to": 3, "label": "toc"}, ...],
                              "notes": "..."}; runs use the database page orders, which
                              start at 0, and cover every page exactly once, in order.
                              {"usable": false, "notes": "why"} for a document that
                              cannot be labeled into a usable agreement.
Apply   sets `pages.gold_label` for every page of the agreement and logs each page whose
        value changes. Nothing else is written: not `review_flag`, not the model label.
        With a gold label on every page, the gate's first condition no longer holds;
        the agreement leaves the gate when it also has at least 5 body pages. A
        judgment with `usable: false` writes nothing and is listed for the owner.
        Then run tagging, xml_build, xml_verify and sections.

Apply reads the pages with `FOR UPDATE` and writes each page only while its
gold label still holds the value it read (`gold_label <=> :old`). If another
writer changed a page in between, the agreement's transaction rolls back.

Agent gold labels and the owner's own gold labels share `pages.gold_label`.
The only record of which pages an agent labeled is `agent_review_log`
(target_table `pages`, action `gold_label`, target_key the page uuid).
Training or evaluation code that needs owner-only gold must exclude those
pages by joining that log.

The rule "never write CRF-only page labels" applies here: the agreement is
held because its model labels are uncertain. A judgment that equals the
model label on every page is still accepted (the model can be right), but
validate says so plainly, and validate and apply both report how many
review-flagged pages keep the model label.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from sqlalchemy import text
from sqlalchemy.engine import Connection

from etl.agent.review.base import (
    Contract,
    Printer,
    ReviewDir,
    ReviewLog,
    SkipApply,
    problems,
    write_json,
)
from etl.agent.runtime import Runtime
from etl.agent.state import (
    MIN_BODY_PAGES,
    PAGINATION_GATE_REASON,
    AgreementState,
    fetch_states,
    not_in_pipeline_reason,
)
from etl.agent.status import position_of

LABELS = ("front_matter", "toc", "body", "sig", "back_matter")
PROB_KEYS = (
    ("f", "page_type_prob_front_matter"),
    ("t", "page_type_prob_toc"),
    ("b", "page_type_prob_body"),
    ("s", "page_type_prob_sig"),
    ("m", "page_type_prob_back_matter"),
)
GATE_POSITION = "gate:page_review"
HEAD_CHARS = 350
TAIL_CHARS = 160
OUTPUT_KEYS = frozenset({"usable", "runs", "notes", "agreement_uuid"})
RUN_KEYS = frozenset({"from", "to", "label"})

BRIEF = """# Brief: label every page of M&A agreements held at the page gate

You stand in for the page review step. The page classifier's labels for these agreements were too
uncertain to use, or gave too few body pages. Your labels become the gold labels (`pages.gold_label`).
After that, the body pages are NER-tagged and turned into XML (articles and sections), so a wrong body
boundary damages the served agreement.

## Files
- `in/<uuid>.md`: one agreement per file. The header gives the parties, the filing date, the SEC URL and
  the page count. Then one block per page:
  `--- p<order> <page_uuid> model=<label> (f=.. t=.. b=.. s=.. m=..) [gold=<label>] [REVIEW] len=<chars>`
  followed by the start and the end of the page text. f, t, b, s and m are the model's probabilities for
  front_matter, toc, body, sig and back_matter. `gold=` is a label someone already gave the page.
  `REVIEW` marks a page the classifier flagged as uncertain.
- `in/<uuid>.pages.json`: the full text of every page, keyed by page order as a string ("0", "1", ...).
  Read a whole page there whenever the excerpt does not settle its label.

## Labels
- `front_matter`: cover page, title page, the parties block before the table of contents, an exhibit cover
  ("Exhibit 2.1" alone), and a preamble or recitals printed before the table of contents.
- `toc`: table of contents pages, including the lists of exhibits and schedules that belong to it.
- `body`: the operative agreement text, from the preamble ("This AGREEMENT AND PLAN OF MERGER is entered
  into...") or the first article through the last body section.
- `sig`: the signature pages of the main agreement: pages that hold only signature blocks.
- `back_matter`: everything after the main signature pages: exhibits, annexes, schedules, appended forms
  (voting agreement, escrow agreement) and amendments.

## House rules (the owner's rulings)
- Any body text makes the page body. A table of contents page that also starts the agreement text is
  body. A page that ends a body sentence and then shows signature blocks is body; do not split it.
- Only a page with nothing but signature blocks ("IN WITNESS WHEREOF" with signature blocks,
  "[Signature Page to Merger Agreement]") is sig.
- A preamble or recitals printed before the table of contents are front_matter, never body. Labels run in
  the order front_matter, toc, body, sig, back_matter; body there would turn the table of contents into body.
- Amendments, joinders and other documents appended after the main signature pages are back_matter.
- An exhibit or annex placed before the signature pages is back_matter too. A definitions annex that comes
  after the signatures is back_matter even when the articles treat it as part of the agreement.
- UK and Australian deeds with schedules before the execution pages: once the schedules start, everything
  after them is back_matter, execution pages included.
- Running "Table of Contents" headers or footers: ignore them and label each page by its content.
- Each label normally forms one run in the order above. Front matter may sit between the table of contents
  and the body.
- The model's label is usually right for clear pages. Check every boundary yourself: the first body page,
  the last body page, the signature run and the start of the exhibits. Read the full page at each boundary.
- Decide each page by reading it. Do not write a keyword-matching script to assign labels. A script may
  only help you write or check the JSON file.

## What to write
For each agreement, write `out/<uuid>.json`:
```json
{"usable": true,
 "runs": [{"from": 0, "to": 0, "label": "front_matter"}, {"from": 1, "to": 3, "label": "toc"},
          {"from": 4, "to": 80, "label": "body"}, {"from": 81, "to": 82, "label": "sig"},
          {"from": 83, "to": 95, "label": "back_matter"}],
 "notes": "one or two sentences: anything unusual, and the pages you were unsure of"}
```
- Page orders start at 0. Copy each boundary number from the `--- p<order>` marker of the page view; do not
  count pages yourself. The first run starts at the first page and the last run ends at the last page.
- The runs cover every page exactly once, in order, with no gap and no overlap. Each run has exactly the
  keys `from`, `to` and `label`, and `from` is not greater than `to`.
- At least one page must be body. An agreement with fewer than 5 body pages stays at the gate after apply.
- Set `usable` to false only when the document cannot be labeled into a usable agreement: a filing with no
  agreement text, only an amendment, scrambled text, or an agreement buried in a proxy statement. Then
  write `{"usable": false, "notes": "why"}` with no runs. Nothing is written for it; the owner decides.
- Work one agreement at a time and write its file before you start the next.
- Check your work with `python -m etl.agent review page-labels validate --dir <this folder>`.
"""


def _clean(value: str | None) -> str:
    return " ".join((value or "").split())


def _excerpt(content: str) -> str:
    if len(content) > HEAD_CHARS + TAIL_CHARS:
        return content[:HEAD_CHARS] + " … " + content[-TAIL_CHARS:]
    return content


def _prob(value: Any) -> str:
    return f"{float(value or 0):.2f}"


def _label_or_none(value: Any) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    return str(value)


def page_view(header: dict[str, Any], pages: Sequence[dict[str, Any]], agreement_uuid: str) -> str:
    """The compact page view an agent reads: header, then one block per page."""
    lines = [
        f"# {agreement_uuid}",
        f"{header.get('target')} / {header.get('acquirer')} | filed {header.get('filing_date')} | {header.get('url')}",
        f"{len(pages)} pages"
        + (f" (orders {pages[0]['page_order']} to {pages[-1]['page_order']})" if pages else ""),
        "",
    ]
    for page in pages:
        content = _clean(page.get("processed_page_content"))
        probs = " ".join(f"{short}={_prob(page.get(column))}" for short, column in PROB_KEYS)
        gold = _label_or_none(page.get("gold_label"))
        lines.append(
            f"--- p{page['page_order']} {page['page_uuid']} model={page.get('source_page_type')} ({probs})"
            + (f" gold={gold}" if gold else "")
            + (" REVIEW" if page.get("review_flag") else "")
            + f" len={len(content)}"
        )
        lines.append(_excerpt(content))
    return "\n".join(lines) + "\n"


def _reason_not_held(state: AgreementState) -> str:
    if (reason := not_in_pipeline_reason(state)) is not None:
        return reason
    if state.is_not_paginated:
        return PAGINATION_GATE_REASON
    if state.page_count == 0:
        if state.agreement_is_gated:
            return "no pages yet: held at the validity gate (see the validity contract)"
        return "no pages yet: run pre_processing first"
    return f"not held by the page-review gate (pipeline position: {position_of(state)})"


class PageLabelsContract(Contract):
    name = "page-labels"
    summary = "A gold label for every page of an agreement held at the page-review gate."
    gate = "page_review"
    next_steps = ("tagging", "xml_build", "xml_verify", "sections")
    has_billed_provider = False

    # --- selection -------------------------------------------------------

    def backlog(self, conn: Connection, schema: str) -> list[str]:
        states = fetch_states(conn, schema, None)
        return sorted(u for u, state in states.items() if state.exists and position_of(state) == GATE_POSITION)

    def eligible(self, conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        uuids = sorted(set(agreement_uuids or ()))
        states = fetch_states(conn, schema, uuids) if uuids else {}
        skipped: dict[str, str] = {}
        for u in uuids:
            state = states.get(u.lower()) or AgreementState(agreement_uuid=u)
            if position_of(state) != GATE_POSITION or not state.exists:
                skipped[u] = _reason_not_held(state)
        return skipped

    # --- prepare ---------------------------------------------------------

    def _fetch_pages(self, conn: Connection, schema: str, agreement_uuid: str) -> list[dict[str, Any]]:
        rows = conn.execute(
            text(
                f"""
                SELECT page_order, page_uuid, source_page_type, gold_label, review_flag,
                       page_type_prob_front_matter, page_type_prob_toc, page_type_prob_body,
                       page_type_prob_sig, page_type_prob_back_matter, processed_page_content
                FROM {schema}.pages
                WHERE agreement_uuid = :agreement_uuid
                ORDER BY page_order
                """
            ),
            {"agreement_uuid": agreement_uuid},
        ).mappings().fetchall()
        return [dict(row) for row in rows]

    def prepare(
        self, runtime: Runtime, conn: Connection, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        schema = runtime.db.database
        _ = rdir.brief_path.write_text(BRIEF)
        header_q = text(
            f"""
            SELECT target, acquirer, filing_date, url
            FROM {schema}.agreements
            WHERE agreement_uuid = :agreement_uuid
            """
        )
        items: dict[str, Any] = {}
        total = len(agreement_uuids)
        emit(f"PROGRESS review_page-labels_prepare 0/{total}")
        for index, agreement_uuid in enumerate(agreement_uuids, start=1):
            header_row = conn.execute(header_q, {"agreement_uuid": agreement_uuid}).mappings().first()
            header: dict[str, Any] = dict(header_row) if header_row is not None else {}
            pages = self._fetch_pages(conn, schema, agreement_uuid)
            _ = rdir.input_path(agreement_uuid).write_text(page_view(header, pages, agreement_uuid))
            write_json(
                rdir.input_path(agreement_uuid, ".pages.json"),
                {str(p["page_order"]): p.get("processed_page_content") or "" for p in pages},
            )
            items[agreement_uuid] = {
                "pages": [
                    {
                        "order": int(p["page_order"]),
                        "page_uuid": str(p["page_uuid"]),
                        "model": _label_or_none(p.get("source_page_type")),
                        "gold": _label_or_none(p.get("gold_label")),
                        "flagged": bool(p.get("review_flag")),
                    }
                    for p in pages
                ]
            }
            if index % 25 == 0 or index == total:
                pages_done = sum(len(i["pages"]) for i in items.values())
                emit(f"PROGRESS review_page-labels_prepare {index}/{total} pages={pages_done}")
        return {"items": items, "page_orders_start_at": 0}

    # --- validate --------------------------------------------------------

    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        pages: list[dict[str, Any]] = manifest["items"][agreement_uuid]["pages"]
        orders = [int(p["order"]) for p in pages]
        if not isinstance(output, dict):
            raise problems(["the file must hold one JSON object with `usable`, `runs` and `notes`"])
        output = cast("dict[str, Any]", output)
        errors: list[str] = []
        if extra := sorted(str(k) for k in output if k not in OUTPUT_KEYS):
            errors.append(f"unknown keys {', '.join(extra)}: use only usable, runs and notes")
        if "agreement_uuid" in output and str(output["agreement_uuid"]).lower() != agreement_uuid.lower():
            errors.append(f"agreement_uuid {output['agreement_uuid']!r} does not match the file name")
        usable = output.get("usable")
        notes = output.get("notes")
        if not isinstance(usable, bool):
            errors.append("`usable` must be true or false")
        if notes is not None and not isinstance(notes, str):
            errors.append("`notes` must be a string")
        runs = output.get("runs")
        if usable is False:
            if not isinstance(notes, str) or not notes.strip():
                errors.append("`usable: false` needs `notes` that say why the document is not usable")
            if runs not in (None, []):
                errors.append("`usable: false` takes no runs: remove `runs`")
            if errors:
                raise problems(errors)
            return {"usable": False, "notes": str(notes).strip()}, ["not usable: nothing will be written"]
        if usable is not True:
            raise problems(errors)
        labels, run_errors = _expand_runs(runs, orders)
        errors += run_errors
        if errors:
            raise problems(errors)
        body = sum(1 for label in labels.values() if label == "body")
        if body == 0:
            raise problems(["no page is labeled body: a usable agreement has body pages"])
        model = {int(p["order"]): p.get("model") for p in pages}
        differ = sum(1 for o, label in labels.items() if label != model[o])
        result_notes = [f"{differ} of {len(orders)} pages differ from the model label"]
        if differ == 0:
            result_notes.append(
                "the judgment equals the model label on every page: confirm that each flagged page was read"
            )
        result_notes.append(_flagged_note(pages, labels))
        if body < MIN_BODY_PAGES:
            result_notes.append(
                f"only {body} body pages: the agreement stays at the page gate (needs {MIN_BODY_PAGES})"
            )
        if not _in_usual_order([labels[o] for o in orders]):
            result_notes.append("labels are not in the usual order front_matter, toc, body, sig, back_matter")
        judgment = {"usable": True, "labels": {str(o): labels[o] for o in orders}, "notes": (notes or "").strip()}
        return judgment, result_notes

    # --- apply -----------------------------------------------------------

    def _plan(
        self,
        conn: Connection,
        schema: str,
        agreement_uuid: str,
        judgment: dict[str, Any],
        manifest: dict[str, Any],
        *,
        for_update: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """The pages whose gold label changes (with old and new), and facts for the outcome.

        `for_update` locks the page rows for the rest of the apply transaction.
        """
        if not judgment["usable"]:
            raise SkipApply(f"judged not usable, nothing written: {judgment['notes']}")
        reviewed: list[dict[str, Any]] = manifest["items"][agreement_uuid]["pages"]
        rows = conn.execute(
            text(
                f"""
                SELECT p.page_uuid, p.page_order, p.gold_label, p.source_page_type,
                       CASE WHEN t.page_uuid IS NULL THEN 0 ELSE 1 END AS has_tags
                FROM {schema}.pages p
                LEFT JOIN {schema}.tagged_outputs t
                  ON t.page_uuid = p.page_uuid
                WHERE p.agreement_uuid = :agreement_uuid
                ORDER BY p.page_order
                {"FOR UPDATE" if for_update else ""}
                """
            ),
            {"agreement_uuid": agreement_uuid},
        ).mappings().fetchall()
        current = {str(r["page_uuid"]): dict(r) for r in rows}
        now_pages = sorted((int(r["page_order"]), str(r["page_uuid"])) for r in rows)
        then_pages = sorted((int(p["order"]), str(p["page_uuid"])) for p in reviewed)
        if now_pages != then_pages:
            raise SkipApply(
                f"the page set changed since prepare ({len(then_pages)} pages reviewed, {len(now_pages)} now): "
                + "the agreement was re-paginated. Prepare it again."
            )
        now_gold = {p["page_uuid"]: _label_or_none(current[p["page_uuid"]]["gold_label"]) for p in reviewed}
        if all(now_gold[p["page_uuid"]] == judgment["labels"][str(p["order"])] for p in reviewed):
            raise SkipApply("already applied: every page's gold label already equals this judgment")
        moved = [p["page_uuid"] for p in reviewed if now_gold[p["page_uuid"]] != p["gold"]]
        if moved:
            raise SkipApply(
                f"{len(moved)} pages got a different gold label after prepare (first: {moved[0]}). Prepare it again."
            )
        changes: list[dict[str, Any]] = []
        tagged_leaving_body = 0
        for p in reviewed:
            row = current[p["page_uuid"]]
            old = _label_or_none(row["gold_label"])
            new = judgment["labels"][str(p["order"])]
            if old == new:
                continue
            changes.append({"page_uuid": p["page_uuid"], "old": old, "new": new})
            was_body = (old or _label_or_none(row["source_page_type"])) == "body"
            if was_body and new != "body" and row["has_tags"]:
                tagged_leaving_body += 1
        counts = {
            "pages": len(reviewed),
            "body": sum(1 for label in judgment["labels"].values() if label == "body"),
            "tagged_leaving_body": tagged_leaving_body,
            "flagged_note": _flagged_note(reviewed, {int(o): label for o, label in judgment["labels"].items()}),
        }
        return changes, counts

    def _outcome(self, verb: str, changes: list[dict[str, Any]], counts: dict[str, Any]) -> str:
        parts = [
            f"{verb} gold labels on {len(changes)} of {counts['pages']} pages; {counts['body']} body pages",
            counts["flagged_note"],
        ]
        if counts["body"] < MIN_BODY_PAGES:
            parts.append(f"stays at the page gate: fewer than {MIN_BODY_PAGES} body pages")
        if counts["tagged_leaving_body"]:
            parts.append(
                f"{counts['tagged_leaving_body']} tagged pages leave body: xml_build will not see this change "
                + "unless a body tag changes (queue blind spot)"
            )
        return "; ".join(parts)

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        changes, counts = self._plan(conn, runtime.db.database, agreement_uuid, judgment, manifest)
        return self._outcome("would set", changes, counts)

    def apply_one(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        log: ReviewLog,
    ) -> str:
        schema = runtime.db.database
        changes, counts = self._plan(conn, schema, agreement_uuid, judgment, manifest, for_update=True)
        update = text(
            f"""
            UPDATE {schema}.pages
            SET gold_label = :gold_label
            WHERE page_uuid = :page_uuid
              AND agreement_uuid = :agreement_uuid
              AND gold_label <=> :old
            """
        )
        for change in changes:
            log.record(
                agreement_uuid=agreement_uuid,
                target_table="pages",
                target_key=change["page_uuid"],
                action="gold_label",
                before={"gold_label": change["old"]},
                after={"gold_label": change["new"]},
            )
            result = conn.execute(
                update,
                {
                    "gold_label": change["new"],
                    "page_uuid": change["page_uuid"],
                    "agreement_uuid": agreement_uuid,
                    "old": change["old"],
                },
            )
            if result.rowcount != 1:
                # Raised inside the apply transaction: every write for this agreement rolls back.
                raise SkipApply(
                    f"page {change['page_uuid']} changed during apply (updated {result.rowcount} rows, "
                    + "expected 1): nothing was written for this agreement. Prepare it again."
                )
        return self._outcome("set", changes, counts)


def _flagged_note(pages: Sequence[dict[str, Any]], labels: dict[int, str]) -> str:
    """How many review-flagged pages keep the model label (the CRF-only check)."""
    flagged = [p for p in pages if p.get("flagged")]
    same = sum(1 for p in flagged if labels[int(p["order"])] == p.get("model"))
    return f"{same} of {len(flagged)} review-flagged pages keep the model label"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _expand_runs(runs: Any, orders: list[int]) -> tuple[dict[int, str], list[str]]:
    """Page order -> label from the runs, and every problem with them."""
    if not isinstance(runs, list) or not runs:
        return {}, ["`usable: true` needs a non-empty `runs` list"]
    errors: list[str] = []
    clean: list[tuple[int, int, str]] = []
    for n, item in enumerate(cast("list[Any]", runs), start=1):
        if not isinstance(item, dict):
            errors.append(f"run {n}: must be an object with from, to and label")
            continue
        run = cast("dict[str, Any]", item)
        keys = frozenset(run)
        if keys != RUN_KEYS:
            missing = sorted(RUN_KEYS - keys)
            extra = sorted(str(k) for k in keys - RUN_KEYS)
            errors.append(
                f"run {n}: needs exactly from, to and label"
                + (f" (missing {', '.join(missing)})" if missing else "")
                + (f" (unknown {', '.join(extra)})" if extra else "")
            )
            continue
        start, end, label = run["from"], run["to"], run["label"]
        if not _is_int(start) or not _is_int(end):
            errors.append(f"run {n}: from and to must be whole numbers")
            continue
        if label not in LABELS:
            errors.append(f"run {n}: unknown label {label!r}; use one of {', '.join(LABELS)}")
            continue
        if start > end:
            errors.append(f"run {n}: from {start} is after to {end}")
            continue
        clean.append((start, end, label))
    if errors:
        return {}, errors
    first, last = orders[0], orders[-1]
    if clean[0][0] == first + 1 and clean[-1][1] == last + 1:
        return {}, [
            f"the page orders are off by one: the runs cover {first + 1} to {last + 1}, but this agreement's "
            + f"pages are {first} to {last}. Page orders start at {first}; copy them from the `--- p<order>` markers."
        ]
    position = {o: i for i, o in enumerate(orders)}
    unknown = sorted({o for start, end, _ in clean for o in (start, end) if o not in position})
    if unknown:
        return {}, [
            f"page {', '.join(str(o) for o in unknown[:5])} does not exist: this agreement's pages are {first} to {last}"
        ]
    if clean[0][0] != first:
        errors.append(f"run 1 starts at page {clean[0][0]}: pages {first} to {orders[position[clean[0][0]] - 1]} are in no run")
    for n in range(1, len(clean)):
        prev_start, prev_end, _ = clean[n - 1]
        start, end, _ = clean[n]
        if start < prev_start:
            errors.append(f"run {n + 1} ({start}-{end}) is out of order: it starts before run {n} ({prev_start}-{prev_end})")
        elif start <= prev_end:
            errors.append(f"run {n + 1} starts at page {start}, which run {n} ({prev_start}-{prev_end}) already covers")
        elif position[start] > position[prev_end] + 1:
            gap = f"{orders[position[prev_end] + 1]} to {orders[position[start] - 1]}"
            errors.append(f"pages {gap} are in no run (gap between run {n} and run {n + 1})")
    furthest = max(end for _, end, _ in clean)
    if furthest != last:
        errors.append(f"the runs end at page {furthest}: pages {orders[position[furthest] + 1]} to {last} are in no run")
    if errors:
        return {}, errors
    labels: dict[int, str] = {}
    for start, end, label in clean:
        for o in orders[position[start] : position[end] + 1]:
            labels[o] = label
    return labels, errors


def _in_usual_order(labels: list[str]) -> bool:
    """True when labels follow front_matter, toc, body, sig, back_matter (front_matter may follow toc)."""
    rank = {"front_matter": 0, "toc": 0, "body": 1, "sig": 2, "back_matter": 3}
    ranks = [rank[label] for label in labels]
    return all(a <= b for a, b in zip(ranks, ranks[1:]))


CONTRACT = PageLabelsContract()

__all__ = ["BRIEF", "CONTRACT", "LABELS", "PageLabelsContract", "page_view"]
