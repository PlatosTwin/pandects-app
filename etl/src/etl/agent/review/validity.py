"""Review contract `validity`: is a held filing a usable M&A agreement?

Staging sets `agreements.status = 'verified'` only when the auto-verify title
rule passes (`domain/a_staging.should_auto_verify_agreement`). Every other
EDGAR filing waits at the validity gate with `status` NULL, and no pages are
made for it. No billed model step ever set `agreements.status`: until now a
person (or an agent by hand) did. The judge reads the filing and gives a
verdict.

Input   in/<uuid>.md      a header (URL, filing date, form type, word count,
                          open duplicate hints with the first pages of the
                          other agreement) and the filing text, fetched from
                          the URL with pre-processing's own fetch and
                          HTML-to-text helpers, with page-break markers
Output  out/<uuid>.json   {"verdict": "valid"|"invalid", "confidence":
                          "high"|"medium"|"low", "category": ..., "title",
                          "target", "acquirer", "agreement_date":
                          "YYYY-MM-DD"|null, "duplicate_of": uuid|null,
                          "supersedes": uuid|null, "reason": "..."}
Apply   sets `agreements.status` to `verified` or `invalid` where it is still
        NULL, for high-confidence verdicts only. Nothing else is written and
        nothing is deleted. A superseded agreement is named for the owner.
        Then run the `pre_processing` step on the verified agreements.

`prepare` fetches every filing from sec.gov, one request at a time, through
the rate limiter of `domain/b_pre_processing`.
- A rerun into the same folder resumes: `run_prepare` refuses only a folder that
  already has a manifest, and an `in/<uuid>.md` that is already there is reused,
  not fetched again. Input files are written whole (temp file, then rename).
- A 404 or 410 for one filing writes no input file. The filing is listed under
  `not_fetched` in the manifest, with the reason, and is left out of `items`.
- A refusal (403, 429), a server error after retries, a connection error, an
  SEC block or notice page, or a document under `MIN_WORDS` words stops
  `prepare` with an error that names the URL. It is never read as a document.

Apply writes the status, category, links and reason to `agent_review_log`, and
appends every decision left to the owner (a superseded uuid) to
`owner_actions.json` in the review folder.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.review.base import Contract, OutputMissing, Printer, ReviewDir, ReviewLog, SkipApply, problems
from etl.agent.review.duplicates import (
    agreement_rows,
    record_owner_actions,
    describe_agreement,
    excerpt_lines,
    open_pairs,
    pair_lines,
)
from etl.agent.runtime import Runtime
from etl.agent.state import PAGINATION_GATE_REASON, chunked, fetch_states, not_in_pipeline_reason
from etl.utils.sec_utils import SecContactMissing

PAGE_BREAK = "===== PAGE BREAK ====="
VALID_CATEGORIES = ("merger", "stock_purchase", "asset_purchase_business", "bca_despac", "tender_offer", "a_and_r")
INVALID_CATEGORIES = (
    "amendment",
    "financing",
    "minority_or_jv",
    "asset_only",
    "ip_or_product",
    "affiliate",
    "thin",
    "draft_or_form",
    "shell",
    "duplicate",
    "non_us",
    "other_non_mna",
)
CATEGORIES = VALID_CATEGORIES + INVALID_CATEGORIES
VERDICTS = ("valid", "invalid")
CONFIDENCES = ("high", "medium", "low")
OUTPUT_KEYS = frozenset(
    {
        "verdict",
        "confidence",
        "category",
        "title",
        "target",
        "acquirer",
        "agreement_date",
        "duplicate_of",
        "supersedes",
        "reason",
    }
)
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

FetchFn = Callable[[str], str]
# A filing with fewer words than this after formatting is a notice or error page, not an agreement.
MIN_WORDS = 200
# Phrases of the pages sec.gov serves with status 200 when it blocks a client.
SEC_BLOCK_PHRASES = (
    "Request Rate Threshold Exceeded",
    "Undeclared Automated Tool",
    "Your Request Originates from an Undeclared Automated Tool",
)
GONE_STATUSES = (404, 410)
HINT_RE = re.compile(r"^### Hint (\d+): possible duplicate of (\S+)$")


class FetchRefused(RuntimeError):
    """The filing could not be fetched. `prepare` stops; nothing is written for the rest."""


def sec_fetch(url: str) -> str:
    """The pre-processing fetch: SEC User-Agent, shared rate limiter, retries only on 429 and 5xx."""
    from etl.domain.b_pre_processing import pull_agreement_content

    return pull_agreement_content(url)


def http_status(exc: BaseException) -> int | None:
    """The HTTP status of a failed fetch, when the error carries a response."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def block_phrase(content: str) -> str | None:
    """The SEC block phrase in a fetched page, if any."""
    lowered = content.lower()
    return next((p for p in SEC_BLOCK_PHRASES if p.lower() in lowered), None)


def _write_whole(path: Path, body: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    _ = tmp.write_text(body)
    _ = tmp.replace(path)


def item_from_input(path: Path) -> dict[str, Any] | None:
    """The manifest item of an input file written by an earlier run; None if it cannot be read."""
    url: str | None = None
    words: int | None = None
    pages: int | None = None
    hints: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if line == "## Filing text":
            break
        if line.startswith("URL: ") and url is None:
            url = line[5:].strip()
        elif line.startswith("WORDS: "):
            words = int(line[7:]) if line[7:].strip().isdigit() else None
        elif line.startswith("PAGES: "):
            pages = int(line[7:]) if line[7:].strip().isdigit() else None
        elif match := HINT_RE.match(line):
            hints.append({"review_id": int(match.group(1)), "other_uuid": match.group(2)})
    if url is None or words is None or pages is None:
        return None
    return {"url": url, "words": words, "pages": pages, "hints": hints}


def source_kind(url: str) -> tuple[str, bool, bool] | None:
    """(clean url, is_html, is_txt) by file extension, as pre-processing decides; None if unknown."""
    raw_url = url.split(":", 1)[1] if url.startswith("view-source:") else url
    _, ext = os.path.splitext(os.path.basename(urlparse(raw_url).path))
    if ext.lower() in (".html", ".htm"):
        return raw_url, True, False
    if ext.lower() == ".txt":
        return raw_url, False, True
    return None


def filing_text(content: str, *, is_html: bool, is_txt: bool) -> list[str]:
    """The filing as formatted page texts: pre-processing's split and format helpers."""
    from etl.domain.b_html_format import format_content, split_to_pages

    pages: list[str] = []
    for page in split_to_pages(content, is_txt, is_html):
        formatted = format_content(page["content"], is_txt, is_html)
        if formatted and formatted.strip():
            pages.append(formatted.strip())
    return pages


BRIEF = """# Brief: decide whether each held filing is a usable M&A agreement

You stand in for the corpus owner at the validity gate. An automatic title check held these SEC exhibit
filings back (`agreements.status` is NULL). Decide for each whether it belongs in a scholarly corpus of public
M&A agreements. No pages are made for a filing until it has a verdict.

## Files
- `in/<uuid>.md`: one filing per file. A header gives the URL, filing date, form type, word count, and any open
  duplicate hint (another agreement the dedupe guard found similar, with its facts and first pages). Then the
  filing text follows. `===== PAGE BREAK =====` marks page breaks.
- Make no network calls and touch no database. Everything you need is in the file.

## The rule
VALID = an executed, arm's-length, definitive agreement to acquire a company or an operating business, with
standard M&A architecture: definitions, purchase or merger mechanics, representations and warranties of both
sides, covenants, conditions to closing, termination, indemnification or no-survival, general provisions.

ERR ON THE SIDE OF INVALID. When in doubt, mark it invalid and say why.

INVALID:
- bare sales of oil, gas or mineral interests, real estate, a property, a plant, a lease portfolio, reserves,
  or a single facility;
- product-rights, drug-program, brand or IP-only sales; licenses;
- minority stakes, PIPEs, securities purchase or subscription agreements for an investment, joint ventures;
- affiliate deals: parent and subsidiary, common control, sponsor-related internal reorganizations, insider or
  related-party deals. Check who controls each side (preamble, recitals, related-party statements, signature
  blocks);
- drafts, forms, unsigned templates, and documents with a "not binding until executed" legend;
- standalone amendments, waivers, joinders, side letters, support or voting agreements, transition services,
  escrow, credit or financing agreements, employment agreements, and plans of reorganization in bankruptcy
  that are not acquisition agreements;
- thin agreements: under about 15,000 words with few reps and no conditions or termination architecture,
  unless it is plainly a complete small-business acquisition agreement with full reps and indemnification;
- shells, reverse mergers into shells, newly formed vehicles, option agreements;
- duplicates of an agreement already in the corpus;
- non-US agreements: UK or Australian style or law (share purchase agreements with warranty schedules, schemes
  of arrangement, scheme implementation deeds), and agreements under civil-law or other non-US law (French,
  Norwegian, Swiss and so on). Use category `non_us`.

VALID even though unusual:
- a full amended and restated acquisition agreement (category `a_and_r`);
- a whole-company acquisition of a development-stage biotech or mining company;
- a de-SPAC business combination agreement with a real operating target;
- an asset purchase agreement that buys an operating business as a going concern (employees, customers,
  contracts, goodwill), not bare assets;
- a stock, equity, unit or membership interest purchase agreement for control (majority or 100%) of an
  operating company;
- a bankruptcy section 363 sale of substantially all of an operating business to an unaffiliated buyer under
  a full asset purchase agreement;
- a Canadian arrangement agreement or a deal with a foreign party, when it has US-style architecture (articles
  of reps, covenants, conditions, termination) and meets the rule. Delaware or New York style agreements with a
  foreign party are fine;
- an agreement whose date is blank or bracketed ("as of [ ], 20[ ]").
  Blank dates never make an agreement invalid.

## Duplicates and versions
- When the header shows a duplicate hint, compare the parties and the agreement date with the other
  agreement. Same parties, same date and same document: invalid, category `duplicate`, and put the other
  agreement's uuid in `duplicate_of`.
- A later amended and restated version of an agreement already in the corpus is valid: put the superseded
  uuid in `supersedes`. The corpus serves the version in force at closing; if the deal did not close, the latest
  version before termination.
- Different deals with template text (serial acquirers, the same law firm) are not duplicates.
- If two filings in this folder are the same document filed by both parties, keep one: mark the other invalid
  with `duplicate_of` set to the one you keep.

## How to read each file
Read the start of the text: cover, table of contents, preamble, recitals, and the purchase or merger section.
Then check the structure: search for ARTICLE headings, REPRESENTATIONS, Closing, Termination, and IN WITNESS
WHEREOF near the end of the main agreement. Read more where the answer is not clear: who controls the parties,
what is bought, and what share of the company. Do not read whole files end to end; some hold over 100,000 words.

## What to write
For each input file, write `out/<uuid>.json`:

    {"verdict": "valid", "confidence": "high", "category": "merger",
     "title": "Agreement and Plan of Merger", "target": "...", "acquirer": "...",
     "agreement_date": "2026-12-01", "duplicate_of": null, "supersedes": null,
     "reason": "the deciding facts you read"}

- `verdict`: `valid` or `invalid`.
- `confidence`: `high`, `medium` or `low`. Only `high` verdicts are applied. A `medium` or `low` verdict waits
  for a second reader, so use it when a second reader should look.
- `category`: for a valid verdict, one of {{VALID}}; for an invalid verdict, one of {{INVALID}}.
- `title`: the exact title on the cover or in the preamble. `target`, `acquirer`: the names as printed, or null
  when the document has none (for example a form).
- `agreement_date`: `YYYY-MM-DD`, or null when the date is blank or missing.
- `duplicate_of`: the uuid this filing duplicates, only with verdict invalid and category `duplicate`.
  Category `duplicate` needs it. It must be a duplicate hint of this filing or another filing of this folder,
  and the copy that stays must be verified, or judged valid at high confidence in this folder.
- `supersedes`: the uuid of the earlier version this filing replaces, only with verdict valid.
- `reason`: one or two sentences with the deciding facts you read.
- Decide each filing by reading, as a lawyer would. Do not write a keyword script that decides verdicts.
- Work one filing at a time and write its file before you start the next.
- Check your work with `python -m etl.agent review validity validate --dir <this folder>`.
"""


class ValidityContract(Contract):
    name = "validity"
    summary = "Is a filing held at the validity gate a usable M&A agreement? Sets agreements.status."
    gate = "validity"
    next_steps = ("pre_processing",)
    has_billed_provider = False

    def __init__(self, fetch: FetchFn | None = None) -> None:
        # Tests pass a fake. The default fetches from sec.gov through pre-processing's helper.
        self.fetch: FetchFn = fetch if fetch is not None else sec_fetch

    def backlog(self, conn: Connection, schema: str) -> list[str]:
        """The same rule as `status`: status NULL, not DMA, not held by pagination, no pages yet."""
        rows = conn.execute(
            text(
                f"""
                SELECT a.agreement_uuid
                FROM {schema}.agreements a
                WHERE a.status IS NULL
                  AND NOT (a.source <=> 'dma')
                  AND NOT (a.paginated <=> 0)
                  AND NOT EXISTS (SELECT 1 FROM {schema}.pages p WHERE p.agreement_uuid = a.agreement_uuid)
                """
            )
        ).fetchall()
        return sorted({str(r[0]).lower() for r in rows})

    def eligible(self, conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        uuids = sorted({u.lower() for u in (agreement_uuids or ())})
        if not uuids:
            return {}
        states = fetch_states(conn, schema, uuids)
        urls = _urls(conn, schema, uuids)
        skipped: dict[str, str] = {}
        for u in uuids:
            state = states[u]
            if (reason := not_in_pipeline_reason(state)) is not None:
                skipped[u] = reason
            elif state.status is not None:
                skipped[u] = f"status is already '{state.status}': past the validity gate"
            elif state.source == "dma":
                skipped[u] = "a DMA agreement: the validity gate never holds it"
            elif state.is_not_paginated:
                skipped[u] = PAGINATION_GATE_REASON
            elif state.page_count > 0:
                skipped[u] = f"already has {state.page_count} pages: past the validity gate"
            elif source_kind(urls.get(u) or "") is None:
                skipped[u] = f"unknown filing extension in the URL {urls.get(u)!r}: pre-processing cannot read it"
        return skipped

    def prepare(
        self, runtime: Runtime, conn: Connection, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        schema = runtime.db.database
        brief = BRIEF.replace("{{VALID}}", ", ".join(f"`{c}`" for c in VALID_CATEGORIES))
        _ = rdir.brief_path.write_text(brief.replace("{{INVALID}}", ", ".join(f"`{c}`" for c in INVALID_CATEGORIES)))
        rows = agreement_rows(conn, schema, agreement_uuids)
        pairs = open_pairs(conn, schema, agreement_uuids)
        others = {p["existing_agreement_uuid"] for p in pairs} | {p["new_agreement_uuid"] for p in pairs}
        other_rows = agreement_rows(conn, schema, sorted(others - set(rows))) if others - set(rows) else {}
        all_rows = {**other_rows, **rows}
        items: dict[str, Any] = {}
        not_fetched: dict[str, str] = {}
        reused = 0
        total = len(agreement_uuids)
        emit(f"PROGRESS review_validity_prepare 0/{total}")
        for index, agreement_uuid in enumerate(agreement_uuids, start=1):
            done = f"stopped after {index - 1} of {total}; no manifest was written. A rerun into this folder resumes."
            input_path = rdir.input_path(agreement_uuid)
            if input_path.is_file() and (item := item_from_input(input_path)) is not None:
                items[agreement_uuid] = item
                reused += 1
                emit(f"PROGRESS review_validity_prepare {index}/{total} reused={reused}")
                continue
            row = rows.get(agreement_uuid)
            if row is None:
                raise ValueError(f"{agreement_uuid}: no agreements row")
            kind = source_kind(str(row["url"]))
            if kind is None:
                raise ValueError(f"{agreement_uuid}: unknown filing extension in {row['url']!r}")
            url, is_html, is_txt = kind
            try:
                content = self.fetch(url)
            except SecContactMissing:
                raise
            except Exception as exc:
                status = http_status(exc)
                if status in GONE_STATUSES:
                    not_fetched[agreement_uuid] = f"HTTP {status} from {url}: the filing is not there"
                    emit(f"PROGRESS review_validity_prepare {index}/{total} not_fetched={len(not_fetched)}")
                    continue
                raise FetchRefused(
                    f"{agreement_uuid}: fetching {url} failed ({type(exc).__name__}: {exc}); {done} "
                    + "If sec.gov refused (403 or 429), wait and run one fetch job at a time; do not retry in a loop."
                ) from exc
            if not content or not content.strip():
                raise FetchRefused(f"{agreement_uuid}: {url} returned an empty document; {done}")
            if (phrase := block_phrase(content)) is not None:
                raise FetchRefused(
                    f"{agreement_uuid}: {url} returned an SEC block page ({phrase!r}); {done} "
                    + "Wait, and run one fetch job at a time."
                )
            pages = filing_text(content, is_html=is_html, is_txt=is_txt)
            words = sum(len(p.split()) for p in pages)
            if words < MIN_WORDS:
                raise FetchRefused(
                    f"{agreement_uuid}: {url} has {words} words after formatting (the floor is {MIN_WORDS}): "
                    + f"a notice or error page, not a filing; {done}"
                )
            my_pairs = [p for p in pairs if agreement_uuid in (p["new_agreement_uuid"], p["existing_agreement_uuid"])]
            lines = [
                f"# {agreement_uuid}",
                "",
                f"URL: {url}",
                f"Filing date: {_text(row.get('filing_date'))}",
                f"Form type: {_text(row.get('form_type'))}; exhibit: {_text(row.get('exhibit_type'))}",
                f"Filer: {_text(row.get('filing_company_name'))}",
                f"WORDS: {words}",
                f"PAGES: {len(pages)}",
            ]
            if row.get("secondary_filing_url"):
                lines.insert(3, f"Secondary URL: {row['secondary_filing_url']}")
            hints: list[dict[str, Any]] = []
            if not my_pairs:
                lines += ["Open duplicate hints: none"]
            else:
                lines += ["", f"## Open duplicate hints: {len(my_pairs)}"]
                for pair in my_pairs:
                    other = (
                        pair["existing_agreement_uuid"]
                        if pair["new_agreement_uuid"] == agreement_uuid
                        else pair["new_agreement_uuid"]
                    )
                    other_row = all_rows.get(other)
                    hints.append({"review_id": int(pair["review_id"]), "other_uuid": other})
                    lines += ["", f"### Hint {int(pair['review_id'])}: possible duplicate of {other}"]
                    lines += pair_lines(pair)
                    other_url = pair["existing_url"] if other == pair["existing_agreement_uuid"] else pair["new_url"]
                    lines += [""] + describe_agreement("Other agreement", other, other_row, pair_url=str(other_url))
                    lines += [""] + excerpt_lines(conn, schema, "Other agreement", other, other_row)
            lines += ["", "## Filing text", ""]
            lines.append(f"\n\n{PAGE_BREAK}\n\n".join(pages))
            _write_whole(input_path, "\n".join(lines) + "\n")
            items[agreement_uuid] = {"url": url, "words": words, "pages": len(pages), "hints": hints}
            emit(f"PROGRESS review_validity_prepare {index}/{total}")
        return {"items": items, "not_fetched": not_fetched, "review_dir": str(rdir.root)}

    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        if not isinstance(output, dict):
            raise problems(["the file must hold one JSON object"])
        output = cast("dict[str, Any]", output)
        errors: list[str] = []
        if extra := sorted(set(output) - OUTPUT_KEYS):
            errors.append(f"unknown keys: {', '.join(map(str, extra))}")
        if missing := sorted(OUTPUT_KEYS - set(output)):
            errors.append(f"missing keys: {', '.join(missing)}")
        if errors:
            raise problems(errors)
        verdict, confidence, category = output["verdict"], output["confidence"], output["category"]
        if verdict not in VERDICTS:
            errors.append(f"verdict must be one of {', '.join(VERDICTS)}")
        if confidence not in CONFIDENCES:
            errors.append(f"confidence must be one of {', '.join(CONFIDENCES)}")
        if category not in CATEGORIES:
            errors.append(f"category must be one of {', '.join(CATEGORIES)}")
        elif verdict == "valid" and category not in VALID_CATEGORIES:
            errors.append(f"category '{category}' is for invalid verdicts; a valid one uses {', '.join(VALID_CATEGORIES)}")
        elif verdict == "invalid" and category not in INVALID_CATEGORIES:
            errors.append(f"category '{category}' is for valid verdicts; an invalid one uses {', '.join(INVALID_CATEGORIES)}")
        title = output["title"]
        if not isinstance(title, str) or not title.strip():
            errors.append("title must be a non-empty string")
        for key in ("target", "acquirer"):
            if output[key] is not None and not isinstance(output[key], str):
                errors.append(f"{key} must be a string or null")
        agreement_date = output["agreement_date"]
        if agreement_date is not None:
            if not isinstance(agreement_date, str) or not DATE_RE.match(agreement_date):
                errors.append("agreement_date must be YYYY-MM-DD or null")
            else:
                try:
                    _ = date.fromisoformat(agreement_date)
                except ValueError:
                    errors.append(f"agreement_date {agreement_date} is not a real date")
        links: dict[str, str | None] = {}
        for key in ("duplicate_of", "supersedes"):
            value = output[key]
            if value is None:
                links[key] = None
            elif not isinstance(value, str) or not UUID_RE.match(value.strip().lower()):
                errors.append(f"{key} must be an agreement uuid or null")
            elif value.strip().lower() == agreement_uuid:
                errors.append(f"{key} names this agreement itself")
            else:
                links[key] = value.strip().lower()
        duplicate_of, supersedes = links.get("duplicate_of"), links.get("supersedes")
        if duplicate_of is not None and (verdict != "invalid" or category != "duplicate"):
            errors.append("duplicate_of needs verdict invalid and category duplicate")
        if category == "duplicate" and output["duplicate_of"] is None:
            errors.append("category duplicate needs duplicate_of: the uuid this filing duplicates")
        if supersedes is not None and verdict != "valid":
            errors.append("supersedes needs verdict valid: only a kept version supersedes another")
        reason = output["reason"]
        if not isinstance(reason, str) or not reason.strip():
            errors.append("reason must be a non-empty string")
        if errors:
            raise problems(errors)
        notes: list[str] = []
        hinted = {h["other_uuid"] for h in manifest["items"][agreement_uuid].get("hints", [])}
        for key, value in (("duplicate_of", duplicate_of), ("supersedes", supersedes)):
            if value is not None and value not in hinted and value not in manifest["items"]:
                notes.append(f"{key} {value} is neither a duplicate hint nor a filing of this folder")
        if confidence != "high":
            notes.append(f"confidence {confidence}: apply skips it until a second reader gives a high verdict")
        judgment = {
            "verdict": verdict,
            "confidence": confidence,
            "category": category,
            "title": str(title).strip(),
            "target": output["target"],
            "acquirer": output["acquirer"],
            "agreement_date": agreement_date,
            "duplicate_of": duplicate_of,
            "supersedes": supersedes,
            "reason": str(reason).strip(),
        }
        return judgment, notes

    def _plan(
        self,
        conn: Connection,
        schema: str,
        agreement_uuid: str,
        judgment: dict[str, Any],
        manifest: dict[str, Any],
        folder: Path | None,
        *,
        lock: bool,
        run_order: Sequence[str] | None = None,
    ) -> tuple[str, str | None]:
        """(the new status, the condition a dry run's outcome depends on); raises `SkipApply` when apply must not write.

        `run_order` is the dry run's uuid list in apply order; None means a full apply of the folder.
        """
        if judgment["confidence"] != "high":
            raise SkipApply(f"needs a second review (confidence {judgment['confidence']})")
        suffix = " FOR UPDATE" if lock else ""
        row = conn.execute(
            text(f"SELECT status FROM {schema}.agreements WHERE agreement_uuid = :uuid{suffix}"),
            {"uuid": agreement_uuid},
        ).mappings().first()
        if row is None:
            raise SkipApply("the agreement no longer exists")
        if row["status"] is not None:
            raise SkipApply(f"status is already '{row['status']}'")
        duplicate_of = judgment["duplicate_of"]
        condition = None
        if duplicate_of is not None:
            condition = self._check_kept_copy(
                conn, schema, agreement_uuid, duplicate_of, manifest, folder, lock=lock, run_order=run_order
            )
        return ("verified" if judgment["verdict"] == "valid" else "invalid"), condition

    def apply_order(self, agreement_uuids: list[str], accepted: dict[str, Any]) -> list[str]:
        """Duplicates last: the copy a duplicate points to must be verified before the duplicate goes invalid."""
        return sorted(agreement_uuids, key=lambda u: (bool(accepted[u].get("duplicate_of")), u))

    def _check_kept_copy(
        self,
        conn: Connection,
        schema: str,
        agreement_uuid: str,
        duplicate_of: str,
        manifest: dict[str, Any],
        folder: Path | None,
        *,
        lock: bool,
        run_order: Sequence[str] | None,
    ) -> str | None:
        """The copy that stays must be a hint or a filing of this folder, and `verified` in the database.

        A judgment in the folder is not enough: the kept copy may never be applied (a partial
        apply, a failed write), and then the deal would have no valid copy. `apply_order`
        takes the duplicates last, so in one run the kept copy is verified first. Only the dry
        run (`lock` false), which writes nothing, accepts a kept copy that is judged valid at
        high confidence in the folder, and only when the run applies it first: it is in
        `run_order` before this filing (None stands for a full apply of the folder). Then it
        returns the condition, for the outcome text. Otherwise it reports the skip the real
        apply would give.
        """
        item = manifest["items"].get(agreement_uuid, {})
        hinted = {str(h["other_uuid"]) for h in item.get("hints", [])}
        in_folder = duplicate_of in manifest["items"]
        if duplicate_of not in hinted and not in_folder:
            raise SkipApply(
                f"duplicate_of {duplicate_of} is neither a duplicate hint of this filing nor a filing of this "
                + "review folder: needs a second review"
            )
        suffix = " FOR UPDATE" if lock else ""
        other = conn.execute(
            text(f"SELECT status FROM {schema}.agreements WHERE agreement_uuid = :uuid{suffix}"),
            {"uuid": duplicate_of},
        ).mappings().first()
        if other is None:
            raise SkipApply(f"the agreement it duplicates, {duplicate_of}, does not exist: needs a second review")
        if other["status"] == "invalid":
            raise SkipApply(f"the agreement it duplicates, {duplicate_of}, is invalid: needs a second review")
        if other["status"] == "verified":
            return None
        applied_first = run_order is None or (
            duplicate_of in run_order
            and agreement_uuid in run_order
            and list(run_order).index(duplicate_of) < list(run_order).index(agreement_uuid)
        )
        if not lock and in_folder and folder is not None and applied_first:
            try:
                judged, _ = self.validate_one(duplicate_of, ReviewDir(folder).read_output(duplicate_of), manifest)
            except (OutputMissing, ValueError, TypeError, KeyError):
                judged = None
            if judged is not None and judged["verdict"] == "valid" and judged["confidence"] == "high":
                # The kept copy's own dry-run check: when this run would skip it, the
                # duplicate is skipped too, as in the real apply.
                try:
                    _ = self._plan(conn, schema, duplicate_of, judged, manifest, folder, lock=False, run_order=run_order)
                except SkipApply as exc:
                    raise SkipApply(
                        f"the agreement it duplicates, {duplicate_of}, is not verified, and this run would skip it "
                        + f"({exc}): apply that filing first, or give it a second review"
                    ) from exc
                return f"only if {duplicate_of} is applied first"
        raise SkipApply(
            f"the agreement it duplicates, {duplicate_of}, is not verified: apply that filing first, "
            + "or give it a second review"
        )

    @staticmethod
    def _owner_lines(agreement_uuid: str, judgment: dict[str, Any]) -> list[str]:
        if judgment["supersedes"] is None:
            return []
        return [f"owner: {judgment['supersedes']} is superseded by {agreement_uuid} (version to serve)"]

    @staticmethod
    def _outcome(judgment: dict[str, Any], status: str, *, dry_run: bool, condition: str | None = None) -> str:
        verb = "would set" if dry_run else "set"
        outcome = f"{verb} status {status} ({judgment['category']})"
        if judgment["duplicate_of"] is not None:
            outcome += f"; duplicate of {judgment['duplicate_of']}"
        if condition is not None:
            outcome += f", {condition}"
        if judgment["supersedes"] is not None:
            outcome += f"; owner: {judgment['supersedes']} is superseded by this agreement"
        return outcome

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        return self._check(runtime, conn, agreement_uuid, judgment, manifest, None)

    def check_in_run(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        run_order: Sequence[str],
    ) -> str:
        """The dry run of `apply`: a kept copy judged in the folder counts only when the run applies it first."""
        return self._check(runtime, conn, agreement_uuid, judgment, manifest, run_order)

    def _check(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        run_order: Sequence[str] | None,
    ) -> str:
        folder = Path(manifest["review_dir"]) if manifest.get("review_dir") else None
        status, condition = self._plan(
            conn, runtime.db.database, agreement_uuid, judgment, manifest, folder, lock=False, run_order=run_order
        )
        return self._outcome(judgment, status, dry_run=True, condition=condition)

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
        folder (cut to 512 characters by `ReviewLog`), so the folder is read and written there.
        """
        schema = runtime.db.database
        folder = Path(log.source_dir)
        status, _ = self._plan(conn, schema, agreement_uuid, judgment, manifest, folder, lock=True)
        log.record(
            agreement_uuid=agreement_uuid,
            target_table="agreements",
            target_key=agreement_uuid,
            action="set_status",
            before={"status": None},
            after={
                "status": status,
                "category": judgment["category"],
                "duplicate_of": judgment["duplicate_of"],
                "supersedes": judgment["supersedes"],
                "reason": judgment["reason"],
            },
        )
        result = conn.execute(
            text(f"UPDATE {schema}.agreements SET status = :status WHERE agreement_uuid = :uuid AND status IS NULL"),
            {"status": status, "uuid": agreement_uuid},
        )
        if result.rowcount != 1:
            raise SkipApply("the status changed during apply")
        _ = record_owner_actions(
            folder, contract=self.name, agreement_uuid=agreement_uuid,
            lines=self._owner_lines(agreement_uuid, judgment), run_tag=log.run_tag,
        )
        return self._outcome(judgment, status, dry_run=False)

def _text(value: Any) -> str:
    return "(not stored)" if value is None or str(value).strip() == "" else str(value)


def _urls(conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> dict[str, str]:
    query = text(f"SELECT agreement_uuid, url FROM {schema}.agreements WHERE agreement_uuid IN :auuids").bindparams(
        bindparam("auuids", expanding=True)
    )
    urls: dict[str, str] = {}
    for chunk in chunked(sorted(agreement_uuids)):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            urls[str(row["agreement_uuid"]).lower()] = str(row["url"] or "")
    return urls


CONTRACT = ValidityContract()

__all__ = [
    "CONTRACT",
    "FetchRefused",
    "ValidityContract",
    "block_phrase",
    "filing_text",
    "http_status",
    "item_from_input",
    "sec_fetch",
    "source_kind",
]
