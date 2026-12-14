"""Review contract `taxonomy`: section taxonomy labels from the section titles.

Stands in for the billed taxonomy step (`taxonomy_asset` in `llm` mode). The
judge sees each section's article title and section title, in document order,
and gives each section zero to four taxonomy codes.

Input   in/<uuid>.md      one line per section: `n | article title | section title`
        TAXONOMY.md       every category with a short code (T001, T002, ...)
Output  out/<uuid>.json   {"1": ["T019"], "2": [], ...}: one key per input line
Apply   sets `sections.section_standard_id_gold_label` where it is empty and
        records the provider in `sections.gold_label_model` (`agent`, or the
        billed model's name). Then run the `taxonomy_gold_backfill` step.
"""
# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, cast

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.review.base import (
    PROVIDER_AGENT,
    Contract,
    Printer,
    ReviewDir,
    ReviewLog,
    SkipApply,
    problems,
    write_json,
)
from etl.agent.runtime import Runtime
from etl.agent.state import chunked, fetch_states, not_in_pipeline_reason, verified_xml_reason
from etl.defs.resources import TaxonomyMode

MAX_CODES_PER_SECTION = 4
TITLE_CHARS = 160
BILLED_SECTIONS_PER_REQUEST = 5
# From this many sections on, a file with no category on any line is refused.
MIN_SECTIONS_FOR_EMPTY_CHECK = 10
AGENT_MODEL_LABEL = "agent"


def _clean_title(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip()).replace("|", "/")[:TITLE_CHARS]


def build_codes(taxonomy_rows: Sequence[dict[str, Any]]) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Short codes for every L2 and L3 node.

    Returns (code -> standard_id, L3 standard_id -> its L2 parent, the lines of TAXONOMY.md).
    """
    codes: dict[str, str] = {}
    parents: dict[str, str] = {}
    lines: list[str] = ["# Taxonomy codes", "", "L2 lines are parents. L3 lines are their children."]
    seen_l2: set[str] = set()
    current_l1: str | None = None
    for row in taxonomy_rows:
        l2_id, l3_id = row.get("l2_standard_id"), row.get("l3_standard_id")
        if l2_id is None:
            continue
        if row["l1_label"] != current_l1:
            current_l1 = str(row["l1_label"])
            lines += ["", f"## {current_l1}"]
        if l2_id not in seen_l2:
            seen_l2.add(str(l2_id))
            code = f"T{len(codes) + 1:03d}"
            codes[code] = str(l2_id)
            lines.append(f"- {code} (L2) {row['l2_label']}")
        if l3_id is not None:
            code = f"T{len(codes) + 1:03d}"
            codes[code] = str(l3_id)
            parents[str(l3_id)] = str(l2_id)
            lines.append(f"  - {code} (L3) {row['l2_label']} > {row['l3_label']}")
    return codes, parents, lines


BRIEF = """# Brief: label M&A agreement sections with taxonomy categories (titles only)

You stand in for the pipeline's section taxonomy step. You are an expert M&A lawyer who
categorizes agreement sections from their headings.

## Files
- `TAXONOMY.md`: every category with a short code (T001...). L2 lines are parents; L3 lines are their children.
- `in/<uuid>.md`: one agreement per file. Each line is `n | article title | section title`, in document
  order. The lines above and below a section are its neighbors.

## What to write
For each agreement, write `out/<uuid>.json`: one JSON object whose keys are the line numbers n as strings
and whose values are arrays of codes, for example `{"1": ["T019"], "2": [], "3": ["T045", "T051"]}`.
- Every n in the input file must appear exactly once. Use `[]` when no category applies or you are not confident.
- Use only codes from `TAXONOMY.md`. Assign the lowest level that applies: an L3 code when one fits, else its
  L2 parent. Never return a parent together with its child. Never use more than 4 codes.
- Decide each section by judgment as a lawyer would. Do not write a keyword-matching script to assign labels.
  A script may only help you write or check the JSON file.
- Work one agreement at a time and write its file before you start the next.
- Check your work with `python -m etl.agent review taxonomy validate --dir <this folder>`.

## Rules (the pipeline's own)
{{RULES}}
"""

RULES = """- Be judicious: do not treat categories too broadly, and do not construe them too narrowly.
- If none apply or you are not confident, return an empty list for that section.

For every section:
1. Combine the title signals. The section title is the primary evidence. The article title is strong context
   (Conditions, Covenants, Termination, Indemnification, Representations). Neighboring titles are weak tie-breakers.
2. Pick the single best category for the dominant subject of the titles.
3. Add up to 3 more categories only when the titles clearly name distinct further topics, for example a compound
   title such as "Fees and Expenses; Brokers" or "No-Shop; Fiduciary Out". You do not have the full text, so be
   conservative.
4. Drop any category that the title language does not directly support.

Evidence standards:
- Do not pick a narrow or jurisdiction-specific category from generic words alone ("foreign", "governmental",
  "regulatory", "applicable law", "authority", "court", "agency", "filing", "approval").
- Assign a narrow subcategory only when the titles hold a named statute or regime (HSR, DGCL, Exchange Act,
  ERISA, CFIUS), a named authority (SEC, DOJ, FTC, European Commission, CMA), a named document type (Proxy
  Statement, Schedule 14A, Form S-4), or an unmistakable term of art (go-shop, reverse termination fee, RWI,
  paying agent, appraisal rights).
- Use the article title to choose between two homes: under "Conditions" prefer condition leaves; under
  "Covenants" prefer covenant leaves; under "Representations and Warranties" prefer rep leaves even when the
  section title is short; under "Indemnification" prefer indemnity leaves; under "Termination" prefer
  termination leaves; under "Dispute Resolution" or "Enforcement" prefer forum, law, jury trial, specific
  performance and damages waiver leaves.
- Do not tag disclosure schedules or letters unless a title names "Disclosure Schedules", "Disclosure Letter"
  or "Interpretation".
- When a specific leaf clearly matches through a named statute, authority, document or term of art, include it
  and do not replace it with a broader bucket.
- Do not use access or inspection categories for titles about preparing disclosure documents (proxy,
  prospectus, S-4, 14A) or regulatory filings. Keep access for diligence headings (books and records,
  premises, personnel, information access)."""


def _eligible_section_counts(conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, int]:
    """Agreements whose latest verified XML has sections without a gold label, with the count."""
    from etl.defs.h_taxonomy_asset import _llm_title_eligibility_clause, _prediction_clause_for_mode

    scope = "" if agreement_uuids is None else "AND s.agreement_uuid IN :auuids"
    query = text(
        f"""
        SELECT s.agreement_uuid, COUNT(*) AS n
        FROM {schema}.sections s
        JOIN {schema}.xml x
          ON x.agreement_uuid = s.agreement_uuid
         AND x.version = s.xml_version
        WHERE x.latest = 1
          AND x.status = 'verified'
          AND {_prediction_clause_for_mode(TaxonomyMode.LLM)}
          AND {_llm_title_eligibility_clause()}
          {scope}
        GROUP BY s.agreement_uuid
        """
    )
    if agreement_uuids is None:
        rows = conn.execute(query).mappings().fetchall()
        return {str(r["agreement_uuid"]).lower(): int(r["n"]) for r in rows}
    query = query.bindparams(bindparam("auuids", expanding=True))
    counts: dict[str, int] = {}
    for chunk in chunked(sorted(set(agreement_uuids))):
        for r in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            counts[str(r["agreement_uuid"]).lower()] = int(r["n"])
    return counts


class TaxonomyContract(Contract):
    name = "taxonomy"
    summary = "Section taxonomy labels from article and section titles."
    gate = None
    next_steps = ("taxonomy_gold_backfill",)
    has_billed_provider = True

    def backlog(self, conn: Connection, schema: str) -> list[str]:
        return sorted(_eligible_section_counts(conn, schema, None))

    def eligible(self, conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        uuids = sorted(set(agreement_uuids or ()))
        counts = _eligible_section_counts(conn, schema, uuids)
        rest = [u for u in uuids if u not in counts]
        states = fetch_states(conn, schema, rest) if rest else {}
        skipped: dict[str, str] = {}
        for u in rest:
            state = states[u]
            if (reason := not_in_pipeline_reason(state)) is not None:
                skipped[u] = reason
            elif state.latest_xml_status != "verified":
                skipped[u] = verified_xml_reason(state)
            elif state.latest_section_count == 0:
                skipped[u] = "latest verified XML has no sections: run the sections step first"
            else:
                skipped[u] = "every section with usable titles already has a gold taxonomy label"
        return skipped

    def prepare(
        self, runtime: Runtime, conn: Connection, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        from etl.defs.h_taxonomy_asset import _fetch_prediction_rows, _fetch_taxonomy_json

        schema = runtime.db.database
        taxonomy_rows = _fetch_taxonomy_json(conn, schema)
        codes, parents, taxonomy_lines = build_codes(taxonomy_rows)
        _ = (rdir.root / "TAXONOMY.md").write_text("\n".join(taxonomy_lines) + "\n")
        _ = rdir.brief_path.write_text(BRIEF.replace("{{RULES}}", RULES))
        items: dict[str, Any] = {}
        total = len(agreement_uuids)
        emit(f"PROGRESS review_taxonomy_prepare 0/{total}")
        done = 0
        for chunk in chunked(agreement_uuids, 50):
            rows = _fetch_prediction_rows(
                conn,
                sections_table=f"{schema}.sections",
                xml_table=f"{schema}.xml",
                agreement_uuids=chunk,
                mode=TaxonomyMode.LLM,
                section_title_regex=None,
            )
            by_agreement: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                by_agreement.setdefault(str(row["agreement_uuid"]).lower(), []).append(row)
            for agreement_uuid, section_rows in by_agreement.items():
                sections = [
                    {
                        "section_uuid": str(r["section_uuid"]),
                        "article_title": _clean_title(cast("str | None", r.get("article_title"))),
                        "section_title": _clean_title(cast("str | None", r.get("section_title"))),
                    }
                    for r in section_rows
                ]
                lines = [f"# {agreement_uuid}", "n | article title | section title"]
                lines += [f"{n} | {s['article_title']} | {s['section_title']}" for n, s in enumerate(sections, 1)]
                _ = rdir.input_path(agreement_uuid).write_text("\n".join(lines) + "\n")
                items[agreement_uuid] = {"sections": sections}
            done += len(chunk)
            emit(f"PROGRESS review_taxonomy_prepare {done}/{total} sections={sum(len(i['sections']) for i in items.values())}")
        return {"items": items, "codes": codes, "parents": parents, "taxonomy_file": "TAXONOMY.md"}

    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        sections = manifest["items"][agreement_uuid]["sections"]
        codes: dict[str, str] = manifest["codes"]
        parents: dict[str, str] = manifest["parents"]
        if not isinstance(output, dict):
            raise problems(["the file must hold one JSON object: line number -> list of codes"])
        expected = {str(n) for n in range(1, len(sections) + 1)}
        found = {str(k) for k in output}
        errors: list[str] = []
        if missing := sorted(expected - found, key=int):
            errors.append(f"{len(missing)} line numbers have no entry (first: {', '.join(missing[:5])})")
        if extra := sorted(found - expected):
            errors.append(f"{len(extra)} keys are not line numbers of the input file (first: {', '.join(extra[:5])})")
        notes: list[str] = []
        judgment: dict[str, list[str]] = {}
        dropped_parents = 0
        for n in sorted(expected & found, key=int):
            value = output[n]
            if not isinstance(value, list) or not all(isinstance(c, str) for c in value):
                errors.append(f"line {n}: the value must be a list of code strings")
                continue
            unknown = [c for c in value if c.strip() not in codes]
            if unknown:
                errors.append(f"line {n}: unknown code {', '.join(unknown[:3])}")
                continue
            ids: list[str] = []
            for c in value:
                if (standard_id := codes[c.strip()]) not in ids:
                    ids.append(standard_id)
            with_child = {parents[i] for i in ids if i in parents}
            kept = [i for i in ids if i not in with_child]
            dropped_parents += len(ids) - len(kept)
            if len(kept) > MAX_CODES_PER_SECTION:
                errors.append(f"line {n}: {len(kept)} codes, the limit is {MAX_CODES_PER_SECTION}")
                continue
            judgment[sections[int(n) - 1]["section_uuid"]] = kept
        if errors:
            raise problems(errors)
        if dropped_parents:
            notes.append(f"dropped {dropped_parents} parent codes that came with their child")
        empty = sum(1 for codes in judgment.values() if not codes)
        if len(judgment) >= MIN_SECTIONS_FOR_EMPTY_CHECK and empty == len(judgment):
            raise problems(
                [f"every one of the {empty} lines is []: an agreement has sections that fit the taxonomy; judge it again"]
            )
        if judgment and empty * 2 > len(judgment):
            notes.append(f"{empty} of {len(judgment)} sections have no category: check that the file is complete")
        return judgment, notes

    def _current_labels(self, conn: Connection, schema: str, section_uuids: Sequence[str]) -> dict[str, dict[str, Any]]:
        query = text(
            f"""
            SELECT section_uuid, agreement_uuid, section_standard_id_gold_label, gold_label_model
            FROM {schema}.sections
            WHERE section_uuid IN :suuids
            """
        ).bindparams(bindparam("suuids", expanding=True))
        current: dict[str, dict[str, Any]] = {}
        for chunk in chunked(sorted(section_uuids)):
            for row in conn.execute(query, {"suuids": tuple(chunk)}).mappings().fetchall():
                current[str(row["section_uuid"])] = dict(row)
        return current

    def _plan(
        self, conn: Connection, schema: str, agreement_uuid: str, judgment: dict[str, list[str]]
    ) -> tuple[list[tuple[str, dict[str, Any]]], int]:
        """The sections to write (with their current row) and the count that already have a label."""
        current = self._current_labels(conn, schema, list(judgment))
        gone = [s for s in judgment if s not in current or str(current[s]["agreement_uuid"]).lower() != agreement_uuid]
        if gone:
            raise SkipApply(
                f"{len(gone)} of {len(judgment)} reviewed sections no longer exist: "
                + "the XML was rebuilt after prepare. Prepare this agreement again."
            )
        todo: list[tuple[str, dict[str, Any]]] = []
        already = 0
        for section_uuid in judgment:
            existing = current[section_uuid]["section_standard_id_gold_label"]
            if existing is not None and str(existing).strip() != "":
                already += 1
            else:
                todo.append((section_uuid, current[section_uuid]))
        return todo, already

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        todo, already = self._plan(conn, runtime.db.database, agreement_uuid, judgment)
        return f"would label {len(todo)} sections; {already} already have a gold label"

    def apply_one(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        log: ReviewLog,
    ) -> str:
        from etl.domain.h_taxonomy import serialize_taxonomy_labels

        schema = runtime.db.database
        todo, already = self._plan(conn, schema, agreement_uuid, judgment)
        model_label = gold_label_model_for(log.provider)
        update = text(
            f"""
            UPDATE {schema}.sections
            SET section_standard_id_gold_label = :payload, gold_label_model = :model
            WHERE section_uuid = :section_uuid
              AND (section_standard_id_gold_label IS NULL OR TRIM(section_standard_id_gold_label) = '')
            """
        )
        for section_uuid, before in todo:
            payload = serialize_taxonomy_labels(judgment[section_uuid])
            log.record(
                agreement_uuid=agreement_uuid,
                target_table="sections",
                target_key=section_uuid,
                action="gold_label",
                before={
                    "section_standard_id_gold_label": before["section_standard_id_gold_label"],
                    "gold_label_model": before["gold_label_model"],
                },
                after={"section_standard_id_gold_label": payload, "gold_label_model": model_label},
            )
            done = conn.execute(update, {"payload": payload, "model": model_label, "section_uuid": section_uuid})
            if done.rowcount != 1:
                # Raised inside the transaction: the agreement rolls back with its log rows.
                raise RuntimeError(f"section {section_uuid} got a gold label from another writer during apply")
        return f"labeled {len(todo)} sections; {already} already had a gold label"

    def billed_label(self, runtime: Runtime) -> str:
        return f"billed:{runtime.pipeline_config.taxonomy_llm_model}"

    def judge_billed(self, runtime: Runtime, rdir: ReviewDir, manifest: dict[str, Any], emit: Printer) -> str:
        """The pipeline's own titles-only prompt, one request per few sections, same output files.

        A file is written only when the model answered every section. A section the
        model left out is not the same as "no category": the pipeline leaves it
        unlabeled, so it is asked again, and so does this provider.
        """
        from etl.defs.h_taxonomy_asset import _fetch_taxonomy_json, _oai_client
        from etl.domain.h_taxonomy import (
            TaxonomyLLMRow,
            build_taxonomy_llm_request_body,
            build_taxonomy_prompt_payload,
            parse_taxonomy_llm_response_text,
        )

        model = runtime.pipeline_config.taxonomy_llm_model
        client = _oai_client()
        with runtime.db.get_engine().connect() as conn:
            taxonomy_json = _fetch_taxonomy_json(conn, runtime.db.database)
        code_of = {standard_id: code for code, standard_id in manifest["codes"].items()}
        pending = [u for u in sorted(manifest["items"]) if not rdir.output_path(u).exists()]
        emit(f"PROGRESS review_taxonomy_judge 0/{len(pending)}")
        incomplete: list[str] = []
        for index, agreement_uuid in enumerate(pending, start=1):
            sections = manifest["items"][agreement_uuid]["sections"]
            rows: list[TaxonomyLLMRow] = []
            for i, section in enumerate(sections):
                prev_s = sections[i - 1] if i > 0 else None
                next_s = sections[i + 1] if i + 1 < len(sections) else None
                rows.append(
                    {
                        "section_uuid": section["section_uuid"],
                        "agreement_uuid": agreement_uuid,
                        "article_title": section["article_title"],
                        "section_title": section["section_title"],
                        "prev_article_title": None if prev_s is None else prev_s["article_title"],
                        "prev_section_title": None if prev_s is None else prev_s["section_title"],
                        "next_article_title": None if next_s is None else next_s["article_title"],
                        "next_section_title": None if next_s is None else next_s["section_title"],
                    }
                )
            number_of = {s["section_uuid"]: str(n) for n, s in enumerate(sections, 1)}
            output: dict[str, list[str]] = {}
            for start in range(0, len(rows), BILLED_SECTIONS_PER_REQUEST):
                group = rows[start : start + BILLED_SECTIONS_PER_REQUEST]
                body = build_taxonomy_llm_request_body(
                    custom_id=f"{agreement_uuid}:{start}",
                    section_payloads=[build_taxonomy_prompt_payload(r) for r in group],
                    taxonomy_json=taxonomy_json,
                    model=model,
                )["body"]
                response = client.responses.create(**body)
                for section_uuid, standard_ids in parse_taxonomy_llm_response_text(response.output_text).items():
                    if section_uuid in number_of:
                        output[number_of[section_uuid]] = [code_of[i] for i in standard_ids if i in code_of]
            unanswered = len(number_of) - len(output)
            if unanswered:
                incomplete.append(agreement_uuid)
                runtime.context.log.warning(
                    "review taxonomy judge: %s: the model left %s of %s sections unanswered; no file written",
                    agreement_uuid, unanswered, len(number_of),
                )
            else:
                write_json(rdir.output_path(agreement_uuid), dict(sorted(output.items(), key=lambda kv: int(kv[0]))))
            emit(f"PROGRESS review_taxonomy_judge {index}/{len(pending)} incomplete={len(incomplete)}")
        return self.billed_label(runtime)


def gold_label_model_for(provider: str) -> str:
    """The `sections.gold_label_model` value for a provider label."""
    if provider == PROVIDER_AGENT:
        return AGENT_MODEL_LABEL
    return provider.split(":", 1)[1] if provider.startswith("billed:") else provider


CONTRACT = TaxonomyContract()

__all__ = ["CONTRACT", "TaxonomyContract", "build_codes", "gold_label_model_for"]
