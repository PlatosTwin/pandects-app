"""Taxonomy label files (`pandects.taxonomy_labels/1`): parse, check and turn into rows.

The corpus labeling run writes one file per agreement (its OUTPUT_SCHEMA.md in
ma_validation_review/taxonomy_corpus_run). `python -m etl.agent taxonomy load`
reads them; this module holds the checks that need no database and the rows
it writes. No Dagster, no database.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from etl.domain import taxonomy_pack

LABEL_FILE_SCHEMA = "pandects.taxonomy_labels/1"
# The six party values of the maintainer's ruling (R11, 2026-11-25).
PARTIES = frozenset({"target", "buyer", "merger_sub", "seller", "sponsor", "mutual"})
CONFIDENCES = frozenset({"high", "medium", "low"})
MAX_QUOTE_CHARS = 4000
# Column widths in etl/sql/migrations/20261216_taxonomy_labels.sql. A value that does
# not fit rejects the file in validation, before any write.
MAX_SOURCE_CHARS = 32  # section_taxonomy_labels.source
MAX_SUPERSEDED_CHARS = 32  # section_taxonomy_labels.superseded_by
MAX_MODEL_CHARS = 64  # section_taxonomy_labels.model and .fixed_by (20261229_taxonomy_label_model.sql)
MAX_RUN_SET_CHARS = 32  # taxonomy_labeled_agreements.run_set
MAX_CONCEPT_ID_CHARS = 128  # section_taxonomy_labels.concept_id


def sections_sha256(section_uuids: Iterable[str]) -> str:
    """Hash of a section set: sorted lowercase uuids joined by commas."""
    joined = ",".join(sorted({u.strip().lower() for u in section_uuids}))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LabelRow:
    section_uuid: str
    label_seq: int
    concept_id: str
    party: str | None
    quote: str | None
    quote_ok: bool | None
    confidence: str | None
    source: str
    superseded_by: str | None
    # The exact ID of the model that made the label, or `script`. None: the run did not record it.
    model: str | None
    # The model whose review changed or added the label; `model` still names the first reader.
    fixed_by: str | None


@dataclass(frozen=True)
class LabelFile:
    path: Path
    agreement_uuid: str
    release: str
    sha: str
    run_set: str
    built_at: str | None
    section_uuids: tuple[str, ...]
    labels: tuple[LabelRow, ...]
    file_sha256: str


@functools.cache
def pack_release(root: Path = taxonomy_pack.DEFAULT_ROOT) -> str:
    """The one release that every pack file states."""
    releases: set[str] = set()
    for pack in taxonomy_pack.PACKS:
        for path in sorted((root / pack).glob("*.yaml")):
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            releases.add(str(doc.get("release")))
    if len(releases) != 1:
        raise ValueError(f"the taxonomy packs state more than one release: {sorted(releases)}")
    return releases.pop()


def node_rows(taxonomy: taxonomy_pack.Taxonomy, release: str) -> list[dict[str, Any]]:
    """One `taxonomy_nodes` row per pack node.

    `sort_order` is the branch's `order` for a branch, else the node's position
    among the nodes with the same navigation parent, in file order.
    """
    rows: list[dict[str, Any]] = []
    position: dict[str | None, int] = {}
    for node in taxonomy.nodes.values():
        data = node.data
        if node.kind == "branch":
            sort_order = int(data.get("order") or 0)
        else:
            sort_order = position.get(node.nav_parent, 0)
            position[node.nav_parent] = sort_order + 1
        attributes = _as_dict(data.get("attributes"))
        also = data.get("also_listed_under")
        replaced = data.get("replaced_by")
        rows.append(
            {
                "node_id": node.id,
                "pack": node.pack,
                "label": node.label,
                "kind": node.kind,
                "description": data.get("description"),
                "nav_parent": node.nav_parent,
                "concept_parent": data.get("parent") if isinstance(data.get("parent"), str) else None,
                "wave": data.get("wave") if isinstance(data.get("wave"), int) else None,
                "assignable": int(node.is_concept or bool(data.get("assignable"))),
                "party_role": attributes.get("party"),
                "tier": data.get("tier"),
                "derived": int(bool(data.get("derived"))),
                "sort_order": sort_order,
                "also_listed_under": json.dumps(also) if also else None,
                "introduced_in": _opt_str(data.get("introduced_in")),
                "deprecated_in": _opt_str(data.get("deprecated_in")),
                "replaced_by": json.dumps(replaced) if replaced else None,
                "release": release,
            }
        )
    return rows


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _opt_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def parse_label_file(
    path: Path, taxonomy: taxonomy_pack.Taxonomy, release: str
) -> tuple[LabelFile | None, list[str]]:
    """Read and check one file. Returns (file, []) or (None, the problems)."""
    raw = path.read_bytes()
    try:
        doc = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"not JSON: {exc}"]
    if not isinstance(doc, dict):
        return None, ["the file is not a JSON object"]
    errors: list[str] = []
    if doc.get("schema") != LABEL_FILE_SCHEMA:
        errors.append(f"schema is {doc.get('schema')!r}, expected {LABEL_FILE_SCHEMA!r}")
    agreement_uuid = str(doc.get("agreement_uuid") or "").strip().lower()
    if not agreement_uuid:
        errors.append("agreement_uuid is missing")
    elif agreement_uuid != path.stem.lower():
        errors.append(f"agreement_uuid {agreement_uuid} does not match the file name")
    tax = _as_dict(doc.get("taxonomy"))
    if tax.get("release") != release:
        errors.append(f"taxonomy.release is {tax.get('release')!r}, the packs are {release!r}")
    sha = str(tax.get("sha") or "")
    if len(sha) != 40:
        errors.append("taxonomy.sha is not a 40-character commit sha")
    run = _as_dict(doc.get("run"))
    run_set = str(run.get("set") or "")
    if not run_set:
        errors.append("run.set is missing")
    elif len(run_set) > MAX_RUN_SET_CHARS:
        errors.append(f"run.set is longer than {MAX_RUN_SET_CHARS} characters")
    built_at = _str_or_none(run.get("built_at"))
    if built_at is not None:
        try:
            # Stored as a DATETIME column: plain "YYYY-MM-DD HH:MM:SS", any offset dropped.
            built_at = datetime.fromisoformat(built_at).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            errors.append(f"run.built_at {built_at!r} is not an ISO date and time")

    sections = doc.get("sections")
    section_uuids: list[str] = []
    if not isinstance(sections, list) or not sections:
        errors.append("sections is missing or empty")
    else:
        for entry in sections:
            su = str((entry or {}).get("section_uuid") or "").strip().lower() if isinstance(entry, dict) else ""
            if not su:
                errors.append("a section entry has no section_uuid")
            elif su in section_uuids:
                errors.append(f"section {su} is listed twice")
            else:
                section_uuids.append(su)
    known_sections = set(section_uuids)

    labels = doc.get("labels")
    rows: list[LabelRow] = []
    if not isinstance(labels, list):
        errors.append("labels is not a list")
        labels = []
    for seq, label in enumerate(labels):
        where = f"labels[{seq}]"
        if not isinstance(label, dict):
            errors.append(f"{where}: not an object")
            continue
        su = str(label.get("section_uuid") or "").strip().lower()
        if su not in known_sections:
            errors.append(f"{where}: section_uuid {su or '(none)'} is not in sections")
        concept_id = label.get("concept_id")
        if not isinstance(concept_id, str) or concept_id not in taxonomy.nodes:
            errors.append(f"{where}: concept_id {concept_id!r} is not in the taxonomy packs")
        elif len(concept_id) > MAX_CONCEPT_ID_CHARS:
            errors.append(f"{where}: concept_id is longer than {MAX_CONCEPT_ID_CHARS} characters")
        elif taxonomy.nodes[concept_id].is_nav and not taxonomy.nodes[concept_id].data.get("assignable"):
            errors.append(f"{where}: concept_id {concept_id} is a navigation node that is not assignable")
        party = label.get("party")
        if party is not None and party not in PARTIES:
            errors.append(f"{where}: party {party!r} is not one of {sorted(PARTIES)} or null")
        confidence = label.get("confidence")
        if confidence is not None and confidence not in CONFIDENCES:
            errors.append(f"{where}: confidence {confidence!r} is not high, medium, low or null")
        source = label.get("source")
        if not isinstance(source, str) or not source:
            errors.append(f"{where}: source is missing")
        elif len(source) > MAX_SOURCE_CHARS:
            errors.append(f"{where}: source is longer than {MAX_SOURCE_CHARS} characters")
        quote = _str_or_none(label.get("quote"))
        if quote is not None and len(quote) > MAX_QUOTE_CHARS:
            errors.append(f"{where}: quote is longer than {MAX_QUOTE_CHARS} characters")
        superseded = label.get("superseded")
        if superseded is not None and not isinstance(superseded, str):
            errors.append(f"{where}: superseded is not a string")
        elif superseded is not None and len(superseded) > MAX_SUPERSEDED_CHARS:
            errors.append(f"{where}: superseded is longer than {MAX_SUPERSEDED_CHARS} characters")
        # Every label states its model, so a harness cannot drop it unnoticed. Null is allowed.
        if "model" not in label:
            errors.append(f"{where}: model is missing (write null when it was not recorded)")
        for name in ("model", "fixed_by"):
            value = label.get(name)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{where}: {name} is not a model id or null")
            elif len(value) > MAX_MODEL_CHARS:
                errors.append(f"{where}: {name} is longer than {MAX_MODEL_CHARS} characters")
        quote_ok = label.get("quote_ok")
        rows.append(
            LabelRow(
                section_uuid=su,
                label_seq=seq,
                concept_id=str(concept_id),
                party=_str_or_none(party),
                quote=quote,
                quote_ok=quote_ok if isinstance(quote_ok, bool) else None,
                confidence=_str_or_none(confidence),
                source=str(source),
                superseded_by=_str_or_none(superseded),
                model=_str_or_none(label.get("model")),
                fixed_by=_str_or_none(label.get("fixed_by")),
            )
        )
    if errors:
        return None, errors
    return (
        LabelFile(
            path=path,
            agreement_uuid=agreement_uuid,
            release=release,
            sha=sha,
            run_set=run_set,
            built_at=built_at,
            section_uuids=tuple(section_uuids),
            labels=tuple(rows),
            file_sha256=hashlib.sha256(raw).hexdigest(),
        ),
        [],
    )
