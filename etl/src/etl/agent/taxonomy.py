"""`python -m etl.agent taxonomy load`: load taxonomy label files into the database.

The taxonomy is the packs in etl/taxonomy/ma and etl/taxonomy/tax. Claude
agents label sections with the harness in
ma_validation_review/taxonomy_corpus_run, which writes one file per agreement
(`pandects.taxonomy_labels/1`). This command:

1. syncs `taxonomy_nodes` from the packs (insert or update; it never deletes a
   node, because released ids never change);
2. checks each file: the schema string, every concept id in the packs, the
   party values, the agreement in the database, and the file's sections equal
   to the agreement's served sections (latest verified XML);
3. replaces the agreement's rows in `section_taxonomy_labels` and its row in
   `taxonomy_labeled_agreements`, in one transaction per agreement.

An agreement whose served sections differ from the file is skipped with the
reason; it is never half loaded. A file that loaded before and has not changed
is `unchanged`, so a rerun writes nothing, with one exception: labels loaded
before the columns `model` and `fixed_by` existed get those two values from the
same file, and nothing else about them changes. Superseded labels are kept, with
`superseded_by` set. The `fixes.removed` list of a file is ignored.

The command is a dry run without `--apply`. The tables come from
etl/sql/migrations/20261216_taxonomy_labels.sql, and the model columns from
etl/sql/migrations/20261229_taxonomy_label_model.sql; the command never creates
them.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import functools
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.runtime import Runtime, WriterLockLost, writer_lock
from etl.agent.state import chunked
from etl.domain import taxonomy_pack
from etl.domain.taxonomy_labels import LabelFile, node_rows, pack_release, parse_label_file, sections_sha256

MIGRATION = "etl/sql/migrations/20261216_taxonomy_labels.sql"
MODEL_MIGRATION = "etl/sql/migrations/20261229_taxonomy_label_model.sql"
MODEL_COLUMNS = ("model", "fixed_by")
TABLES = ("taxonomy_nodes", "section_taxonomy_labels", "taxonomy_labeled_agreements")
NODE_COLUMNS = (
    "node_id",
    "pack",
    "label",
    "kind",
    "description",
    "nav_parent",
    "concept_parent",
    "wave",
    "assignable",
    "party_role",
    "tier",
    "derived",
    "sort_order",
    "also_listed_under",
    "introduced_in",
    "deprecated_in",
    "replaced_by",
    "release",
)

Printer = Callable[[str], None]


def missing_tables(conn: Connection, schema: str) -> list[str]:
    found = set(
        conn.execute(
            text(
                """
                SELECT TABLE_NAME
                FROM information_schema.TABLES
                WHERE TABLE_SCHEMA = :schema AND TABLE_NAME IN :names
                """
            ).bindparams(bindparam("names", expanding=True)),
            {"schema": schema, "names": TABLES},
        ).scalars().all()
    )
    return [t for t in TABLES if t not in found]


def missing_tables_message(missing: Sequence[str]) -> str:
    return f"table(s) {', '.join(missing)} do not exist: the maintainer applies {MIGRATION} first"


def missing_model_columns(conn: Connection, schema: str) -> list[str]:
    found = set(
        conn.execute(
            text(
                """
                SELECT COLUMN_NAME
                FROM information_schema.COLUMNS
                WHERE TABLE_SCHEMA = :schema
                  AND TABLE_NAME = 'section_taxonomy_labels'
                  AND COLUMN_NAME IN :names
                """
            ).bindparams(bindparam("names", expanding=True)),
            {"schema": schema, "names": MODEL_COLUMNS},
        ).scalars().all()
    )
    return [c for c in MODEL_COLUMNS if c not in found]


def missing_columns_message(missing: Sequence[str]) -> str:
    return (
        f"section_taxonomy_labels has no column {', '.join(missing)}: "
        + f"the maintainer applies {MODEL_MIGRATION} first"
    )


@dataclass(frozen=True)
class Served:
    xml_version: int
    section_uuids: frozenset[str]


def served_sections(conn: Connection, schema: str, uuids: Sequence[str]) -> dict[str, Served]:
    """The sections of each agreement's latest verified XML."""
    found: dict[str, tuple[int, set[str]]] = {}
    query = text(
        f"""
        SELECT s.agreement_uuid, s.section_uuid, x.version
        FROM {schema}.sections s
        JOIN {schema}.xml x
          ON x.agreement_uuid = s.agreement_uuid
         AND x.version = s.xml_version
         AND x.latest = 1
         AND x.status = 'verified'
        WHERE s.agreement_uuid IN :auuids
        """
    ).bindparams(bindparam("auuids", expanding=True))
    for chunk in chunked(sorted(set(uuids))):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            entry = found.setdefault(str(row["agreement_uuid"]).lower(), (int(row["version"]), set()))
            entry[1].add(str(row["section_uuid"]).lower())
    return {u: Served(xml_version=v, section_uuids=frozenset(s)) for u, (v, s) in found.items()}


def _existing_agreements(conn: Connection, schema: str, uuids: Sequence[str]) -> set[str]:
    query = text(f"SELECT agreement_uuid FROM {schema}.agreements WHERE agreement_uuid IN :auuids").bindparams(
        bindparam("auuids", expanding=True)
    )
    found: set[str] = set()
    for chunk in chunked(sorted(set(uuids))):
        found.update(str(u).lower() for u in conn.execute(query, {"auuids": tuple(chunk)}).scalars().all())
    return found


def _loaded_state(conn: Connection, schema: str, uuids: Sequence[str]) -> dict[str, tuple[str, str]]:
    query = text(
        f"""
        SELECT agreement_uuid, file_sha256, sections_sha256
        FROM {schema}.taxonomy_labeled_agreements
        WHERE agreement_uuid IN :auuids
        """
    ).bindparams(bindparam("auuids", expanding=True))
    found: dict[str, tuple[str, str]] = {}
    for chunk in chunked(sorted(set(uuids))):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            found[str(row["agreement_uuid"]).lower()] = (str(row["file_sha256"]), str(row["sections_sha256"]))
    return found


# (model, fixed_by) -> the label_seq of each row that takes them
ModelGaps = dict[tuple[str | None, str | None], list[int]]


def _model_gaps(conn: Connection, schema: str, files: dict[str, LabelFile]) -> dict[str, ModelGaps]:
    """uuid -> the loaded rows with no model whose file states one.

    `files` holds only files whose hash is the loaded one, so `label_seq` names the same
    label in both. A rebuild can move a row to another section, but it keeps its `label_seq`.
    """
    query = text(
        f"""
        SELECT agreement_uuid, label_seq, fixed_by
        FROM {schema}.section_taxonomy_labels
        WHERE agreement_uuid IN :auuids
          AND model IS NULL
        """
    ).bindparams(bindparam("auuids", expanding=True))
    gaps: dict[str, ModelGaps] = {}
    for chunk in chunked(sorted(files)):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            uuid, seq = str(row["agreement_uuid"]).lower(), int(row["label_seq"])
            label = files[uuid].labels[seq]
            if (label.model, label.fixed_by) != (None, row["fixed_by"]):
                gaps.setdefault(uuid, {}).setdefault((label.model, label.fixed_by), []).append(seq)
    return gaps


def _fill_models(conn: Connection, schema: str, file: LabelFile, gaps: ModelGaps) -> int:
    """Write the two model columns of already loaded rows; every other column stays."""
    query = text(
        f"""
        UPDATE {schema}.section_taxonomy_labels
        SET model = :model, fixed_by = :fixed_by
        WHERE agreement_uuid = :agreement_uuid
          AND label_seq IN :seqs
          AND model IS NULL
          AND EXISTS (
              SELECT 1 FROM {schema}.taxonomy_labeled_agreements t
              WHERE t.agreement_uuid = :agreement_uuid AND t.file_sha256 = :file_sha256
          )
        """
    ).bindparams(bindparam("seqs", expanding=True))
    filled = 0
    for (model, fixed_by), seqs in gaps.items():
        result = conn.execute(
            query,
            {
                "model": model,
                "fixed_by": fixed_by,
                "agreement_uuid": file.agreement_uuid,
                "seqs": tuple(seqs),
                "file_sha256": file.file_sha256,
            },
        )
        filled += int(result.rowcount or 0)
    return filled


def section_mismatch(file: LabelFile, served: Served | None) -> str | None:
    """Why the file's sections are not the agreement's served sections, or None when they are."""
    if served is None:
        return "the agreement has no served sections (no latest verified XML with sections)"
    in_file = set(file.section_uuids)
    if in_file == served.section_uuids:
        return None
    return (
        f"served sections differ from the file: {len(in_file - served.section_uuids)} only in the file, "
        + f"{len(served.section_uuids - in_file)} only in the database (XML version {served.xml_version}); "
        + "label the agreement again"
    )


def _node_changes(conn: Connection, schema: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    columns = ", ".join(f"`{c}`" for c in NODE_COLUMNS)
    stored = {
        str(r["node_id"]): {c: r[c] for c in NODE_COLUMNS}
        for r in conn.execute(text(f"SELECT {columns} FROM {schema}.taxonomy_nodes")).mappings().fetchall()
    }
    new = [r["node_id"] for r in rows if r["node_id"] not in stored]
    changed = [
        r["node_id"]
        for r in rows
        if r["node_id"] in stored and any(_differs(stored[r["node_id"]][c], r[c]) for c in NODE_COLUMNS)
    ]
    pack_ids = {r["node_id"] for r in rows}
    return {
        "insert": len(new),
        "update": len(changed),
        "unchanged": len(rows) - len(new) - len(changed),
        "only_in_database": sorted(set(stored) - pack_ids),
    }


def _differs(stored: Any, new: Any) -> bool:
    if stored is None or new is None:
        return stored is not new
    return str(stored) != str(new)


def _sync_nodes(conn: Connection, schema: str, rows: list[dict[str, Any]], now: datetime) -> None:
    columns = ", ".join(f"`{c}`" for c in NODE_COLUMNS)
    values = ", ".join(f":{c}" for c in NODE_COLUMNS)
    updates = ", ".join(f"`{c}` = VALUES(`{c}`)" for c in NODE_COLUMNS if c != "node_id")
    sql = text(
        f"""
        INSERT INTO {schema}.taxonomy_nodes ({columns}, synced_at)
        VALUES ({values}, :synced_at)
        ON DUPLICATE KEY UPDATE {updates}, synced_at = VALUES(synced_at)
        """
    )
    _ = conn.execute(sql, [{**r, "synced_at": now} for r in rows])


def _load_agreement(conn: Connection, schema: str, file: LabelFile, served: Served, now: datetime) -> None:
    uuid = file.agreement_uuid
    _ = conn.execute(text(f"DELETE FROM {schema}.section_taxonomy_labels WHERE agreement_uuid = :a"), {"a": uuid})
    if file.labels:
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {schema}.section_taxonomy_labels (
                    agreement_uuid, section_uuid, label_seq, concept_id, party, quote,
                    quote_ok, confidence, source, superseded_by, model, fixed_by
                ) VALUES (
                    :agreement_uuid, :section_uuid, :label_seq, :concept_id, :party, :quote,
                    :quote_ok, :confidence, :source, :superseded_by, :model, :fixed_by
                )
                """
            ),
            [
                {
                    "agreement_uuid": uuid,
                    "section_uuid": label.section_uuid,
                    "label_seq": label.label_seq,
                    "concept_id": label.concept_id,
                    "party": label.party,
                    "quote": label.quote,
                    "quote_ok": None if label.quote_ok is None else int(label.quote_ok),
                    "confidence": label.confidence,
                    "source": label.source,
                    "superseded_by": label.superseded_by,
                    "model": label.model,
                    "fixed_by": label.fixed_by,
                }
                for label in file.labels
            ],
        )
    _ = conn.execute(
        text(
            f"""
            INSERT INTO {schema}.taxonomy_labeled_agreements (
                agreement_uuid, taxonomy_release, taxonomy_sha, run_set, built_at, loaded_at,
                xml_version, section_count, label_count, sections_sha256, file_sha256
            ) VALUES (
                :agreement_uuid, :taxonomy_release, :taxonomy_sha, :run_set, :built_at, :loaded_at,
                :xml_version, :section_count, :label_count, :sections_sha256, :file_sha256
            )
            ON DUPLICATE KEY UPDATE
                taxonomy_release = VALUES(taxonomy_release),
                taxonomy_sha = VALUES(taxonomy_sha),
                run_set = VALUES(run_set),
                built_at = VALUES(built_at),
                loaded_at = VALUES(loaded_at),
                xml_version = VALUES(xml_version),
                section_count = VALUES(section_count),
                label_count = VALUES(label_count),
                sections_sha256 = VALUES(sections_sha256),
                file_sha256 = VALUES(file_sha256)
            """
        ),
        {
            "agreement_uuid": uuid,
            "taxonomy_release": file.release,
            "taxonomy_sha": file.sha,
            "run_set": file.run_set,
            "built_at": _parse_built_at(file.built_at),
            "loaded_at": now,
            "xml_version": served.xml_version,
            "section_count": len(file.section_uuids),
            "label_count": len(file.labels),
            "sections_sha256": sections_sha256(file.section_uuids),
            "file_sha256": file.file_sha256,
        },
    )


def _parse_built_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).replace(tzinfo=None)
    except ValueError:
        return None


@functools.cache
def _packs() -> taxonomy_pack.Taxonomy:
    """The packs, read once per process. The YAML files do not change while a command runs."""
    return taxonomy_pack.load()


def read_label_files(
    directory: Path, taxonomy: taxonomy_pack.Taxonomy
) -> tuple[dict[str, LabelFile], dict[str, list[str]], int, str]:
    """Parse every `*.json` under `directory`. Returns (files by uuid, rejected by file, file count, release)."""
    problems = taxonomy.load_errors + taxonomy_pack.validate(taxonomy)
    if problems:
        raise RuntimeError(f"the taxonomy packs do not validate ({len(problems)} problems): {problems[:3]}")
    release = pack_release()
    paths = sorted(p for p in directory.rglob("*.json") if p.is_file())
    if not paths:
        raise ValueError(f"{directory}: no *.json label files")
    parsed: dict[str, list[LabelFile]] = defaultdict(list)
    rejected: dict[str, list[str]] = {}
    for path in paths:
        file, errors = parse_label_file(path, taxonomy, release)
        if file is None:
            rejected[str(path.relative_to(directory))] = errors
        else:
            parsed[file.agreement_uuid].append(file)
    files: dict[str, LabelFile] = {}
    for uuid, copies in parsed.items():
        if len(copies) > 1:
            for copy in copies:
                rejected[str(copy.path.relative_to(directory))] = [
                    f"agreement {uuid} has {len(copies)} label files in this folder; keep one"
                ]
        else:
            files[uuid] = copies[0]
    return files, rejected, len(paths), release


def run_load(
    runtime: Runtime,
    directory: Path,
    *,
    dry_run: bool,
    wait_lock_seconds: int = 0,
    emit: Printer,
) -> tuple[dict[str, Any], bool, bool]:
    """Returns (result, ok, aborted)."""
    schema = runtime.db.database
    taxonomy = _packs()
    files, rejected, file_count, release = read_label_files(directory, taxonomy)
    nodes = node_rows(taxonomy, release)
    uuids = sorted(files)
    emit(f"PROGRESS taxonomy_load 0/{len(uuids)} files={file_count} rejected={len(rejected)}")

    skipped: dict[str, str] = {}
    unchanged: list[str] = []
    to_load: list[str] = []
    with runtime.db.get_engine().connect() as conn:
        missing = missing_tables(conn, schema)
        if missing and not dry_run:
            raise RuntimeError(missing_tables_message(missing))
        no_columns = [] if missing else missing_model_columns(conn, schema)
        if no_columns and not dry_run:
            raise RuntimeError(missing_columns_message(no_columns))
        existing = _existing_agreements(conn, schema, uuids)
        served = served_sections(conn, schema, uuids)
        loaded = {} if missing else _loaded_state(conn, schema, uuids)
        node_changes = None if missing else _node_changes(conn, schema, nodes)
        # Also for an agreement whose sections changed since: its loaded labels are still these.
        same_file = {u: files[u] for u in uuids if loaded.get(u, ("", ""))[0] == files[u].file_sha256}
        # None: the columns do not exist, so what a fill would write is not known.
        gaps = None if missing or no_columns else _model_gaps(conn, schema, same_file)
    for uuid in uuids:
        file = files[uuid]
        if uuid not in existing:
            skipped[uuid] = "the agreement is not in the database"
            continue
        reason = section_mismatch(file, served.get(uuid))
        if reason is not None:
            skipped[uuid] = reason
            continue
        if loaded.get(uuid) == (file.file_sha256, sections_sha256(file.section_uuids)):
            unchanged.append(uuid)
            continue
        to_load.append(uuid)

    result: dict[str, Any] = {
        "command": "taxonomy load",
        "dry_run": dry_run,
        "dir": str(directory),
        "release": release,
        "files": file_count,
        "nodes": {"in_packs": len(nodes), **(node_changes or {"note": "taxonomy_nodes does not exist"})},
        "rejected": rejected,
        "skipped": skipped,
        "unchanged": unchanged,
    }
    if missing:
        result["missing_tables"] = missing
        result["message"] = missing_tables_message(missing)
    elif no_columns:
        result["missing_columns"] = no_columns
        result["message"] = missing_columns_message(no_columns)
    labels_by_source = Counter(label.source for uuid in to_load for label in files[uuid].labels)
    if dry_run:
        result["would_load"] = to_load
        result["counts"] = _counts(file_count, rejected, skipped, unchanged, to_load, "would_load")
        result["would_load_labels"] = sum(len(files[u].labels) for u in to_load)
        result["would_load_labels_by_source"] = dict(labels_by_source)
        result["would_fill_models"] = (
            None
            if gaps is None
            else {
                "agreements": len(gaps),
                "labels": sum(len(seqs) for groups in gaps.values() for seqs in groups.values()),
            }
        )
        emit(f"PROGRESS taxonomy_load {len(uuids)}/{len(uuids)} dry_run=1")
        return result, not rejected and not skipped, False

    done: list[str] = []
    filled: dict[str, int] = {}
    aborted = False
    now = datetime.now(UTC).replace(tzinfo=None, microsecond=0)
    with writer_lock(runtime.db, holder="taxonomy_load", wait_seconds=wait_lock_seconds) as lock:
        engine = runtime.db.get_engine()
        try:
            lock.ensure_held()
            with engine.begin() as conn:
                _sync_nodes(conn, schema, nodes, now)
            for index, uuid in enumerate(to_load, start=1):
                lock.ensure_held()
                with engine.begin() as conn:
                    # Check again inside the transaction: a sections step may have run since.
                    current = served_sections(conn, schema, [uuid]).get(uuid)
                    reason = section_mismatch(files[uuid], current)
                    if reason is not None or current is None:
                        skipped[uuid] = reason or "the agreement has no served sections"
                        continue
                    _load_agreement(conn, schema, files[uuid], current, now)
                done.append(uuid)
                emit(f"PROGRESS taxonomy_load {index}/{len(to_load)}")
            to_fill = gaps or {}
            for index, uuid in enumerate(sorted(to_fill), start=1):
                lock.ensure_held()
                with engine.begin() as conn:
                    changed = _fill_models(conn, schema, files[uuid], to_fill[uuid])
                if changed:
                    filled[uuid] = changed
                if index % 100 == 0 or index == len(to_fill):
                    emit(f"PROGRESS taxonomy_fill_models {index}/{len(to_fill)}")
        except WriterLockLost as exc:
            aborted = True
            result["aborted"] = str(exc)
            result["not_run"] = [u for u in to_load if u not in done and u not in skipped]
    result["loaded"] = done
    result["counts"] = _counts(file_count, rejected, skipped, unchanged, done, "loaded")
    result["filled_models"] = {"agreements": len(filled), "labels": sum(filled.values())}
    result["loaded_labels"] = sum(len(files[u].labels) for u in done)
    return result, not rejected and not skipped and not aborted, aborted


def _counts(
    file_count: int,
    rejected: dict[str, list[str]],
    skipped: dict[str, str],
    unchanged: list[str],
    taken: list[str],
    taken_key: str,
) -> dict[str, int]:
    return {
        "files": file_count,
        "rejected": len(rejected),
        "skipped": len(skipped),
        "unchanged": len(unchanged),
        taken_key: len(taken),
    }


TAXONOMY_NEXT = (
    "label the agreements with Claude agents on the plan (harness: "
    + "ma_validation_review/taxonomy_corpus_run, RUNBOOK.md), then `taxonomy load --dir final/<SET> --apply`"
)


def taxonomy_coverage(
    conn: Connection, schema: str, processed: Sequence[str], out_of_scope: set[str]
) -> dict[str, Any]:
    """Which processed agreements are owed taxonomy labels. Read-only.

    An agreement is owed labels when it has no row in `taxonomy_labeled_agreements`,
    or when its served sections no longer hash the same as at load time. An
    agreement listed as out of scope (a non-US agreement) is reported apart.
    """
    in_scope = sorted(u for u in processed if u.lower() not in out_of_scope)
    excluded = sorted(u for u in processed if u.lower() in out_of_scope)
    missing = missing_tables(conn, schema)
    if missing:
        owed = {u: "no taxonomy labels (the taxonomy tables do not exist yet)" for u in in_scope}
        return {
            "what": "processed agreements in scope with no current taxonomy labels",
            "next": TAXONOMY_NEXT,
            "count": len(owed),
            "labeled": 0,
            "owed": owed,
            "out_of_scope": excluded,
            "message": missing_tables_message(missing),
        }
    query = text(
        f"""
        SELECT agreement_uuid, sections_sha256
        FROM {schema}.taxonomy_labeled_agreements
        WHERE agreement_uuid IN :auuids
        """
    ).bindparams(bindparam("auuids", expanding=True))
    loaded: dict[str, str] = {}
    for chunk in chunked(in_scope):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            loaded[str(row["agreement_uuid"]).lower()] = str(row["sections_sha256"])
    served = served_sections(conn, schema, sorted(loaded))
    owed: dict[str, str] = {}
    for uuid in in_scope:
        stored = loaded.get(uuid.lower())
        if stored is None:
            owed[uuid] = "no taxonomy labels"
            continue
        current = served.get(uuid.lower())
        if current is None or sections_sha256(current.section_uuids) != stored:
            owed[uuid] = "the served sections changed after the labels were loaded"
    return {
        "what": "processed agreements in scope with no current taxonomy labels",
        "next": TAXONOMY_NEXT,
        "count": len(owed),
        "labeled": len(in_scope) - len(owed),
        "owed": owed,
        "out_of_scope": excluded,
    }
