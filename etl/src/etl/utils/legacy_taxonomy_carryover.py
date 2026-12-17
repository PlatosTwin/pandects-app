"""Carry frozen legacy taxonomy labels into a rebuilt XML.

The legacy taxonomy (`taxonomy_l1`..`l3`, `sections.section_standard_id*`) is
retired from the ETL: nothing here writes a new legacy label. The site still
reads the frozen labels until a later cutover, so a rebuild must not lose them.

The labels themselves live on `sections` rows. `upsert_sections` never touches
the label columns, so a section whose uuid survives a rebuild keeps its label.
A rebuilt XML, though, comes back with `standardId="<placeholder>"` on every
section. Until 2026-12-16 the `taxonomy_gold_backfill` step copied the gold
labels back into the XML. This module is the part of that step that is kept:
the sections step calls it after it writes the sections of an agreement. It
copies existing gold labels only. It never writes a `sections` label column.
"""
# pyright: reportAny=false

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection


def _gold_payload(raw: object) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return None if cleaned in {"", "[]"} else cleaned


def apply_standard_ids_to_xml(xml_str: str, section_uuid_to_label: dict[str, str]) -> str | None:
    """The XML with `standardId` set on the listed sections, or None when nothing changes."""
    if not section_uuid_to_label:
        return None
    root = ET.fromstring(xml_str)
    changed = False
    for elem in root.iter("section"):
        label = section_uuid_to_label.get(elem.get("uuid") or "")
        if label is not None and elem.get("standardId") != label:
            elem.set("standardId", label)
            changed = True
    return ET.tostring(root, encoding="unicode") if changed else None


def carry_legacy_gold_labels_into_xml(conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> int:
    """Copy the frozen gold labels of the served sections into the latest verified XML.

    Returns the number of XML rows rewritten. The XML keeps its version; only
    `standardId` attributes change, so the text and the reader index stay valid.
    """
    if not agreement_uuids:
        return 0
    rows = conn.execute(
        text(
            f"""
            SELECT s.agreement_uuid, s.section_uuid, s.section_standard_id_gold_label
            FROM {schema}.sections s
            JOIN {schema}.xml x
              ON x.agreement_uuid = s.agreement_uuid
             AND x.version = s.xml_version
             AND x.latest = 1
             AND x.status = 'verified'
            WHERE s.agreement_uuid IN :auuids
              AND s.section_standard_id_gold_label IS NOT NULL
            """
        ).bindparams(bindparam("auuids", expanding=True)),
        {"auuids": tuple(sorted(set(agreement_uuids)))},
    ).mappings().fetchall()
    labels: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        payload = _gold_payload(row["section_standard_id_gold_label"])
        if payload is not None:
            labels[str(row["agreement_uuid"])][str(row["section_uuid"])] = payload
    if not labels:
        return 0
    xml_rows = conn.execute(
        text(
            f"""
            SELECT agreement_uuid, version, xml
            FROM {schema}.xml
            WHERE agreement_uuid IN :auuids
              AND latest = 1
              AND status = 'verified'
            """
        ).bindparams(bindparam("auuids", expanding=True)),
        {"auuids": tuple(sorted(labels))},
    ).mappings().fetchall()
    rewritten = 0
    for row in xml_rows:
        new_xml = apply_standard_ids_to_xml(str(row["xml"]), labels[str(row["agreement_uuid"])])
        if new_xml is None:
            continue
        _ = conn.execute(
            text(f"UPDATE {schema}.xml SET xml = :xml WHERE agreement_uuid = :auuid AND version = :version"),
            {"xml": new_xml, "auuid": row["agreement_uuid"], "version": row["version"]},
        )
        rewritten += 1
    return rewritten
