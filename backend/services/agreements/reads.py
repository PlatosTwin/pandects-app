"""Single-agreement and single-section reads, and the reader index."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from typing import cast

from sqlalchemy import and_, asc

from backend.core.deps import AccessContextProtocol, AgreementsDeps
from backend.services.filtering import agreement_is_public_eligible_expr
from backend.services.redaction import (
    READER_INDEX_REDACTION_VERSION,
    is_open_agreement,
    redact_agreement_xml,
    redact_reader_index,
)
from backend.services.agreements.metadata import (
    agreement_metadata_columns,
    row_to_agreement_metadata,
)
from backend.services.agreements.sources import agreement_sources, sources_column
from backend.models.main_db import (
    agreement_latest_xml_join_condition,
    coalesced_section_standard_ids,
    parse_section_standard_ids,
    section_latest_xml_join_condition,
)
from backend.core.runtime_utils import row_mapping_as_dict


# ---------------------------------------------------------------------------
# Single-agreement and single-section reads
# ---------------------------------------------------------------------------


def get_agreement_row(
    deps: AgreementsDeps, agreement_uuid: str, *, include_xml: bool, include_sources: bool = False
) -> dict[str, object] | None:
    """Metadata (and optionally XML and stored sources) for one publicly eligible agreement."""
    agreements = deps.Agreements
    xml = deps.XML
    columns = agreement_metadata_columns(deps)
    # The XML join is kept either way so agreements without a latest XML row 404.
    if include_xml:
        columns.append(xml.xml.label("xml"))
    if include_sources:
        columns.append(sources_column(deps))
    row = (
        deps.db.session.query(*columns)
        .join(xml, agreement_latest_xml_join_condition())
        .filter(
            agreements.agreement_uuid == agreement_uuid,
            agreement_is_public_eligible_expr(agreements),
        )
        .first()
    )
    if row is None:
        return None
    return row_mapping_as_dict(cast(object, row))


def get_agreement(
    deps: AgreementsDeps,
    *,
    ctx: AccessContextProtocol,
    agreement_uuid: str,
    focus_section_uuid: str | None,
    neighbor_sections: int,
    include_sources: bool = False,
) -> dict[str, object] | None:
    row_map = get_agreement_row(
        deps, agreement_uuid, include_xml=True, include_sources=include_sources
    )
    if row_map is None:
        return None
    xml_content_obj = row_map.get("xml")
    xml_content = xml_content_obj if isinstance(xml_content_obj, str) else ""
    payload = row_to_agreement_metadata(row_map)
    if include_sources:
        payload.update(agreement_sources(row_map.get("metadata_sources"), payload))
    if not ctx.is_authenticated and not is_open_agreement(agreement_uuid):
        # A neighbor_sections value out of range raises ValueError; callers map it.
        payload["xml"] = redact_agreement_xml(
            xml_content,
            focus_section_uuid=focus_section_uuid,
            neighbor_sections=neighbor_sections,
        )
        payload["is_redacted"] = True
        return payload
    payload["xml"] = xml_content
    return payload


def get_reader_index_row(
    deps: AgreementsDeps, agreement_uuid: str, *, include_payload: bool, include_xml: bool
) -> dict[str, object] | None:
    """The stored reader index for the XML version `get_agreement` serves.

    None when the agreement is not public, the table is not in this schema yet,
    or the index has not been built for the current XML version. With
    ``include_payload``, ``payload_gz`` is the gzip-compressed JSON as the ETL
    stored it; without it only the versions come back, which is enough to answer
    a revalidation."""
    reader_index = deps.ReaderIndex
    if reader_index is None:
        return None
    agreements = deps.Agreements
    xml = deps.XML
    columns: list[object] = [
        reader_index.xml_version.label("xml_version"),
        reader_index.enricher_version.label("enricher_version"),
    ]
    if include_payload:
        columns.append(reader_index.payload_gz.label("payload_gz"))
    if include_xml:
        columns.append(xml.xml.label("xml"))
    row = (
        deps.db.session.query(*columns)
        .select_from(agreements)
        .join(xml, agreement_latest_xml_join_condition())
        .join(
            reader_index,
            and_(
                reader_index.agreement_uuid == xml.agreement_uuid,
                reader_index.xml_version == xml.version,
            ),
        )
        .filter(
            agreements.agreement_uuid == agreement_uuid,
            agreement_is_public_eligible_expr(agreements),
        )
        .first()
    )
    if row is None:
        return None
    return row_mapping_as_dict(cast(object, row))


def reader_index_etag(
    row: Mapping[str, object],
    *,
    redact: bool,
    focus_section_uuid: str | None,
    neighbor_sections: int,
) -> str:
    """The validator of a reader-index row as one caller sees it.

    A redacted payload depends on the redaction rules and the caller's window, so
    those are part of its validator."""
    etag = f"{row['xml_version']}-{row['enricher_version']}"
    if redact:
        etag += f"-r{READER_INDEX_REDACTION_VERSION}-{focus_section_uuid or ''}-{neighbor_sections}"
    return etag


def reader_index_body(
    row: Mapping[str, object],
    *,
    redact: bool,
    focus_section_uuid: str | None,
    neighbor_sections: int,
) -> bytes:
    """The gzip-compressed reader-index JSON for one caller.

    ``row`` comes from ``get_reader_index_row`` with ``include_payload`` (and, to
    redact, ``include_xml``). Unredacted, the stored bytes are served as they are."""
    body = cast(bytes, row["payload_gz"])
    if not redact:
        return body
    payload = json.loads(gzip.decompress(body))
    payload = redact_reader_index(
        payload,
        cast(str, row.get("xml") or ""),
        focus_section_uuid=focus_section_uuid,
        neighbor_sections=neighbor_sections,
    )
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return gzip.compress(raw, compresslevel=6)


def list_agreement_sections(deps: AgreementsDeps, agreement_uuid: str) -> dict[str, object] | None:
    agreements = deps.Agreements
    sections = deps.Sections
    xml = deps.XML
    db = deps.db
    agreement_exists = (
        db.session.query(agreements.agreement_uuid)
        .join(xml, agreement_latest_xml_join_condition())
        .filter(
            agreements.agreement_uuid == agreement_uuid,
            agreement_is_public_eligible_expr(agreements),
        )
        .first()
    )
    if agreement_exists is None:
        return None

    rows = cast(
        list[object],
        db.session.query(
            sections.section_uuid.label("section_uuid"),
            sections.article_title.label("article_title"),
            sections.section_title.label("section_title"),
            sections.article_order.label("article_order"),
            sections.section_order.label("section_order"),
            coalesced_section_standard_ids().label("section_standard_ids"),
        )
        .join(
            xml,
            and_(
                sections.agreement_uuid == xml.agreement_uuid,
                sections.xml_version == xml.version,
                xml.latest == 1,
            ),
        )
        .filter(sections.agreement_uuid == agreement_uuid)
        .order_by(
            asc(sections.article_order),
            asc(sections.section_order),
            asc(sections.section_uuid),
        )
        .all(),
    )
    return {
        "agreement_uuid": agreement_exists.agreement_uuid,
        "results": [
            {
                "section_uuid": row_map.get("section_uuid"),
                "article_title": row_map.get("article_title"),
                "section_title": row_map.get("section_title"),
                "article_order": row_map.get("article_order"),
                "section_order": row_map.get("section_order"),
                "standard_id": parse_section_standard_ids(row_map.get("section_standard_ids")),
            }
            for row_map in (row_mapping_as_dict(row) for row in rows)
        ],
    }


def get_section(deps: AgreementsDeps, section_uuid: str) -> dict[str, object] | None:
    """One latest section of a publicly eligible agreement.

    Returns both ``standard_id`` (the name every other section payload uses) and the
    legacy ``section_standard_id`` alias.
    """
    sections = deps.Sections
    agreements = deps.Agreements
    row = (
        deps.db.session.query(
            sections.agreement_uuid.label("agreement_uuid"),
            sections.section_uuid.label("section_uuid"),
            coalesced_section_standard_ids().label("section_standard_ids"),
            sections.xml_content.label("xml_content"),
            sections.article_title.label("article_title"),
            sections.section_title.label("section_title"),
        )
        .join(deps.XML, section_latest_xml_join_condition())
        .join(agreements, agreements.agreement_uuid == sections.agreement_uuid)
        .filter(
            sections.section_uuid == section_uuid,
            agreement_is_public_eligible_expr(agreements),
        )
        .first()
    )
    if row is None:
        return None
    row_map = row_mapping_as_dict(cast(object, row))
    standard_ids = parse_section_standard_ids(row_map.get("section_standard_ids"))
    return {
        "agreement_uuid": row_map.get("agreement_uuid"),
        "section_uuid": row_map.get("section_uuid"),
        "standard_id": standard_ids,
        "section_standard_id": list(standard_ids),
        "xml": row_map.get("xml_content"),
        "article_title": row_map.get("article_title"),
        "section_title": row_map.get("section_title"),
    }
