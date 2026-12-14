from sqlalchemy.engine import Connection
from sqlalchemy import bindparam, text
from collections.abc import Iterator, Sequence, Mapping
from typing import Protocol, TypeVar
import json

_WRITE_BATCH_SIZE = 250

_RowT = TypeVar("_RowT")

_PAGE_INSERT_COLS = [
    "agreement_uuid",
    "page_order",
    "raw_page_content",
    "processed_page_content",
    "source_is_txt",
    "source_is_html",
    "source_page_type",
    "page_type_prob_front_matter",
    "page_type_prob_toc",
    "page_type_prob_body",
    "page_type_prob_sig",
    "page_type_prob_back_matter",
    "postprocess_modified",
    "review_flag",
    "validation_priority",
]

_PAGE_UPDATE_COLS = [
    "page_uuid",
    "processed_page_content",
    "source_page_type",
    "page_type_prob_front_matter",
    "page_type_prob_toc",
    "page_type_prob_body",
    "page_type_prob_sig",
    "page_type_prob_back_matter",
    "postprocess_modified",
    "review_flag",
    "validation_priority",
]


def _batches(rows: Sequence[_RowT]) -> Iterator[Sequence[_RowT]]:
    for i in range(0, len(rows), _WRITE_BATCH_SIZE):
        yield rows[i : i + _WRITE_BATCH_SIZE]


class AgreementRow(Protocol):
    agreement_uuid: str
    url: str
    filing_date: object | None
    # Optional fields
    target: str | None
    acquirer: str | None
    announce_date: object | None  # Deal announcement date
    # Optional fields (SEC index flow)
    prob_filing: float | None
    filing_company_name: str | None
    filing_company_cik: str | None
    form_type: str | None
    exhibit_type: str | None  # "2", "10", or "99"
    secondary_filing_url: str | None  # URL of duplicate filing if detected
    auto_status_verified: bool


class PageRow(Protocol):
    agreement_uuid: str | None
    page_uuid: str | None
    page_order: int | None
    raw_page_content: str | None
    processed_page_content: str | None
    source_is_txt: bool | None
    source_is_html: bool | None
    source_page_type: str | None
    page_type_prob_front_matter: float | None
    page_type_prob_toc: float | None
    page_type_prob_body: float | None
    page_type_prob_sig: float | None
    page_type_prob_back_matter: float | None
    postprocess_modified: bool | None
    review_flag: bool | None
    validation_priority: float | None


class TagRow(Protocol):
    page_uuid: str
    tagged_text: str
    low_count: int
    spans: list[dict[str, object]]
    tokens: list[dict[str, object]]


class XmlRow(Protocol):
    agreement_uuid: str
    xml: str
    version: int


class ClauseRow(Protocol):
    clause_uuid: str
    agreement_uuid: str
    section_uuid: str
    xml_version: int | None
    module: str
    clause_order: int
    anchor_label: str | None
    start_char: int
    end_char: int
    clause_text: str
    source_method: str
    context_type: str


class ClauseAssignmentRow(Protocol):
    clause_uuid: str
    standard_id: str
    is_gold_label: int
    model_name: str | None


def upsert_agreements(
    staged_agreements: Sequence[AgreementRow],
    schema: str,
    conn: Connection,
) -> None:
    agreements_table = f"{schema}.agreements"
    insert_sql = text(
        f"""
            INSERT INTO {agreements_table} (
              agreement_uuid,
              url,
              filing_date,
              target,
              acquirer,
              announce_date,
              prob_filing,
              filing_company_name,
              filing_company_cik,
              form_type,
              exhibit_type,
              secondary_filing_url,
              status,
              source,
              ingested_date
            ) VALUES (
              :agreement_uuid,
              :url,
              :filing_date,
              :target,
              :acquirer,
              :announce_date,
              :prob_filing,
              :filing_company_name,
              :filing_company_cik,
              :form_type,
              :exhibit_type,
              :secondary_filing_url,
              :status,
              :source,
              DEFAULT
            )
        """
    )
    update_sql = text(
        f"""
        UPDATE {agreements_table}
        SET
            url = COALESCE(:url, url),
            filing_date = COALESCE(:filing_date, filing_date),
            target = COALESCE(:target, target),
            acquirer = COALESCE(:acquirer, acquirer),
            announce_date = COALESCE(:announce_date, announce_date),
            prob_filing = COALESCE(:prob_filing, prob_filing),
            filing_company_name = COALESCE(:filing_company_name, filing_company_name),
            filing_company_cik = COALESCE(:filing_company_cik, filing_company_cik),
            form_type = COALESCE(:form_type, form_type),
            exhibit_type = COALESCE(:exhibit_type, exhibit_type),
            secondary_filing_url = COALESCE(:secondary_filing_url, secondary_filing_url),
            status = CASE
                WHEN status IS NULL AND :auto_status_verified THEN 'verified'
                ELSE status
            END,
            source = COALESCE(:source, source)
        WHERE agreement_uuid = :agreement_uuid
          AND (
            NOT (url <=> COALESCE(:url, url))
            OR NOT (filing_date <=> COALESCE(:filing_date, filing_date))
            OR NOT (target <=> COALESCE(:target, target))
            OR NOT (acquirer <=> COALESCE(:acquirer, acquirer))
            OR NOT (announce_date <=> COALESCE(:announce_date, announce_date))
            OR NOT (prob_filing <=> COALESCE(:prob_filing, prob_filing))
            OR NOT (filing_company_name <=> COALESCE(:filing_company_name, filing_company_name))
            OR NOT (filing_company_cik <=> COALESCE(:filing_company_cik, filing_company_cik))
            OR NOT (form_type <=> COALESCE(:form_type, form_type))
            OR NOT (exhibit_type <=> COALESCE(:exhibit_type, exhibit_type))
            OR NOT (secondary_filing_url <=> COALESCE(:secondary_filing_url, secondary_filing_url))
            OR (status IS NULL AND :auto_status_verified)
            OR NOT (source <=> COALESCE(:source, source))
          )
        """
    )
    select_existing_sql = text(
        f"""
        SELECT agreement_uuid
        FROM {agreements_table}
        WHERE agreement_uuid IN :uuids
        """
    ).bindparams(bindparam("uuids", expanding=True))

    # Staging writes every agreement with source "edgar".
    rows: list[dict[str, object]] = [
        {
            "agreement_uuid": f.agreement_uuid,
            "url": f.url,
            "filing_date": f.filing_date,
            "target": f.target,
            "acquirer": f.acquirer,
            "announce_date": f.announce_date,
            "prob_filing": f.prob_filing,
            "filing_company_name": f.filing_company_name,
            "filing_company_cik": f.filing_company_cik,
            "form_type": f.form_type,
            "exhibit_type": f.exhibit_type,
            "secondary_filing_url": f.secondary_filing_url,
            "status": "verified" if f.auto_status_verified else None,
            "auto_status_verified": f.auto_status_verified,
            "source": "edgar",
        }
        for f in staged_agreements
    ]

    for batch in _batches(rows):
        deduped_batch_by_uuid: dict[object, dict[str, object]] = {}
        for row in batch:
            deduped_batch_by_uuid[row["agreement_uuid"]] = row
        batch = list(deduped_batch_by_uuid.values())
        uuids = [row["agreement_uuid"] for row in batch]
        existing_uuids = set(
            conn.execute(select_existing_sql, {"uuids": uuids}).scalars().all()
        )
        rows_insert = [row for row in batch if row["agreement_uuid"] not in existing_uuids]
        rows_update = [row for row in batch if row["agreement_uuid"] in existing_uuids]
        if rows_insert:
            _ = conn.execute(insert_sql, rows_insert)
        if rows_update:
            _ = conn.execute(update_sql, rows_update)


def insert_or_update_pages_by_order(
    staged_pages: Sequence[PageRow],
    schema: str,
    conn: Connection,
) -> None:
    """
    Insert pages into the pages table of `schema`, or update them in place.

    Rows are matched on (agreement_uuid, page_order). A batch whose rows all
    lack an agreement_uuid is skipped.
    """
    pages_table = f"{schema}.pages"
    cols = ",\n    ".join(_PAGE_INSERT_COLS)
    value_placeholders = ",\n    ".join(f":{c}" for c in _PAGE_INSERT_COLS)
    insert_sql = text(
        f"""
        INSERT INTO {pages_table} (
            {cols}
        ) VALUES (
            {value_placeholders}
        )
        """
    )
    update_sql = text(
        f"""
            UPDATE {pages_table}
            SET
                raw_page_content = :raw_page_content,
                processed_page_content = :processed_page_content,
                source_is_txt = :source_is_txt,
                source_is_html = :source_is_html,
                source_page_type = :source_page_type,
                page_type_prob_front_matter = :page_type_prob_front_matter,
                page_type_prob_toc = :page_type_prob_toc,
                page_type_prob_body = :page_type_prob_body,
                page_type_prob_sig = :page_type_prob_sig,
                page_type_prob_back_matter = :page_type_prob_back_matter,
                postprocess_modified = :postprocess_modified,
                review_flag = :review_flag,
                validation_priority = :validation_priority
            WHERE agreement_uuid = :agreement_uuid
              AND page_order = :page_order
              AND (
                NOT (raw_page_content <=> :raw_page_content)
                OR NOT (processed_page_content <=> :processed_page_content)
                OR NOT (source_is_txt <=> :source_is_txt)
                OR NOT (source_is_html <=> :source_is_html)
                OR NOT (source_page_type <=> :source_page_type)
                OR NOT (page_type_prob_front_matter <=> :page_type_prob_front_matter)
                OR NOT (page_type_prob_toc <=> :page_type_prob_toc)
                OR NOT (page_type_prob_body <=> :page_type_prob_body)
                OR NOT (page_type_prob_sig <=> :page_type_prob_sig)
                OR NOT (page_type_prob_back_matter <=> :page_type_prob_back_matter)
                OR NOT (postprocess_modified <=> :postprocess_modified)
                OR NOT (review_flag <=> :review_flag)
                OR NOT (validation_priority <=> :validation_priority)
              )
            """
    )
    select_existing_sql = text(
        f"""
            SELECT agreement_uuid, page_order
            FROM {pages_table}
            WHERE agreement_uuid IN :agreement_uuids
            """
    ).bindparams(bindparam("agreement_uuids", expanding=True))

    rows: list[dict[str, object]] = [
        {col: getattr(page, col) for col in _PAGE_INSERT_COLS} for page in staged_pages
    ]
    for batch in _batches(rows):
        deduped_batch_by_key: dict[tuple[object, object], dict[str, object]] = {}
        for row in batch:
            deduped_batch_by_key[(row["agreement_uuid"], row["page_order"])] = row
        batch = list(deduped_batch_by_key.values())
        agreement_uuids = sorted(
            {
                str(row["agreement_uuid"])
                for row in batch
                if row["agreement_uuid"] is not None
            }
        )
        if not agreement_uuids:
            continue
        existing_rows = conn.execute(
            select_existing_sql,
            {"agreement_uuids": agreement_uuids},
        ).mappings().fetchall()
        existing_keys = {
            (row["agreement_uuid"], row["page_order"]) for row in existing_rows
        }
        rows_insert = [
            row
            for row in batch
            if (row["agreement_uuid"], row["page_order"]) not in existing_keys
        ]
        rows_update = [
            row
            for row in batch
            if (row["agreement_uuid"], row["page_order"]) in existing_keys
        ]
        if rows_insert:
            _ = conn.execute(insert_sql, rows_insert)
        if rows_update:
            _ = conn.execute(update_sql, rows_update)


def update_pages_by_uuid(
    staged_pages: Sequence[PageRow],
    schema: str,
    conn: Connection,
) -> None:
    """Update the classification columns of existing pages, matched on page_uuid."""
    pages_table = f"{schema}.pages"
    # build a SET clause for all cols except the pk
    set_clause = ",\n    ".join(
        f"{c} = :{c}" for c in _PAGE_UPDATE_COLS if c != "page_uuid"
    )
    where_changed = " OR ".join(
        f"NOT ({c} <=> :{c})" for c in _PAGE_UPDATE_COLS if c != "page_uuid"
    )

    update_sql = text(
        f"""
        UPDATE {pages_table}
        SET
            {set_clause}
        WHERE page_uuid = :page_uuid
          AND ({where_changed})
        """
    )
    rows = [
        {col: getattr(page, col) for col in _PAGE_UPDATE_COLS} for page in staged_pages
    ]
    for batch in _batches(rows):
        _ = conn.execute(update_sql, batch)


def insert_new_tags(
    staged_tags: Sequence[TagRow],
    schema: str,
    conn: Connection,
) -> None:
    """
    Insert freshly tagged pages without a preflight existence query.

    The tagging asset selects only pages with no tagged_outputs row. The duplicate
    branch keeps this idempotent if a concurrent run wins the race.
    """
    tagged_outputs_table = f"{schema}.tagged_outputs"
    insert_sql_tags = text(
        f"""
        INSERT INTO {tagged_outputs_table} (
            page_uuid,
            tagged_text,
            low_count,
            spans,
            tokens,
            created_date
        ) VALUES (
            :page_uuid,
            :tagged_text,
            :low_count,
            :spans,
            :tokens,
            DEFAULT
        )
        ON DUPLICATE KEY UPDATE
            tagged_text = VALUES(tagged_text),
            low_count = VALUES(low_count),
            spans = VALUES(spans),
            tokens = VALUES(tokens)
        """
    )
    rows_tags: list[dict[str, object]] = [
        {
            "page_uuid": tag.page_uuid,
            "tagged_text": tag.tagged_text,
            "low_count": tag.low_count,
            "spans": json.dumps(tag.spans),
            "tokens": json.dumps(tag.tokens),
        }
        for tag in staged_tags
    ]

    for batch_tags in _batches(rows_tags):
        deduped_batch_by_pid: dict[object, dict[str, object]] = {}
        for row in batch_tags:
            deduped_batch_by_pid[row["page_uuid"]] = row
        _ = conn.execute(insert_sql_tags, list(deduped_batch_by_pid.values()))


def upsert_xml(
    staged_xml: Sequence[XmlRow],
    schema: str,
    conn: Connection,
) -> None:
    """
    Upserts a batch of XML objects into the xml table of `schema`.
    
    Uses the version provided in staged_xml (no auto-increment).
    Only the xml_asset should create new versions; taxonomy and other
    downstream assets preserve the version when updating.
    created_date is set automatically by the database (UTC_TIMESTAMP()).
    
    Args:
        staged_xml (Sequence): List of XML objects with keys
            agreement_uuid, xml, version
        conn (Connection): SQLAlchemy connection.
    """
    xml_table = f"{schema}.xml"
    upsert_sql_xml = text(
        f"""
        INSERT INTO {xml_table} (
            agreement_uuid,
            xml,
            version
        ) VALUES (
            :agreement_uuid,
            :xml,
            :version
        )
        ON DUPLICATE KEY UPDATE
            xml = VALUES(xml)
        """
    )

    rows_xmls: list[dict[str, object]] = []
    for xml in staged_xml:
        rows_xmls.append(
            {
                "agreement_uuid": xml.agreement_uuid,
                "xml": xml.xml,
                "version": xml.version,
            }
        )

    for batch in _batches(rows_xmls):
        _ = conn.execute(upsert_sql_xml, batch)


def upsert_sections(
    staged_sections: Sequence[Mapping[str, object]],
    schema: str,
    conn: Connection,
) -> None:
    """
    Upsert section rows into the sections table of `schema`.

    Each item in staged_sections must be a dict with keys:
      agreement_uuid, section_uuid, article_title, article_title_normed,
      section_title, section_title_normed, xml_content, xml_version
    """
    sections_table = f"{schema}.sections"
    upsert_sql = text(
        f"""
        INSERT INTO {sections_table} (
            agreement_uuid,
            section_uuid,
            article_title,
            article_title_normed,
            article_order,
            section_title,
            section_title_normed,
            section_order,
            xml_content,
            xml_version
        ) VALUES (
            :agreement_uuid,
            :section_uuid,
            :article_title,
            :article_title_normed,
            :article_order,
            :section_title,
            :section_title_normed,
            :section_order,
            :xml_content,
            :xml_version
        )
        ON DUPLICATE KEY UPDATE
            article_title = VALUES(article_title),
            article_title_normed = VALUES(article_title_normed),
            article_order = VALUES(article_order),
            section_title = VALUES(section_title),
            section_title_normed = VALUES(section_title_normed),
            section_order = VALUES(section_order),
            xml_content = VALUES(xml_content),
            xml_version = VALUES(xml_version)
        """
    )

    rows: list[Mapping[str, object]] = list(staged_sections)
    for batch in _batches(rows):
        _ = conn.execute(upsert_sql, batch)


def delete_stale_sections(
    agreement_versions: Mapping[str, int],
    schema: str,
    conn: Connection,
) -> int:
    """
    Delete sections (and their clauses) left from older XML versions.

    The upsert stamps every extracted section with the current xml_version, so a
    row with any other version is a section the rebuilt XML no longer contains.
    Returns the number of section rows deleted.
    """
    if not agreement_versions:
        return 0

    sections_table = f"{schema}.sections"
    clauses_table = f"{schema}.clauses"
    assignments_table = f"{schema}.tax_clause_assignments"
    stale_sections = f"""
        SELECT s.section_uuid
        FROM {sections_table} s
        WHERE s.agreement_uuid = :agreement_uuid
          AND (s.xml_version IS NULL OR s.xml_version <> :xml_version)
    """
    delete_assignments_sql = text(
        f"""
        DELETE FROM {assignments_table}
        WHERE clause_uuid IN (
            SELECT c.clause_uuid
            FROM {clauses_table} c
            WHERE c.section_uuid IN ({stale_sections})
        )
        """
    )
    delete_clauses_sql = text(
        f"""
        DELETE FROM {clauses_table}
        WHERE section_uuid IN ({stale_sections})
        """
    )
    delete_sections_sql = text(
        f"""
        DELETE FROM {sections_table}
        WHERE agreement_uuid = :agreement_uuid
          AND (xml_version IS NULL OR xml_version <> :xml_version)
        """
    )

    params = [
        {"agreement_uuid": agreement_uuid, "xml_version": xml_version}
        for agreement_uuid, xml_version in agreement_versions.items()
    ]
    deleted = 0
    for p in params:
        _ = conn.execute(delete_assignments_sql, p)
        _ = conn.execute(delete_clauses_sql, p)
        deleted += int(conn.execute(delete_sections_sql, p).rowcount or 0)
    return deleted


def replace_module_clauses(
    staged_clauses: Sequence[Mapping[str, object]],
    *,
    agreement_uuids: Sequence[str],
    module: str,
    schema: str,
    conn: Connection,
) -> None:
    if not agreement_uuids:
        return

    clauses_table = f"{schema}.clauses"
    assignments_table = f"{schema}.tax_clause_assignments"
    delete_assignments_sql = text(
        f"""
        DELETE a
        FROM {assignments_table} a
        JOIN {clauses_table} c
          ON c.clause_uuid = a.clause_uuid
        WHERE c.agreement_uuid IN :agreement_uuids
          AND c.module = :module
        """
    ).bindparams(bindparam("agreement_uuids", expanding=True))
    delete_clauses_sql = text(
        f"""
        DELETE FROM {clauses_table}
        WHERE agreement_uuid IN :agreement_uuids
          AND module = :module
        """
    ).bindparams(bindparam("agreement_uuids", expanding=True))
    insert_sql = text(
        f"""
        INSERT INTO {clauses_table} (
            clause_uuid,
            agreement_uuid,
            section_uuid,
            xml_version,
            module,
            clause_order,
            anchor_label,
            start_char,
            end_char,
            clause_text,
            source_method,
            context_type
        ) VALUES (
            :clause_uuid,
            :agreement_uuid,
            :section_uuid,
            :xml_version,
            :module,
            :clause_order,
            :anchor_label,
            :start_char,
            :end_char,
            :clause_text,
            :source_method,
            :context_type
        )
        """
    )

    params = {"agreement_uuids": tuple(agreement_uuids), "module": module}
    _ = conn.execute(delete_assignments_sql, params)
    _ = conn.execute(delete_clauses_sql, params)

    rows: list[Mapping[str, object]] = list(staged_clauses)
    for batch in _batches(rows):
        _ = conn.execute(insert_sql, batch)


def upsert_tax_clause_assignments(
    staged_assignments: Sequence[Mapping[str, object]],
    *,
    schema: str,
    conn: Connection,
) -> None:
    assignments_table = f"{schema}.tax_clause_assignments"
    upsert_sql = text(
        f"""
        INSERT INTO {assignments_table} (
            clause_uuid,
            standard_id,
            is_gold_label,
            model_name,
            assigned_at
        ) VALUES (
            :clause_uuid,
            :standard_id,
            :is_gold_label,
            :model_name,
            UTC_TIMESTAMP()
        )
        ON DUPLICATE KEY UPDATE
            is_gold_label = VALUES(is_gold_label),
            model_name = VALUES(model_name),
            assigned_at = UTC_TIMESTAMP()
        """
    )
    rows: list[Mapping[str, object]] = list(staged_assignments)
    for batch in _batches(rows):
        _ = conn.execute(upsert_sql, batch)
