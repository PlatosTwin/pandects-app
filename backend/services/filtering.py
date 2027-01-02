"""Shared SQL filter builders for agreement-level metadata.

Every search surface (REST and MCP) filters on the same agreement metadata --
filing-date windows, price buckets, deal attributes, counsel, PE flags. Those
columns exist under identical names on both the ``agreements`` table and the
denormalized ``latest_sections_search`` table, so a single implementation,
``apply_agreement_filters``, serves both: callers pass whichever model the
query is built on as ``cols``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any, Protocol, cast

from sqlalchemy import (
    Float,
    Integer,
    Numeric,
    and_,
    cast as sql_cast,
    func,
    not_,
    or_,
    select,
    true,
)
from sqlalchemy.sql.elements import ColumnElement


_TRANSACTION_PRICE_BUCKETS: dict[str, tuple[Decimal, Decimal | None]] = {
    "0 - 100M": (Decimal("0"), Decimal("100000000")),
    "100M - 250M": (Decimal("100000000"), Decimal("250000000")),
    "250M - 500M": (Decimal("250000000"), Decimal("500000000")),
    "500M - 750M": (Decimal("500000000"), Decimal("750000000")),
    "750M - 1B": (Decimal("750000000"), Decimal("1000000000")),
    "1B - 2B": (Decimal("1000000000"), Decimal("2000000000")),
    "2B - 5B": (Decimal("2000000000"), Decimal("5000000000")),
    "5B - 10B": (Decimal("5000000000"), Decimal("10000000000")),
    "10B - 20B": (Decimal("10000000000"), Decimal("20000000000")),
    "20B+": (Decimal("20000000000"), None),
}
# The canonical price-bucket labels, in ascending order. Every price filter
# (`transaction_price_total` / `_stock` / `_cash` / `_assets` / `_rollover` /
# `_buyer_owned`) accepts only these.
TRANSACTION_PRICE_BUCKETS: tuple[str, ...] = tuple(_TRANSACTION_PRICE_BUCKETS)


_NUMERIC_SQL_TYPES = (Float, Integer, Numeric)


def numeric_transaction_price(column: Any) -> Any:
    column_type = getattr(column, "type", None)
    # The price columns are DECIMAL(18,2) in MariaDB. Reflected, they are Numeric and
    # compare bare. Under SKIP_MAIN_DB_REFLECTION the static models declare TEXT, so
    # this CASTs; SQLAlchemy's MySQL compiler drops a CAST to FLOAT (with an
    # SAWarning), so MariaDB still gets a bare, index-backed `col >= n AND col < m`
    # range (idx_lss_txn_price_*). The CAST only takes effect on SQLite, where a
    # TEXT-affinity column would otherwise compare as text.
    return (
        column
        if isinstance(column_type, _NUMERIC_SQL_TYPES)
        else sql_cast(column, Float)
    )


def build_transaction_price_bucket_filter(
    column: Any,
    selected_buckets: Iterable[str],
) -> ColumnElement[bool] | None:
    predicates: list[ColumnElement[bool]] = []
    numeric_column = numeric_transaction_price(column)
    for bucket in selected_buckets:
        bounds = _TRANSACTION_PRICE_BUCKETS.get(bucket)
        if bounds is None:
            continue
        lower_bound, upper_bound = bounds
        if upper_bound is None:
            predicates.append(numeric_column >= lower_bound)
        else:
            predicates.append(
                and_(numeric_column >= lower_bound, numeric_column < upper_bound)
            )

    if not predicates:
        return None

    return or_(*predicates)


def build_canonical_counsel_agreement_uuid_subquery(
    *,
    side: str,
    canonical_names: Iterable[str],
    agreement_counsel: Any,
    counsel: Any,
) -> Any | None:
    selected_names = [value for value in canonical_names if value]
    if not selected_names:
        return None

    return (
        select(agreement_counsel.agreement_uuid)
        .join(counsel, counsel.counsel_id == agreement_counsel.counsel_id)
        .where(
            agreement_counsel.side == side,
            counsel.canonical_name.in_(selected_names),
        )
        .distinct()
    )


def build_any_counsel_agreement_uuid_subquery(
    *,
    canonical_names: Iterable[str],
    agreement_counsel: Any,
    counsel: Any,
) -> Any | None:
    """Match agreements where the firm appears on either side (target or acquirer)."""
    selected_names = [value for value in canonical_names if value]
    if not selected_names:
        return None

    return (
        select(agreement_counsel.agreement_uuid)
        .join(counsel, counsel.counsel_id == agreement_counsel.counsel_id)
        .where(counsel.canonical_name.in_(selected_names))
        .distinct()
    )


class _PublicEligibleAgreementModel(Protocol):
    __table__: Any
    agreement_uuid: Any
    verified: Any


def agreement_is_public_eligible_expr(
    agreements: _PublicEligibleAgreementModel,
) -> ColumnElement[bool]:
    """Use the same agreement exclusions as the ETL summaries."""
    columns = agreements.__table__.c
    status = columns.get("status")
    valid = func.coalesce(func.lower(status), "") != "invalid" if status is not None else true()
    gated = columns.get("gated")
    if gated is None:
        return valid
    return and_(valid, or_(func.coalesce(gated, 0) != 1, func.coalesce(agreements.verified, 0) == 1))


def join_indexed_label_sections(query: Any, labels: Any, latest: Any, *, isouter: bool = False) -> Any:
    """Match a label only if the index still has that section under the same owner."""
    query = query.join(
        latest,
        (latest.section_uuid == labels.section_uuid)
        & (latest.agreement_uuid == labels.agreement_uuid),
        isouter=isouter,
    )
    # InnoDB stores the section primary key in the agreement index. It covers
    # both join keys and avoids a wide search-table row read per label.
    if any(idx.name == "idx_lss_agreement" for idx in latest.__table__.indexes):
        query = query.with_hint(latest, "FORCE INDEX (idx_lss_agreement)", dialect_name="mysql")
    return query


def ineligible_agreement_uuids_query(
    agreement_uuid_column: Any,
    agreements: _PublicEligibleAgreementModel,
) -> Any:
    """Probe for unserved agreements still present in the section or label index.

    Keep the XML join out of section counts. Checking each candidate section
    against a subquery prevents covering-index counts in MariaDB.
    """
    # Request schemas also import the filter constants before database setup.
    from backend.models.main_db import XML, agreement_latest_xml_join_condition

    # DISTINCT keeps this list a separate step. Without it, MariaDB merges the two
    # queries and looks up almost every agreement in the index, not only these few.
    unserved = (
        select(agreements.agreement_uuid)
        .outerjoin(XML, agreement_latest_xml_join_condition())
        .where(or_(not_(agreement_is_public_eligible_expr(agreements)), XML.agreement_uuid.is_(None)))
        .distinct()
        .subquery("unserved")
    )
    # For EXISTS, MariaDB reads the entire section index first. A single-row
    # lookup stops at the first match for each agreement.
    indexed = (
        select(agreement_uuid_column)
        .where(agreement_uuid_column == unserved.c.agreement_uuid)
        .limit(1)
        .correlate(unserved)
        .scalar_subquery()
    )
    return select(unserved.c.agreement_uuid).where(indexed.is_not(None))


def is_filing_year_query(query: str) -> bool:
    """Only four digits select a year. A shorter prefix can start a company name."""
    return len(query) == 4 and query.isdecimal()


def escape_like_literal(query: str) -> str:
    """Escape a name for LIKE ... ESCAPE '!' before adding the search wildcards."""
    return query.replace("!", "!!").replace("%", "!%").replace("_", "!_")


def pe_flag_values(values: Iterable[object]) -> list[int]:
    """Map the public ``"true"``/``"false"`` PE filter values to stored 1/0 flags."""
    mapped: list[int] = []
    for value in values:
        if value == "true":
            mapped.append(1)
        elif value == "false":
            mapped.append(0)
    return mapped


# List filters, keyed by both the request argument and the column name.
AGREEMENT_LIST_FILTER_FIELDS: tuple[str, ...] = (
    "target",
    "acquirer",
    "transaction_consideration",
    "target_type",
    "acquirer_type",
    "target_industry",
    "acquirer_industry",
    "deal_status",
    "attitude",
    "deal_type",
    "purpose",
)
# NAICS codes. A sector code here also matches its subsectors (``industry_code_filter``).
INDUSTRY_FILTER_FIELDS: tuple[str, ...] = ("target_industry", "acquirer_industry")
AGREEMENT_PRICE_FILTER_FIELDS: tuple[str, ...] = (
    "transaction_price_total",
    "transaction_price_stock",
    "transaction_price_cash",
    "transaction_price_assets",
    "transaction_price_rollover",
    "transaction_price_buyer_owned",
)
AGREEMENT_PE_FILTER_FIELDS: tuple[str, ...] = ("target_pe", "acquirer_pe")
AGREEMENT_RANGE_FILTER_FIELDS: tuple[str, ...] = (
    "year_min",
    "year_max",
    "filed_after",
    "filed_before",
)


def is_sector_code(value: str) -> bool:
    return len(value) == 2 and value.isdecimal()


def industry_code_filter(column: Any, codes: Iterable[str]) -> ColumnElement[bool]:
    """Match NAICS codes. A two-digit sector code also matches each code under it.

    Agreements store the subsector (``621``), and the catalogs list the sectors
    (``62``) first. Every code under a sector starts with the sector's two digits.
    """
    requested = list(codes)
    exact = [code for code in requested if not is_sector_code(code)]
    # A prefix LIKE keeps the index range that IN had.
    sectors = [column.like(f"{code}%") for code in requested if is_sector_code(code)]
    return or_(*([column.in_(exact)] if exact else []), *sectors)


def _list_arg(args: Mapping[str, object], key: str) -> list[Any]:
    value = args.get(key)
    if isinstance(value, (list, tuple)):
        return list(cast(Iterable[Any], value))
    return []


def _str_arg(args: Mapping[str, object], key: str) -> str | None:
    value = args.get(key)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def agreement_filter_predicates(
    cols: Any,
    args: Mapping[str, object],
    *,
    agreement_counsel: Any,
    counsel: Any,
) -> list[ColumnElement[bool]]:
    """Predicates for every agreement-metadata filter present in ``args``.

    ``cols`` is the model the query is built on -- ``Agreements`` or
    ``LatestSectionsSearch`` -- since both expose these columns by the same names.
    Keys a route's schema does not define are simply absent from ``args`` and
    contribute nothing, so one implementation serves every surface:

    - ``year``: any of the listed filing years.
    - ``year_min`` / ``year_max``: inclusive filing-year bounds.
    - ``filed_after`` (inclusive) / ``filed_before`` (exclusive): ISO dates.
    - list filters (``target``, ``deal_type``, ...): exact match on any value.
    - ``target_industry`` / ``acquirer_industry``: any of the NAICS codes. A two-digit
      sector code also matches its subsectors.
    - price buckets: any of the named buckets. The request schemas reject names
      outside ``TRANSACTION_PRICE_BUCKETS``; one that still reaches here is ignored.
    - ``target_counsel`` / ``acquirer_counsel``: canonical firm on that side;
      ``any_counsel``: canonical firm on either side.
    - ``target_pe`` / ``acquirer_pe``: ``"true"``/``"false"``.
    - ``agreement_uuid``: one agreement.

    Section-scoped filters (``section_uuid``, ``standard_id``) depend on the table and
    stay with the caller.
    """
    predicates: list[ColumnElement[bool]] = []

    years = [year for year in _list_arg(args, "year") if isinstance(year, int)]
    if years:
        predicates.append(
            or_(
                *(
                    and_(
                        cols.filing_date >= f"{year:04d}-01-01",
                        cols.filing_date < f"{year + 1:04d}-01-01",
                    )
                    for year in years
                )
            )
        )

    year_min = args.get("year_min")
    if isinstance(year_min, int):
        predicates.append(cols.filing_date >= f"{year_min:04d}-01-01")
    year_max = args.get("year_max")
    if isinstance(year_max, int):
        predicates.append(cols.filing_date < f"{year_max + 1:04d}-01-01")
    filed_after = _str_arg(args, "filed_after")
    if filed_after is not None:
        predicates.append(cols.filing_date >= filed_after)
    filed_before = _str_arg(args, "filed_before")
    if filed_before is not None:
        predicates.append(cols.filing_date < filed_before)

    for field_name in ("target", "acquirer"):
        values = _list_arg(args, field_name)
        if values:
            predicates.append(getattr(cols, field_name).in_(values))

    for field_name in AGREEMENT_PRICE_FILTER_FIELDS:
        bucket_filter = build_transaction_price_bucket_filter(
            getattr(cols, field_name),
            [value for value in _list_arg(args, field_name) if isinstance(value, str)],
        )
        if bucket_filter is not None:
            predicates.append(bucket_filter)

    for field_name in ("transaction_consideration", "target_type", "acquirer_type"):
        values = _list_arg(args, field_name)
        if values:
            predicates.append(getattr(cols, field_name).in_(values))

    for side in ("target", "acquirer"):
        counsel_subquery = build_canonical_counsel_agreement_uuid_subquery(
            side=side,
            canonical_names=_list_arg(args, f"{side}_counsel"),
            agreement_counsel=agreement_counsel,
            counsel=counsel,
        )
        if counsel_subquery is not None:
            predicates.append(cols.agreement_uuid.in_(counsel_subquery))
    any_counsel_subquery = build_any_counsel_agreement_uuid_subquery(
        canonical_names=_list_arg(args, "any_counsel"),
        agreement_counsel=agreement_counsel,
        counsel=counsel,
    )
    if any_counsel_subquery is not None:
        predicates.append(cols.agreement_uuid.in_(any_counsel_subquery))

    for field_name in INDUSTRY_FILTER_FIELDS:
        values = _list_arg(args, field_name)
        if values:
            predicates.append(industry_code_filter(getattr(cols, field_name), values))

    for field_name in ("deal_status", "attitude", "deal_type", "purpose"):
        values = _list_arg(args, field_name)
        if values:
            predicates.append(getattr(cols, field_name).in_(values))

    for field_name in AGREEMENT_PE_FILTER_FIELDS:
        flags = pe_flag_values(_list_arg(args, field_name))
        if flags:
            predicates.append(getattr(cols, field_name).in_(flags))

    agreement_uuid = _str_arg(args, "agreement_uuid")
    if agreement_uuid is not None:
        predicates.append(cols.agreement_uuid == agreement_uuid)

    return predicates


def apply_agreement_filters(
    query: Any,
    cols: Any,
    args: Mapping[str, object],
    *,
    agreement_counsel: Any,
    counsel: Any,
) -> Any:
    """Apply every agreement-metadata filter in ``args`` to ``query``.

    See ``agreement_filter_predicates`` for the semantics of each argument.
    """
    for predicate in agreement_filter_predicates(
        cols,
        args,
        agreement_counsel=agreement_counsel,
        counsel=counsel,
    ):
        query = query.filter(predicate)
    return query


def has_agreement_filters(args: Mapping[str, object]) -> bool:
    """True when ``args`` carries any filter ``apply_agreement_filters`` would apply."""
    list_fields = (
        "year",
        *AGREEMENT_LIST_FILTER_FIELDS,
        *AGREEMENT_PRICE_FILTER_FIELDS,
        *AGREEMENT_PE_FILTER_FIELDS,
        "target_counsel",
        "acquirer_counsel",
        "any_counsel",
    )
    for field_name in list_fields:
        if _list_arg(args, field_name):
            return True
    if isinstance(args.get("year_min"), int) or isinstance(args.get("year_max"), int):
        return True
    return any(
        _str_arg(args, key) is not None
        for key in ("filed_after", "filed_before", "agreement_uuid")
    )


__all__ = [
    "AGREEMENT_LIST_FILTER_FIELDS",
    "AGREEMENT_PE_FILTER_FIELDS",
    "AGREEMENT_PRICE_FILTER_FIELDS",
    "TRANSACTION_PRICE_BUCKETS",
    "AGREEMENT_RANGE_FILTER_FIELDS",
    "INDUSTRY_FILTER_FIELDS",
    "agreement_filter_predicates",
    "agreement_is_public_eligible_expr",
    "apply_agreement_filters",
    "build_any_counsel_agreement_uuid_subquery",
    "build_canonical_counsel_agreement_uuid_subquery",
    "build_transaction_price_bucket_filter",
    "escape_like_literal",
    "has_agreement_filters",
    "ineligible_agreement_uuids_query",
    "industry_code_filter",
    "is_filing_year_query",
    "is_sector_code",
    "join_indexed_label_sections",
    "numeric_transaction_price",
    "pe_flag_values",
]
