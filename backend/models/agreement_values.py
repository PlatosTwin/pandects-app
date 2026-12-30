"""The values of the ENUM columns of `agreements`, in database order.

The static tables in ``main_db.py`` declare these columns as TEXT, so the database is the
only other place with the lists. `test_openapi_spec.py` compares them with
`bulk/schema_docs/pandects.dbml`, which is generated from the live schema.
"""

AGREEMENT_ENUM_VALUES: dict[str, tuple[str, ...]] = {
    "transaction_consideration": ("stock", "cash", "assets", "mixed", "unknown"),
    "target_type": ("public", "private"),
    "acquirer_type": ("public", "private"),
    "deal_status": ("pending", "complete", "cancelled"),
    "attitude": ("friendly", "hostile", "unsolicited"),
    "deal_type": (
        "merger",
        "stock_acquisition",
        "asset_acquisition",
        "tender_offer",
        "membership_interest_purchase",
    ),
    "purpose": ("strategic", "financial"),
}
