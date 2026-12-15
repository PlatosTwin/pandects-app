"""Dagster assets, jobs and resources for the ETL pipeline.

File letters do not follow run order. The two-digit prefix of an asset
name is its stage number, and the number after the dash orders the assets
in that stage. A standalone asset and its regular_ingest copy often share
a number (`04-01_build_xml`, `04-01_regular_ingest_build_xml`).

    file                          prefixes  managed jobs
    a_staging_asset.py            01        regular_ingest
    b_pre_processing_asset.py     02        regular_ingest
    c_tagging_asset.py            03        regular_ingest, cleanup_a
    f_xml_asset.py                04        regular_ingest, cleanup_a, cleanup_c
    d_ai_repair_asset.py          05        regular_ingest, cleanup_a, cleanup_b
    e_reconcile_tags.py           05        regular_ingest, cleanup_a, cleanup_b
    f_xml_repair_cycle_asset.py   05        regular_ingest, cleanup_a, cleanup_b
    g_sections_asset.py           06        all five
    h_taxonomy_asset.py           07, 09    all five
    k_tax_module_asset.py         08        all five
    i_tx_metadata_asset.py        10        all five
    j_embed_sections_asset.py     11        none
    l_reader_index_asset.py       12        none
    gating_asset.py               99        none

"All five" means regular_ingest and ingestion_cleanup_a to _d. The 04 and
05 standalone assets also run in the xml_fresh_pipeline and
xml_repair_cycle_pipeline jobs. `jobs.py` defines every job.

Two assets share the prefix 05-10:
`05-10_ingestion_cleanup_a_post_repair_verify_xml` and
`05-10_ingestion_cleanup_b_ai_repair_enqueue_asset`. Asset keys are not
renamed, because they hold Dagster history and tests pin them.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false

