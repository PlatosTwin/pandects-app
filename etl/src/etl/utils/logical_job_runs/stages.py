"""Managed jobs, their stage order, and the completed-stage list stored with a logical run."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false

from __future__ import annotations

import json
from typing import Any


MANAGED_LOGICAL_JOB_NAMES = {
    "regular_ingest",
    "ingestion_cleanup_a",
    "ingestion_cleanup_b",
    "ingestion_cleanup_c",
    "ingestion_cleanup_d",
}


MANAGED_JOB_STAGE_SEQUENCE: dict[str, tuple[str, ...]] = {
    "regular_ingest": (
        "regular_ingest_staging",
        "regular_ingest_pre_processing",
        "regular_ingest_tagging",
        "regular_ingest_build_xml",
        "regular_ingest_verify_xml",
        "regular_ingest_ai_repair_enqueue",
        "regular_ingest_ai_repair_poll",
        "regular_ingest_reconcile_tags",
        "regular_ingest_post_repair_build_xml",
        "regular_ingest_post_repair_verify_xml",
        "regular_ingest_sections_from_fresh_xml",
        "regular_ingest_sections_from_repair_xml",
        "regular_ingest_taxonomy_llm",
        "regular_ingest_tax_module",
        "regular_ingest_taxonomy_gold_backfill",
        "regular_ingest_tx_metadata_offline",
        "regular_ingest_tx_metadata_web_search",
    ),
    "ingestion_cleanup_a": (
        "ingestion_cleanup_a_tagging",
        "ingestion_cleanup_a_build_xml",
        "ingestion_cleanup_a_verify_xml",
        "ingestion_cleanup_a_sections_from_fresh_xml",
        "ingestion_cleanup_a_ai_repair_enqueue",
        "ingestion_cleanup_a_ai_repair_poll",
        "ingestion_cleanup_a_reconcile_tags",
        "ingestion_cleanup_a_post_repair_build_xml",
        "ingestion_cleanup_a_post_repair_verify_xml",
        "ingestion_cleanup_a_sections_from_repair_xml",
        "ingestion_cleanup_a_taxonomy_llm",
        "ingestion_cleanup_a_tax_module",
        "ingestion_cleanup_a_taxonomy_gold_backfill",
        "ingestion_cleanup_a_tx_metadata_offline",
        "ingestion_cleanup_a_tx_metadata_web_search",
    ),
    "ingestion_cleanup_b": (
        "ingestion_cleanup_b_ai_repair_enqueue",
        "ingestion_cleanup_b_ai_repair_poll",
        "ingestion_cleanup_b_reconcile_tags",
        "ingestion_cleanup_b_post_repair_build_xml",
        "ingestion_cleanup_b_post_repair_verify_xml",
        "ingestion_cleanup_b_sections_from_repair_xml",
        "ingestion_cleanup_b_taxonomy_llm",
        "ingestion_cleanup_b_tax_module",
        "ingestion_cleanup_b_taxonomy_gold_backfill",
        "ingestion_cleanup_b_tx_metadata_offline",
        "ingestion_cleanup_b_tx_metadata_web_search",
    ),
    "ingestion_cleanup_c": (
        "ingestion_cleanup_c_build_xml",
        "ingestion_cleanup_c_verify_xml",
        "ingestion_cleanup_c_sections",
        "ingestion_cleanup_c_taxonomy_llm",
        "ingestion_cleanup_c_tax_module",
        "ingestion_cleanup_c_taxonomy_gold_backfill",
        "ingestion_cleanup_c_tx_metadata_offline",
        "ingestion_cleanup_c_tx_metadata_web_search",
    ),
    "ingestion_cleanup_d": (
        "ingestion_cleanup_d_sections",
        "ingestion_cleanup_d_taxonomy_llm",
        "ingestion_cleanup_d_tax_module",
        "ingestion_cleanup_d_taxonomy_gold_backfill",
        "ingestion_cleanup_d_tx_metadata_offline",
        "ingestion_cleanup_d_tx_metadata_web_search",
    ),
}


def normalize_managed_stage_name(stage_name: str | None) -> str | None:
    if not stage_name:
        return None
    tokens = [token for token in str(stage_name).split("_") if token]
    while tokens and tokens[0].isdigit():
        _ = tokens.pop(0)
    if not tokens:
        return None
    normalized = "_".join(tokens)
    if normalized.endswith("_asset"):
        normalized = normalized[: -len("_asset")]
    return normalized or None


def _stage_index(job_name: str, stage_name: str | None) -> int:
    stage_sequence = MANAGED_JOB_STAGE_SEQUENCE.get(job_name)
    normalized = normalize_managed_stage_name(stage_name)
    if stage_sequence is None or normalized not in stage_sequence:
        return -1
    return stage_sequence.index(normalized)


def _stage_sort_key(job_name: str, stage_name: str) -> tuple[int, str]:
    return (_stage_index(job_name, stage_name), stage_name)


def _infer_completed_stages_from_current_stage(job_name: str, current_stage: str | None) -> list[str]:
    normalized_stage = normalize_managed_stage_name(current_stage)
    stage_sequence = MANAGED_JOB_STAGE_SEQUENCE.get(job_name)
    if normalized_stage is None or stage_sequence is None or normalized_stage not in stage_sequence:
        return []
    stage_idx = stage_sequence.index(normalized_stage)
    return list(stage_sequence[: stage_idx + 1])


def _decode_completed_stages(
    *,
    job_name: str,
    raw_value: Any,
    current_stage: str | None,
) -> list[str]:
    if isinstance(raw_value, str) and raw_value.strip():
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            normalized = {
                stage_name
                for item in parsed
                for stage_name in [normalize_managed_stage_name(str(item))]
                if stage_name
            }
            return sorted(normalized, key=lambda stage_name: _stage_sort_key(job_name, stage_name))
    return _infer_completed_stages_from_current_stage(job_name, current_stage)


def _encode_completed_stages(job_name: str, completed_stages: set[str]) -> str:
    normalized: set[str] = set()
    for stage_name in completed_stages:
        normalized_stage = normalize_managed_stage_name(stage_name)
        if normalized_stage:
            normalized.add(normalized_stage)
    return json.dumps(sorted(normalized, key=lambda stage_name: _stage_sort_key(job_name, stage_name)))


def _highest_completed_stage(job_name: str, completed_stages: set[str]) -> str | None:
    if not completed_stages:
        return None
    return sorted(completed_stages, key=lambda stage_name: _stage_sort_key(job_name, stage_name))[-1]
