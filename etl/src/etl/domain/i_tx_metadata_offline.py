# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
"""Offline transaction metadata and counsel: request bodies, response parsing and update params."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from etl.domain.i_tx_metadata_schema import (
    DEAL_TYPE_ALLOWED,
    TX_METADATA_OFFLINE_COUNSEL_INSTRUCTIONS,
    TX_METADATA_OFFLINE_INSTRUCTIONS,
    json_schema_offline_counsel,
    json_schema_offline_metadata,
)


def build_offline_tx_metadata_request_body(
    agreement_uuid: str,
    concatenated_page_text: str,
    *,
    model: str = "gpt-5.4-mini",
) -> Dict[str, Any]:
    """Build request body for offline extraction (one agreement). No tools; JSON output."""
    schema = json_schema_offline_metadata()
    return {
        "custom_id": agreement_uuid,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "instructions": TX_METADATA_OFFLINE_INSTRUCTIONS,
            "input": [{"role": "user", "content": concatenated_page_text}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "offline_tx_metadata",
                    "strict": True,
                    "schema": schema,
                }
            },
        },
    }


def parse_offline_tx_metadata_response_text(raw_text: str) -> Dict[str, Any]:
    obj = json.loads(raw_text)
    if not isinstance(obj, dict):
        raise ValueError("Response JSON is not an object.")
    for key in ("target", "acquirer", "deal_type"):
        if key not in obj:
            raise ValueError(f"Missing required key in response JSON: {key!r}.")
    target = obj.get("target")
    acquirer = obj.get("acquirer")
    deal_type_raw = obj.get("deal_type")
    if target is not None and not isinstance(target, str):
        raise TypeError("target must be a string or null.")
    if acquirer is not None and not isinstance(acquirer, str):
        raise TypeError("acquirer must be a string or null.")
    return {
        "target": target if (isinstance(target, str) and target.strip()) else None,
        "acquirer": acquirer if (isinstance(acquirer, str) and acquirer.strip()) else None,
        "deal_type": _validate_nullable_enum_standalone(
            deal_type_raw, field_name="deal_type", allowed=DEAL_TYPE_ALLOWED
        ),
    }


def _validate_nullable_enum_standalone(
    v: object | None, *, field_name: str, allowed: tuple[str, ...]
) -> Optional[str]:
    if v is None:
        return None
    if not isinstance(v, str):
        raise TypeError(f"{field_name} must be a string or null.")
    if v not in allowed:
        raise TypeError(f"{field_name} must be one of {allowed} or null.")
    return v


def build_offline_update_params(
    *, agreement_uuid: str, parsed: Dict[str, Any]
) -> Dict[str, Any]:
    """Params for UPDATE agreements SET target, acquirer, deal_type only."""
    target = parsed.get("target")
    acquirer = parsed.get("acquirer")
    deal_type = parsed.get("deal_type")
    if target is not None and not isinstance(target, str):
        raise TypeError("target must be a string or null.")
    if acquirer is not None and not isinstance(acquirer, str):
        raise TypeError("acquirer must be a string or null.")
    deal_type = _validate_nullable_enum_standalone(
        deal_type, field_name="deal_type", allowed=DEAL_TYPE_ALLOWED
    )
    return {
        "uuid": agreement_uuid,
        "target": target or None,
        "acquirer": acquirer or None,
        "deal_type": deal_type,
    }


def build_offline_counsel_request_body(
    agreement_uuid: str,
    *,
    section_text: str,
    target_name: str,
    acquirer_name: str,
    model: str = "gpt-5.4-mini",
) -> Dict[str, Any]:
    """Build request body for counsel extraction from the counsel section."""
    schema = json_schema_offline_counsel()
    prompt = (
        f"Target name: {target_name}\n"
        f"Acquirer name: {acquirer_name}\n\n"
        "Counsel section text:\n"
        f"{section_text}"
    )
    return {
        "custom_id": agreement_uuid,
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": model,
            "instructions": TX_METADATA_OFFLINE_COUNSEL_INSTRUCTIONS,
            "input": [{"role": "user", "content": prompt}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "offline_tx_counsel",
                    "strict": True,
                    "schema": schema,
                }
            },
        },
    }


def parse_offline_counsel_response_text(raw_text: str) -> Dict[str, Any]:
    obj = json.loads(raw_text)
    if not isinstance(obj, dict):
        raise ValueError("Response JSON is not an object.")
    for key in ("target_counsel", "acquirer_counsel"):
        if key not in obj:
            raise ValueError(f"Missing required key in response JSON: {key!r}.")
        if obj[key] is not None and not isinstance(obj[key], str):
            raise TypeError(f"{key} must be a string or null.")
    target_counsel_raw = obj.get("target_counsel")
    acquirer_counsel_raw = obj.get("acquirer_counsel")
    target_counsel = (
        target_counsel_raw.strip() if isinstance(target_counsel_raw, str) and target_counsel_raw.strip() else None
    )
    acquirer_counsel = (
        acquirer_counsel_raw.strip()
        if isinstance(acquirer_counsel_raw, str) and acquirer_counsel_raw.strip()
        else None
    )
    return {
        "target_counsel": target_counsel,
        "acquirer_counsel": acquirer_counsel,
    }


def build_offline_counsel_update_params(
    *,
    agreement_uuid: str,
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    target_counsel = parsed.get("target_counsel")
    acquirer_counsel = parsed.get("acquirer_counsel")
    if target_counsel is not None and not isinstance(target_counsel, str):
        raise TypeError("target_counsel must be a string or null.")
    if acquirer_counsel is not None and not isinstance(acquirer_counsel, str):
        raise TypeError("acquirer_counsel must be a string or null.")
    return {
        "uuid": agreement_uuid,
        "target_counsel": target_counsel or None,
        "acquirer_counsel": acquirer_counsel or None,
    }
