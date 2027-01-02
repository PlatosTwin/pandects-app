"""Build XML verify requests and sort latest XML rows into the verify routes."""

import xml.etree.ElementTree as ET
from typing import Any, NamedTuple
from collections.abc import Iterable, Mapping, Sequence

from etl.domain.xml_hard_rules import (
    TAG_TREE_SKIP_TAGS,
    XML_REASON_TAG_TREE_RENDER_FAILURE,
    XML_REASON_XML_PARSE_FAILURE,
    XMLHardRuleViolation,
    extract_toc_section_sequences,
    find_hard_rule_violations,
)
from etl.utils.llm_models import XML_VERIFY_MODEL

# A JSON-shaped dict (request lines, reason rows) and a database row mapping.
_JsonDict = dict[str, Any]  # pyright: ignore[reportExplicitAny]
_DbRow = Mapping[str, Any]  # pyright: ignore[reportExplicitAny]

XML_VERIFY_INSTRUCTIONS = (
    "Validate an agreement XML tag tree and return JSON with key `status` only. "
    "Apply these hard rules exactly: "
    "1) Empty articles are allowed, but at most one article may have zero sections, "
    "excluding articles whose titles mark them as omitted, deleted, reserved, or ***. "
    "2) Within each article, sections must start at 1 and be strictly sequential with no gaps, "
    "unless the XML's own tableOfContents shows the same local section-number jump or the "
    "expected/skipped section number is absent from the body text and titles. "
    "3) Every section title must begin with a valid section number prefix in one of these forms: "
    "`Section A.B ...`, `Sections A.B ...`, `SECTION A.B ...`, `A.B ...`, or `3A.B ...`; "
    "titles that do not match this are invalid. "
    "4) In `<body>`, the first structural child must be an `<article>`, and the first article must be Article I/1. "
    "If any hard rule fails, return status='invalid'. "
    "If all hard rules pass and structure is coherent, return status='verified'. "
    "If still unclear, return status=null."
)


def _render_tag_tree_from_root(root: ET.Element) -> str:
    lines: list[str] = []

    def _walk(elem: ET.Element, indent: int) -> None:
        attrs: list[str] = []
        for key in ("title", "order", "standardId"):
            if key in elem.attrib:
                attrs.append(f'{key}="{elem.attrib[key]}"')
        attr_str = " " + " ".join(attrs) if attrs else ""
        lines.append("    " * indent + f"{elem.tag}{attr_str}")
        for child in elem:
            if child.tag not in TAG_TREE_SKIP_TAGS:
                _walk(child, indent + 1)

    _walk(root, indent=0)
    return "\n".join(lines)


def _build_xml_verify_toc_context(root: ET.Element) -> str | None:
    toc_sequences = extract_toc_section_sequences(root)
    if not toc_sequences:
        return None
    lines: list[str] = []
    for article_num in sorted(toc_sequences):
        sequence = toc_sequences[article_num]
        if not sequence:
            continue
        numbering = ", ".join(f"{article_num}.{section_num}" for section_num in sequence)
        lines.append(f"Article {article_num}: {numbering}")
    if not lines:
        return None
    return "XML tableOfContents numbering:\n" + "\n".join(lines)


def _build_xml_verify_batch_request_body(
    *,
    custom_id: str,
    tag_tree: str,
    model: str,
    toc_context: str | None = None,
) -> _JsonDict:
    schema: _JsonDict = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "status": {
                "anyOf": [
                    {"type": "string", "enum": ["verified", "invalid"]},
                    {"type": "null"},
                ]
            }
        },
        "required": ["status"],
    }
    input_text = f"XML tag tree:\n{tag_tree}"
    if toc_context is not None and toc_context.strip():
        input_text += f"\n\n{toc_context.strip()}"
    body: _JsonDict = {
        "model": model,
        "instructions": XML_VERIFY_INSTRUCTIONS,
        "input": input_text,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "xml_tree_validation",
                "strict": True,
                "schema": schema,
            }
        },
    }
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/responses",
        "body": body,
    }


def _violations_to_reason_rows(violations: Sequence[XMLHardRuleViolation]) -> list[_JsonDict]:
    """One reason row per violation and page, or one row with no page."""
    reason_rows: list[_JsonDict] = []
    for violation in violations:
        if violation.page_uuids:
            for page_uuid in violation.page_uuids:
                reason_rows.append(
                    {
                        "reason_code": violation.reason_code,
                        "reason_detail": violation.reason_detail,
                        "page_uuid": page_uuid,
                    }
                )
        else:
            reason_rows.append(
                {
                    "reason_code": violation.reason_code,
                    "reason_detail": violation.reason_detail,
                    "page_uuid": None,
                }
            )
    return reason_rows


class _VerifyRoutes(NamedTuple):
    lines: list[_JsonDict]
    direct_verify_rows: list[tuple[str, int]]
    hard_invalid_rows: list[_JsonDict]


def _hard_invalid_row(agreement_uuid: str, version: int, reason_rows: list[_JsonDict]) -> _JsonDict:
    return {"agreement_uuid": agreement_uuid, "version": version, "reason_rows": reason_rows}


def _classify_rows_for_verify(
    rows: Iterable[_DbRow],
    *,
    llm_verification_enabled: bool,
    include_toc_context: bool,
) -> _VerifyRoutes:
    """Sort latest XML rows into hard-rule invalid, directly verified, and model requests.

    A row that fails to parse, fails a hard rule, or fails to render its tag tree is
    hard-rule invalid. With LLM verification off, every other row is verified
    directly. With it on, every other row becomes one batch request line.
    """
    lines: list[_JsonDict] = []
    direct_verify_rows: list[tuple[str, int]] = []
    hard_invalid_rows: list[_JsonDict] = []
    for row in rows:
        agreement_uuid = str(row["agreement_uuid"])  # pyright: ignore[reportAny]
        version = int(row["version"])  # pyright: ignore[reportAny]
        xml_text = row["xml"]  # pyright: ignore[reportAny]
        try:
            root = ET.fromstring(str(xml_text))  # pyright: ignore[reportAny]
        except Exception as e:
            hard_invalid_rows.append(
                _hard_invalid_row(
                    agreement_uuid,
                    version,
                    [
                        {
                            "reason_code": XML_REASON_XML_PARSE_FAILURE,
                            "reason_detail": f"XML parse failure: {e}",
                            "page_uuid": None,
                        }
                    ],
                )
            )
            continue

        hard_rule_violations = find_hard_rule_violations(root)
        if hard_rule_violations:
            hard_invalid_rows.append(
                _hard_invalid_row(agreement_uuid, version, _violations_to_reason_rows(hard_rule_violations))
            )
            continue

        if not llm_verification_enabled:
            direct_verify_rows.append((agreement_uuid, version))
            continue

        try:
            tag_tree = _render_tag_tree_from_root(root)
        except Exception as e:
            hard_invalid_rows.append(
                _hard_invalid_row(
                    agreement_uuid,
                    version,
                    [
                        {
                            "reason_code": XML_REASON_TAG_TREE_RENDER_FAILURE,
                            "reason_detail": f"Tag tree render failure: {e}",
                            "page_uuid": None,
                        }
                    ],
                )
            )
            continue

        lines.append(
            _build_xml_verify_batch_request_body(
                custom_id=f"{agreement_uuid}|{version}",
                tag_tree=tag_tree,
                model=XML_VERIFY_MODEL,
                toc_context=_build_xml_verify_toc_context(root) if include_toc_context else None,
            )
        )
    return _VerifyRoutes(lines, direct_verify_rows, hard_invalid_rows)
