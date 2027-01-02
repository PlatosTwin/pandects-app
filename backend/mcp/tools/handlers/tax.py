"""The tax clause tools."""

from __future__ import annotations

from typing import cast

from flask import abort

from backend.auth.mcp_runtime import McpPrincipal
from backend.mcp.tools.args_schemas import (
    McpAgreementTaxClausesArgsSchema,
    McpSectionTaxClausesArgsSchema,
)
from backend.mcp.tools.dispatch import (
    McpToolResult,
    _require_scope,
    _validate_payload,
)
from backend.mcp.tools.shared import (
    _abort_invalid_argument,
    _attach_pandects_urls,
    replaced_taxonomy_id_note,
)
from backend.core.deps import AgreementsDeps
from backend.schemas.tax_clauses import (
    TaxClausesArgsPayload,
    TaxClausesArgsSchema,
)
from backend.services.taxonomy_service import (
    names_tax_representation,
    taxonomy_total_note,
)
from backend.services.tax_clauses_service import (
    TaxClausesServiceDeps,
    labeled_agreement_count,
    record_has_clause_labels,
    run_tax_clauses,
    tax_clause_count,
    tax_clause_rows,
    tax_record_is_served,
)
from backend.core.runtime_utils import pagination_metadata
from backend.core.ids import SECTION_ID_RE
from backend.mcp.tools.handlers.common import (
    _agreement_key,
    _check_search_rate_limit,
    _filter_value_notes,
    _partition_known_tax_standard_ids,
)


def _tax_interpretation(unrecognized: list[str]) -> dict[str, object] | None:
    """Explain why a filter with no recognized tax IDs yields an empty result."""
    if not unrecognized:
        return None
    clause_family_ids = [sid for sid in unrecognized if sid.startswith("ma.")]
    note = (
        f"Unrecognized tax_standard_id values match no clauses. Check {', '.join(unrecognized)}. "
        + "Use get_tax_clause_taxonomy or suggest_clause_families(taxonomy='tax_clauses') to obtain tax.* IDs."
        + replaced_taxonomy_id_note(unrecognized)
    )
    notes = [note]
    if clause_family_ids:
        notes.append(
            f"Use clause-family IDs ({', '.join(clause_family_ids)}) with search_sections or search_agreements."
        )
    return {"unrecognized_tax_standard_ids": unrecognized, "notes": notes}


def _tax_search_interpretation(
    *, tax_standard_ids: list[str], unrecognized: list[str]
) -> dict[str, object] | None:
    """The interpretation block of a corpus-wide search filtered by tax_standard_id."""
    if not tax_standard_ids:
        return None
    interpretation = _tax_interpretation(unrecognized) or {"notes": []}
    cast(list[str], interpretation["notes"]).append(taxonomy_total_note("tax_clauses"))
    return interpretation


def _search_tax_clauses(
    deps: TaxClausesServiceDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
    agreements_deps: AgreementsDeps,
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = cast(
        TaxClausesArgsPayload,
        cast(object, _validate_payload(TaxClausesArgsSchema(), payload)),
    )
    _check_search_rate_limit(principal)
    response = run_tax_clauses(deps, ctx=principal.access_context, parsed_args=parsed_args)
    results = cast(list[dict[str, object]], response.get("results", []))
    tax_standard_ids = [v for v in parsed_args["tax_standard_id"] if v]
    _, unrecognized_tax_standard_ids = _partition_known_tax_standard_ids(deps, tax_standard_ids)
    interpretation = _tax_search_interpretation(
        tax_standard_ids=tax_standard_ids,
        unrecognized=unrecognized_tax_standard_ids,
    )
    value_notes = _filter_value_notes(
        agreements_deps, cast(dict[str, object], cast(object, parsed_args))
    )
    if parsed_args["include_rep_warranty"] is None and not names_tax_representation(tax_standard_ids):
        value_notes.append(
            "Clauses inside representations and warranties are left out. "
            "Set include_rep_warranty to true to include them."
        )
    if parsed_args["count_mode"] == "exact":
        if "total_agreement_count" not in response:
            value_notes.append(
                "The count of agreements timed out, so total_agreement_count is missing. "
                "Add a filter such as a year to get it."
            )
        # A filter on one record has no share of agreements to report.
        if tax_standard_ids and not (parsed_args["section_uuid"] or parsed_args["clause_uuid"]):
            response["labeled_agreement_count"] = labeled_agreement_count(deps, parsed_args)
    if value_notes:
        interpretation = interpretation or {"notes": []}
        cast(list[str], interpretation["notes"]).extend(value_notes)
    if interpretation is not None:
        response["interpretation"] = interpretation
    # clause_uuid identifies the row; `id` is a verbatim copy of it, so MCP results
    # omit it, as search_sections omits its copy of section_uuid.
    for result in results:
        _ = result.pop("id", None)
    _attach_pandects_urls(results)
    return McpToolResult(
        text=f"Returned {len(results)} tax clause(s).",
        structured_content=response,
    )


_TAX_EXTRACTION_NOTES = {
    "found": "Tax-module clauses were extracted here.",
    "no_tax_clauses": (
        "This record was labeled, and no tax clauses were found; treat the empty result as "
        "a genuine absence of extracted tax provisions."
    ),
    "not_extracted": (
        "No extracted clauses of any module exist here, so clause extraction has likely "
        "not run for this record — the empty result is uninformative and does not confirm "
        "that the document lacks tax provisions."
    ),
}


def _tax_extraction_status(
    deps: AgreementsDeps,
    *,
    agreement_uuid: str | None = None,
    section_uuid: str | None = None,
    has_tax_clauses: bool,
) -> tuple[str, str]:
    """Classify an empty tax-clause result so callers can tell absence from non-coverage.

    An empty ``clauses`` list is ambiguous: the record may genuinely have no tax
    provisions, or clause extraction may simply never have run for it. One labeling
    pass assigns both the clause-family (``ma.*``) and the tax labels, so a
    clause-family label, or a non-tax clause, proves that it ran.
    """
    if has_tax_clauses:
        return "found", _TAX_EXTRACTION_NOTES["found"]
    was_labeled = record_has_clause_labels(
        deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid
    )
    status = "no_tax_clauses" if was_labeled else "not_extracted"
    return status, _TAX_EXTRACTION_NOTES[status]


def _get_agreement_tax_clauses(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = _validate_payload(McpAgreementTaxClausesArgsSchema(), payload)
    agreement_uuid = _agreement_key(cast(str, parsed_args["agreement_uuid"]).strip())
    if agreement_uuid == "":
        _abort_invalid_argument("Invalid agreement_uuid.")
    return _tax_clause_page(deps, parsed_args, agreement_uuid=agreement_uuid)


def _get_section_tax_clauses(
    deps: AgreementsDeps,
    *,
    principal: McpPrincipal,
    payload: dict[str, object],
) -> McpToolResult:
    _require_scope(principal, "agreements:read")
    parsed_args = _validate_payload(McpSectionTaxClausesArgsSchema(), payload)
    section_uuid = cast(str, parsed_args["section_uuid"]).strip().lower()
    if not SECTION_ID_RE.match(section_uuid):
        _abort_invalid_argument("Invalid section_uuid.")
    return _tax_clause_page(deps, parsed_args, section_uuid=section_uuid)


def _tax_clause_page(
    deps: AgreementsDeps,
    parsed_args: dict[str, object],
    *,
    agreement_uuid: str | None = None,
    section_uuid: str | None = None,
) -> McpToolResult:
    tax_standard_id = cast(list[str], parsed_args["tax_standard_id"])
    _, unrecognized = _partition_known_tax_standard_ids(deps, tax_standard_id)
    page = cast(int, parsed_args["page"])
    page_size = cast(int, parsed_args["page_size"])
    record = {"agreement_uuid": agreement_uuid} if agreement_uuid else {"section_uuid": section_uuid}
    clauses = tax_clause_rows(
        deps, **record, tax_standard_id=tax_standard_id, limit=page_size, offset=(page - 1) * page_size
    )
    _attach_pandects_urls(clauses)
    total = tax_clause_count(deps, **record, tax_standard_id=tax_standard_id)
    if total == 0 and not tax_record_is_served(deps, **record):
        abort(404)
    # Extraction describes the entire record, even for a filter that matches nothing.
    has_tax_clauses = total > 0
    if tax_standard_id and not has_tax_clauses:
        has_tax_clauses = tax_clause_count(
            deps, agreement_uuid=agreement_uuid, section_uuid=section_uuid
        ) > 0
    extraction_status, extraction_note = _tax_extraction_status(
        deps, **record, has_tax_clauses=has_tax_clauses
    )
    response = {
        **record,
        "clauses": clauses,
        "returned_count": len(clauses),
        "extraction_status": extraction_status,
        "extraction_note": extraction_note,
        **pagination_metadata(total_count=total, page=page, page_size=page_size),
    }
    interpretation = _tax_interpretation(unrecognized)
    if interpretation is not None:
        response["interpretation"] = interpretation
    label = f"agreement {agreement_uuid}" if agreement_uuid else f"section {section_uuid}"
    return McpToolResult(
        text=f"Returned {len(clauses)} of {total} tax clause(s) for {label}.",
        structured_content=response,
    )
