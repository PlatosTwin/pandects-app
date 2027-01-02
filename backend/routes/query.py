"""Catch filters copied from related endpoints without rejecting unrelated URL keys."""

from collections.abc import Mapping

from flask import abort, request

from backend.schemas.public_api import AgreementSearchArgsSchema, AgreementsBulkArgsSchema
from backend.schemas.sections import SectionsArgsSchema
from backend.schemas.tax_clauses import TaxClausesQueryArgsSchema

# Webargs discards unknown query keys. Keep tracking parameters harmless,
# but never let a filter from a neighboring search disappear silently.
_SEARCH_PARAMS = frozenset(
    name
    for schema in (SectionsArgsSchema, AgreementsBulkArgsSchema, AgreementSearchArgsSchema, TaxClausesQueryArgsSchema)
    for name in schema().fields
    # Response controls such as include_xml have historically been accepted
    # on searches without affecting the result set.
    if name not in {"include_xml", "include_dump", "count_mode"}
) | {"query", "sort_dir", "any_counsel", "q", "match"}
# Recognize alternate spellings to explain errors, never to apply filters implicitly.
_PARAM_BY_SPELLING = {name.replace("_", ""): name for name in _SEARCH_PARAMS}
_GUIDANCE = {
    "q": "Use text_query on /v1/sections or /v1/search/agreements.",
    "match": "Use text_match_mode on /v1/sections or /v1/search/agreements.",
    "any_counsel": "Use target_counsel or acquirer_counsel. Only MCP agreement tools support any_counsel.",
    "clause_uuid": "Use /v1/tax-clauses for individual clauses.",
    "include_rep_warranty": "Use /v1/tax-clauses for tax representations.",
    "text_match_mode": "Use /v1/sections or /v1/search/agreements for full-text search.",
}


def reject_unsupported_params(
    parsed: Mapping[str, object],
    *,
    alternative: str | None = None,
    **guidance: str,
) -> None:
    errors: list[str] = []
    for key in request.args:
        if key in parsed:
            # Webargs reads only the first value for scalar fields.
            if not isinstance(parsed[key], list) and len(set(request.args.getlist(key))) > 1:
                errors.append(f"{key}: Supply a single value for this parameter.")
            continue
        # Some client libraries send year[] or year[0]. Webargs reads only year.
        spelling = key.partition("[")[0].strip().lower().replace("_", "").replace("-", "")
        name = _PARAM_BY_SPELLING.get(spelling)
        if name is None:
            continue
        if name in parsed:
            hint = f"Use {name} without brackets." if "[" in key else f"Use {name}."
            if isinstance(parsed[name], list):
                hint += " For lists, repeat the parameter."
        else:
            hint = alternative or guidance.get(name) or _GUIDANCE.get(name, "Unsupported on this endpoint.")
        errors.append(f"{name}: {hint}")
    if errors:
        abort(422, description=" ".join(errors))
