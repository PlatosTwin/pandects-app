from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from flask_smorest import Blueprint
from flask.views import MethodView

from backend.core.deps import AccessContextProtocol
from backend.routes.query import reject_unsupported_params
from backend.schemas.tax_clauses import (
    TaxClausesArgsPayload,
    TaxClausesQueryArgsSchema,
    TaxClausesResponseSchema,
)
from backend.services.dumps import with_dump_version
from backend.services.tax_clauses_service import TaxClausesServiceDeps, run_tax_clauses


@dataclass(frozen=True)
class TaxClausesDeps:
    _current_access_context: Callable[[], AccessContextProtocol]
    tax_clauses_service_deps: TaxClausesServiceDeps


def register_tax_clauses_routes(*, deps: TaxClausesDeps) -> Blueprint:
    tax_clauses_blp = Blueprint(
        "tax-clauses",
        "tax-clauses",
        url_prefix="/v1/tax-clauses",
        description="List tax clause precedents extracted from merger agreements",
    )

    @tax_clauses_blp.route("")
    class TaxClausesResource(MethodView):
        @tax_clauses_blp.doc(
            operationId="listTaxClauses",
            summary="List tax clause precedents",
            tags=["tax-clauses"],
            description=(
                "Searches per-clause tax precedents using structured filters and taxonomy IDs. "
                "Leaves out clauses inside representations & warranties by default, unless "
                "`tax_standard_id` names a tax representation; pass "
                "`include_rep_warranty=true` to include them."
            ),
        )
        @tax_clauses_blp.arguments(TaxClausesQueryArgsSchema, location="query")
        @tax_clauses_blp.response(200, TaxClausesResponseSchema)
        def get(self, args: dict[str, object]) -> dict[str, object]:
            reject_unsupported_params(
                args,
                standard_id="Use tax_standard_id with a tax clause ID.",
                query="Use target or acquirer for parties, or tax_standard_id for clauses.",
                text_query="Use /v1/sections for full-text search.",
                year_min="Repeat year for each filing year.",
                year_max="Repeat year for each filing year.",
                filed_after="Filter tax clauses by filing year with year.",
                filed_before="Filter tax clauses by filing year with year.",
                sort_dir="Use sort_direction.",
                cursor="Use page and page_size.",
            )
            ctx = deps._current_access_context()
            parsed_args = cast(TaxClausesArgsPayload, cast(object, args))
            result = run_tax_clauses(
                deps.tax_clauses_service_deps,
                ctx=ctx,
                parsed_args=parsed_args,
            )
            return with_dump_version(result, args)

    return tax_clauses_blp


__all__ = ["TaxClausesDeps", "register_tax_clauses_routes"]
