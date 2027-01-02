from __future__ import annotations

from typing import cast

from flask_smorest import Blueprint
from flask.views import MethodView

from backend.routes.deps import SectionsDeps
from backend.routes.query import reject_unsupported_params
from backend.schemas.sections import SectionsArgsPayload, SectionsArgsSchema, SectionsResponseSchema
from backend.services.dumps import with_dump_version
from backend.services.sections_service import run_sections


def register_sections_routes(*, deps: SectionsDeps) -> Blueprint:
    sections_blp = Blueprint(
        "sections_list",
        "sections_list",
        url_prefix="/v1/sections",
        description="Search merger agreement sections",
    )

    @sections_blp.route("")
    class SectionsResource(MethodView):
        @sections_blp.doc(
            operationId="listSections",
            summary="Search agreement sections",
            tags=["sections"],
            description=(
                "Searches section text with phrase, all-term, or any-term matching and composes "
                "it with structured filters and taxonomy IDs. For list filters, "
                "repeat query keys (for example `year=2023&year=2024`)."
            ),
        )
        @sections_blp.arguments(SectionsArgsSchema, location="query")
        @sections_blp.response(200, SectionsResponseSchema)
        def get(self, args: dict[str, object]) -> dict[str, object]:
            reject_unsupported_params(
                args,
                query="Use text_query for section text or target and acquirer for parties.",
                sort_dir="Use sort_direction.",
                tax_standard_id="Use standard_id for sections or /v1/tax-clauses for tax labels.",
                cursor="Use page and page_size.",
            )
            ctx = deps._current_access_context()
            parsed_args = cast(SectionsArgsPayload, cast(object, args))
            result = run_sections(deps.sections_service_deps, ctx=ctx, parsed_args=parsed_args)
            return with_dump_version(result, args)

    return sections_blp
