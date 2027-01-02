"""Reference-data routes: taxonomies, NAICS, counsel, bulk dumps, changelog.

The payloads and their ``ttl_cached`` memos live in
``services/reference_data_service.py`` and ``services/dumps.py``; the taxonomy
trees and counts are cached per database by ``taxonomy_service``.
"""

from __future__ import annotations

from flask import Response, abort
from flask.views import MethodView
from flask_smorest import Blueprint

from backend.core.deps import ReferenceDataDeps
from backend.core.responses import public_cache_control, public_cached_json
from backend.services import dumps, reference_data_service, taxonomy_service
from backend.schemas.public_api import (
    ChangelogArgsSchema,
    ChangelogResponseSchema,
    CounselResponseSchema,
    DumpEntrySchema,
    NaicsResponseSchema,
    TaxonomyCountsResponseSchema,
)

TAXONOMY_TTL_SECONDS = taxonomy_service.TAXONOMY_TTL_SECONDS
_STORAGE_UNAVAILABLE = "The release files are unavailable right now. Try again later."


def register_reference_data_routes(
    *,
    deps: ReferenceDataDeps,
) -> tuple[Blueprint, Blueprint, Blueprint, Blueprint, Blueprint, Blueprint]:
    taxonomy_blp = Blueprint(
        "taxonomy",
        "taxonomy",
        url_prefix="/v1/taxonomy",
        description="Access the Pandects agreement taxonomy",
    )

    naics_blp = Blueprint(
        "naics",
        "naics",
        url_prefix="/v1/naics",
        description="Access the NAICS sector and subsector taxonomy",
    )

    counsel_blp = Blueprint(
        "counsel",
        "counsel",
        url_prefix="/v1/counsel",
        description="Access canonical counsel names",
    )

    dumps_blp = Blueprint(
        "dumps",
        "dumps",
        url_prefix="/v1/dumps",
        description="Access metadata about bulk data on Cloudflare",
    )

    tax_clause_taxonomy_blp = Blueprint(
        "tax-clause-taxonomy",
        "tax-clause-taxonomy",
        url_prefix="/v1/taxonomy/tax-clauses",
        description="Access the Pandects tax-clause taxonomy",
    )

    changelog_blp = Blueprint(
        "changelog",
        "changelog",
        url_prefix="/v1/changelog",
        description="Dataset, schema, and API change history per bulk release",
    )

    @taxonomy_blp.route("")
    class TaxonomyResource(MethodView):
        @taxonomy_blp.doc(
            operationId="getTaxonomy",
            summary="Retrieve clause taxonomy",
            description=(
                "Returns the hierarchical Pandects clause taxonomy: nodes keyed by label, "
                "each carrying its `id` (standard ID). Nodes in the first two of the three levels "
                "also carry their `children`."
            ),
        )
        @taxonomy_blp.response(
            200,
            {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "children": {
                            "type": "object",
                            "additionalProperties": {"type": "object"},
                        },
                    },
                },
            },
        )
        def get(self) -> Response:
            payload = taxonomy_service.taxonomy_tree("clauses")
            return public_cached_json(payload, max_age=TAXONOMY_TTL_SECONDS)

    @tax_clause_taxonomy_blp.route("")
    class TaxClauseTaxonomyResource(MethodView):
        @tax_clause_taxonomy_blp.doc(
            operationId="getTaxClauseTaxonomy",
            summary="Retrieve tax-clause taxonomy",
            description="Returns the hierarchical Pandects tax-clause taxonomy tree.",
        )
        @tax_clause_taxonomy_blp.response(
            200,
            {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "required": ["id"],
                    "properties": {
                        "id": {"type": "string"},
                        "children": {
                            "type": "object",
                            "additionalProperties": {"type": "object"},
                        },
                    },
                },
            },
        )
        def get(self) -> Response:
            payload = taxonomy_service.taxonomy_tree("tax_clauses")
            return public_cached_json(payload, max_age=TAXONOMY_TTL_SECONDS)

    @taxonomy_blp.route("/counts")
    class TaxonomyCountsResource(MethodView):
        @taxonomy_blp.doc(
            operationId="getTaxonomyCounts",
            summary="Section counts per clause-taxonomy node",
            description=(
                "Returns, for every clause-taxonomy node, how many sections "
                "`GET /v1/sections?standard_id=<id>` matches: a parent node counts the "
                "distinct sections tagged with it or any descendant. Nodes with no "
                "sections are omitted."
            ),
        )
        @taxonomy_blp.response(200, TaxonomyCountsResponseSchema)
        def get(self) -> Response:
            return public_cached_json(
                {"counts": taxonomy_service.taxonomy_section_counts()},
                max_age=TAXONOMY_TTL_SECONDS,
            )

    @tax_clause_taxonomy_blp.route("/counts")
    class TaxClauseTaxonomyCountsResource(MethodView):
        @tax_clause_taxonomy_blp.doc(
            operationId="getTaxClauseTaxonomyCounts",
            summary="Tax-clause counts per tax-clause-taxonomy node",
            description=(
                "Returns, for every tax-clause-taxonomy node, how many clauses "
                "`GET /v1/tax-clauses?tax_standard_id=<id>&include_rep_warranty=true` "
                "matches: a parent node counts the distinct clauses tagged with it or "
                "any descendant. Nodes with no clauses are omitted."
            ),
        )
        @tax_clause_taxonomy_blp.response(200, TaxonomyCountsResponseSchema)
        def get(self) -> Response:
            return public_cached_json(
                {"counts": taxonomy_service.tax_clause_taxonomy_clause_counts()},
                max_age=TAXONOMY_TTL_SECONDS,
            )

    @naics_blp.route("")
    class NaicsResource(MethodView):
        @naics_blp.doc(
            operationId="getNaics",
            summary="Retrieve NAICS sectors and subsectors",
            description=(
                "Returns NAICS sectors with nested subsectors."
            ),
        )
        @naics_blp.response(200, NaicsResponseSchema)
        def get(self) -> Response:
            return public_cached_json(
                reference_data_service.naics_payload_cached(deps),
                max_age=reference_data_service.NAICS_TTL_SECONDS,
            )

    @counsel_blp.route("")
    class CounselResource(MethodView):
        @counsel_blp.doc(
            operationId="getCounsel",
            summary="Retrieve canonical counsel names",
            description=(
                "Returns canonical counsel IDs and names for the law firms named on at least one served agreement."
            ),
        )
        @counsel_blp.response(200, CounselResponseSchema)
        def get(self) -> Response:
            return public_cached_json(
                reference_data_service.counsel_payload_cached(deps),
                max_age=reference_data_service.COUNSEL_TTL_SECONDS,
            )

    @dumps_blp.route("")
    class DumpListResource(MethodView):
        @dumps_blp.doc(
            operationId="listDumps",
            summary="List available bulk dumps",
            description=(
                "Returns newest-first metadata for publicly available database dump artifacts."
            ),
        )
        @dumps_blp.response(200, DumpEntrySchema(many=True))
        def get(self) -> list[dict[str, object]]:
            listing = dumps.dump_list_cached(deps)
            if listing is None:
                abort(503, description=_STORAGE_UNAVAILABLE)
            return listing

    @changelog_blp.route("")
    class ChangelogResource(MethodView):
        @changelog_blp.doc(
            operationId="getChangelog",
            summary="Dataset and schema change history",
            description=(
                "Returns the changelog for the public database dumps, the REST API, and "
                "the MCP surface, newest release first. Each release corresponds to one "
                "published bulk dump; match `dump_sha256` against the "
                "`X-Pandects-Dump-Hash` response header (or the `dump_version.hash` body "
                "field) to see exactly which changes the data you are querying includes. "
                "`latest_version`/`latest_released` always describe the newest published "
                "release, even when `since`/`dump_sha256` filter the `releases` list."
            ),
        )
        @changelog_blp.arguments(ChangelogArgsSchema, location="query")
        @changelog_blp.response(200, ChangelogResponseSchema)
        def get(self, args: dict[str, object]) -> tuple[dict[str, object], int, dict[str, str]]:
            payload = reference_data_service.changelog_response(
                deps, dump_sha256=args.get("dump_sha256"), since=args.get("since")
            )
            if payload is None:
                abort(503, description=_STORAGE_UNAVAILABLE)
            # A Response would skip the schema, which drops undeclared keys of the file.
            max_age = reference_data_service.CHANGELOG_CACHE_TTL_SECONDS
            return payload, 200, {"Cache-Control": public_cache_control(max_age)}

    return taxonomy_blp, naics_blp, counsel_blp, dumps_blp, tax_clause_taxonomy_blp, changelog_blp
