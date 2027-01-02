"""HTTP wiring for the agreements domain.

Each view validates its request, delegates to ``backend.services.agreements``,
and shapes the response (access checks, dump version, cache headers). The summary
endpoints and the default filter-options payload keep an in-process
``ttl_cached`` entry per database release (see ``backend/core/caching.py``).
"""

from __future__ import annotations

import gzip
import os
import re
import time
from collections.abc import Hashable
from threading import Lock
from typing import cast

from flask import Flask, Response, abort, jsonify, request
from flask.views import MethodView
from flask_smorest import Blueprint

from backend.core.caching import ttl_cached, ttl_caching_active, unverified_dump_request
from backend.models.main_db import database_cache_scope
from backend.services.redaction import (
    MAX_NEIGHBOR_SECTIONS,
    is_open_agreement,
    neighbor_sections_in_range,
)
from backend.core.deps import AgreementsDeps
from backend.core.responses import public_cached_json
from backend.schemas.examples import (
    EXAMPLE_AGREEMENT_UUID,
    EXAMPLE_SECTION_UUID,
    EXAMPLE_TAX_SECTION_UUID,
)
from backend.schemas.public_api import (
    AgreementArgsPayload,
    AgreementArgsSchema,
    AgreementReadArgsPayload,
    AgreementReadArgsSchema,
    AgreementResponseSchema,
    AgreementSearchArgsSchema,
    AgreementSearchResponseSchema,
    AgreementSectionIndexResponseSchema,
    AgreementsBulkArgsPayload,
    AgreementsBulkArgsSchema,
    AgreementsIndexQueryArgsSchema,
    AgreementsListResponseSchema,
    ReaderIndexResponseSchema,
    SectionResponseSchema,
    TaxClauseListResponseSchema,
)
from backend.routes.query import reject_unsupported_params
from backend.schemas.sections import SearchArgsPayload
from backend.services import entities, tax_clauses_service
from backend.services.dumps import with_dump_version
from backend.services.agreements import (
    filter_options,
    listing,
    pages,
    reads,
    search,
    summaries,
    trends,
)
from backend.core.ids import SECTION_ID_RE

__all__ = [
    "AGREEMENTS_SUMMARY_TTL_SECONDS",
    "ENTITY_INDEX_TTL_SECONDS",
    "FILTER_OPTIONS_TTL_SECONDS",
    "register_agreements_routes",
]

AGREEMENTS_SUMMARY_TTL_SECONDS = int(os.environ.get("AGREEMENTS_SUMMARY_TTL_SECONDS", "60"))
FILING_YEAR_RE = re.compile(r"[12][0-9]{3}")
FILTER_OPTIONS_TTL_SECONDS = int(os.environ.get("FILTER_OPTIONS_TTL_SECONDS", "21600"))
# The entity index reads every served agreement, so it is kept for the release.
ENTITY_INDEX_TTL_SECONDS = 6 * 60 * 60
ENTITY_BROWSER_MAX_AGE_SECONDS = 60 * 60
# One thread builds the entity index; the others wait for it, but not for long.
ENTITY_BUILD_WAIT_SECONDS = 10
ENTITY_BUILD_RETRY_SECONDS = 30
_entity_index_lock = Lock()
# "failed_at": when the last build raised.
_entity_build_state: dict[str, float] = {}


def _agreement_path_id() -> list[dict[str, object]]:
    """Text and example for the reference. flask-smorest adds the rest to these dicts."""
    return [
        {
            "in": "path",
            "name": "agreement_uuid",
            "description": "UUID of the agreement, from a search or a list.",
            "example": EXAMPLE_AGREEMENT_UUID,
        }
    ]


def _section_path_id(example: str) -> list[dict[str, object]]:
    return [
        {
            "in": "path",
            "name": "section_uuid",
            "description": "UUID of the section, from a section search or an agreement's section list.",
            "example": example,
        }
    ]


def _release_key(_deps: AgreementsDeps, /) -> Hashable:
    return database_cache_scope()


@ttl_cached(AGREEMENTS_SUMMARY_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def agreements_summary_cached(deps: AgreementsDeps) -> dict[str, object]:
    return summaries.agreements_corpus_summary_payload(deps)


@ttl_cached(AGREEMENTS_SUMMARY_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def agreements_status_summary_cached(deps: AgreementsDeps) -> dict[str, object]:
    return summaries.agreements_status_summary_payload(deps)


@ttl_cached(AGREEMENTS_SUMMARY_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def agreements_deal_types_summary_cached(deps: AgreementsDeps) -> dict[str, object]:
    return summaries.agreements_deal_types_summary_payload(deps)


@ttl_cached(AGREEMENTS_SUMMARY_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def counsel_leaderboards_cached(deps: AgreementsDeps) -> dict[str, object]:
    return summaries.counsel_leaderboards_payload(deps)


@ttl_cached(AGREEMENTS_SUMMARY_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def agreement_trends_cached(deps: AgreementsDeps) -> dict[str, object]:
    return trends.agreement_trends_payload(deps)


@ttl_cached(FILTER_OPTIONS_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def default_filter_options_cached(deps: AgreementsDeps) -> dict[str, object]:
    """The full filter-options payload; a `fields=` subset is never cached."""
    return filter_options.filter_options_payload(deps, filter_options.FILTER_OPTION_FIELDS)


@ttl_cached(ENTITY_INDEX_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def _entity_index_for_release(deps: AgreementsDeps) -> entities.EntityIndex:
    return entities.load_entity_index(deps)


def entity_index_cached(deps: AgreementsDeps) -> entities.EntityIndex | None:
    """The index for the served release, or None when it cannot be had now.

    A build reads every served agreement, so it never runs without a verified
    release (a restore is in progress, or the marker could not be read): there
    would be nothing to cache it under, and every request would build again.
    """
    if ttl_caching_active() and unverified_dump_request():
        return None
    if not _entity_index_lock.acquire(timeout=ENTITY_BUILD_WAIT_SECONDS):
        return None
    try:
        failed_at = _entity_build_state.get("failed_at")
        if failed_at is not None and time.monotonic() - failed_at < ENTITY_BUILD_RETRY_SECONDS:
            return None
        try:
            index = _entity_index_for_release(deps)
        except Exception:
            _entity_build_state["failed_at"] = time.monotonic()
            raise
        _entity_build_state.clear()
        return index
    finally:
        _ = _entity_index_lock.release()


def register_agreements_routes(
    target_app: Flask,
    *,
    deps: AgreementsDeps,
) -> tuple[Blueprint, Blueprint, Blueprint]:
    agreements_blp = Blueprint(
        "agreements",
        "agreements",
        url_prefix="/v1/agreements",
        description="Retrieve full text for a given agreement",
    )
    sections_blp = Blueprint(
        "sections",
        "sections",
        url_prefix="/v1/sections",
        description="Retrieve full text for a given section",
    )
    agreement_search_blp = Blueprint(
        "agreements_search",
        "agreements_search",
        url_prefix="/v1/search/agreements",
        description="Return one result per agreement with previews of matching sections.",
    )

    @agreements_blp.route("")
    class AgreementsListResource(MethodView):
        @agreements_blp.doc(
            operationId="listAgreements",
            summary="List agreements with keyset pagination",
            description=(
                "Lists eligible agreements using a base64 cursor. Supports the same agreement-level "
                "filters as `/v1/sections` (including `year_min`/`year_max` and "
                "`filed_after`/`filed_before`) except clause-type taxonomy filtering."
            ),
        )
        @agreements_blp.arguments(AgreementsBulkArgsSchema, location="query")
        @agreements_blp.response(200, AgreementsListResponseSchema)
        def get(self, args: dict[str, object]) -> dict[str, object]:
            ctx = deps._current_access_context()
            parsed_args = cast(AgreementsBulkArgsPayload, cast(object, args))
            if "standard_id" in request.args:
                abort(400, description="The standard_id filter is not supported on /v1/agreements.")
            reject_unsupported_params(
                args,
                query="Use target or acquirer for parties.",
                text_query="Use /v1/search/agreements for full-text search.",
                page="Use the next_cursor from the previous response as cursor.",
                sort_by="Use /v1/search/agreements for custom sorting.",
                sort_dir="Use sort_direction on /v1/search/agreements.",
                sort_direction="Use /v1/search/agreements for custom sorting.",
                tax_standard_id="Use /v1/tax-clauses for tax labels.",
            )
            if parsed_args["include_xml"] and not ctx.is_authenticated:
                abort(403, description="Authentication required when include_xml=true.")
            payload = listing.list_agreements(deps, ctx=ctx, parsed_args=parsed_args)
            return with_dump_version(payload, args)

    @agreement_search_blp.route("")
    class AgreementSearchResource(MethodView):
        @agreement_search_blp.doc(
            operationId="searchAgreements",
            summary="Search agreements with matched section previews",
            description=(
                "Searches agreements with the same structured filters as `/v1/sections`, "
                "including taxonomy IDs and `text_query`, and returns one row per agreement. "
                "With `standard_id`, `section_uuid`, or `text_query`, an agreement matches when "
                "at least one of its latest sections matches them all; `match_count` counts those "
                "sections and `matched_sections` previews the first three in document order "
                "(with `text_query`, each snippet is centered on the match and `matched_terms` "
                "lists the matched text). `text_query` searches section bodies, not headings. "
                "Every row includes the full agreement metadata."
            ),
        )
        @agreement_search_blp.arguments(AgreementSearchArgsSchema, location="query")
        @agreement_search_blp.response(200, AgreementSearchResponseSchema)
        def get(self, args: dict[str, object]) -> dict[str, object]:
            reject_unsupported_params(
                args,
                metadata="Omit metadata. Each result already includes the full agreement metadata.",
                query="Use target or acquirer for an exact company name, or text_query for section text.",
                sort_dir="Use sort_direction=asc or sort_direction=desc.",
                tax_standard_id="Use standard_id for sections or /v1/tax-clauses for tax labels.",
                cursor="Use page and page_size.",
            )
            ctx = deps._current_access_context()
            parsed_args = cast(SearchArgsPayload, cast(object, args))
            payload = search.search_agreements(deps, ctx=ctx, parsed_args=parsed_args)
            return with_dump_version(payload, args)

    @agreements_blp.route("/<string:agreement_uuid>", parameters=_agreement_path_id())
    class AgreementResource(MethodView):
        @agreements_blp.doc(
            operationId="getAgreement",
            summary="Retrieve agreement text by UUID",
            description="Returns agreement metadata and XML content. For anonymous callers, XML can be redacted based on `focus_section_uuid` and `neighbor_sections`. Pass `include_sources=true` to also get the sources recorded for the deal details.",
        )
        @agreements_blp.arguments(AgreementReadArgsSchema, location="query")
        @agreements_blp.response(200, AgreementResponseSchema)
        def get(self, args: dict[str, object], agreement_uuid: str) -> dict[str, object]:
            ctx = deps._current_access_context()
            parsed_args = cast(AgreementReadArgsPayload, cast(object, args))
            focus_section_uuid = parsed_args.get("focus_section_uuid")
            if focus_section_uuid is not None:
                focus_section_uuid = focus_section_uuid.strip()
                if not SECTION_ID_RE.match(focus_section_uuid):
                    abort(400, description="Invalid focus_section_uuid.")
            try:
                payload = reads.get_agreement(
                    deps,
                    ctx=ctx,
                    agreement_uuid=agreement_uuid,
                    focus_section_uuid=focus_section_uuid,
                    neighbor_sections=parsed_args["neighbor_sections"],
                    include_sources=parsed_args["include_sources"],
                )
            except ValueError as exc:
                abort(400, description=str(exc))
            if payload is None:
                abort(404, description="No agreement has this agreement_uuid.")
            return payload

    @agreements_blp.route("/<string:agreement_uuid>/sections", parameters=_agreement_path_id())
    class AgreementSectionsIndexResource(MethodView):
        @agreements_blp.doc(
            operationId="listAgreementSections",
            summary="List ordered agreement sections",
            description=(
                "Returns ordered section metadata for one agreement, including section UUIDs "
                "and taxonomy IDs, for in-document navigation."
            ),
        )
        @agreements_blp.response(200, AgreementSectionIndexResponseSchema)
        def get(self, agreement_uuid: str) -> dict[str, object]:
            reject_unsupported_params({}, alternative="For filtered or paginated sections, use /v1/sections?agreement_uuid=<id>.")
            payload = reads.list_agreement_sections(deps, agreement_uuid)
            if payload is None:
                abort(404, description="No agreement has this agreement_uuid.")
            return payload

    @agreements_blp.route("/<string:agreement_uuid>/reader-index", parameters=_agreement_path_id())
    class AgreementReaderIndexResource(MethodView):
        @agreements_blp.doc(
            operationId="getAgreementReaderIndex",
            summary="Retrieve the reader index for an agreement",
            description=(
                "Returns the outline, defined terms (declarations and uses), and cross-references "
                "of the XML version `/v1/agreements/{agreement_uuid}` serves, as stand-off "
                "anchors into that XML; no agreement text is included. For anonymous callers, "
                "items inside redacted text are dropped and declarations there are masked, "
                "following the same `focus_section_uuid` and `neighbor_sections` as the "
                "agreement endpoint. Returns 404 when no index has been built for the current "
                "XML version. Supports `If-None-Match`."
            ),
        )
        @agreements_blp.arguments(AgreementArgsSchema, location="query")
        @agreements_blp.response(200, ReaderIndexResponseSchema)
        def get(self, args: dict[str, object], agreement_uuid: str) -> Response:
            ctx = deps._current_access_context()
            parsed_args = cast(AgreementArgsPayload, cast(object, args))
            focus_section_uuid = parsed_args.get("focus_section_uuid")
            if focus_section_uuid is not None:
                focus_section_uuid = focus_section_uuid.strip()
                if not SECTION_ID_RE.match(focus_section_uuid):
                    abort(400, description="Invalid focus_section_uuid.")
            neighbor_sections = parsed_args["neighbor_sections"]
            if not neighbor_sections_in_range(neighbor_sections):
                abort(
                    400,
                    description=f"neighbor_sections must be between 0 and {MAX_NEIGHBOR_SECTIONS}.",
                )
            agreement_uuid = agreement_uuid.strip()
            redact = not ctx.is_authenticated and not is_open_agreement(agreement_uuid)
            # versions first: a browser revalidates on every view, and a 304 should not
            # pull the payload (or, for anonymous callers, the whole XML) from the database
            row = reads.get_reader_index_row(
                deps, agreement_uuid, include_payload=False, include_xml=False
            )
            if row is None:
                abort(404, description="No reader index exists for this agreement_uuid.")

            def _etag(r: dict[str, object]) -> str:
                return reads.reader_index_etag(
                    r,
                    redact=redact,
                    focus_section_uuid=focus_section_uuid,
                    neighbor_sections=neighbor_sections,
                )

            etag = _etag(row)
            if request.if_none_match.contains_weak(etag):
                resp = Response(status=304)
            else:
                row = reads.get_reader_index_row(
                    deps, agreement_uuid, include_payload=True, include_xml=redact
                )
                if row is None:
                    abort(404, description="No reader index exists for this agreement_uuid.")
                etag = _etag(row)  # the row may have been rebuilt between the two reads
                body = reads.reader_index_body(
                    row,
                    redact=redact,
                    focus_section_uuid=focus_section_uuid,
                    neighbor_sections=neighbor_sections,
                )
                if request.accept_encodings.quality("gzip") > 0:
                    resp = Response(body, status=200, mimetype="application/json")
                    resp.headers["Content-Encoding"] = "gzip"
                else:
                    resp = Response(gzip.decompress(body), status=200, mimetype="application/json")
            # weak: the same payload is sent gzip-encoded or not
            resp.set_etag(etag, weak=True)
            # The payload differs once a caller signs in, so no shared cache keeps it and the
            # browser revalidates every time; an unchanged index costs a 304.
            resp.headers["Cache-Control"] = "private, no-cache"
            resp.vary.add("Accept-Encoding")
            return resp

    @sections_blp.route("/<string:section_uuid>", parameters=_section_path_id(EXAMPLE_SECTION_UUID))
    class SectionResource(MethodView):
        @sections_blp.doc(
            operationId="getSection",
            summary="Retrieve section text by UUID",
            description=(
                "Returns one section payload including taxonomy IDs (`standard_id`; "
                "`section_standard_id` is a deprecated alias) and XML content."
            ),
        )
        @sections_blp.response(200, SectionResponseSchema)
        def get(self, section_uuid: str) -> dict[str, object]:
            section_uuid = section_uuid.strip()
            if not SECTION_ID_RE.match(section_uuid):
                abort(400, description="Invalid section_uuid.")
            payload = reads.get_section(deps, section_uuid)
            if payload is None:
                abort(404, description="No section has this section_uuid.")
            return payload

    @agreements_blp.route("/<string:agreement_uuid>/tax-clauses", parameters=_agreement_path_id())
    class AgreementTaxClausesResource(MethodView):
        @agreements_blp.doc(
            operationId="getAgreementTaxClauses",
            summary="Retrieve tax clauses for an agreement",
            description="Returns extracted tax-module clauses for the latest verified XML of an agreement.",
        )
        @agreements_blp.response(200, TaxClauseListResponseSchema)
        def get(self, agreement_uuid: str) -> dict[str, object]:
            reject_unsupported_params(
                {}, alternative="For all clauses with pagination, use /v1/tax-clauses?agreement_uuid=<id>&include_rep_warranty=true."
            )
            agreement_uuid = agreement_uuid.strip()
            if agreement_uuid == "":
                abort(400, description="Invalid agreement_uuid.")
            clauses = tax_clauses_service.tax_clause_rows(deps, agreement_uuid=agreement_uuid)
            if not clauses and not tax_clauses_service.tax_record_is_served(
                deps, agreement_uuid=agreement_uuid
            ):
                abort(404, description="No agreement has this agreement_uuid.")
            return {"clauses": clauses}

    @sections_blp.route(
        "/<string:section_uuid>/tax-clauses", parameters=_section_path_id(EXAMPLE_TAX_SECTION_UUID)
    )
    class SectionTaxClausesResource(MethodView):
        @sections_blp.doc(
            operationId="getSectionTaxClauses",
            summary="Retrieve tax clauses for a section",
            description="Returns extracted tax-module clauses for a specific latest section.",
        )
        @sections_blp.response(200, TaxClauseListResponseSchema)
        def get(self, section_uuid: str) -> dict[str, object]:
            reject_unsupported_params(
                {}, alternative="For all clauses with pagination, use /v1/tax-clauses?section_uuid=<id>&include_rep_warranty=true."
            )
            section_uuid = section_uuid.strip()
            if not SECTION_ID_RE.match(section_uuid):
                abort(400, description="Invalid section_uuid.")
            clauses = tax_clauses_service.tax_clause_rows(deps, section_uuid=section_uuid)
            if not clauses and not tax_clauses_service.tax_record_is_served(
                deps, section_uuid=section_uuid
            ):
                abort(404, description="No section has this section_uuid.")
            return {"clauses": clauses}

    def get_agreements_index() -> dict[str, object]:
        ctx = deps._current_access_context()
        args = deps._load_query(AgreementsIndexQueryArgsSchema())
        reject_unsupported_params(
            args,
            alternative="Use query for a year or party name, or /v1/search/agreements for structured filters.",
        )
        # `sort_direction` matches every other endpoint; `sort_dir` is the deprecated
        # spelling this endpoint used to require, and still works when it is the only one.
        sort_direction = args.get("sort_direction") or args.get("sort_dir") or "desc"
        return listing.agreements_index(
            deps,
            ctx=ctx,
            page=cast(int, args["page"]),
            page_size=cast(int, args["page_size"]),
            sort_by=str(args["sort_by"] or "year"),
            sort_direction=str(sort_direction),
            query=str(args.get("query") or "").strip(),
        )

    def _summary_response(payload: dict[str, object]) -> tuple[Response, int]:
        return public_cached_json(payload, max_age=AGREEMENTS_SUMMARY_TTL_SECONDS), 200

    def get_agreements_status_summary() -> tuple[Response, int]:
        return _summary_response(agreements_status_summary_cached(deps))

    def get_agreements_deal_types_summary() -> tuple[Response, int]:
        return _summary_response(agreements_deal_types_summary_cached(deps))

    def get_counsel_leaderboards() -> tuple[Response, int]:
        return _summary_response(counsel_leaderboards_cached(deps))

    def get_agreement_trends() -> tuple[Response, int]:
        return _summary_response(agreement_trends_cached(deps))

    def get_agreements_summary() -> tuple[Response, int]:
        return _summary_response(agreements_summary_cached(deps))

    def get_agreement_page(agreement_uuid: str) -> tuple[Response, int]:
        payload = pages.agreement_page(deps, agreement_uuid.strip().lower())
        if payload is None:
            abort(404)
        return public_cached_json(payload, max_age=pages.AGREEMENT_PAGES_TTL_SECONDS), 200

    def get_agreement_pages() -> tuple[Response, int]:
        reject_unsupported_params(
            {"year": None}, alternative="For filters and paging, use /v1/agreements."
        )
        years = pages.agreement_page_years(deps)
        payload: dict[str, object] = {"years": years}
        year = request.args.get("year")
        if year is not None:
            if not FILING_YEAR_RE.fullmatch(year):
                abort(400, description="Invalid year.")
            if int(year) not in {entry["year"] for entry in years}:
                abort(404)
            payload.update(year=int(year), results=pages.agreement_pages_of_year(deps, int(year)))
        return public_cached_json(payload, max_age=pages.AGREEMENT_PAGES_TTL_SECONDS), 200

    def get_filter_options() -> tuple[Response, int]:
        allowed_fields = set(filter_options.FILTER_OPTION_FIELDS)
        requested_fields_raw = [
            field.strip()
            for field in request.args.getlist("fields")
            if isinstance(field, str) and field.strip()
        ]
        if requested_fields_raw:
            unknown_fields = sorted(set(requested_fields_raw) - allowed_fields)
            if unknown_fields:
                abort(400, description=f"Unsupported filter option fields: {', '.join(unknown_fields)}.")
            requested_fields = tuple(dict.fromkeys(requested_fields_raw))
            payload = filter_options.filter_options_payload(deps, requested_fields)
        else:
            payload = default_filter_options_cached(deps)
        return public_cached_json(payload, max_age=FILTER_OPTIONS_TTL_SECONDS), 200

    def get_filter_option_values(field_name: str) -> tuple[Response, int]:
        normalized_field_name = field_name.strip().lower()
        if normalized_field_name not in {"target", "acquirer"}:
            abort(404)
        limit_raw = request.args.get("limit")
        try:
            limit = int(limit_raw) if limit_raw is not None else 100
        except (TypeError, ValueError):
            abort(400, description="Invalid limit.")
        options = filter_options.filter_option_values(
            deps,
            field_name=normalized_field_name,
            query=str(request.args.get("query") or "").strip(),
            limit=max(1, min(limit, 200)),
        )
        return jsonify({"options": options}), 200

    def get_entity_names() -> tuple[Response, int]:
        index = entity_index_cached(deps)
        response = public_cached_json(
            entities.entity_names_payload(index), max_age=ENTITY_BROWSER_MAX_AGE_SECONDS
        )
        if index is None:
            # No links for now. Nothing may keep this answer.
            response.headers["Cache-Control"] = "no-store"
        return response, 200

    def get_entity_profile(kind: str, slug: str) -> tuple[Response, int]:
        if kind not in ("company", "firm"):
            abort(404)
        index = entity_index_cached(deps)
        if index is None:
            abort(503, description="Intel pages are not available right now. Try again shortly.")
        payload = entities.entity_profile_payload(index, kind=cast(entities.EntityKind, kind), slug=slug)
        if payload is None:
            abort(404, description="No profile for this name.")
        return public_cached_json(payload, max_age=ENTITY_BROWSER_MAX_AGE_SECONDS), 200

    target_app.add_url_rule("/v1/entity-names", view_func=get_entity_names, methods=["GET"])
    target_app.add_url_rule(
        "/v1/entities/<string:kind>/<string:slug>", view_func=get_entity_profile, methods=["GET"]
    )
    target_app.add_url_rule("/v1/agreement-pages", view_func=get_agreement_pages, methods=["GET"])
    target_app.add_url_rule(
        "/v1/agreement-pages/<string:agreement_uuid>",
        view_func=get_agreement_page,
        methods=["GET"],
    )
    target_app.add_url_rule("/v1/agreements-index", view_func=get_agreements_index, methods=["GET"])
    target_app.add_url_rule("/v1/agreements-summary", view_func=get_agreements_summary, methods=["GET"])
    target_app.add_url_rule(
        "/v1/counsel-leaderboards", view_func=get_counsel_leaderboards, methods=["GET"]
    )
    target_app.add_url_rule("/v1/agreement-trends", view_func=get_agreement_trends, methods=["GET"])
    target_app.add_url_rule(
        "/v1/agreements-status-summary", view_func=get_agreements_status_summary, methods=["GET"]
    )
    target_app.add_url_rule(
        "/v1/agreements-deal-types-summary",
        view_func=get_agreements_deal_types_summary,
        methods=["GET"],
    )
    target_app.add_url_rule("/v1/filter-options", view_func=get_filter_options, methods=["GET"])
    target_app.add_url_rule(
        "/v1/filter-options/<string:field_name>",
        view_func=get_filter_option_values,
        methods=["GET"],
    )

    return agreements_blp, sections_blp, agreement_search_blp
