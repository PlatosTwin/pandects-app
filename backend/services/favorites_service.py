"""Favorites, favorite projects, and tags: queries and mutations.

Every function takes the explicit ``FavoritesDeps`` and the signed-in user's
id. Request parsing, auth gates, and HTTP shaping stay in
``backend/routes/favorites``.

Error contract: a client-facing failure raises ``FavoritesError`` (the route
turns it into the matching HTTP error); a database failure propagates as
``SQLAlchemyError`` (the route rolls back and answers 503). Enrichment lookups
for response payloads (agreement UUIDs, tags, project ids) degrade to empty
results on a database error instead of failing the request.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from html import escape
from typing import Any, cast

from marshmallow import Schema
from sqlalchemy import Text, cast as sql_cast, func, insert
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from backend.services.filtering import agreement_is_public_eligible_expr
from backend.models.main_db import clause_section_join_condition, year_from_filing_date_value
from backend.core.deps import AccessContextProtocol, UserLikeProtocol
from backend.core.runtime_utils import utc_isoformat
from backend.services.agreements.metadata import to_float_or_none
from backend.services.snippets import strip_xml_snippet
from backend.services.taxonomy_service import standard_id_labels

DEFAULT_PROJECT_NAME = "Scratchpad"
PROJECT_NAME_TAKEN = "A project with that name already exists."
TAG_NAME_TAKEN = "A tag with that name already exists."


@dataclass(frozen=True)
class FavoritesDeps:
    Favorite: type
    FavoriteProject: type
    FavoriteProjectAssignment: type
    FavoriteTag: type
    FavoriteTagAssignment: type
    Sections: type
    Clauses: type
    Agreements: type
    XML: type
    db: object
    _section_latest_xml_join_condition: Callable[[], Any]
    _agreement_latest_xml_join_condition: Callable[[], Any]
    _coalesced_section_standard_ids: Callable[..., Any]
    _parse_section_standard_ids: Callable[[object], list[str]]
    _require_auth_db: Callable[[], None]
    _require_verified_user: Callable[[], tuple[UserLikeProtocol, AccessContextProtocol]]
    _load_json: Callable[[Schema], dict[str, object]]
    _utc_now: Callable[[], datetime]


class FavoritesError(Exception):
    """A client-facing failure: HTTP status plus the message to show."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status: int = status
        self.message: str = message


class NoteConflictError(Exception):
    """The saved note is not the one the edit started from. Carries the current favorite."""

    def __init__(self, favorite: Any) -> None:
        super().__init__("The note was changed somewhere else.")
        self.favorite: Any = favorite


# The account's page loads everything it saved at once, so an account has limits.
MAX_FAVORITES = 5_000
MAX_PROJECTS = 200
MAX_TAGS = 500
# Of notes and excerpts as JSON, which is what the page loads: a control character takes six bytes.
MAX_SAVED_BYTES = 10_000_000
# Of all favorites together: tags on favorites, and places of favorites in projects.
MAX_TAG_ASSIGNMENTS = 20_000
MAX_PROJECT_ASSIGNMENTS = 20_000


def _refuse_over_limit(model: Any, *, user_id: str, limit: int, things: str) -> None:
    """Refuse one more row of ``model`` when the account has ``limit`` of them."""
    if model.query.filter_by(user_id=user_id).count() >= limit:
        raise FavoritesError(409, f"You can save up to {limit:,} {things}. Delete some to add more.")


def _refuse_too_much_text(deps: FavoritesDeps, *, user_id: str) -> None:
    """Undo the change in progress when the notes and excerpts hold too much text."""
    session = db_session(deps)
    session.flush()
    favorite = cast(Any, deps.Favorite)
    sqlite = session.get_bind(mapper=favorite).dialect.name == "sqlite"
    note_json = func.json_quote(favorite.note) if sqlite else sql_cast(func.to_json(favorite.note), Text)
    notes, contexts = (
        session.query(
            func.coalesce(func.sum(func.octet_length(note_json)), 0),
            func.coalesce(func.sum(func.octet_length(sql_cast(favorite.context, Text))), 0),
        )
        .filter(favorite.user_id == user_id)
        .one()
    )
    if int(notes) + int(contexts) > MAX_SAVED_BYTES:
        session.rollback()
        raise FavoritesError(409, "Your notes and excerpts are at the size limit. Delete some to add more.")


def _refuse_too_many_assignments(
    deps: FavoritesDeps, assignment: Any, *, user_id: str, limit: int, message: str
) -> None:
    session = db_session(deps)
    session.flush()
    favorite = cast(Any, deps.Favorite)
    count = (
        session.query(func.count())
        .select_from(assignment)
        .join(favorite, favorite.id == assignment.favorite_id)
        .filter(favorite.user_id == user_id)
        .scalar()
    )
    if count > limit:
        session.rollback()
        raise FavoritesError(409, message)


def _refuse_too_many_tag_assignments(deps: FavoritesDeps, *, user_id: str) -> None:
    """Undo the change in progress when it leaves too many tags on the favorites."""
    _refuse_too_many_assignments(
        deps,
        deps.FavoriteTagAssignment,
        user_id=user_id,
        limit=MAX_TAG_ASSIGNMENTS,
        message=(
            f"All your favorites together can have up to {MAX_TAG_ASSIGNMENTS:,} tags. "
            "Take tags off some to add more."
        ),
    )


def _refuse_too_many_project_assignments(deps: FavoritesDeps, *, user_id: str) -> None:
    """Undo the change in progress when it leaves the favorites in too many projects."""
    _refuse_too_many_assignments(
        deps,
        deps.FavoriteProjectAssignment,
        user_id=user_id,
        limit=MAX_PROJECT_ASSIGNMENTS,
        message=(
            f"Your projects together can hold up to {MAX_PROJECT_ASSIGNMENTS:,} favorites. "
            "Take favorites out of some projects to add more."
        ),
    )


def _note_bytes(note: str | None) -> int:
    return len(json.dumps(note or "", ensure_ascii=False).encode())


def _saved_text_bytes(fav: Any) -> int:
    context = "" if fav.context is None else json.dumps(fav.context)
    return _note_bytes(fav.note) + len(context)


def db_session(deps: FavoritesDeps) -> Any:
    return cast(Any, deps.db).session


# ── Serializers ───────────────────────────────────────────────────────────
def serialize_favorite(
    fav: Any,
    *,
    location: FavoriteLocation | None,
    tags: list[dict[str, object]] | None = None,
    project_ids: list[str] | None = None,
) -> dict[str, object]:
    agreement_uuid = location.agreement_uuid if location else None
    context = fav.context
    if location and location.clause_details:
        context = {**(context or {}), **location.clause_details}
    # An excerpt's own UUID identifies the selection, not a corpus row.
    if fav.item_type == "excerpt":
        agreement_uuid = fav.context["agreement_uuid"]
    return {
        "id": fav.id,
        "project_id": fav.project_id,
        "project_ids": project_ids or [fav.project_id],
        "item_type": fav.item_type,
        "item_uuid": fav.item_uuid,
        "agreement_uuid": agreement_uuid,
        "note": fav.note,
        "context": context,
        "tags": tags or [],
        "created_at": utc_isoformat(fav.created_at) if fav.created_at else None,
        "updated_at": utc_isoformat(fav.updated_at) if fav.updated_at else None,
    }


def serialize_favorite_minimal(fav: Any) -> dict[str, object]:
    return {
        "id": fav.id,
        "project_id": fav.project_id,
        "project_ids": [fav.project_id],
        "item_type": fav.item_type,
        "item_uuid": fav.item_uuid,
        "note": fav.note,
        "context": fav.context,
        "created_at": utc_isoformat(fav.created_at) if fav.created_at else None,
        "updated_at": utc_isoformat(fav.updated_at) if fav.updated_at else None,
    }


def serialize_project(project: Any) -> dict[str, object]:
    return {
        "id": project.id,
        "name": project.name,
        "color": project.color,
        "is_default": bool(project.is_default),
        "sort_order": project.sort_order,
        "created_at": utc_isoformat(project.created_at) if project.created_at else None,
    }


def serialize_tag(tag: Any) -> dict[str, object]:
    return {
        "id": tag.id,
        "name": tag.name,
        "color": tag.color,
        "created_at": utc_isoformat(tag.created_at) if tag.created_at else None,
    }


# ── Shared loaders ────────────────────────────────────────────────────────
def ensure_default_project(deps: FavoritesDeps, *, user_id: str) -> Any:
    projects = cast(Any, deps.FavoriteProject).query.filter_by(user_id=user_id)
    project = projects.filter_by(is_default=True).first()
    if project is not None:
        return project
    # Older accounts can already have a Scratchpad after deleting a renamed default.
    project = projects.filter_by(name=DEFAULT_PROJECT_NAME).first()
    session = db_session(deps)
    if project is None:
        project = cast(Any, deps.FavoriteProject)()
        project.id = str(uuid.uuid4())
        project.user_id = user_id
        project.name = DEFAULT_PROJECT_NAME
        project.color = "slate"
        project.sort_order = 0
        session.add(project)
    project.is_default = True
    try:
        session.commit()
    except IntegrityError:
        # Another tab can create the default while this request is starting.
        session.rollback()
        project = projects.filter_by(is_default=True).first()
        if project is None:
            raise
    return project


def _commit_name(deps: FavoritesDeps, *, taken: str) -> None:
    """Commit a new or changed name. Another request can take the name after the check."""
    session = db_session(deps)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise FavoritesError(409, taken) from exc


def _owned_project(deps: FavoritesDeps, *, user_id: str, project_id: str) -> Any:
    return cast(Any, deps.FavoriteProject).query.filter_by(id=project_id, user_id=user_id).first()


def _owned_favorite(deps: FavoritesDeps, *, user_id: str, favorite_id: str) -> Any:
    fav = cast(Any, deps.Favorite).query.filter_by(id=favorite_id, user_id=user_id).first()
    if fav is None:
        raise FavoritesError(404, "Favorite not found.")
    return fav


def _update_owned_favorites(
    deps: FavoritesDeps, *, user_id: str, favorite_ids: list[str], project_id: str | None = None
) -> list[str]:
    """Validate the whole batch before writing. Keep only IDs so commit cannot trigger per-row reloads."""
    favorite = cast(Any, deps.Favorite)
    owned = favorite.query.filter(favorite.user_id == user_id, favorite.id.in_(favorite_ids))
    ids = [row.id for row in owned.with_entities(favorite.id).all()]
    if set(ids) != set(favorite_ids):
        raise FavoritesError(404, "One or more favorites not found.")
    updates: dict[str, object] = {"updated_at": deps._utc_now()}
    if project_id is not None:
        updates["project_id"] = project_id
    owned.update(updates, synchronize_session=False)
    return ids


def _owned_tag_ids_exactly(deps: FavoritesDeps, *, user_id: str, tag_ids: list[str]) -> list[str]:
    tag_model = cast(Any, deps.FavoriteTag)
    tags = cast(
        list[Any],
        tag_model.query.filter(tag_model.user_id == user_id, tag_model.id.in_(tag_ids)).all(),
    )
    valid_tag_ids = [tag.id for tag in tags]
    if len(valid_tag_ids) != len(set(tag_ids)):
        raise FavoritesError(404, "One or more tags not found.")
    return valid_tag_ids


def _next_project_sort_order(deps: FavoritesDeps, *, user_id: str) -> int:
    rows = cast(list[Any], cast(Any, deps.FavoriteProject).query.filter_by(user_id=user_id).all())
    if not rows:
        return 0
    return max(int(row.sort_order or 0) for row in rows) + 1


def load_tags_for_favorites(
    deps: FavoritesDeps, *, favorite_ids: list[str]
) -> dict[str, list[dict[str, object]]]:
    if not favorite_ids:
        return {}
    assignment = cast(Any, deps.FavoriteTagAssignment)
    tag_model = cast(Any, deps.FavoriteTag)
    rows = (
        db_session(deps)
        .query(assignment.favorite_id, tag_model.id, tag_model.name, tag_model.color)
        .join(tag_model, tag_model.id == assignment.tag_id)
        .filter(assignment.favorite_id.in_(favorite_ids))
        .order_by(tag_model.name.asc())
        .all()
    )
    out: dict[str, list[dict[str, object]]] = {}
    for favorite_id, tag_id, name, color in rows:
        out.setdefault(favorite_id, []).append({"id": tag_id, "name": name, "color": color})
    return out


def load_projects_for_favorites(
    deps: FavoritesDeps, *, favorite_ids: list[str]
) -> dict[str, list[str]]:
    if not favorite_ids:
        return {}
    assignment = cast(Any, deps.FavoriteProjectAssignment)
    rows = (
        db_session(deps)
        .query(assignment.favorite_id, assignment.project_id)
        .filter(assignment.favorite_id.in_(favorite_ids))
        .all()
    )
    out: dict[str, list[str]] = {}
    for favorite_id, project_id in rows:
        out.setdefault(favorite_id, []).append(project_id)
    return out


def ensure_favorite_project_assignment(
    deps: FavoritesDeps, *, favorite_id: str, project_id: str
) -> bool:
    """Put the favorite in the project. False when it is there already."""
    assignment_model = cast(Any, deps.FavoriteProjectAssignment)
    existing = assignment_model.query.filter_by(
        favorite_id=favorite_id, project_id=project_id
    ).first()
    if existing is not None:
        return False
    assignment = assignment_model()
    assignment.favorite_id = favorite_id
    assignment.project_id = project_id
    db_session(deps).add(assignment)
    return True


def _backfill_favorite_project_assignments(deps: FavoritesDeps, *, user_id: str) -> None:
    session = db_session(deps)
    favorite = cast(Any, deps.Favorite)
    assignment = cast(Any, deps.FavoriteProjectAssignment)
    missing = (
        session.query(favorite.id, favorite.project_id)
        .outerjoin(
            assignment,
            (assignment.favorite_id == favorite.id) & (assignment.project_id == favorite.project_id),
        )
        .filter(favorite.user_id == user_id, assignment.favorite_id.is_(None))
        .all()
    )
    for favorite_id, project_id in missing:
        session.add(assignment(favorite_id=favorite_id, project_id=project_id))


@dataclass(frozen=True)
class FavoriteLocation:
    agreement_uuid: str
    clause_details: dict[str, object] | None = None


def _served_favorite_sections(deps: FavoritesDeps, section_uuids: list[str], *columns: Any) -> Any:
    """Resolve locations and details against the same sections the reader serves."""
    sections = cast(Any, deps.Sections)
    agreements = cast(Any, deps.Agreements)
    return (
        db_session(deps)
        .query(*columns)
        .select_from(sections)
        .join(deps.XML, deps._section_latest_xml_join_condition())
        .join(agreements, agreements.agreement_uuid == sections.agreement_uuid)
        .filter(
            sections.section_uuid.in_(section_uuids),
            agreement_is_public_eligible_expr(agreements),
        )
    )


def resolve_favorite_locations(
    deps: FavoritesDeps, *, favorites: list[Any]
) -> dict[tuple[str, str], FavoriteLocation]:
    section_uuids: list[str] = []
    clause_uuids: list[str] = []
    agreement_uuids: list[str] = []
    for fav in favorites:
        item_type = cast(str, fav.item_type)
        item_uuid = cast(str, fav.item_uuid)
        if item_type == "section":
            section_uuids.append(item_uuid)
        elif item_type == "tax_clause":
            clause_uuids.append(item_uuid)
        elif item_type == "agreement":
            agreement_uuids.append(item_uuid)

    resolved: dict[tuple[str, str], FavoriteLocation] = {}
    session = db_session(deps)
    sections = cast(Any, deps.Sections)
    clauses = cast(Any, deps.Clauses)
    if section_uuids:
        rows = _served_favorite_sections(
            deps, section_uuids, sections.section_uuid, sections.agreement_uuid
        ).all()
        for section_uuid, agreement_uuid in rows:
            resolved[("section", section_uuid)] = FavoriteLocation(agreement_uuid)
    if clause_uuids:
        # Older stars stored only the parties. Resolve their exact location
        # against the current verified document without rewriting saved data.
        agreements = cast(Any, deps.Agreements)
        rows = (
            session.query(
                clauses.clause_uuid, clauses.agreement_uuid, clauses.section_uuid,
                sections.section_title, clauses.anchor_label, func.substr(clauses.clause_text, 1, 200),
            )
            .select_from(clauses)
            .join(sections, clause_section_join_condition(clauses, sections))
            .join(deps.XML, deps._section_latest_xml_join_condition())
            .join(agreements, agreements.agreement_uuid == clauses.agreement_uuid)
            .filter(
                clauses.clause_uuid.in_(clause_uuids),
                clauses.module == "tax",
                agreement_is_public_eligible_expr(agreements),
            )
            .all()
        )
        for clause_uuid, agreement_uuid, section_uuid, title, anchor, preview in rows:
            resolved[("tax_clause", clause_uuid)] = FavoriteLocation(agreement_uuid, {
                "section_uuid": section_uuid,
                "section_title": title,
                "anchor_label": anchor,
                "clause_text": preview,
            })
    for agreement_uuid in agreement_uuids:
        resolved[("agreement", agreement_uuid)] = FavoriteLocation(agreement_uuid)
    return resolved


def _favorite_locations_best_effort(
    deps: FavoritesDeps, favorites: list[Any]
) -> dict[tuple[str, str], FavoriteLocation]:
    try:
        return resolve_favorite_locations(deps, favorites=favorites)
    except SQLAlchemyError:
        return {}


def favorite_payloads(
    deps: FavoritesDeps,
    favorites: list[Any],
    *,
    locations: dict[tuple[str, str], FavoriteLocation] | None = None,
) -> list[dict[str, object]]:
    """Full favorite payloads, enriched best-effort with agreement, tags, and projects."""
    favorite_ids = [fav.id for fav in favorites]
    if locations is None:
        locations = _favorite_locations_best_effort(deps, favorites)
    try:
        tag_map = load_tags_for_favorites(deps, favorite_ids=favorite_ids)
    except SQLAlchemyError:
        tag_map = {}
    try:
        project_map = load_projects_for_favorites(deps, favorite_ids=favorite_ids)
    except SQLAlchemyError:
        project_map = {}
    return [
        serialize_favorite(
            fav,
            location=locations.get((fav.item_type, fav.item_uuid)),
            tags=tag_map.get(fav.id, []),
            project_ids=project_map.get(fav.id, [fav.project_id]),
        )
        for fav in favorites
    ]


def favorite_tags_best_effort(deps: FavoritesDeps, favorite_id: str) -> list[dict[str, object]]:
    try:
        tag_map = load_tags_for_favorites(deps, favorite_ids=[favorite_id])
    except SQLAlchemyError:
        tag_map = {}
    return tag_map.get(favorite_id, [])


def load_agreement_metadata(
    deps: FavoritesDeps, *, agreement_uuids: list[str]
) -> dict[str, dict[str, object]]:
    """Batch-load display metadata for agreements the favorites UI renders.

    Only touches serving-schema tables (prod lacks ETL-only tables) and applies
    the same public-eligibility filter and latest-verified-XML join as
    /v1/agreements/<uuid>, so batch misses match that endpoint's 404s.
    """
    if not agreement_uuids:
        return {}
    agreements = cast(Any, deps.Agreements)
    xml = cast(Any, deps.XML)
    rows = (
        db_session(deps)
        .query(
            agreements.agreement_uuid,
            agreements.filing_date,
            agreements.target,
            agreements.acquirer,
            agreements.transaction_price_total,
        )
        .join(xml, deps._agreement_latest_xml_join_condition())
        .filter(
            agreements.agreement_uuid.in_(agreement_uuids),
            agreement_is_public_eligible_expr(agreements),
        )
        .all()
    )
    out: dict[str, dict[str, object]] = {}
    for agreement_uuid, filing_date, target, acquirer, price_total in rows:
        out[agreement_uuid] = {
            "agreement_uuid": agreement_uuid,
            "year": year_from_filing_date_value(filing_date),
            "target": target,
            "acquirer": acquirer,
            "transaction_price_total": to_float_or_none(price_total),
        }
    return out


# The favorites page shows the first 25 words of a section. A request can name 500 sections,
# each with 100,000 characters, so the database sends only the start of each.
_SECTION_START_CHARACTERS = 4_000
_SECTION_PREVIEW_CHARACTERS = 400
# A page number, a tag or an entity that the cut left open at the end.
_OPEN_END_RE = re.compile(r"(?:<page(?:UUID)?\b[^>]*(?<!/)>[^<]*(?:<[^>]*)?|<[^>]*|&[^;\s<]*)$")


def _section_preview_xml(xml_start: object) -> str | None:
    """The first words of a section as one XML element without inner tags."""
    if not isinstance(xml_start, str):
        return None
    preview = strip_xml_snippet(
        _OPEN_END_RE.sub("", xml_start), max_chars=_SECTION_PREVIEW_CHARACTERS
    )
    return f"<section>{escape(preview or '', quote=False)}</section>"


def load_section_details(
    deps: FavoritesDeps, *, section_uuids: list[str]
) -> dict[str, dict[str, object]]:
    """Batch-load what the favorites page shows of each available section."""
    if not section_uuids:
        return {}
    sections = cast(Any, deps.Sections)
    rows = _served_favorite_sections(
        deps, section_uuids,
        sections.agreement_uuid,
        sections.section_uuid,
        deps._coalesced_section_standard_ids().label("section_standard_ids"),
        func.substr(sections.xml_content, 1, _SECTION_START_CHARACTERS),
        sections.article_title,
        sections.section_title,
    ).all()
    out: dict[str, dict[str, object]] = {}
    for (
        agreement_uuid,
        section_uuid,
        section_standard_ids_raw,
        xml_start,
        article_title,
        section_title,
    ) in rows:
        section_standard_id = deps._parse_section_standard_ids(section_standard_ids_raw)
        out[section_uuid] = {
            "agreement_uuid": agreement_uuid,
            "section_uuid": section_uuid,
            "section_standard_id": section_standard_id,
            "standard_id_labels": standard_id_labels(section_standard_id),
            "xml": _section_preview_xml(xml_start),
            "article_title": article_title,
            "section_title": section_title,
        }
    return out


# ── Projects ──────────────────────────────────────────────────────────────
def list_projects(deps: FavoritesDeps, *, user_id: str) -> list[dict[str, object]]:
    _ = ensure_default_project(deps, user_id=user_id)
    session = db_session(deps)
    for attempt in (0, 1):
        try:
            _backfill_favorite_project_assignments(deps, user_id=user_id)
            session.commit()
            break
        except IntegrityError:
            # Another request can repair the same rows. Recheck what is still missing.
            session.rollback()
            if attempt:
                raise
    project_model = cast(Any, deps.FavoriteProject)
    projects = cast(
        list[Any],
        project_model.query.filter_by(user_id=user_id)
        .order_by(
            project_model.is_default.desc(),
            project_model.sort_order.asc(),
            project_model.created_at.asc(),
        )
        .all(),
    )
    return [serialize_project(p) for p in projects]


def create_project(deps: FavoritesDeps, *, user_id: str, name: str, color: str) -> dict[str, object]:
    _ = ensure_default_project(deps, user_id=user_id)
    project_model = cast(Any, deps.FavoriteProject)
    if project_model.query.filter_by(user_id=user_id, name=name).first() is not None:
        raise FavoritesError(409, PROJECT_NAME_TAKEN)
    _refuse_over_limit(project_model, user_id=user_id, limit=MAX_PROJECTS, things="projects")
    project = project_model()
    project.id = str(uuid.uuid4())
    project.user_id = user_id
    project.name = name
    project.color = color
    project.is_default = False
    project.sort_order = _next_project_sort_order(deps, user_id=user_id)
    db_session(deps).add(project)
    _commit_name(deps, taken=PROJECT_NAME_TAKEN)
    return serialize_project(project)


def update_project(
    deps: FavoritesDeps, *, user_id: str, project_id: str, data: dict[str, object]
) -> dict[str, object]:
    project = _owned_project(deps, user_id=user_id, project_id=project_id)
    if project is None:
        raise FavoritesError(404, "Project not found.")
    if "name" in data:
        new_name = cast(str, data["name"]).strip()
        if not new_name:
            raise FavoritesError(400, "Project name is required.")
        if new_name != project.name:
            clash = cast(Any, deps.FavoriteProject).query.filter_by(
                user_id=user_id, name=new_name
            ).first()
            if clash is not None and clash.id != project.id:
                raise FavoritesError(409, PROJECT_NAME_TAKEN)
            project.name = new_name
    if "color" in data:
        project.color = cast(str, data["color"])
    if "sort_order" in data:
        project.sort_order = cast(int, data["sort_order"])
    _commit_name(deps, taken=PROJECT_NAME_TAKEN)
    return serialize_project(project)


def delete_project(
    deps: FavoritesDeps, *, user_id: str, project_id: str, reassign_project_id: str | None
) -> dict[str, object]:
    """Delete a project, moving its favorites to another project first."""
    project_model = cast(Any, deps.FavoriteProject)
    project = _owned_project(deps, user_id=user_id, project_id=project_id)
    if project is None:
        raise FavoritesError(404, "Project not found.")
    if reassign_project_id:
        target = _owned_project(deps, user_id=user_id, project_id=reassign_project_id)
        if target is None:
            raise FavoritesError(404, "Project not found.")
        if target.id == project.id:
            raise FavoritesError(400, "Choose a different project to reassign favorites.")
    else:
        default_project = ensure_default_project(deps, user_id=user_id)
        if default_project.id != project.id:
            target = default_project
        else:
            target = (
                project_model.query.filter(
                    project_model.user_id == user_id,
                    project_model.id != project.id,
                )
                .order_by(project_model.sort_order.asc())
                .first()
            )
    if target is None:
        raise FavoritesError(
            400,
            "Create another project or provide reassign_project_id before deleting this project.",
        )
    session = db_session(deps)
    assignment_model = cast(Any, deps.FavoriteProjectAssignment)
    assigned_rows = (
        session.query(assignment_model.favorite_id).filter_by(project_id=project.id).all()
    )
    affected_favorite_ids = [row[0] for row in assigned_rows]
    moved = cast(Any, deps.Favorite).query.filter_by(
        user_id=user_id, project_id=project.id
    ).update({"project_id": target.id}, synchronize_session=False)
    session.query(assignment_model).filter_by(project_id=project.id).delete(
        synchronize_session=False
    )
    for favorite_id in affected_favorite_ids:
        ensure_favorite_project_assignment(deps, favorite_id=favorite_id, project_id=target.id)
    if project.is_default:
        target.is_default = True
    session.delete(project)
    session.commit()
    return {"deleted": True, "reassigned_to_project_id": target.id, "moved": moved}


# ── Favorites ─────────────────────────────────────────────────────────────
# A full account holds 10 MB of text, so only this many favorites are in memory at once.
_LIST_BATCH = 200


def list_favorites(
    deps: FavoritesDeps,
    *,
    user_id: str,
    item_type: str | None,
    excerpt_agreement_uuid: str | None,
    project_id: str | None,
    tag_ids: list[str],
) -> Iterator[dict[str, object]]:
    """Favorite payloads, newest first, filtered by type, excerpt source, project,
    and ALL of ``tag_ids``."""
    favorite = cast(Any, deps.Favorite)
    q = favorite.query.filter_by(user_id=user_id)
    if item_type:
        q = q.filter_by(item_type=item_type)
    if excerpt_agreement_uuid is not None:
        q = q.filter(favorite.context["agreement_uuid"].as_string() == excerpt_agreement_uuid)
    if project_id:
        project_assignment = cast(Any, deps.FavoriteProjectAssignment)
        sub = (
            db_session(deps)
            .query(project_assignment.favorite_id)
            .filter(project_assignment.project_id == project_id)
        )
        q = q.filter(favorite.id.in_(sub))
    if tag_ids:
        tag_assignment = cast(Any, deps.FavoriteTagAssignment)
        sub = (
            db_session(deps)
            .query(tag_assignment.favorite_id)
            .filter(tag_assignment.tag_id.in_(tag_ids))
            .group_by(tag_assignment.favorite_id)
            .having(func.count() == len(set(tag_ids)))
        )
        q = q.filter(favorite.id.in_(sub))
    newest_first = (favorite.created_at.desc(), favorite.id)
    found = (
        q.with_entities(favorite.id, favorite.item_type, favorite.item_uuid).order_by(*newest_first).all()
    )
    locations = _favorite_locations_best_effort(deps, found)
    for start in range(0, len(found), _LIST_BATCH):
        ids = [row.id for row in found[start : start + _LIST_BATCH]]
        batch = favorite.query.filter(favorite.id.in_(ids)).order_by(*newest_first).all()
        yield from favorite_payloads(deps, batch, locations=locations)


def favorite_ids_by_item_uuid(
    deps: FavoritesDeps, *, user_id: str, item_type: str, item_uuids: list[str]
) -> dict[str, str]:
    favorite = cast(Any, deps.Favorite)
    rows = (
        db_session(deps)
        .query(favorite.item_uuid, favorite.id)
        .filter(
            favorite.user_id == user_id,
            favorite.item_type == item_type,
            favorite.item_uuid.in_(item_uuids),
        )
        .all()
    )
    return {item_uuid: favorite_id for item_uuid, favorite_id in rows}


def upsert_favorite(
    deps: FavoritesDeps,
    *,
    user_id: str,
    item_type: str,
    item_uuid: str,
    note: str | None,
    context: dict[str, object] | None,
    project_id: str | None,
) -> tuple[Any, bool]:
    """Create a favorite, or update the existing one for the same item.

    Returns ``(favorite, created)``. Only new favorites use the default project
    when the request omits a project.
    """
    if project_id and _owned_project(deps, user_id=user_id, project_id=project_id) is None:
        raise FavoritesError(404, "Project not found.")

    session = db_session(deps)
    favorite = cast(Any, deps.Favorite)
    item = favorite.query.filter_by(user_id=user_id, item_type=item_type, item_uuid=item_uuid)
    fav = item.first()
    created = False
    if fav is None:
        _refuse_over_limit(favorite, user_id=user_id, limit=MAX_FAVORITES, things="favorites")
        fav = favorite(
            id=str(uuid.uuid4()),
            user_id=user_id,
            project_id=project_id or ensure_default_project(deps, user_id=user_id).id,
            item_type=item_type,
            item_uuid=item_uuid,
            note=note,
            context=context,
        )
        session.add(fav)
        try:
            session.flush()
            created = True
        except IntegrityError:
            # A concurrent save can win the unique (user, type, item) insert.
            session.rollback()
            fav = item.first()
            if fav is None:
                raise
    text_before = 0 if created else _saved_text_bytes(fav)
    if not created:
        if note is not None:
            fav.note = note
        if context is not None:
            fav.context = context
        if project_id:
            fav.project_id = project_id
        fav.updated_at = deps._utc_now()
    if ensure_favorite_project_assignment(deps, favorite_id=fav.id, project_id=fav.project_id):
        _refuse_too_many_project_assignments(deps, user_id=user_id)
    if _saved_text_bytes(fav) > text_before:
        _refuse_too_much_text(deps, user_id=user_id)
    session.commit()
    return fav, created


def _save_note_if_unchanged(
    deps: FavoritesDeps, fav: Any, *, note: str | None, base_note: str | None
) -> bool:
    """Save ``note`` in one statement, but only over ``base_note``.

    The database checks and writes the row together, so two saves cannot both
    pass. A note that already has the new text also passes: the client may
    repeat a save whose answer it never received.

    The note text is the version. ``updated_at`` would refuse good saves,
    because tag and project changes move it too.
    """
    favorite = cast(Any, deps.Favorite)
    saved = favorite.query.filter(
        favorite.id == fav.id,
        favorite.note.is_not_distinct_from(base_note) | favorite.note.is_not_distinct_from(note),
    ).update({"note": note}, synchronize_session=False)
    return bool(saved)


def update_favorite(
    deps: FavoritesDeps, *, user_id: str, favorite_id: str, data: dict[str, object]
) -> Any:
    """Change the note, the project, or both. Raises ``NoteConflictError`` and
    changes nothing when ``base_note`` is given and is not the saved note."""
    fav = _owned_favorite(deps, user_id=user_id, favorite_id=favorite_id)
    session = db_session(deps)
    if "project_id" in data:
        project_id = data.get("project_id")
        if project_id is None:
            fav.project_id = ensure_default_project(deps, user_id=user_id).id
        else:
            if not isinstance(project_id, str):
                raise FavoritesError(400, "project_id must be a string.")
            project = _owned_project(deps, user_id=user_id, project_id=project_id)
            if project is None:
                raise FavoritesError(404, "Project not found.")
            fav.project_id = project.id
        if ensure_favorite_project_assignment(deps, favorite_id=fav.id, project_id=fav.project_id):
            _refuse_too_many_project_assignments(deps, user_id=user_id)
    if "note" in data:
        note_val = data.get("note")
        note = note_val.strip() if isinstance(note_val, str) and note_val.strip() else None
        grows = _note_bytes(note) > _note_bytes(fav.note)
        if "base_note" not in data:
            fav.note = note
        elif not _save_note_if_unchanged(
            deps, fav, note=note, base_note=cast("str | None", data["base_note"]) or None
        ):
            session.rollback()
            raise NoteConflictError(_owned_favorite(deps, user_id=user_id, favorite_id=favorite_id))
        if grows:
            _refuse_too_much_text(deps, user_id=user_id)
    fav.updated_at = deps._utc_now()
    session.commit()
    return fav


def bulk_move_favorites(
    deps: FavoritesDeps, *, user_id: str, favorite_ids: list[str], project_id: str
) -> dict[str, object]:
    """Make ``project_id`` the only project of each favorite."""
    project = _owned_project(deps, user_id=user_id, project_id=project_id)
    if project is None:
        raise FavoritesError(404, "Project not found.")
    project_id = project.id
    ids = _update_owned_favorites(deps, user_id=user_id, favorite_ids=favorite_ids, project_id=project_id)
    session = db_session(deps)
    assignment_model = cast(Any, deps.FavoriteProjectAssignment)
    session.query(assignment_model).filter(assignment_model.favorite_id.in_(ids)).delete(
        synchronize_session=False
    )
    session.execute(
        insert(assignment_model),
        [{"favorite_id": favorite_id, "project_id": project_id} for favorite_id in ids],
    )
    session.commit()
    return {"project_id": project_id, "favorite_ids": ids, "moved": len(ids)}


def bulk_copy_favorites(
    deps: FavoritesDeps, *, user_id: str, favorite_ids: list[str], project_ids: list[str]
) -> dict[str, object]:
    """Add each favorite to every project in ``project_ids`` (keeping existing ones)."""
    project_model = cast(Any, deps.FavoriteProject)
    projects = cast(
        list[Any],
        project_model.query.filter(
            project_model.user_id == user_id,
            project_model.id.in_(project_ids),
        ).all(),
    )
    valid_project_ids = {project.id for project in projects}
    if valid_project_ids != set(project_ids):
        raise FavoritesError(404, "One or more projects not found.")
    ids = _update_owned_favorites(deps, user_id=user_id, favorite_ids=favorite_ids)
    session = db_session(deps)
    assignment = cast(Any, deps.FavoriteProjectAssignment)
    existing = set(
        session.query(assignment.favorite_id, assignment.project_id)
        .filter(assignment.favorite_id.in_(ids), assignment.project_id.in_(valid_project_ids))
        .all()
    )
    missing = [
        {"favorite_id": favorite_id, "project_id": project_id}
        for favorite_id in ids
        for project_id in valid_project_ids
        if (favorite_id, project_id) not in existing
    ]
    if missing:
        session.execute(insert(assignment), missing)
        _refuse_too_many_project_assignments(deps, user_id=user_id)
    session.commit()
    return {"project_ids": project_ids, "favorite_ids": ids, "copied": len(ids)}


def bulk_update_favorite_tags(
    deps: FavoritesDeps,
    *,
    user_id: str,
    favorite_ids: list[str],
    tag_ids: list[str],
    action: str,
) -> dict[str, object]:
    """Add (``action == "add"``) or remove ``tag_ids`` on every favorite."""
    valid_tag_ids = _owned_tag_ids_exactly(deps, user_id=user_id, tag_ids=tag_ids)
    ids = _update_owned_favorites(deps, user_id=user_id, favorite_ids=favorite_ids)

    session = db_session(deps)
    assignment_model = cast(Any, deps.FavoriteTagAssignment)
    if action == "add":
        existing = {
            (favorite_id, tag_id)
            for favorite_id, tag_id in session.query(
                assignment_model.favorite_id,
                assignment_model.tag_id,
            )
            .filter(assignment_model.favorite_id.in_(ids))
            .filter(assignment_model.tag_id.in_(valid_tag_ids))
            .all()
        }
        missing = [
            {"favorite_id": favorite_id, "tag_id": tag_id}
            for favorite_id in ids
            for tag_id in valid_tag_ids
            if (favorite_id, tag_id) not in existing
        ]
        if missing:
            session.execute(insert(assignment_model), missing)
            _refuse_too_many_tag_assignments(deps, user_id=user_id)
    else:
        session.query(assignment_model).filter(
            assignment_model.favorite_id.in_(ids),
            assignment_model.tag_id.in_(valid_tag_ids),
        ).delete(synchronize_session=False)
    session.commit()
    return {
        "action": action,
        "tag_ids": valid_tag_ids,
        "favorite_ids": ids,
        "updated": len(ids),
    }


def iter_tags_by_favorite(
    deps: FavoritesDeps, *, favorite_ids: list[str]
) -> Iterator[tuple[str, list[dict[str, object]]]]:
    """Each favorite with all its tags. Loads a batch at a time: an account can have 20,000 tags."""
    for start in range(0, len(favorite_ids), _LIST_BATCH):
        batch = favorite_ids[start : start + _LIST_BATCH]
        tag_map = load_tags_for_favorites(deps, favorite_ids=batch)
        for favorite_id in batch:
            yield favorite_id, tag_map.get(favorite_id, [])


def delete_favorite(deps: FavoritesDeps, *, user_id: str, favorite_id: str) -> None:
    fav = _owned_favorite(deps, user_id=user_id, favorite_id=favorite_id)
    session = db_session(deps)
    session.query(deps.FavoriteTagAssignment).filter_by(favorite_id=fav.id).delete(
        synchronize_session=False
    )
    session.query(deps.FavoriteProjectAssignment).filter_by(favorite_id=fav.id).delete(
        synchronize_session=False
    )
    session.delete(fav)
    session.commit()


def get_owned_favorite(deps: FavoritesDeps, *, user_id: str, favorite_id: str) -> Any:
    return _owned_favorite(deps, user_id=user_id, favorite_id=favorite_id)


def set_favorite_tags(
    deps: FavoritesDeps, *, user_id: str, favorite_id: str, tag_ids: list[str]
) -> Any:
    """Replace a favorite's tags with ``tag_ids``; returns the favorite."""
    fav = _owned_favorite(deps, user_id=user_id, favorite_id=favorite_id)
    valid_ids: list[str] = []
    if tag_ids:
        valid_ids = _owned_tag_ids_exactly(deps, user_id=user_id, tag_ids=tag_ids)
    session = db_session(deps)
    assignment_model = cast(Any, deps.FavoriteTagAssignment)
    removed = session.query(assignment_model).filter_by(favorite_id=fav.id).delete(
        synchronize_session=False
    )
    for tag_id in valid_ids:
        assignment = assignment_model()
        assignment.favorite_id = fav.id
        assignment.tag_id = tag_id
        session.add(assignment)
    if len(valid_ids) > removed:
        _refuse_too_many_tag_assignments(deps, user_id=user_id)
    fav.updated_at = deps._utc_now()
    session.commit()
    return fav


def set_favorite_projects(
    deps: FavoritesDeps, *, user_id: str, favorite_id: str, project_ids: list[str]
) -> list[str]:
    """Replace a favorite's projects; its primary project stays if still listed."""
    fav = _owned_favorite(deps, user_id=user_id, favorite_id=favorite_id)
    project_model = cast(Any, deps.FavoriteProject)
    rows = cast(
        list[Any],
        project_model.query.filter(
            project_model.user_id == user_id,
            project_model.id.in_(project_ids),
        ).all(),
    )
    valid_ids = [row.id for row in rows]
    if len(valid_ids) != len(set(project_ids)):
        raise FavoritesError(404, "One or more projects not found.")
    session = db_session(deps)
    removed = session.query(deps.FavoriteProjectAssignment).filter_by(favorite_id=fav.id).delete(
        synchronize_session=False
    )
    for project_id in valid_ids:
        ensure_favorite_project_assignment(deps, favorite_id=fav.id, project_id=project_id)
    if len(valid_ids) > removed:
        _refuse_too_many_project_assignments(deps, user_id=user_id)
    if fav.project_id not in valid_ids:
        fav.project_id = valid_ids[0]
    fav.updated_at = deps._utc_now()
    session.commit()
    return valid_ids


# ── Tags ──────────────────────────────────────────────────────────────────
def list_tags(deps: FavoritesDeps, *, user_id: str) -> list[dict[str, object]]:
    tag_model = cast(Any, deps.FavoriteTag)
    tags = cast(
        list[Any],
        tag_model.query.filter_by(user_id=user_id).order_by(tag_model.name.asc()).all(),
    )
    return [serialize_tag(t) for t in tags]


def create_tag(
    deps: FavoritesDeps, *, user_id: str, name: str, color: str
) -> tuple[dict[str, object], bool]:
    """Create a tag, or return the existing one with that name. ``(tag, created)``."""
    tag_model = cast(Any, deps.FavoriteTag)
    existing = tag_model.query.filter_by(user_id=user_id, name=name).first()
    if existing is not None:
        return serialize_tag(existing), False
    _refuse_over_limit(tag_model, user_id=user_id, limit=MAX_TAGS, things="tags")
    tag = tag_model()
    tag.id = str(uuid.uuid4())
    tag.user_id = user_id
    tag.name = name
    tag.color = color
    session = db_session(deps)
    session.add(tag)
    try:
        session.commit()
    except IntegrityError:
        # Another request created the tag after the check above.
        session.rollback()
        existing = tag_model.query.filter_by(user_id=user_id, name=name).first()
        if existing is None:
            raise
        return serialize_tag(existing), False
    return serialize_tag(tag), True


def update_tag(
    deps: FavoritesDeps, *, user_id: str, tag_id: str, data: dict[str, object]
) -> dict[str, object]:
    tag_model = cast(Any, deps.FavoriteTag)
    tag = tag_model.query.filter_by(id=tag_id, user_id=user_id).first()
    if tag is None:
        raise FavoritesError(404, "Tag not found.")
    if "name" in data:
        new_name = cast(str, data["name"]).strip()
        if not new_name:
            raise FavoritesError(400, "Tag name is required.")
        if new_name != tag.name:
            clash = tag_model.query.filter_by(user_id=user_id, name=new_name).first()
            if clash is not None and clash.id != tag.id:
                raise FavoritesError(409, TAG_NAME_TAKEN)
            tag.name = new_name
    if "color" in data:
        tag.color = cast(str, data["color"])
    _commit_name(deps, taken=TAG_NAME_TAKEN)
    return serialize_tag(tag)


def delete_tag(deps: FavoritesDeps, *, user_id: str, tag_id: str) -> None:
    tag = cast(Any, deps.FavoriteTag).query.filter_by(id=tag_id, user_id=user_id).first()
    if tag is None:
        raise FavoritesError(404, "Tag not found.")
    session = db_session(deps)
    session.query(deps.FavoriteTagAssignment).filter_by(tag_id=tag.id).delete(
        synchronize_session=False
    )
    session.delete(tag)
    session.commit()
