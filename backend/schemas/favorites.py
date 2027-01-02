"""Schemas for favorites/projects/tags."""

import json
from collections.abc import Iterator
from typing import cast

from marshmallow import Schema, ValidationError, fields, pre_load, validate, validates_schema

from backend.core.ids import SECTION_ID_RE
from backend.core.runtime_utils import STORABLE_TEXT_RE

ITEM_TYPES = ("section", "agreement", "tax_clause", "excerpt")
MAX_EXCERPT_LENGTH = 20_000
MAX_NOTE_LENGTH = 10_000
# An excerpt of the full length fits, also when each character takes two in JSON.
_MAX_CONTEXT_LENGTH = 50_000
# The list of favorites stops at MAX_FAVORITES (backend/services/favorites_service.py).
_MAX_IDS = 5_000
# Each of these goes on every favorite in the request.
_MAX_BULK_TARGETS = 20
_UUID = validate.Regexp(
    r"(?i)^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\Z", error="Not a valid UUID."
)


# A function, not a Regexp: the rule is for the database and stays out of the API spec.
def _storable(value: str) -> None:
    if STORABLE_TEXT_RE.match(value) is None:
        raise ValidationError("Invalid text.")


# Length of the item_uuid column (backend/models/auth.py).
_MAX_ITEM_UUID_LENGTH = 36
# Far below the integer column's limit: a new project takes the highest value plus one.
_MAX_SORT_ORDER = 1_000_000
_EXCERPT_LABEL = (validate.Length(max=1000), _storable)

# Fixed palette: keeps tag visuals coherent across the app and avoids a11y traps
# from arbitrary user-picked hex colors.
TAG_COLORS = (
    "slate",
    "red",
    "orange",
    "amber",
    "green",
    "teal",
    "blue",
    "violet",
)


class ExcerptPointSchema(Schema):
    kind = fields.Str(required=True, validate=validate.OneOf(("paragraph", "section", "region", "document")))
    key = fields.Str(required=True, validate=[validate.Length(min=1, max=128), _storable])
    # DOM Range offsets count UTF-16 code units, not Unicode code points.
    offset = fields.Int(required=True, strict=True, validate=validate.Range(min=0, max=2_147_483_647))


class ExcerptLocationSchema(Schema):
    region = fields.Str(
        required=True,
        validate=validate.OneOf(("frontMatter", "tableOfContents", "body", "sigPages", "backMatter")),
    )
    start = fields.Nested(ExcerptPointSchema, required=True)
    end = fields.Nested(ExcerptPointSchema, required=True)


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in cast(dict[str, object], value).items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in cast(list[object], value):
            yield from _strings(item)


def _validate_context(value: dict[str, object]) -> None:
    """Refuse what a PostgreSQL JSON column cannot store or read back."""
    for text in _strings(value):
        _storable(text)
    try:
        size = len(json.dumps(value, allow_nan=False, ensure_ascii=False))
    except ValueError:
        raise ValidationError("NaN and Infinity are not valid JSON.") from None
    if size > _MAX_CONTEXT_LENGTH:
        raise ValidationError(f"The context has more than {_MAX_CONTEXT_LENGTH:,} characters.")


def _id_list(max_ids: int = _MAX_IDS) -> "fields.List[str]":
    return fields.List(
        fields.Str(validate=_storable), required=True, validate=validate.Length(max=max_ids)
    )


def _note_field() -> fields.Str:
    return fields.Str(
        required=False, allow_none=True, validate=[validate.Length(max=MAX_NOTE_LENGTH), _storable]
    )


def _validate_section_id(value: str) -> None:
    if not SECTION_ID_RE.fullmatch(value):
        raise ValidationError("Not a valid section ID.")


class ExcerptContextSchema(Schema):
    agreement_uuid = fields.Str(required=True, validate=_UUID)
    section_uuid = fields.Str(allow_none=True, validate=_validate_section_id)
    location = fields.Nested(ExcerptLocationSchema)
    quote = fields.Str(
        required=True,
        validate=[
            validate.Length(max=MAX_EXCERPT_LENGTH),
            _storable,
            validate.Regexp(r"^\s*\S", error="Select nonempty text."),
        ],
    )
    section_title = fields.Str(allow_none=True, validate=_EXCERPT_LABEL)
    target = fields.Str(allow_none=True, validate=_EXCERPT_LABEL)
    acquirer = fields.Str(allow_none=True, validate=_EXCERPT_LABEL)


class _ExcerptSchema(Schema):
    item_uuid = fields.Str(required=True, validate=_UUID)
    context = fields.Nested(ExcerptContextSchema, required=True)


class FavoriteCreateSchema(Schema):
    item_type = fields.Str(required=True, validate=validate.OneOf(ITEM_TYPES))
    item_uuid = fields.Str(
        required=True, validate=[validate.Length(max=_MAX_ITEM_UUID_LENGTH), _storable]
    )
    project_id = fields.Str(required=False, allow_none=True, validate=_storable)
    note = _note_field()
    context = fields.Dict(
        required=False,
        allow_none=True,
        validate=_validate_context,
        metadata={
            "description": (
                "Excerpts require agreement_uuid and a nonblank quote "
                f"(up to {MAX_EXCERPT_LENGTH:,} characters). "
                "Optional fields include section_uuid, section_title, target, acquirer, and location. "
                "A location contains a reader region and start and end points, each with a kind, "
                "a stable block key, and a zero-based UTF-16 offset. The end is exclusive."
            )
        },
    )

    # A section's XML can pass the context limit, and it is read from the corpus anyway.
    @pre_load
    def drop_section_xml(self, data: object, **_kwargs: object) -> object:
        if isinstance(data, dict):
            fields_in = cast(dict[str, object], data)
            context = fields_in.get("context")
            if fields_in.get("item_type") == "section" and isinstance(context, dict):
                kept = {key: value for key, value in cast(dict[str, object], context).items() if key != "xml"}
                return {**fields_in, "context": kept}
        return cast(object, data)

    @validates_schema
    def validate_excerpt(self, data: dict[str, object], **_kwargs: object) -> None:
        if data["item_type"] == "excerpt":
            _ = _ExcerptSchema().load(
                {"item_uuid": data["item_uuid"], "context": data.get("context")}
            )


class FavoriteUpdateSchema(Schema):
    note = _note_field()
    base_note = fields.Str(
        required=False,
        allow_none=True,
        validate=_storable,
        metadata={
            "description": (
                "The saved note that the edit in `note` started from. When the saved note is no longer "
                "this one, the update is refused with 409 `note_conflict`. Leave it out to skip the check."
            )
        },
    )
    project_id = fields.Str(required=False, allow_none=True, validate=_storable)


class FavoriteExistsQuerySchema(Schema):
    item_type = fields.Str(required=True, validate=validate.OneOf(ITEM_TYPES))
    item_uuids = fields.Str(required=True)


class TagCreateSchema(Schema):
    name = fields.Str(required=True, validate=[validate.Length(min=1, max=64), _storable])
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))


class TagUpdateSchema(Schema):
    name = fields.Str(required=False, validate=[validate.Length(min=1, max=64), _storable])
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))


class FavoriteTagsSetSchema(Schema):
    tag_ids = _id_list()


class FavoritesBulkTagsSchema(Schema):
    favorite_ids = _id_list()
    tag_ids = _id_list(_MAX_BULK_TARGETS)
    action = fields.Str(required=True, validate=validate.OneOf(("add", "remove")))


class FavoriteProjectsSetSchema(Schema):
    project_ids = _id_list()


class ProjectCreateSchema(Schema):
    name = fields.Str(required=True, validate=[validate.Length(min=1, max=120), _storable])
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))


class ProjectUpdateSchema(Schema):
    name = fields.Str(required=False, validate=[validate.Length(min=1, max=120), _storable])
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))
    sort_order = fields.Int(required=False, validate=validate.Range(min=0, max=_MAX_SORT_ORDER))


class ProjectDeleteQuerySchema(Schema):
    reassign_project_id = fields.Str(required=False)


class FavoritesAgreementMetadataSchema(Schema):
    agreement_uuids = _id_list()


class FavoritesSectionDetailsSchema(Schema):
    section_uuids = _id_list()


class FavoritesBulkMoveSchema(Schema):
    favorite_ids = _id_list()
    project_id = fields.Str(required=True, validate=_storable)


class FavoritesBulkCopySchema(Schema):
    favorite_ids = _id_list()
    project_ids = _id_list(_MAX_BULK_TARGETS)
