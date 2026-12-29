"""Schemas for favorites/projects/tags."""

from marshmallow import Schema, ValidationError, fields, validate, validates_schema

from backend.core.ids import SECTION_ID_RE

ITEM_TYPES = ("section", "agreement", "tax_clause", "excerpt")
MAX_EXCERPT_LENGTH = 20_000
_UUID = validate.Regexp(
    r"(?i)^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\Z", error="Not a valid UUID."
)
_TEXT = validate.Regexp(r"^[^\x00\ud800-\udfff]*\Z", error="Invalid text.")
_EXCERPT_LABEL = (validate.Length(max=1000), _TEXT)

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
    key = fields.Str(required=True, validate=[validate.Length(min=1, max=128), _TEXT])
    # DOM Range offsets count UTF-16 code units, not Unicode code points.
    offset = fields.Int(required=True, strict=True, validate=validate.Range(min=0, max=2_147_483_647))


class ExcerptLocationSchema(Schema):
    region = fields.Str(
        required=True,
        validate=validate.OneOf(("frontMatter", "tableOfContents", "body", "sigPages", "backMatter")),
    )
    start = fields.Nested(ExcerptPointSchema, required=True)
    end = fields.Nested(ExcerptPointSchema, required=True)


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
            _TEXT,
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
    item_uuid = fields.Str(required=True)
    project_id = fields.Str(required=False, allow_none=True)
    note = fields.Str(required=False, allow_none=True)
    context = fields.Dict(
        required=False,
        allow_none=True,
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

    @validates_schema
    def validate_excerpt(self, data: dict[str, object], **_kwargs: object) -> None:
        if data["item_type"] == "excerpt":
            _ = _ExcerptSchema().load(
                {"item_uuid": data["item_uuid"], "context": data.get("context")}
            )


class FavoriteUpdateSchema(Schema):
    note = fields.Str(required=False, allow_none=True)
    project_id = fields.Str(required=False, allow_none=True)


class FavoriteExistsQuerySchema(Schema):
    item_type = fields.Str(required=True, validate=validate.OneOf(ITEM_TYPES))
    item_uuids = fields.Str(required=True)


class TagCreateSchema(Schema):
    name = fields.Str(required=True, validate=validate.Length(min=1, max=64))
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))


class TagUpdateSchema(Schema):
    name = fields.Str(required=False, validate=validate.Length(min=1, max=64))
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))


class FavoriteTagsSetSchema(Schema):
    tag_ids = fields.List(fields.Str(), required=True)


class FavoritesBulkTagsSchema(Schema):
    favorite_ids = fields.List(fields.Str(), required=True)
    tag_ids = fields.List(fields.Str(), required=True)
    action = fields.Str(required=True, validate=validate.OneOf(("add", "remove")))


class FavoriteProjectsSetSchema(Schema):
    project_ids = fields.List(fields.Str(), required=True)


class ProjectCreateSchema(Schema):
    name = fields.Str(required=True, validate=validate.Length(min=1, max=120))
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))


class ProjectUpdateSchema(Schema):
    name = fields.Str(required=False, validate=validate.Length(min=1, max=120))
    color = fields.Str(required=False, validate=validate.OneOf(TAG_COLORS))
    sort_order = fields.Int(required=False)


class ProjectDeleteQuerySchema(Schema):
    reassign_project_id = fields.Str(required=False)


class FavoritesAgreementMetadataSchema(Schema):
    agreement_uuids = fields.List(fields.Str(), required=True)


class FavoritesSectionDetailsSchema(Schema):
    section_uuids = fields.List(fields.Str(), required=True)


class FavoritesBulkMoveSchema(Schema):
    favorite_ids = fields.List(fields.Str(), required=True)
    project_id = fields.Str(required=True)


class FavoritesBulkCopySchema(Schema):
    favorite_ids = fields.List(fields.Str(), required=True)
    project_ids = fields.List(fields.Str(), required=True)
