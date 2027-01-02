"""Marshmallow schemas for auth request/response validation."""

from marshmallow import Schema, fields, validate


class AuthApiKeySchema(Schema):
    name = fields.Str(required=False, allow_none=True)


class AuthDeleteAccountSchema(Schema):
    confirm = fields.Str(required=True)


class AuthPasswordLoginSchema(Schema):
    email = fields.Email(required=True)
    password = fields.Str(required=True)
    next = fields.Str(required=False, allow_none=True)


class AuthPasswordSignupSchema(Schema):
    email = fields.Email(required=True)
    password = fields.Str(required=True)
    first_name = fields.Str(required=False, allow_none=True, validate=validate.Length(max=200))
    last_name = fields.Str(required=False, allow_none=True, validate=validate.Length(max=200))
    next = fields.Str(required=False, allow_none=True)
    captcha_token = fields.Str(required=False, allow_none=True)


class AuthPasswordResetRequestSchema(Schema):
    email = fields.Email(required=True)
    captcha_token = fields.Str(required=False, allow_none=True)


class AuthPasswordResetConfirmSchema(Schema):
    user_id = fields.Str(required=True)
    code = fields.Str(required=True)
    password = fields.Str(required=True)
    sign_out_only = fields.Bool(
        metadata={
            "description": (
                "Send true after a `sign_out_incomplete` error to repeat only the sign-out. "
                "The password does not change again."
            )
        }
    )


class AuthExternalSubjectLinkSchema(Schema):
    access_token = fields.Str(required=True)
    provider = fields.Str(required=False, allow_none=True)


class AuthFlagInaccurateSchema(Schema):
    source = fields.Str(required=True)
    agreement_uuid = fields.Str(required=True)
    section_uuid = fields.Str(required=False, allow_none=True)
    message = fields.Str(
        required=False, allow_none=True, validate=validate.Length(max=2000)
    )
    request_follow_up = fields.Bool(required=False, allow_none=True)
    issue_types = fields.List(fields.Str(), required=True)
