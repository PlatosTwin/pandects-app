"""Explicit dependency contracts shared by services, auth helpers and routes."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import date, datetime
from re import Pattern
from typing import Any, Protocol

from flask import Response
from marshmallow import Schema
from werkzeug.wrappers.response import Response as WerkzeugResponse


class AccessContextProtocol(Protocol):
    tier: str
    user_id: str | None
    api_key_id: str | None

    @property
    def is_authenticated(self) -> bool: ...


class UserLikeProtocol(Protocol):
    id: str
    email: str
    created_at: datetime
    password_hash: str | None
    email_verified_at: datetime | None


class ExternalIdentityLikeProtocol(Protocol):
    @property
    def issuer(self) -> str: ...

    @property
    def subject(self) -> str: ...


class ApiKeyLikeProtocol(Protocol):
    id: str
    name: str | None
    prefix: str
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


class ToIntProtocol(Protocol):
    def __call__(self, value: object, *, default: int = 0) -> int: ...


class CachedExactQueryCountProtocol(Protocol):
    def __call__(self, query: object, *, cache_key: str | None) -> int: ...


class CreateApiKeyProtocol(Protocol):
    def __call__(self, *, user_id: str, name: str | None) -> tuple[ApiKeyLikeProtocol, str]: ...


class PermanentlyDeleteApiKeyProtocol(Protocol):
    def __call__(self, *, user_id: str, key_id: str) -> bool: ...


class EnsureCurrentLegalAcceptancesProtocol(Protocol):
    def __call__(self, *, user_id: str, checked_at: datetime) -> None: ...


class OidcFetchJsonProtocol(Protocol):
    def __call__(
        self,
        url: str,
        *,
        data: dict[str, str] | None = None,
        json_body: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
        method: str | None = None,
    ) -> dict[str, object]: ...


class IsAgreementSectionEligibleProtocol(Protocol):
    def __call__(self, agreement_uuid: str, section_uuid: str | None) -> bool: ...


class RecordSignonEventProtocol(Protocol):
    def __call__(self, *, user_id: str, provider: str, action: str) -> None: ...


class AuthenticateExternalIdentityProtocol(Protocol):
    def __call__(
        self,
        *,
        access_token: str,
        provider_name: str | None = None,
    ) -> ExternalIdentityLikeProtocol: ...


class RequireVerifiedUserProtocol(Protocol):
    def __call__(self) -> tuple[UserLikeProtocol, AccessContextProtocol]: ...


class SendSignupNotificationEmailProtocol(Protocol):
    def __call__(
        self,
        *,
        new_user_email: str,
        provider: str,
        signed_up_at: datetime,
        full_name: str | None = None,
    ) -> None: ...


class SendWelcomeEmailProtocol(Protocol):
    def __call__(self, *, to_email: str, full_name: str | None = None) -> None: ...


class SendOwnerEmailProtocol(Protocol):
    def __call__(self, *, to_email: str) -> None: ...


class SendFlagNotificationEmailProtocol(Protocol):
    def __call__(
        self,
        *,
        user_email: str,
        submitted_at: datetime,
        source: str,
        agreement_uuid: str,
        section_uuid: str | None,
        message: str | None,
        request_follow_up: bool,
        issue_types: list[str],
    ) -> bool: ...


class SetAuthCookiesProtocol(Protocol):
    def __call__(self, resp: WerkzeugResponse, *, session_token: str) -> None: ...


class SetCsrfCookieProtocol(Protocol):
    def __call__(self, resp: WerkzeugResponse, value: str, *, max_age: int) -> None: ...


class StatusResponseProtocol(Protocol):
    def __call__(self, status: str, *, code: int = 200) -> Response: ...


class PendingLegalDocumentsProtocol(Protocol):
    def __call__(self, *, user_id: str) -> list[dict[str, str | None]]: ...


class UserHasCurrentLegalAcceptancesProtocol(Protocol):
    def __call__(self, *, user_id: str) -> bool: ...


class VerifyTurnstileTokenProtocol(Protocol):
    def __call__(self, *, token: str) -> None: ...


@dataclass(frozen=True)
class SectionsServiceDeps:
    db: Any
    AgreementCounsel: Any
    Agreements: Any
    Counsel: Any
    LatestSectionsSearch: Any
    LatestSectionsSearchStandardId: Any
    SectionTextSearch: Any
    Sections: Any
    _cached_exact_query_count: CachedExactQueryCountProtocol


@dataclass(frozen=True)
class AgreementsDeps:
    Agreements: Any
    AgreementCounsel: Any
    Clauses: Any
    Counsel: Any
    LatestSectionsSearch: Any
    LatestSectionsSearchStandardId: Any
    SectionTextSearch: Any
    Sections: Any
    TaxonomyL1: Any
    TaxonomyL2: Any
    TaxonomyL3: Any
    TaxClauseAssignment: Any
    TaxClauseTaxonomyL1: Any
    TaxClauseTaxonomyL2: Any
    TaxClauseTaxonomyL3: Any
    XML: Any
    _current_access_context: Callable[[], AccessContextProtocol]
    _load_query: Callable[[Schema], dict[str, object]]
    _schema_prefix: Callable[[], str]
    _cached_exact_query_count: CachedExactQueryCountProtocol
    db: Any
    # None until the reader_index table exists in the serving schema.
    ReaderIndex: Any = None


@dataclass(frozen=True)
class ReferenceDataDeps:
    AgreementCounsel: Any
    Agreements: Any
    Counsel: Any
    NaicsSector: Any
    NaicsSubSector: Any
    PUBLIC_BULK_BASE_URL: str
    R2_BUCKET_NAME: str
    TaxClauseTaxonomyL1: Any
    TaxClauseTaxonomyL2: Any
    TaxClauseTaxonomyL3: Any
    TaxonomyL1: Any
    TaxonomyL2: Any
    TaxonomyL3: Any
    XML: Any
    client: Any
    db: Any


@dataclass(frozen=True)
class AuthDeps:
    ApiKey: Any
    ApiUsageDaily: Any
    AuthApiKeySchema: type[Schema]
    AuthDeleteAccountSchema: type[Schema]
    AuthExternalSubject: Any
    AuthOAuthAuthorizationCode: Any
    AuthOAuthClient: Any
    AuthOAuthRefreshToken: Any
    AuthOAuthSigningKey: Any
    AuthOAuthUserGrant: Any
    AuthExternalSubjectLinkSchema: type[Schema]
    AuthFlagInaccurateSchema: type[Schema]
    AuthPasswordLoginSchema: type[Schema]
    AuthPasswordResetConfirmSchema: type[Schema]
    AuthPasswordResetRequestSchema: type[Schema]
    AuthPasswordSignupSchema: type[Schema]
    AuthSession: Any
    AuthUser: Any
    LegalAcceptance: Any
    _LEGAL_DOCS: dict[str, dict[str, str]]
    _SESSION_COOKIE_NAME: str
    _UUID_RE: Pattern[str]
    _auth_db_is_configured: Callable[[], bool]
    _auth_enumeration_delay: Callable[[], None]
    _check_account_login_rate_limit: Callable[[str, Callable[[], datetime | None]], None]
    _record_account_login_failure: Callable[[str], None]
    _record_account_login_success: Callable[[str], None]
    _account_code_attempt: Callable[[str], AbstractContextManager[None]]
    _count_verification_mail_request: Callable[[str], None]
    _count_password_reset_request: Callable[[str], None]
    _auth_is_mocked: Callable[[], bool]
    _auth_session_transport: Callable[[], str]
    _authenticate_external_identity: AuthenticateExternalIdentityProtocol
    _clear_auth_cookies: Callable[[WerkzeugResponse], None]
    _create_api_key: CreateApiKeyProtocol
    _permanently_delete_api_key: PermanentlyDeleteApiKeyProtocol
    _csrf_cookie_value: Callable[[], str | None]
    _ensure_current_legal_acceptances: EnsureCurrentLegalAcceptancesProtocol
    _frontend_base_url: Callable[[], str]
    _oidc_fetch_json: OidcFetchJsonProtocol
    _is_agreement_section_eligible: IsAgreementSectionEligibleProtocol
    _is_email_like: Callable[[str], bool]
    _issue_session_token: Callable[[str], str]
    _load_json: Callable[[Schema], dict[str, object]]
    _mock_auth: Any
    _normalize_email: Callable[[str], str]
    _record_signon_event: RecordSignonEventProtocol
    _request_ip_address: Callable[[], str | None]
    _request_user_agent: Callable[[], str | None]
    _require_auth_db: Callable[[], None]
    _require_captcha_token: Callable[[dict[str, object]], str]
    _require_legal_acceptance: Callable[[dict[str, object]], datetime]
    _require_verified_user: RequireVerifiedUserProtocol
    _revoke_session_token: Callable[[str], None]
    _safe_next_path: Callable[[str | None], str | None]
    _send_account_exists_email: SendOwnerEmailProtocol
    _send_api_key_created_email: SendOwnerEmailProtocol
    _send_password_changed_email: SendOwnerEmailProtocol
    _send_sign_in_method_added_email: SendOwnerEmailProtocol
    _send_flag_notification_email: SendFlagNotificationEmailProtocol
    _send_signup_notification_email: SendSignupNotificationEmailProtocol
    _send_welcome_email: SendWelcomeEmailProtocol
    _set_auth_cookies: SetAuthCookiesProtocol
    _set_csrf_cookie: SetCsrfCookieProtocol
    _status_response: StatusResponseProtocol
    _turnstile_enabled: Callable[[], bool]
    _require_turnstile_configured: Callable[[], None]
    _turnstile_site_key: Callable[[], str]
    _pending_legal_documents: PendingLegalDocumentsProtocol
    _user_has_current_legal_acceptances: UserHasCurrentLegalAcceptancesProtocol
    _utc_now: Callable[[], datetime]
    _utc_today: Callable[[], date]
    _resolve_mcp_identity_provider_name: Callable[[str | None], str]
    _verify_turnstile_token: VerifyTurnstileTokenProtocol
    db: Any
    text: Callable[[str], object]
    urlencode: Callable[[dict[str, str]], str]
