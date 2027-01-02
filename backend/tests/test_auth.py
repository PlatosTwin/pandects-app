import os
import unittest
import hashlib
import hmac
import json
import re
import threading
import time
import uuid
from base64 import urlsafe_b64encode
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from email.message import Message
from html import unescape
from http.client import RemoteDisconnected
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from types import SimpleNamespace
from unittest.mock import patch
from typing import cast
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from backend.tests.support.app_case import AuthDbTestCase, MainDbTestCase
from backend.tests.support.assertions import assert_error
from backend.tests.support.fake_zitadel import state_of
from backend.tests.support.linked_account import link_pending_account, user_lookup_answer
from backend.app import create_test_app
from backend.extensions import db
from backend.auth.access import user_id_is_verified
from backend.models.auth import ApiKey, ApiUsageDaily, AuthExternalSubject, AuthOAuthAuthorizationCode, AuthOAuthClient, AuthOAuthRefreshToken, AuthOAuthUserGrant, AuthUser, LegalAcceptance
import backend.app as backend_app
from backend.auth import api_keys as api_keys_module
from backend.auth import email_runtime as email_runtime_module
from backend.core import runtime_utils
from backend.services import notifications as notifications_module
from backend.services.async_tasks import AsyncTaskRunner
from backend.services import side_effects as side_effects_module
import backend.routes.auth as auth_routes
from backend.routes.auth.cookies import (
    set_signup_cookie,
    set_verification_return,
    verification_return,
)
from werkzeug.exceptions import Conflict, NotFound

# On top of the shared test env. The session transport stays unset, so it is
# the production default (cookie) unless a test sets it.
_AUTH_TEST_ENV = {
    "MCP_ZITADEL_CLIENT_ID": "test-zitadel-client-id",
    "MCP_OIDC_ISSUER": "https://pandects-test-zitadel.example.com",
    "MCP_OIDC_AUDIENCE": "https://api.pandects.org/mcp",
}
_AUTH_TEST_ENV_UNSET = (
    "AUTH_SESSION_TRANSPORT",
    "AUTH_ZITADEL_PROJECT_ID",
    "AUTH_ZITADEL_PROJECT_NAME",
)


def _make_api_usage_daily(*, api_key_id: str, day: date, count: int) -> object:
    return ApiUsageDaily(api_key_id=api_key_id, day=day, count=count)  # pyright: ignore[reportCallIssue]


def _pkce_challenge(verifier: str) -> str:
    return urlsafe_b64encode(hashlib.sha256(verifier.encode("utf-8")).digest()).rstrip(b"=").decode("ascii")


_FLAG_AGREEMENT_UUID = "11111111-1111-4111-8111-111111111111"
_FLAG_OTHER_AGREEMENT_UUID = "22222222-2222-4222-8222-222222222222"
_FLAG_SECTION_UUID = "33333333-3333-4333-8333-333333333333"


class FlagEligibilityTests(MainDbTestCase):
    def test_reports_follow_current_public_agreements_and_sections(self):
        agreement = _FLAG_AGREEMENT_UUID
        other = _FLAG_OTHER_AGREEMENT_UUID
        legacy_section = "abcdef0123456789"
        with self.app.app_context(), db.engine.begin() as conn:
            for identifier in (agreement, other):
                conn.execute(text(
                    "INSERT INTO agreements (agreement_uuid, gated, verified) VALUES (:id, 1, 1)"
                ), {"id": identifier})
                conn.execute(text(
                    "INSERT INTO xml (agreement_uuid, xml, version, latest, status) "
                    "VALUES (:id, '<document/>', 2, 1, 'verified')"
                ), {"id": identifier})
            conn.execute(text(
                "INSERT INTO sections (agreement_uuid, section_uuid, xml_content, xml_version) "
                "VALUES (:id, :section, '<text>Fee</text>', 2)"
            ), [{"id": agreement, "section": section} for section in (legacy_section, _FLAG_SECTION_UUID)])

        eligible = notifications_module.is_agreement_section_eligible
        with self.app.app_context():
            self.assertTrue(eligible(other, None))  # Verified XML with no sections.
            self.assertFalse(eligible(other, legacy_section))
            self.assertTrue(eligible(agreement, legacy_section))
            self.assertTrue(eligible(agreement, _FLAG_SECTION_UUID))
            self.assertFalse(eligible(agreement, "invalid"))

            for statement in (
                "UPDATE agreements SET verified = 0",
                "UPDATE agreements SET status = 'invalid'",
                "UPDATE xml SET latest = 0",
                "UPDATE xml SET status = NULL",
            ):
                with self.subTest(statement=statement):
                    db.session.execute(text(statement))
                    self.assertFalse(eligible(agreement, None))
                    self.assertFalse(eligible(agreement, _FLAG_SECTION_UUID))
                    db.session.rollback()

            db.session.execute(text("UPDATE sections SET xml_version = 1"))
            self.assertFalse(eligible(agreement, legacy_section))
            self.assertTrue(eligible(agreement, None))


class AuthFlowTests(AuthDbTestCase):
    google_state: str = ""

    @classmethod
    @contextmanager
    def _test_env(cls) -> Generator[None]:
        with super()._test_env():
            os.environ.update(_AUTH_TEST_ENV)
            for key in _AUTH_TEST_ENV_UNSET:
                _ = os.environ.pop(key, None)
            yield

    def setUp(self) -> None:
        self._drain_async_side_effects()
        super().setUp()

    def _drain_async_side_effects(self) -> None:
        # Signup notifications run on the app's background thread and look up
        # email_runtime.send_resend_text_email only when they run. A task left
        # over from an earlier test could reach the sender that this test
        # patches, so wait until the queue is empty. The runner is FIFO with one
        # thread: once this marker task runs, every earlier task has finished.
        runner = cast("AsyncTaskRunner | None", self.app.extensions.get("async_task_runner"))
        if runner is None:
            return
        drained = threading.Event()
        if runner.enqueue(drained.set):
            self.assertTrue(drained.wait(timeout=10), "The async side-effect queue did not drain.")

    def _csrf_cookie_value(self, client) -> str:
        cookie = client.get_cookie("pdcts_csrf")
        if cookie is None:
            self.fail("Expected pdcts_csrf cookie to be set")
        return cookie.value

    def _require_user(self, email: str) -> AuthUser:
        user = AuthUser.query.filter_by(email=email).first()
        if user is None:
            self.fail(f"Expected test user with email={email}")
        return user

    def _legal_acceptance(
        self,
        *,
        user_id: str,
        document: str,
        version: str,
        document_hash: str,
        checked_at: datetime,
    ) -> LegalAcceptance:
        acceptance = LegalAcceptance()
        acceptance.user_id = user_id
        acceptance.document = document
        acceptance.version = version
        acceptance.document_hash = document_hash
        acceptance.checked_at = checked_at
        acceptance.submitted_at = checked_at
        acceptance.ip_address = None
        acceptance.user_agent = None
        return acceptance

    def _auth_external_subject(self, *, user_id: str, issuer: str, subject: str) -> AuthExternalSubject:
        link = AuthExternalSubject()
        link.user_id = user_id
        link.issuer = issuer
        link.subject = subject
        return link

    def _dict_value(self, payload: Mapping[str, object], key: str) -> dict[str, object]:
        value = payload[key]
        self.assertIsInstance(value, dict)
        return cast(dict[str, object], value)

    def _create_local_user(
        self,
        *,
        email: str,
        password: str = "password123",
        verified: bool = True,
        legal: bool = True,
    ) -> str:
        with self.app.app_context():
            user = AuthUser()
            user.email = email
            user.password_hash = backend_app.generate_password_hash(password)
            user.email_verified_at = backend_app._utc_now() if verified else None
            db.session.add(user)
            db.session.flush()
            if legal:
                checked_at = backend_app._utc_now()
                for doc, meta in backend_app._LEGAL_DOCS.items():
                    db.session.add(
                        self._legal_acceptance(
                            user_id=user.id,
                            document=doc,
                            version=meta["version"],
                            document_hash=meta["sha256"],
                            checked_at=checked_at,
                        )
                    )
            db.session.commit()
            return user.id

    def _issue_bearer_session(self, *, email: str) -> str:
        with self.app.app_context():
            user = self._require_user(email)
            with self.app.test_request_context("/v1/auth/zitadel/complete", method="POST"):
                return backend_app._issue_session_token(user.id)

    def _set_cookie_session(self, client, *, email: str) -> str:
        token = self._issue_bearer_session(email=email)
        client.set_cookie("pdcts_session", token, path="/")
        return token

    def _grant_oauth_consent(self, *, email: str, client_id: str, scope: str) -> None:
        """Pre-record per-client OAuth consent so /oauth/authorize will mint a
        code instead of returning consent_required. Tests that drive the full
        authorize -> token flow as an already-trusted client should call this
        after registering the DCR client and before the first authorize."""
        with self.app.app_context():
            user = self._require_user(email)
            normalized = " ".join(sorted({s for s in scope.split(" ") if s}))
            existing = AuthOAuthUserGrant.query.filter_by(
                user_id=user.id, client_id=client_id
            ).first()
            if existing is None:
                grant = AuthOAuthUserGrant()
                grant.user_id = user.id
                grant.client_id = client_id
                grant.scope = normalized
                db.session.add(grant)
            else:
                existing.scope = normalized
                existing.revoked_at = None
            db.session.commit()

    def _zitadel_signature_headers(self, payload: Mapping[str, object]) -> dict[str, str]:
        os.environ["AUTH_ZITADEL_NOTIFICATION_SIGNING_KEY"] = "test-zitadel-notification-signing-key"
        raw = json.dumps(payload).encode("utf-8")
        timestamp = str(int(time.time()))
        digest = hmac.new(
            b"test-zitadel-notification-signing-key",
            timestamp.encode("utf-8") + b"." + raw,
            hashlib.sha256,
        ).hexdigest()
        return {
            "Content-Type": "application/json",
            "Zitadel-Signature": f"t={timestamp},v1={digest}",
        }

    def test_cookie_transport_register_login_csrf_and_logout(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()

        res = client.get("/v1/auth/csrf")
        self.assertEqual(res.status_code, 200)
        csrf = self._csrf_cookie_value(client)

        self._create_local_user(email="a@example.com")
        self._set_cookie_session(client, email="a@example.com")

        res = client.get("/v1/auth/me")
        self.assertEqual(res.status_code, 200)

        res = client.post("/v1/auth/api-keys", json={"name": "x"})
        self.assertEqual(res.status_code, 403)

        csrf = self._csrf_cookie_value(client)
        res = client.post(
            "/v1/auth/api-keys",
            json={"name": "x"},
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(res.status_code, 200)

        res = client.post("/v1/auth/logout")
        self.assertEqual(res.status_code, 403)
        res = client.post("/v1/auth/logout", headers={"X-CSRF-Token": csrf})
        self.assertEqual(res.status_code, 200)
        set_cookie = "\n".join(res.headers.getlist("Set-Cookie"))
        self.assertIn("pdcts_session=;", set_cookie)

        res = client.get("/v1/auth/me")
        assert_error(self, res, 401, "unauthorized")

    def test_sign_out_everywhere_needs_the_csrf_token_and_clears_the_cookies(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        self.assertEqual(client.get("/v1/auth/csrf").status_code, 200)
        self._create_local_user(email="a@example.com")
        self._set_cookie_session(client, email="a@example.com")
        csrf = self._csrf_cookie_value(client)

        self.assertEqual(client.post("/v1/auth/logout/everywhere").status_code, 403)
        self.assertEqual(client.get("/v1/auth/me").status_code, 200)
        res = client.post("/v1/auth/logout/everywhere", headers={"X-CSRF-Token": csrf})

        self.assertEqual(res.status_code, 200)
        set_cookie = "\n".join(res.headers.getlist("Set-Cookie"))
        for name in ("pdcts_session", "pdcts_csrf"):
            self.assertIn(f"{name}=;", set_cookie)
        assert_error(self, client.get("/v1/auth/me"), 401, "unauthorized")

    def test_session_lookup_failure_is_retryable_on_private_auth_routes(self):
        email = "session-retry@example.com"
        self._create_local_user(email=email)
        for transport in ("cookie", "bearer"):
            os.environ["AUTH_SESSION_TRANSPORT"] = transport
            client = self.app.test_client()
            invalid = self.app.test_client()
            headers: dict[str, str] = {}
            invalid_headers: dict[str, str] = {}
            if transport == "cookie":
                self._set_cookie_session(client, email=email)
                invalid.set_cookie("pdcts_session", "expired")
            else:
                headers["Authorization"] = f"Bearer {self._issue_bearer_session(email=email)}"
                invalid_headers["Authorization"] = "Bearer expired"
            for path in ("/v1/auth/me", "/v1/auth/api-keys"):
                with self.subTest(transport=transport, path=path):
                    outage = OperationalError("SELECT auth_sessions", {}, Exception("connection dropped"))
                    with patch("backend.auth.session_runtime.session_token_hash", side_effect=outage):
                        assert_error(self, client.get(path, headers=headers), 503, "service_unavailable")
                    self.assertEqual(client.get(path, headers=headers).status_code, 200)
                    assert_error(self, invalid.get(path, headers=invalid_headers), 401, "unauthorized")

    def test_logout_revokes_bearer_session(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self._create_local_user(email="bearer@example.com")
        session_token = self._issue_bearer_session(email="bearer@example.com")

        res = client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {session_token}"}
        )
        self.assertEqual(res.status_code, 200)

        res = client.post(
            "/v1/auth/logout", headers={"Authorization": f"Bearer {session_token}"}
        )
        self.assertEqual(res.status_code, 200)

        res = client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {session_token}"}
        )
        assert_error(self, res, 401, "unauthorized")

    def test_flag_inaccurate_requires_auth_and_validates(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self.enterContext(patch.dict(os.environ, {
            "RESEND_API_KEY": "test-key", "RESEND_FROM_EMAIL": "from@example.com",
        }))
        send = self.enterContext(patch.object(email_runtime_module, "_urlopen_read_bytes", return_value=b'{"id":"sent"}'))

        res = client.post(
            "/v1/auth/flag-inaccurate",
            json={
                "source": "search_result",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "section_uuid": _FLAG_SECTION_UUID,
                "message": "Typo in summary.",
                "request_follow_up": True,
                "issue_types": ["Incorrect metadata"],
            },
        )
        self.assertEqual(res.status_code, 401)

        self._create_local_user(email="flag@example.com")
        headers = {"Authorization": f"Bearer {self._issue_bearer_session(email='flag@example.com')}"}
        eligible = self.enterContext(
            patch.object(backend_app, "_is_agreement_section_eligible", return_value=True)
        )

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "search_result",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "section_uuid": _FLAG_SECTION_UUID,
                "message": "Metadata mismatch in clause excerpt.",
                "request_follow_up": False,
                "issue_types": ["Incorrect metadata", "Incorrect tagging (Article/Section)"],
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {"status": "ok"})

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "agreement_view",
                "agreement_uuid": _FLAG_OTHER_AGREEMENT_UUID,
                "request_follow_up": True,
                "issue_types": ["Incorrect taxonomy class"],
            },
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            [c.args for c in eligible.call_args_list],
            [(_FLAG_AGREEMENT_UUID, _FLAG_SECTION_UUID), (_FLAG_OTHER_AGREEMENT_UUID, None)],
        )
        self.assertEqual(send.call_count, 2)

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "bad",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "section_uuid": _FLAG_SECTION_UUID,
                "message": "Bad source",
                "request_follow_up": False,
                "issue_types": ["Something else"],
            },
        )
        assert_error(self, res, 400, "bad_request")

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "search_result",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "issue_types": ["Corrupted formatting"],
            },
        )
        assert_error(self, res, 400, "bad_request")

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "agreement_view",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "issue_types": ["Incorrect tagging (Article/Section)"],
            },
        )
        self.assertEqual(res.status_code, 200)

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "agreement_view",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "message": "Invalid issue type.",
                "issue_types": ["Not a real option"],
            },
        )
        assert_error(self, res, 400, "bad_request")

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "agreement_view",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "message": "Missing issue types.",
            },
        )
        assert_error(self, res, 400, "validation_error")

        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "agreement_view",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "issue_types": [],
            },
        )
        assert_error(self, res, 400, "bad_request")

        self.assertEqual(send.call_count, 3)

    def test_flag_inaccurate_refuses_text_that_cannot_be_stored(self):
        self._create_local_user(email="flag-text@example.com")
        headers = {"Authorization": f"Bearer {self._issue_bearer_session(email='flag-text@example.com')}"}
        with patch.dict(os.environ, {
            "RESEND_API_KEY": "test-key", "RESEND_FROM_EMAIL": "from@example.com",
        }), patch.object(backend_app, "_is_agreement_section_eligible", return_value=True), patch.object(
            email_runtime_module, "_urlopen_read_bytes", return_value=b'{"id":"sent"}'
        ) as send:
            for message in ("A\x00B", "A\ud800B"):
                with self.subTest(message=ascii(message)):
                    res = self.app.test_client().post(
                        "/v1/auth/flag-inaccurate",
                        headers=headers,
                        json={
                            "source": "agreement_view",
                            "agreement_uuid": _FLAG_AGREEMENT_UUID,
                            "message": message,
                            "issue_types": ["Something else"],
                        },
                    )
                    assert_error(self, res, 400, "bad_request")
                    self.assertEqual(res.get_json()["message"], "Message has an invalid character.")
        send.assert_not_called()

    def test_flag_inaccurate_reports_delivery_failures(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self._create_local_user(email="report@example.com")
        headers = {"Authorization": f"Bearer {self._issue_bearer_session(email='report@example.com')}"}
        self.enterContext(patch.object(backend_app, "_is_agreement_section_eligible", return_value=True))
        self.enterContext(patch.dict(os.environ, {"RESEND_FROM_EMAIL": "from@example.com"}))
        for failure in (None, HTTPError("https://example.com", 429, "internal", Message(), None),
                        URLError("internal"), TimeoutError("internal")):
            with (
                self.subTest(failure=type(failure).__name__),
                patch.dict(os.environ, {"RESEND_API_KEY": "test-key" if failure else ""}),
                patch.object(email_runtime_module, "_urlopen_read_bytes", side_effect=failure) as send,
            ):
                res = client.post("/v1/auth/flag-inaccurate", headers=headers, json={
                    "source": "agreement_view",
                    "agreement_uuid": _FLAG_AGREEMENT_UUID,
                    "issue_types": ["Incorrect metadata"],
                    "request_follow_up": False,
                })
                error = assert_error(self, res, 503, "service_unavailable")
                self.assertIn("try again", str(error["message"]).lower())
                self.assertNotIn("internal", str(error))
                self.assertEqual(send.call_count, int(failure is not None))

    def test_flag_inaccurate_rejects_ineligible_agreement(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        self._create_local_user(email="flag-ineligible@example.com")
        headers = {
            "Authorization": f"Bearer {self._issue_bearer_session(email='flag-ineligible@example.com')}"
        }
        with patch.object(backend_app, "_is_agreement_section_eligible", return_value=False) as eligible:
            res = self.app.test_client().post(
                "/v1/auth/flag-inaccurate",
                headers=headers,
                json={
                    "source": "agreement_view",
                    "agreement_uuid": _FLAG_AGREEMENT_UUID,
                    "issue_types": ["Incorrect metadata"],
                },
            )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(
            res.get_json()["message"],
            "Agreement or section not found or not eligible for flagging.",
        )
        eligible.assert_called_once_with(_FLAG_AGREEMENT_UUID, None)

    def test_external_subject_link_and_list(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        client = self.app.test_client()
        self._create_local_user(email="link@example.com")
        headers = {"Authorization": f"Bearer {self._issue_bearer_session(email='link@example.com')}"}


        def _fake_authenticate_external_identity(
            *, access_token: str, provider_name: str | None = None
        ):
            self.assertEqual(access_token, "zitadel-access-token")
            self.assertEqual(provider_name, "zitadel")
            return type(
                "ExternalIdentityStub",
                (),
                {
                    "issuer": "https://pandects-test-zitadel.example.com",
                    "subject": "zitadel-user-123",
                },
            )()

        _ = self.enterContext(patch.object(backend_app, "_authenticate_external_identity", _fake_authenticate_external_identity))
        res = client.post(
            "/v1/auth/external-subjects",
            headers=headers,
            json={
                "provider": "zitadel",
                "access_token": "zitadel-access-token",
            },
        )
        self.assertEqual(res.status_code, 201)
        link_payload = res.get_json()
        self.assertEqual(link_payload["status"], "linked")
        self.assertEqual(link_payload["link"]["provider"], "zitadel")
        self.assertEqual(
            link_payload["link"]["issuer"],
            "https://pandects-test-zitadel.example.com",
        )
        self.assertEqual(link_payload["link"]["subject"], "zitadel-user-123")

        res = client.post(
            "/v1/auth/external-subjects",
            headers=headers,
            json={
                "provider": "zitadel",
                "access_token": "zitadel-access-token",
            },
        )
        self.assertEqual(res.status_code, 200)
        link_payload = res.get_json()
        self.assertEqual(link_payload["status"], "already_linked")

        res = client.get("/v1/auth/external-subjects", headers=headers)
        self.assertEqual(res.status_code, 200)
        list_payload = res.get_json()
        self.assertEqual(len(list_payload["links"]), 1)
        self.assertEqual(
            list_payload["links"][0]["issuer"],
            "https://pandects-test-zitadel.example.com",
        )

        link_id = list_payload["links"][0]["id"]
        res = client.delete(f"/v1/auth/external-subjects/{link_id}", headers=headers)
        self.assertEqual(res.status_code, 200)
        unlink_payload = res.get_json()
        self.assertEqual(unlink_payload["status"], "unlinked")

        res = client.get("/v1/auth/external-subjects", headers=headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["links"], [])

        with self.app.app_context():
            rows = AuthExternalSubject.query.all()
            self.assertEqual(rows, [])

    def test_external_subject_link_conflicts_when_identity_is_owned_by_another_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        client = self.app.test_client()
        for email in ("first-link@example.com", "second-link@example.com"):
            self._create_local_user(email=email)

        with self.app.app_context():
            first = self._require_user("first-link@example.com")
            _ = self._require_user("second-link@example.com")
            db.session.add(
                self._auth_external_subject(
                    user_id=first.id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-user-123",
                )
            )
            db.session.commit()

        headers = {
            "Authorization": f"Bearer {self._issue_bearer_session(email='second-link@example.com')}"
        }


        def _fake_authenticate_external_identity(
            *, access_token: str, provider_name: str | None = None
        ):
            self.assertEqual(access_token, "zitadel-access-token")
            self.assertEqual(provider_name, "zitadel")
            return type(
                "ExternalIdentityStub",
                (),
                {
                    "issuer": "https://pandects-test-zitadel.example.com",
                    "subject": "zitadel-user-123",
                },
            )()

        _ = self.enterContext(patch.object(backend_app, "_authenticate_external_identity", _fake_authenticate_external_identity))
        res = client.post(
            "/v1/auth/external-subjects",
            headers=headers,
            json={
                "provider": "zitadel",
                "access_token": "zitadel-access-token",
            },
        )

        assert_error(self, res, 409, "conflict")

    def test_zitadel_oauth_start_and_complete_links_identity(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["MCP_ZITADEL_CLIENT_ID"] = "test-zitadel-client-id"
        os.environ["MCP_OIDC_ISSUER"] = "https://pandects-test-zitadel.example.com"
        os.environ["MCP_OIDC_AUTHORIZATION_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/authorize"
        )
        os.environ["MCP_OIDC_TOKEN_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/token"
        )
        os.environ["MCP_OIDC_AUDIENCE"] = "https://api.pandects.org/mcp"
        os.environ["MCP_ZITADEL_RESOURCE"] = "https://api.pandects.org/mcp"
        os.environ["MCP_ZITADEL_AUDIENCE"] = "https://api.pandects.org/mcp"
        client = self.app.test_client()
        self._create_local_user(email="zitadel-oauth@example.com")
        headers = {
            "Authorization": f"Bearer {self._issue_bearer_session(email='zitadel-oauth@example.com')}"
        }


        def _fake_oauth_fetch_json(url: str, *, data: dict[str, str] | None = None):
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/oauth/v2/token")
            self.assertIsInstance(data, dict)
            assert data is not None
            self.assertEqual(data["grant_type"], "authorization_code")
            self.assertEqual(data["client_id"], "test-zitadel-client-id")
            self.assertEqual(data["code"], "auth-code-123")
            self.assertEqual(
                data["redirect_uri"],
                "http://localhost:8080/auth/zitadel/callback",
            )
            self.assertTrue(data["code_verifier"])
            return {"access_token": "zitadel-access-token"}

        def _fake_authenticate_external_identity(
            *, access_token: str, provider_name: str | None = None
        ):
            self.assertEqual(access_token, "zitadel-access-token")
            self.assertEqual(provider_name, "zitadel")
            return type(
                "ExternalIdentityStub",
                (),
                {
                    "issuer": "https://pandects-test-zitadel.example.com",
                    "subject": "zitadel-user-456",
                },
            )()

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        _ = self.enterContext(patch.object(backend_app, "_authenticate_external_identity", _fake_authenticate_external_identity))
        res = client.get(
            "/v1/auth/external-subjects/zitadel/start?next=/account",
            headers=headers,
        )
        self.assertEqual(res.status_code, 200)
        start_payload = res.get_json()
        self.assertIsInstance(start_payload, dict)
        authorize_url = start_payload.get("authorize_url")
        self.assertIsInstance(authorize_url, str)

        parsed = urlparse(authorize_url)
        self.assertEqual(
            f"{parsed.scheme}://{parsed.netloc}{parsed.path}",
            "https://pandects-test-zitadel.example.com/oauth/v2/authorize",
        )
        query = parse_qs(parsed.query)
        state = query.get("state", [None])[0]
        self.assertIsInstance(state, str)
        self.assertEqual(query.get("client_id"), ["test-zitadel-client-id"])
        self.assertEqual(
            query.get("redirect_uri"),
            ["http://localhost:8080/auth/zitadel/callback"],
        )

        res = client.post(
            "/v1/auth/external-subjects/zitadel/complete",
            headers=headers,
            json={"code": "auth-code-123", "state": state},
        )
        self.assertEqual(res.status_code, 201)
        complete_payload = res.get_json()
        self.assertEqual(complete_payload["status"], "linked")
        self.assertEqual(complete_payload["return_to"], "/account")
        self.assertEqual(
            complete_payload["link"]["issuer"],
            "https://pandects-test-zitadel.example.com",
        )
        self.assertEqual(complete_payload["link"]["subject"], "zitadel-user-456")

        with self.app.app_context():
            rows = AuthExternalSubject.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].issuer, "https://pandects-test-zitadel.example.com")
            self.assertEqual(rows[0].subject, "zitadel-user-456")

    def test_zitadel_website_auth_auto_links_existing_verified_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["MCP_ZITADEL_CLIENT_ID"] = "test-zitadel-client-id"
        os.environ["MCP_OIDC_ISSUER"] = "https://pandects-test-zitadel.example.com"
        os.environ["MCP_OIDC_AUTHORIZATION_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/authorize"
        )
        os.environ["MCP_OIDC_TOKEN_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/token"
        )
        client = self.app.test_client()

        with self.app.app_context():
            existing = AuthUser()
            existing.email = "existing-zitadel@example.com"
            existing.password_hash = backend_app.generate_password_hash("password123")
            existing.email_verified_at = backend_app._utc_now()
            db.session.add(existing)
            db.session.flush()
            checked_at = backend_app._utc_now()
            for doc, meta in backend_app._LEGAL_DOCS.items():
                db.session.add(
                    self._legal_acceptance(
                        user_id=existing.id,
                        document=doc,
                        version=meta["version"],
                        document_hash=meta["sha256"],
                        checked_at=checked_at,
                    )
                )
            db.session.commit()
            existing_user_id = existing.id


        def _fake_oauth_fetch_json(url: str, *, data: dict[str, str] | None = None):
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/oauth/v2/token")
            self.assertIsInstance(data, dict)
            assert data is not None
            self.assertEqual(data["grant_type"], "authorization_code")
            self.assertEqual(
                data["redirect_uri"],
                "http://localhost:8080/auth/zitadel/callback",
            )
            return {"access_token": "zitadel-website-access-token"}

        def _fake_authenticate_external_identity(
            *, access_token: str, provider_name: str | None = None
        ):
            self.assertEqual(access_token, "zitadel-website-access-token")
            self.assertEqual(provider_name, "zitadel")
            return type(
                "ExternalIdentityStub",
                (),
                {
                    "issuer": "https://pandects-test-zitadel.example.com",
                    "subject": "zitadel-website-user-123",
                    "claims": {
                        "email": "existing-zitadel@example.com",
                        "email_verified": True,
                    },
                },
            )()

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        _ = self.enterContext(patch.object(backend_app, "_authenticate_external_identity", _fake_authenticate_external_identity))
        destination = "/agreements/e6ef8e96-61a9-57cf-b90f-0f57cf7e7d12?from=%2Fsearch#s5.2(c)"
        res = client.get(
            "/v1/auth/zitadel/start",
            query_string={"next": destination, "provider": "google", "prompt": "select_account"},
        )
        self.assertEqual(res.status_code, 200)
        start_payload = res.get_json()
        self.assertIsInstance(start_payload, dict)
        authorize_url = start_payload.get("authorize_url")
        self.assertIsInstance(authorize_url, str)

        parsed = urlparse(authorize_url)
        query = parse_qs(parsed.query)
        state = query.get("state", [None])[0]
        self.assertIsInstance(state, str)
        self.assertEqual(query.get("prompt"), ["select_account"])

        res = client.post(
            "/v1/auth/zitadel/complete",
            json={"code": "auth-code-website-123", "state": state},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["next_path"], destination)
        session_token = payload.get("session_token")
        self.assertIsInstance(session_token, str)
        me = client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {session_token}"}
        )
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.get_json()["user"]["email"], "existing-zitadel@example.com")

        with self.app.app_context():
            rows = AuthExternalSubject.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].user_id, existing_user_id)
            engine = db.engines["auth"]
            with engine.begin() as conn:
                signons = conn.execute(
                    text("SELECT provider, action FROM auth_signon_events")
                ).fetchall()
            self.assertEqual(signons, [("zitadel", "login")])

    def test_zitadel_google_intent_auth_auto_links_existing_verified_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_GOOGLE_IDP_ID"] = "google-idp-123"
        client = self.app.test_client()

        existing_user_id = self._create_local_user(email="existing-google@example.com")

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents":
                self.assertEqual(method, "POST")
                assert json_body is not None
                callback = f"http://localhost:8080/auth/zitadel/callback?state={state_of(json_body)}"
                self.assertEqual(
                    json_body,
                    {
                        "idpId": "google-idp-123",
                        "urls": {"successUrl": callback, "failureUrl": callback},
                    },
                )
                self.google_state = state_of(json_body)
                return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-user-google-123":
                self.assertEqual(method, "GET")
                self.assertIsNone(json_body)
                return {
                    "user": {
                        "human": {
                            "profile": {
                                "displayName": "Existing Google",
                                "givenName": "Existing",
                                "familyName": "Google",
                            },
                            "email": {
                                "email": "existing-google@example.com",
                                "isVerified": True,
                            },
                        }
                    }
                }
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents/intent-123":
                self.assertEqual(method, "POST")
                self.assertEqual(json_body, {"idpIntentToken": "intent-token-123"})
                return {
                    "idpInformation": {
                        "idpId": "google-idp-123",
                        "rawInformation": {
                            "User": {
                                "sub": "google-sub-123",
                                "email": "existing-google@example.com",
                                "email_verified": True,
                                "name": "Existing Google",
                                "given_name": "Existing",
                                "family_name": "Google",
                            }
                        },
                    },
                    "userId": "zitadel-user-google-123",
                }
            self.fail(f"Unexpected ZITADEL API request: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.get("/v1/auth/zitadel/google/start?next=/search")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.get_json()["authorize_url"],
            "https://accounts.google.com/o/oauth2/v2/auth?client_id=test",
        )

        res = client.post(
            "/v1/auth/zitadel/complete",
            json={
                "intent_id": "intent-123",
                "intent_token": "intent-token-123",
                "state": self.google_state,
                "user_id": "zitadel-user-google-123",
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["next_path"], "/search")
        session_token = payload.get("session_token")
        self.assertIsInstance(session_token, str)
        me = client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {session_token}"}
        )
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.get_json()["user"]["email"], "existing-google@example.com")

        with self.app.app_context():
            rows = AuthExternalSubject.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].user_id, existing_user_id)
            self.assertEqual(rows[0].issuer, "https://pandects-test-zitadel.example.com")
            self.assertEqual(rows[0].subject, "zitadel-user-google-123")
            engine = db.engines["auth"]
            with engine.begin() as conn:
                signons = conn.execute(
                    text("SELECT provider, action FROM auth_signon_events")
                ).fetchall()
            self.assertEqual(signons, [("zitadel", "login")])

    def test_zitadel_google_intent_new_user_sends_signup_notification(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_GOOGLE_IDP_ID"] = "google-idp-123"
        client = self.app.test_client()

        original_send_resend_text_email = email_runtime_module.send_resend_text_email
        original_send_welcome_email = email_runtime_module.send_welcome_email
        original_async_enabled = side_effects_module.ASYNC_SIDE_EFFECTS_ENABLED
        sent_notifications: list[dict[str, str]] = []

        def _fake_send_resend_text_email(*, to_email: str, subject: str, text: str, **_options: object) -> bool:
            sent_notifications.append({"to_email": to_email, "subject": subject, "text": text})
            return True

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents":
                self.assertEqual(method, "POST")
                self.google_state = state_of(json_body)
                return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents/intent-123":
                self.assertEqual(method, "POST")
                self.assertEqual(json_body, {"idpIntentToken": "intent-token-123"})
                return {
                    "idpInformation": {
                        "idpId": "google-idp-123",
                        "rawInformation": {
                            "User": {
                                "sub": "google-sub-123",
                                "email": "new-google@example.com",
                                "email_verified": True,
                                "name": "New Google",
                                "given_name": "New",
                                "family_name": "Google",
                            }
                        },
                    }
                }
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                self.assertEqual(method, "POST")
                self.assertIsInstance(json_body, dict)
                assert json_body is not None
                self.assertEqual(json_body["username"], "new-google@example.com")
                self.assertEqual(self._dict_value(json_body, "profile")["displayName"], "New Google")
                return {"userId": "zitadel-new-google-123"}
            self.fail(f"Unexpected ZITADEL API request: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        email_runtime_module.send_resend_text_email = _fake_send_resend_text_email
        email_runtime_module.send_welcome_email = lambda **_kwargs: None
        side_effects_module.ASYNC_SIDE_EFFECTS_ENABLED = False
        try:
            start = client.get("/v1/auth/zitadel/google/start?next=/account")
            self.assertEqual(start.status_code, 200)

            res = client.post(
                "/v1/auth/zitadel/complete",
                json={
                    "intent_id": "intent-123",
                    "intent_token": "intent-token-123",
                    "state": self.google_state,
                },
            )
            self.assertEqual(res.status_code, 200)
            payload = res.get_json()
            self.assertEqual(payload["status"], "legal_required")
            self.assertEqual(payload["user"]["email"], "new-google@example.com")
        finally:
            email_runtime_module.send_resend_text_email = original_send_resend_text_email
            email_runtime_module.send_welcome_email = original_send_welcome_email
            side_effects_module.ASYNC_SIDE_EFFECTS_ENABLED = original_async_enabled

        self.assertEqual(len(sent_notifications), 1)
        self.assertEqual(sent_notifications[0]["to_email"], notifications_module.admin_notification_email())
        self.assertEqual(sent_notifications[0]["subject"], "New Pandects signup")
        self.assertIn("Full name: New Google", sent_notifications[0]["text"])
        self.assertIn("Email: new-google@example.com", sent_notifications[0]["text"])
        self.assertIn("Provider: google", sent_notifications[0]["text"])
        self.assertRegex(sent_notifications[0]["text"], r"Signup date: \d{4}-\d{2}-\d{2}")
        self.assertRegex(sent_notifications[0]["text"], r"Signup time: \d{2}:\d{2}:\d{2} UTC")

    def test_zitadel_google_intent_callback_retrieves_intent_before_using_existing_linked_subject(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_GOOGLE_IDP_ID"] = "google-idp-123"
        client = self.app.test_client()

        existing_user_id = self._create_local_user(email="linked-google@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=existing_user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-user-linked-123",
                )
            )
            db.session.commit()

        retrieved_intent = {"value": False}

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents":
                self.google_state = state_of(json_body)
                return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents/intent-123":
                retrieved_intent["value"] = True
                self.assertEqual(method, "POST")
                self.assertEqual(json_body, {"idpIntentToken": "intent-token-123"})
                return {
                    "idpInformation": {
                        "idpId": "google-idp-123",
                        "rawInformation": {
                            "User": {
                                "sub": "google-sub-123",
                                "email": "linked-google@example.com",
                                "email_verified": True,
                                "name": "Linked Google",
                            }
                        },
                    },
                    "userId": "zitadel-user-linked-123",
                }
            self.fail(f"Unexpected ZITADEL API request: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        start = client.get("/v1/auth/zitadel/google/start?next=/account")
        self.assertEqual(start.status_code, 200)
        res = client.post(
            "/v1/auth/zitadel/complete",
            json={
                "intent_id": "intent-123",
                "intent_token": "intent-token-123",
                "state": self.google_state,
                "user_id": "zitadel-user-linked-123",
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "authenticated")
        session_token = payload.get("session_token")
        self.assertIsInstance(session_token, str)
        me = client.get(
            "/v1/auth/me", headers={"Authorization": f"Bearer {session_token}"}
        )
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.get_json()["user"]["email"], "linked-google@example.com")
        self.assertTrue(retrieved_intent["value"])

    def test_zitadel_complete_rejects_google_intent_payload_without_google_intent_flow(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["MCP_ZITADEL_CLIENT_ID"] = "test-zitadel-client-id"
        os.environ["MCP_OIDC_ISSUER"] = "https://pandects-test-zitadel.example.com"
        os.environ["MCP_OIDC_AUTHORIZATION_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/authorize"
        )
        client = self.app.test_client()

        start = client.get("/v1/auth/zitadel/start?next=/account&provider=email")
        self.assertEqual(start.status_code, 200)

        res = client.post(
            "/v1/auth/zitadel/complete",
            json={
                "intent_id": "intent-123",
                "intent_token": "intent-token-123",
                "user_id": "zitadel-user-linked-123",
            },
        )

        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["message"], "Invalid authorization state.")

    def test_zitadel_google_intent_callback_reuses_existing_zitadel_user_after_conflict(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_GOOGLE_IDP_ID"] = "google-idp-123"
        client = self.app.test_client()

        existing_user_id = self._create_local_user(email="conflict-google@example.com")

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents":
                self.google_state = state_of(json_body)
                return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents/intent-123":
                self.assertEqual(method, "POST")
                self.assertEqual(json_body, {"idpIntentToken": "intent-token-123"})
                return {
                    "idpInformation": {
                        "idpId": "google-idp-123",
                        "rawInformation": {
                            "User": {
                                "sub": "google-sub-123",
                                "email": "conflict-google@example.com",
                                "email_verified": True,
                                "name": "Conflict Google",
                            }
                        },
                    }
                }
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                raise Conflict(description="User already exists")
            if url == "https://pandects-test-zitadel.example.com/v2/users":
                self.assertEqual(method, "POST")
                self.assertEqual(
                    json_body,
                    {
                        "pagination": {"limit": 1},
                        "queries": [
                            {
                                "loginNameQuery": {
                                    "loginName": "conflict-google@example.com",
                                    "method": "TEXT_QUERY_METHOD_EQUALS",
                                }
                            }
                        ],
                    },
                )
                return {"result": [{"userId": "zitadel-existing-conflict-user"}]}
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-existing-conflict-user":
                self.assertEqual(method, "GET")
                return {
                    "user": {
                        "human": {
                            "profile": {
                                "displayName": "Conflict Google",
                            },
                            "email": {
                                "email": "conflict-google@example.com",
                                "isVerified": True,
                            },
                        }
                    }
                }
            self.fail(f"Unexpected ZITADEL API request: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        start = client.get("/v1/auth/zitadel/google/start?next=/account")
        self.assertEqual(start.status_code, 200)
        res = client.post(
            "/v1/auth/zitadel/complete",
            json={
                "intent_id": "intent-123",
                "intent_token": "intent-token-123",
                "state": self.google_state,
            },
        )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["user"]["email"], "conflict-google@example.com")

        with self.app.app_context():
            link = AuthExternalSubject.query.filter_by(
                issuer="https://pandects-test-zitadel.example.com",
                subject="zitadel-existing-conflict-user",
            ).first()
            self.assertIsNotNone(link)
            assert link is not None
            self.assertEqual(link.user_id, existing_user_id)

    def test_zitadel_google_start_mints_api_token_from_private_key_jwt(self):
        os.environ["MCP_OIDC_ISSUER"] = "https://pandects-test-zitadel.example.com"
        os.environ["MCP_OIDC_TOKEN_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/token"
        )
        os.environ["AUTH_ZITADEL_API_TOKEN"] = ""
        os.environ["AUTH_ZITADEL_API_CLIENT_ID"] = "service-client-id"
        os.environ["AUTH_ZITADEL_API_KEY_ID"] = "service-key-id"
        os.environ["AUTH_ZITADEL_API_PRIVATE_KEY"] = (
            "-----BEGIN RSA PRIVATE KEY-----\\n"
            "MIIEowIBAAKCAQEAsgennGq2EFP2OIe0JX5yZ9imwIh/FVW40GnvfPzh6KmeAHuP\\n"
            "v1yZ49pNkgA60UqdoWULGyjy/oK+DDg2bPsKSrBgldvRPUHdKxr0a3dQp8C9i8UX\\n"
            "EMMR2CFEPP+063MBKcbdJNKRfiXIO/2DmjQOYVSlmrMoUuXJz1/0YmFsMj7A5Bps\\n"
            "ic5X5J5jSEFpoAeMMZqoCupYjRLioL7RNv+JsPjUVb9h5CQ6ssC4jIpMQHsidTej\\n"
            "iYQlQQeFL3zmU81BzQJ4lM7qdKjFXrkK/0qHe4N5KEmSjxNGc9OkEUhzWwVP25fE\\n"
            "YW6JkqvLTK2ZSDd7T0FeDWbPGEvKM0SgwOERbwIDAQABAoIBAEI7AMr7FAJdCgOb\\n"
            "0JQGR4+ElPyZixWnz1qRnovUFEMXHvW1AhRB4epXY3ZGaZtE9AF/8rLG+CdhAkzP\\n"
            "eMfwWLLSjQwTO/NbFmmb3IRCXhoaZSmjR+Jvf6r1LUq4IllZbnxZRBoX0BKrAaP3\\n"
            "u0bZyOPCtt0ne3/jhsGERAl5juPdv7MUjbUMEp4VVCZcJxoYXOF4P6AY1vcYdLL0\\n"
            "Pg80ngp6q4mx/8ns6Kzbt4rdex1nCji6GIgmxa9gwielJe3YMiNvTKvOBN2ZdqRc\\n"
            "gjGTiruKKExtMg7reNptWeLHPwozOL8xwnjvaL9q5XasOHB8LYbwppgVS71Z98hw\\n"
            "mqN50KECgYEA3h7U/bogsb1K+Gzd3lCogA+EM2BBY8kufyv+wauzFiLLU7JifOAH\\n"
            "eR7bjWQMVi2m2iw24FT+P0an5swxh7FL0QCx2gkt3LYGZH+KrWjvZ4DhX5ZoG2dG\\n"
            "eMIEVhSrvujzTqClnGydhFeBgbqMcC6EZ5OmVR8qwjaZ+aQtoGofed8CgYEAzS82\\n"
            "np8xFK9tWZPJS2zx4R3SyEjr2c/705zO6wU/sPqwBF32fmPatHnnU87XzJxAV3MY\\n"
            "FIvA8QMNZfTtCtWjo6SUEfBpQqBmwcnX9JYuI8d3zBLo56P6SrKoe6D6ODc0Zz5i\\n"
            "dPSzxVR+r/39F4l5z2BxYuhgcfKXlZY3HAQYenECgYAXDbgphXHzQKRRWGtGsbRr\\n"
            "ZjDgbDMdOjo7NMPCMiHqQD4+N5uFPnNIHO3IpQOqxh41MrWXXvrsclbm23agkMQ/\\n"
            "swTCjoVWDQZo09v+149RfMzncOLpRTTJP8nXbVnN/LuUA5RswdEvdS2Z21TMJ+fS\\n"
            "ID75QrzbX3Nnt6SMq7cMnQKBgC4NG7AsQILJALzrG3GvSPZikC1dmHmxYW7UMeiz\\n"
            "q+DX0uuX/zvMw4hgF9hKg0qsAxDdhxkNaMdvDPHGL/GPk4Ol64m/MJDAmW+DEtIV\\n"
            "ZtOm8C9ASz+6IPHk+UWOErrNQRiu+sAPL83pMenkEorW0x0FI020o/jPHtB2/3Vt\\n"
            "QeUxAoGBANIj2oXYRWTR+xTYRr/ZS7ZQX0mQcKlFQ4Hqx91QNXi3nKqSL8jixxVp\\n"
            "2bJTZxUcoB/E2mtzsgVN9lAiHo3wAziDJ8NMNPmb0RcSXxYrEddav8vNxGhDibyr\\n"
            "PVjZ5he+nSAUrEl1esf5mvtrvPgTQbUnWwwQvz+7wqcnUU8ssQ/M\\n"
            "-----END RSA PRIVATE KEY-----\\n"
        )
        os.environ["AUTH_ZITADEL_GOOGLE_IDP_ID"] = "google-idp-123"
        client = self.app.test_client()

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            if url == "https://pandects-test-zitadel.example.com/oauth/v2/token":
                if data is None:
                    self.fail("Expected token request form data.")
                self.assertEqual(data["grant_type"], "client_credentials")
                self.assertEqual(data["scope"], "urn:zitadel:iam:org:project:id:zitadel:aud")
                self.assertEqual(
                    data["client_assertion_type"],
                    "urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                )
                self.assertIsInstance(data.get("client_assertion"), str)
                self.assertIsNone(json_body)
                self.assertIsNone(headers)
                self.assertIsNone(method)
                return {"access_token": "service-api-token", "expires_in": 300}
            if url == "https://pandects-test-zitadel.example.com/v2/idp_intents":
                self.assertIsNone(data)
                self.assertEqual(method, "POST")
                self.assertEqual(headers, {"Authorization": "Bearer service-api-token"})
                if json_body is None:
                    self.fail("Expected IDP intent request JSON.")
                self.assertEqual(json_body["idpId"], "google-idp-123")
                self.google_state = state_of(json_body)
                return {"authUrl": "https://accounts.google.com/o/oauth2/v2/auth?client_id=test"}
            self.fail(f"Unexpected ZITADEL request: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.get("/v1/auth/zitadel/google/start?next=/search")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.get_json()["authorize_url"],
            "https://accounts.google.com/o/oauth2/v2/auth?client_id=test",
        )

    def test_zitadel_website_auth_new_user_requires_legal_then_finalizes(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["MCP_ZITADEL_CLIENT_ID"] = "test-zitadel-client-id"
        os.environ["MCP_OIDC_ISSUER"] = "https://pandects-test-zitadel.example.com"
        os.environ["MCP_OIDC_AUTHORIZATION_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/authorize"
        )
        os.environ["MCP_OIDC_TOKEN_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/token"
        )
        client = self.app.test_client()


        def _fake_oauth_fetch_json(url: str, *, data: dict[str, str] | None = None):
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/oauth/v2/token")
            return {"access_token": "zitadel-website-access-token-2"}

        def _fake_authenticate_external_identity(
            *, access_token: str, provider_name: str | None = None
        ):
            self.assertEqual(access_token, "zitadel-website-access-token-2")
            self.assertEqual(provider_name, "zitadel")
            return type(
                "ExternalIdentityStub",
                (),
                {
                    "issuer": "https://pandects-test-zitadel.example.com",
                    "subject": "zitadel-website-user-456",
                    "claims": {
                        "email": "new-zitadel-user@example.com",
                        "email_verified": True,
                    },
                },
            )()

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        _ = self.enterContext(patch.object(backend_app, "_authenticate_external_identity", _fake_authenticate_external_identity))
        res = client.get("/v1/auth/zitadel/start?next=/account&provider=email&prompt=create")
        self.assertEqual(res.status_code, 200)
        query = parse_qs(urlparse(res.get_json()["authorize_url"]).query)
        state = query.get("state", [None])[0]
        self.assertIsInstance(state, str)
        self.assertEqual(query.get("prompt"), ["create"])

        res = client.post(
            "/v1/auth/zitadel/complete",
            json={"code": "auth-code-website-456", "state": state},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertEqual(payload["user"]["email"], "new-zitadel-user@example.com")

        finalize = client.post(
            "/v1/auth/zitadel/finalize",
            json={
                "legal": {
                    "checked_at_ms": 1700000000000,
                    "docs": ["tos", "privacy", "license"],
                }
            },
        )
        self.assertEqual(finalize.status_code, 200)
        finalize_payload = finalize.get_json()
        self.assertEqual(finalize_payload["status"], "authenticated")
        session_token = finalize_payload.get("session_token")
        self.assertIsInstance(session_token, str)

    def test_password_login_auto_links_existing_verified_user_by_email(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()

        with self.app.app_context():
            existing = AuthUser()
            existing.email = "existing-password@example.com"
            existing.password_hash = backend_app.generate_password_hash("password123")
            existing.email_verified_at = backend_app._utc_now()
            db.session.add(existing)
            db.session.flush()
            checked_at = backend_app._utc_now()
            for doc, meta in backend_app._LEGAL_DOCS.items():
                db.session.add(
                    self._legal_acceptance(
                        user_id=existing.id,
                        document=doc,
                        version=meta["version"],
                        document_hash=meta["sha256"],
                        checked_at=checked_at,
                    )
                )
            db.session.commit()
            existing_user_id = existing.id


        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/v2/sessions")
            self.assertEqual(method, "POST")
            self.assertEqual(
                json_body,
                {"checks": {"user": {"loginName": "existing-password@example.com"}}},
            )
            return {"sessionId": "session-123"}

        def _fake_oauth_fetch_json_second(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/sessions":
                self.assertEqual(method, "POST")
                return {"sessionId": "session-123"}
            if url == "https://pandects-test-zitadel.example.com/v2/sessions/session-123":
                if method == "PATCH":
                    self.assertEqual(
                        json_body,
                        {"checks": {"password": {"password": "password123"}}},
                    )
                    return {"sessionToken": "zitadel-session-token"}
                self.assertEqual(method, "GET")
                return {
                    "session": {
                        "factors": {
                            "user": {
                                "id": "zitadel-user-abc",
                                "loginName": "existing-password@example.com",
                                "displayName": "Existing Password User",
                            },
                            "password": {"verifiedAt": "2026-04-04T00:00:00Z"},
                        }
                    }
                }
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-user-abc":
                self.assertEqual(method, "GET")
                return {
                    "user": {
                        "human": {
                            "email": {
                                "email": "existing-password@example.com",
                                "isVerified": True,
                            },
                            "profile": {
                                "displayName": "Existing Password User",
                            },
                        }
                    }
                }
            self.fail(f"Unexpected URL: {url}")

        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json_second))
        res = client.post(
            "/v1/auth/login/password",
            json={
                "email": "existing-password@example.com",
                "password": "password123",
                "next": "/search",
            },
        )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["next_path"], "/search")
        self.assertEqual(payload["user"]["id"], existing_user_id)
        self.assertIsInstance(payload.get("session_token"), str)

        with self.app.app_context():
            link = AuthExternalSubject.query.filter_by(
                issuer="https://pandects-test-zitadel.example.com",
                subject="zitadel-user-abc",
            ).first()
            self.assertIsNotNone(link)
            assert link is not None
            self.assertEqual(link.user_id, existing_user_id)

    def test_password_login_verified_user_without_legal_gets_inline_prompt(self):
        # A pre-provisioned account (verified email, no legal acceptances) must
        # reach the inline legal prompt at password sign-in, with or without a
        # Zitadel link.
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        email = "preprovisioned@example.com"

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            if url == "https://pandects-test-zitadel.example.com/v2/sessions":
                return {"sessionId": "session-pre"}
            if url == "https://pandects-test-zitadel.example.com/v2/sessions/session-pre":
                if method == "PATCH":
                    return {"sessionToken": "zitadel-session-token"}
                return {
                    "session": {
                        "factors": {
                            "user": {"id": "zitadel-user-pre", "loginName": email},
                            "password": {"verifiedAt": "2026-04-04T00:00:00Z"},
                        }
                    }
                }
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-user-pre":
                return {"user": {"human": {"email": {"email": email, "isVerified": True}}}}
            self.fail(f"Unexpected URL: {url}")

        for linked in (True, False):
            with self.subTest(linked=linked):
                with self.app.app_context():
                    db.session.query(AuthExternalSubject).delete()
                    db.session.query(AuthUser).filter_by(email=email).delete()
                    db.session.commit()
                    user = AuthUser()
                    user.email = email
                    user.password_hash = None
                    user.email_verified_at = backend_app._utc_now()
                    db.session.add(user)
                    db.session.flush()
                    if linked:
                        db.session.add(
                            self._auth_external_subject(
                                user_id=user.id,
                                issuer="https://pandects-test-zitadel.example.com",
                                subject="zitadel-user-pre",
                            )
                        )
                    db.session.commit()
                    user_id = user.id

                def _reject_password(url, *, data=None, json_body=None, headers=None, method=None):
                    if url.endswith("/v2/sessions"):
                        raise NotFound(description="User could not be found")
                    self.fail(f"Unexpected URL: {url}")

                client = self.app.test_client()
                # A wrong password gets the same 401 as an unknown email.
                _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _reject_password))
                wrong = client.post(
                    "/v1/auth/login/password",
                    json={"email": email, "password": "wrong-password"},
                )
                self.assertEqual(wrong.status_code, 401, wrong.get_json())
                self.assertEqual(wrong.get_json()["message"], "Invalid email or password.")

                _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
                res = client.post(
                    "/v1/auth/login/password",
                    json={"email": email, "password": "password123", "next": "/search"},
                )
                self.assertEqual(res.status_code, 200, res.get_json())
                payload = res.get_json()
                self.assertEqual(payload["status"], "legal_required")
                self.assertEqual(payload["user"]["id"], user_id)
                # No session before the terms are accepted.
                self.assertNotIn("session_token", payload)

                finalize = client.post(
                    "/v1/auth/zitadel/finalize",
                    json={
                        "legal": {
                            "checked_at_ms": 1700000000000,
                            "docs": ["tos", "privacy", "license"],
                        }
                    },
                )
                self.assertEqual(finalize.status_code, 200, finalize.get_json())
                self.assertEqual(finalize.get_json()["status"], "authenticated")

                with self.app.app_context():
                    self.assertTrue(
                        backend_app._user_has_current_legal_acceptances(user_id=user_id)
                    )
                    link = AuthExternalSubject.query.filter_by(subject="zitadel-user-pre").first()
                    assert link is not None
                    self.assertEqual(link.user_id, user_id)
                    self.assertEqual(AuthUser.query.filter_by(email=email).count(), 1)

    def test_password_login_migrates_existing_local_password_user_when_zitadel_user_missing(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_PROJECT_ID"] = "pandects-project-123"
        client = self.app.test_client()
        existing_user_id = self._create_local_user(
            email="legacy-password@example.com",
            password="password123",
            verified=True,
            legal=True,
        )


        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/sessions":
                raise NotFound(description="User could not be found")
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                self.assertEqual(method, "POST")
                self.assertIsInstance(json_body, dict)
                assert json_body is not None
                self.assertEqual(json_body["username"], "legacy-password@example.com")
                email_payload = self._dict_value(json_body, "email")
                self.assertIs(email_payload["isVerified"], True)
                return {"userId": "zitadel-user-migrated"}
            if url == "https://pandects-test-zitadel.example.com/management/v1/users/grants/_search":
                self.assertEqual(method, "POST")
                return {"result": []}
            if url == "https://pandects-test-zitadel.example.com/management/v1/users/zitadel-user-migrated/grants":
                self.assertEqual(method, "POST")
                return {"id": "grant-123"}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        try:
            res = client.post(
                "/v1/auth/login/password",
                json={
                    "email": "legacy-password@example.com",
                    "password": "password123",
                },
            )
        finally:
            os.environ.pop("AUTH_ZITADEL_PROJECT_ID", None)

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["user"]["id"], existing_user_id)

        with self.app.app_context():
            link = AuthExternalSubject.query.filter_by(
                issuer="https://pandects-test-zitadel.example.com",
                subject="zitadel-user-migrated",
            ).first()
            self.assertIsNotNone(link)

    def test_password_signup_requires_legal_then_verifies_then_finalizes(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()

        original_send_resend_text_email = email_runtime_module.send_resend_text_email
        original_send_welcome_email = email_runtime_module.send_welcome_email
        original_async_enabled = side_effects_module.ASYNC_SIDE_EFFECTS_ENABLED
        sent_verification = {"called": False}
        sent_notifications: list[dict[str, str]] = []
        created_signup_payloads: list[dict[str, object]] = []

        def _fake_send_resend_text_email(*, to_email: str, subject: str, text: str, **_options: object) -> bool:
            sent_notifications.append({"to_email": to_email, "subject": subject, "text": text})
            return True

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if method == "GET" and "/v2/users/" in url:
                return self._provider_user(email="new-password-user@example.com")
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-new-user/email/send":
                self.assertEqual(method, "POST")
                self.assertEqual(
                    json_body,
                    {
                        "sendCode": {
                            "urlTemplate": "http://localhost:8080/verify-email?user_id={{.UserID}}&code={{.Code}}&org_id={{.OrgID}}"
                        }
                    },
                )
                sent_verification["called"] = True
                return {"details": {}}
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/v2/users/human")
            self.assertEqual(method, "POST")
            self.assertIsInstance(json_body, dict)
            assert json_body is not None
            created_signup_payloads.append(json_body)
            self.assertEqual(json_body["username"], "new-password-user@example.com")
            profile_payload = self._dict_value(json_body, "profile")
            email_payload = self._dict_value(json_body, "email")
            self.assertEqual(profile_payload["givenName"], "New")
            self.assertEqual(profile_payload["familyName"], "User")
            self.assertEqual(email_payload["email"], "new-password-user@example.com")
            self.assertNotIn("sendCode", email_payload)
            self.assertIs(email_payload["isVerified"], False)
            return {"userId": "zitadel-new-user"}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        email_runtime_module.send_resend_text_email = _fake_send_resend_text_email
        email_runtime_module.send_welcome_email = lambda **_kwargs: None
        side_effects_module.ASYNC_SIDE_EFFECTS_ENABLED = False
        try:
            res = client.post(
                "/v1/auth/signup/password",
                json={
                    "email": "new-password-user@example.com",
                    "password": "Secr3tP4ss!",
                    "first_name": "New",
                    "last_name": "User",
                    "next": "/search?year=2024&q=return-test#results",
                },
            )
            self.assertEqual(res.status_code, 200)
            payload = res.get_json()
            self.assertEqual(payload["status"], "legal_required")

            finalize = client.post(
                "/v1/auth/zitadel/finalize",
                json={
                    "legal": {
                        "checked_at_ms": 1_715_000_000_000,
                        "docs": ["tos", "privacy", "license"],
                    }
                },
            )
        finally:
            email_runtime_module.send_resend_text_email = original_send_resend_text_email
            email_runtime_module.send_welcome_email = original_send_welcome_email
            side_effects_module.ASYNC_SIDE_EFFECTS_ENABLED = original_async_enabled

        self.assertEqual(finalize.status_code, 200)
        finalize_payload = finalize.get_json()
        self.assertEqual(finalize_payload["status"], "verification_required")
        self.assertEqual(len(created_signup_payloads), 1)
        endpoint = "/v1/auth/email/verify/confirm"
        cookie = client.get_cookie("pdcts_verify_return", path=endpoint)
        assert cookie is not None
        self.assertTrue(cookie.http_only)
        self.assertEqual(cookie.max_age, 900)
        self.assertNotIn("return-test", cookie.value)
        self.assertNotIn(finalize_payload["user"]["id"], cookie.value)
        verify, _ = self._verify_confirm_fake_fetch(
            subject="zitadel-new-user", email="new-password-user@example.com"
        )
        with patch.object(backend_app, "_oauth_fetch_json", verify):
            confirmed = client.post(
                endpoint, json={"user_id": "zitadel-new-user", "code": "123456", "next": "/account"}
            )
        self.assertEqual(confirmed.status_code, 200, confirmed.get_json())
        self.assertEqual(confirmed.get_json()["next_path"], "/search?year=2024&q=return-test#results")
        self.assertIsNone(client.get_cookie("pdcts_verify_return", path=endpoint))
        self.assertTrue(sent_verification["called"])
        self.assertEqual(len(sent_notifications), 1)
        self.assertEqual(sent_notifications[0]["to_email"], notifications_module.admin_notification_email())
        self.assertEqual(sent_notifications[0]["subject"], "New Pandects signup")
        self.assertIn("Full name: New User", sent_notifications[0]["text"])
        self.assertIn("Email: new-password-user@example.com", sent_notifications[0]["text"])
        self.assertIn("Provider: password", sent_notifications[0]["text"])
        self.assertRegex(sent_notifications[0]["text"], r"Signup date: \d{4}-\d{2}-\d{2}")
        self.assertRegex(sent_notifications[0]["text"], r"Signup time: \d{2}:\d{2}:\d{2} UTC")

    def test_password_signup_assigns_default_zitadel_project_roles_when_project_is_configured(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_PROJECT_ID"] = "pandects-project-123"
        client = self.app.test_client()

        grant_calls: list[tuple[str, str | None, dict[str, object] | None]] = []

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                return {"userId": "zitadel-role-grant-user"}
            if url == "https://pandects-test-zitadel.example.com/management/v1/users/grants/_search":
                grant_calls.append((url, method, json_body))
                return {"result": []}
            if url == "https://pandects-test-zitadel.example.com/management/v1/users/zitadel-role-grant-user/grants":
                grant_calls.append((url, method, json_body))
                return {"id": "grant-123"}
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-role-grant-user/email/send":
                return {"details": {}}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        try:
            res = client.post(
                "/v1/auth/signup/password",
                json={
                    "email": "role-grant@example.com",
                    "password": "Secr3tP4ss!",
                    "next": "/account",
                },
            )
        finally:
            os.environ.pop("AUTH_ZITADEL_PROJECT_ID", None)

        self.assertEqual(res.status_code, 200)
        signup_payload = res.get_json()
        self.assertEqual(signup_payload["status"], "legal_required")
        self.assertEqual(len(grant_calls), 2)
        self.assertEqual(grant_calls[0][0], "https://pandects-test-zitadel.example.com/management/v1/users/grants/_search")
        self.assertEqual(grant_calls[0][1], "POST")
        self.assertEqual(
            grant_calls[0][2],
            {
                "queries": [
                    {"user_id_query": {"user_id": "zitadel-role-grant-user"}},
                    {"project_id_query": {"project_id": "pandects-project-123"}},
                ]
            },
        )
        self.assertEqual(
            grant_calls[1][0],
            "https://pandects-test-zitadel.example.com/management/v1/users/zitadel-role-grant-user/grants",
        )
        self.assertEqual(grant_calls[1][1], "POST")
        self.assertEqual(
            grant_calls[1][2],
            {
                "projectId": "pandects-project-123",
                "roleKeys": [
                    "agreements_read",
                    "agreements_read_fulltext",
                    "agreements_search",
                    "sections_search",
                ],
            },
        )

    def test_password_signup_updates_existing_zitadel_project_grant_when_roles_are_missing(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_PROJECT_ID"] = "pandects-project-123"
        client = self.app.test_client()

        grant_calls: list[tuple[str, str | None, dict[str, object] | None]] = []

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                return {"userId": "zitadel-role-update-user"}
            if url == "https://pandects-test-zitadel.example.com/management/v1/users/grants/_search":
                grant_calls.append((url, method, json_body))
                return {
                    "result": [
                        {
                            "id": "grant-123",
                            "roleKeys": ["agreements_read"],
                        }
                    ]
                }
            if (
                url
                == "https://pandects-test-zitadel.example.com/management/v1/users/zitadel-role-update-user/grants/grant-123"
            ):
                grant_calls.append((url, method, json_body))
                return {"id": "grant-123"}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        try:
            res = client.post(
                "/v1/auth/signup/password",
                json={
                    "email": "role-update@example.com",
                    "password": "Secr3tP4ss!",
                    "next": "/account",
                },
            )
        finally:
            os.environ.pop("AUTH_ZITADEL_PROJECT_ID", None)

        self.assertEqual(res.status_code, 200)
        signup_payload = res.get_json()
        self.assertEqual(signup_payload["status"], "legal_required")
        self.assertEqual(len(grant_calls), 2)
        self.assertEqual(grant_calls[0][1], "POST")
        self.assertEqual(grant_calls[1][1], "PUT")
        self.assertEqual(
            grant_calls[1][2],
            {
                "projectId": "pandects-project-123",
                "roleKeys": [
                    "agreements_read",
                    "agreements_read_fulltext",
                    "agreements_search",
                    "sections_search",
                ],
            },
        )

    def test_password_signup_does_not_resume_a_verified_account_without_current_terms(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            user_id = self._create_local_user(
                email="resume-signup@example.com",
                password="Secr3tP4ss!",
                verified=True,
                legal=False,
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-resume-user",
                )
            )
            db.session.commit()


        def _only_a_lookup(url: str, **_kwargs: object) -> dict[str, object]:
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/v2/users")
            return {"result": []}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _only_a_lookup))
        res = client.post(
            "/v1/auth/signup/password",
            json={
                "email": "resume-signup@example.com",
                "password": "Secr3tP4ss!",
                "first_name": "Resume",
                "last_name": "Signup",
                "next": "/account",
            },
        )

        # A verified account gets the terms prompt after a password check at
        # /login/password. The sign-up form answers as for a new address.
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertEqual(payload["user"]["email"], "resume-signup@example.com")
        self.assertNotEqual(payload["user"]["id"], user_id)

    def test_password_signup_masks_existing_verified_account_to_prevent_enumeration(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            user_id = self._create_local_user(
                email="taken@example.com",
                password="Secr3tP4ss!",
                verified=True,
                legal=True,
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-taken-user",
                )
            )
            db.session.commit()


        def _only_a_lookup(url: str, **_kwargs: object) -> dict[str, object]:
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/v2/users")
            return {"result": []}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _only_a_lookup))
        res = client.post(
            "/v1/auth/signup/password",
            json={
                "email": "taken@example.com",
                "password": "AnotherP4ss!",
                "next": "/account",
            },
        )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertEqual(payload["user"]["email"], "taken@example.com")
        # The id must be a placeholder, not the real user id and not an
        # obviously-fake empty string — both would let an unauthenticated
        # caller distinguish "existing" from "new".
        masked_id = payload["user"]["id"]
        self.assertIsInstance(masked_id, str)
        self.assertNotEqual(masked_id, user_id)
        self.assertNotEqual(masked_id, "")
        self.assertEqual(len(masked_id), 36)

    def test_password_signup_requires_captcha_token_when_turnstile_enabled(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["TURNSTILE_ENABLED"] = "1"
        os.environ["TURNSTILE_SITE_KEY"] = "test-site-key"
        os.environ["TURNSTILE_SECRET_KEY"] = "test-secret-key"
        client = self.app.test_client()
        try:
            res = client.post(
                "/v1/auth/signup/password",
                json={
                    "email": "needs-captcha@example.com",
                    "password": "Secr3tP4ss!",
                    "next": "/account",
                },
            )
        finally:
            os.environ.pop("TURNSTILE_ENABLED", None)
            os.environ.pop("TURNSTILE_SITE_KEY", None)
            os.environ.pop("TURNSTILE_SECRET_KEY", None)

        self.assertEqual(res.status_code, 412)
        payload = res.get_json()
        self.assertEqual(payload["error"], "captcha_required")

    def test_password_signup_pending_no_legal_and_unverified_returns_legal_required(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            user_id = self._create_local_user(
                email="pending-no-legal@example.com",
                password="Secr3tP4ss!",
                verified=False,
                legal=False,
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-pending-no-legal-user",
                )
            )
            db.session.commit()

        calls: list[tuple[str | None, str]] = []

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            calls.append((method, url.removeprefix("https://pandects-test-zitadel.example.com")))
            if method == "DELETE":
                return {}
            if method == "GET":
                return self._provider_user(email="pending-no-legal@example.com")
            assert json_body is not None
            self.assertEqual(self._dict_value(json_body, "password")["password"], "DifferentP4ss!")
            return {"userId": "zitadel-new-pending-user"}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/signup/password",
            json={
                "email": "pending-no-legal@example.com",
                "password": "DifferentP4ss!",
                "next": "/account",
            },
        )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertEqual(payload["user"]["email"], "pending-no-legal@example.com")
        self.assertEqual(
            calls,
            [
                ("GET", "/v2/users/zitadel-pending-no-legal-user"),
                ("DELETE", "/v2/users/zitadel-pending-no-legal-user"),
                ("POST", "/v2/users/human"),
            ],
        )

    def test_password_signup_recreates_missing_remote_user_for_pending_account(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            user_id = self._create_local_user(
                email="pending-missing-remote@example.com",
                password="OldP4ssword!",
                verified=False,
                legal=False,
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-stale-pending-user",
                )
            )
            db.session.commit()


        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-stale-pending-user":
                self.assertIn(method, ("GET", "DELETE"))
                raise NotFound(description="User could not be found")
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                self.assertEqual(method, "POST")
                self.assertIsInstance(json_body, dict)
                assert json_body is not None
                self.assertEqual(json_body["username"], "pending-missing-remote@example.com")
                password_payload = self._dict_value(json_body, "password")
                email_payload = self._dict_value(json_body, "email")
                self.assertEqual(password_payload["password"], "NewP4ssword!")
                self.assertIs(email_payload["isVerified"], False)
                return {"userId": "zitadel-recreated-pending-user"}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/signup/password",
            json={
                "email": "pending-missing-remote@example.com",
                "password": "NewP4ssword!",
                "next": "/account",
            },
        )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertEqual(payload["user"]["email"], "pending-missing-remote@example.com")

        with self.app.app_context():
            link = AuthExternalSubject.query.filter_by(
                user_id=user_id,
                issuer="https://pandects-test-zitadel.example.com",
            ).one()
            self.assertEqual(link.subject, "zitadel-recreated-pending-user")

    def test_password_signup_existing_unverified_user_resends_verification_after_the_terms(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            user_id = self._create_local_user(
                email="verify-again@example.com",
                password="Secr3tP4ss!",
                verified=False,
                legal=True,
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-verify-again-user",
                )
            )
            db.session.commit()


        sent: list[str] = []

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if method == "GET" and "/v2/users/" in url:
                return self._provider_user(email="verify-again@example.com")
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-verify-again-user":
                self.assertEqual(method, "DELETE")
                return {}
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                self.assertEqual(method, "POST")
                return {"userId": "zitadel-verify-again-new-user"}
            self.assertEqual(
                url,
                "https://pandects-test-zitadel.example.com/v2/users/zitadel-verify-again-new-user/email/send",
            )
            self.assertEqual(method, "POST")
            self.assertEqual(
                json_body,
                {
                    "sendCode": {
                        "urlTemplate": "http://localhost:8080/verify-email?user_id={{.UserID}}&code={{.Code}}&org_id={{.OrgID}}"
                    }
                },
            )
            sent.append("zitadel-verify-again-new-user")
            return {"details": {}}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/signup/password",
            json={
                "email": "verify-again@example.com",
                "password": "Secr3tP4ss!",
                "next": "/account",
            },
        )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        # The terms come first even if they were accepted: the step must be the
        # same for every email.
        self.assertEqual(payload["status"], "legal_required")
        self.assertEqual(payload["user"]["email"], "verify-again@example.com")
        self.assertEqual(sent, [])

        finalize = client.post(
            "/v1/auth/zitadel/finalize",
            json={
                "legal": {
                    "checked_at_ms": 1_715_000_000_000,
                    "docs": ["tos", "privacy", "license"],
                }
            },
        )

        self.assertEqual(finalize.status_code, 200)
        self.assertEqual(finalize.get_json()["status"], "verification_required")
        self.assertEqual(sent, ["zitadel-verify-again-new-user"])

    def test_password_signup_defers_verification_send_until_finalize(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()

        signup_payloads: list[dict[str, object]] = []
        sent_verification = {"called": False}

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if method == "GET" and "/v2/users/" in url:
                return self._provider_user(email="deferred-verify@example.com")
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                self.assertEqual(method, "POST")
                self.assertIsInstance(json_body, dict)
                assert json_body is not None
                signup_payloads.append(json_body)
                email_payload = self._dict_value(json_body, "email")
                self.assertNotIn("sendCode", email_payload)
                self.assertIs(email_payload["isVerified"], False)
                return {"userId": "zitadel-deferred-verify-user"}
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-deferred-verify-user/email/send":
                self.assertEqual(method, "POST")
                sent_verification["called"] = True
                return {"details": {}}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/signup/password",
            json={
                "email": "deferred-verify@example.com",
                "password": "Secr3tP4ss!",
                "next": "/account",
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertFalse(sent_verification["called"])

        finalize = client.post(
            "/v1/auth/zitadel/finalize",
            json={
                "legal": {
                    "checked_at_ms": 1_715_000_000_000,
                    "docs": ["tos", "privacy", "license"],
                }
            },
        )

        self.assertEqual(len(signup_payloads), 1)
        self.assertEqual(finalize.status_code, 200)
        finalize_payload = finalize.get_json()
        self.assertEqual(finalize_payload["status"], "verification_required")
        self.assertTrue(sent_verification["called"])

    def test_password_reset_request_migrates_local_user_and_requests_reset_link(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        os.environ["AUTH_ZITADEL_PROJECT_ID"] = "pandects-project-123"
        client = self.app.test_client()
        self._create_local_user(
            email="reset-me@example.com",
            password="password123",
            verified=True,
            legal=True,
        )

        seen_reset = {"called": False}

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/users/human":
                self.assertIsInstance(json_body, dict)
                assert json_body is not None
                email_payload = self._dict_value(json_body, "email")
                self.assertIs(email_payload["isVerified"], True)
                return {"userId": "zitadel-reset-user"}
            if url == "https://pandects-test-zitadel.example.com/management/v1/users/grants/_search":
                self.assertEqual(method, "POST")
                return {"result": []}
            if url == "https://pandects-test-zitadel.example.com/management/v1/users/zitadel-reset-user/grants":
                self.assertEqual(method, "POST")
                return {"id": "grant-123"}
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-reset-user/password_reset":
                self.assertEqual(method, "POST")
                self.assertIsInstance(json_body, dict)
                assert json_body is not None
                send_link_payload = self._dict_value(json_body, "sendLink")
                url_template = send_link_payload["urlTemplate"]
                if not isinstance(url_template, str):
                    self.fail("Expected reset URL template.")
                self.assertIn("/reset-password/confirm", url_template)
                seen_reset["called"] = True
                return {"details": {}}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        try:
            res = client.post(
                "/v1/auth/password-reset/request",
                json={"email": "reset-me@example.com"},
            )
        finally:
            os.environ.pop("AUTH_ZITADEL_PROJECT_ID", None)

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {"status": "requested"})
        self.assertTrue(seen_reset["called"])

    def test_password_reset_request_sends_reset_for_unverified_linked_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            user_id = self._create_local_user(
                email="unverified-reset@example.com",
                password="password123",
                verified=False,
                legal=False,
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-unverified-reset-user",
                )
            )
            db.session.commit()

        seen_reset = {"called": False}

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if method == "GET":
                self.assertTrue(url.endswith("/v2/users/zitadel-unverified-reset-user"), url)
                return {
                    "user": {
                        "human": {
                            "email": {"email": "unverified-reset@example.com", "isVerified": False}
                        }
                    }
                }
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-unverified-reset-user/password_reset":
                self.assertEqual(method, "POST")
                self.assertIsInstance(json_body, dict)
                assert json_body is not None
                send_link_payload = self._dict_value(json_body, "sendLink")
                url_template = send_link_payload["urlTemplate"]
                if not isinstance(url_template, str):
                    self.fail("Expected reset URL template.")
                self.assertIn("/reset-password/confirm", url_template)
                seen_reset["called"] = True
                return {"details": {}}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/password-reset/request",
            json={"email": "unverified-reset@example.com"},
        )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {"status": "requested"})
        self.assertTrue(seen_reset["called"])

    def test_password_login_requires_verified_email(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()


        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/sessions":
                self.assertEqual(method, "POST")
                return {"sessionId": "zitadel-session"}
            if url == "https://pandects-test-zitadel.example.com/v2/sessions/zitadel-session":
                if method == "PATCH":
                    return {"details": {}}
                self.assertEqual(method, "GET")
                return {
                    "session": {
                        "factors": {
                            "user": {
                                "id": "zitadel-unverified-user",
                                "displayName": "Unverified User",
                            },
                            "password": {"verifiedAt": "2026-01-01T00:00:00Z"},
                        }
                    }
                }
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-unverified-user":
                self.assertEqual(method, "GET")
                return {
                    "user": {
                        "human": {
                            "email": {
                                "email": "unverified@example.com",
                                "isVerified": False,
                            },
                            "profile": {
                                "displayName": "Unverified User",
                            },
                        }
                    }
                }
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/login/password",
            json={
                "email": "unverified@example.com",
                "password": "Secr3tP4ss!",
                "next": "/account",
            },
        )

        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["message"], "Verify your email before signing in.")

    def test_email_verify_resend_resends_for_unverified_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            user_id = self._create_local_user(
                email="resend-verify@example.com",
                password="Secr3tP4ss!",
                verified=False,
                legal=True,
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-resend-verify-user",
                )
            )
            db.session.commit()


        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-resend-verify-user":
                self.assertEqual(method, "GET")
                return {
                    "user": {
                        "human": {
                            "email": {
                                "email": "resend-verify@example.com",
                                "isVerified": False,
                            },
                            "profile": {"displayName": "Resend Verify"},
                        }
                    }
                }
            if (
                url
                == "https://pandects-test-zitadel.example.com/v2/users/zitadel-resend-verify-user/email/send"
            ):
                self.assertEqual(method, "POST")
                self.assertEqual(
                    json_body,
                    {
                        "sendCode": {
                            "urlTemplate": "http://localhost:8080/verify-email?user_id={{.UserID}}&code={{.Code}}&org_id={{.OrgID}}"
                        }
                    },
                )
                return {"details": {}}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/email/verify/resend",
            json={"email": "resend-verify@example.com"},
        )

        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["status"], "verification_required")
        self.assertEqual(payload["user"]["email"], "resend-verify@example.com")

    def test_email_verify_resend_unknown_email_returns_same_shape_without_zitadel_calls(self):
        client = self.app.test_client()

        def _fail_oauth_fetch_json(url: str, **_kwargs: object):
            self.fail(f"Unexpected ZITADEL call: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fail_oauth_fetch_json))
        res = client.post(
            "/v1/auth/email/verify/resend",
            json={"email": "nobody-here@example.com"},
        )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.get_json(),
            {"status": "verification_required", "user": {"email": "nobody-here@example.com"}},
        )

    def _provider_user(self, *, email: str) -> dict[str, object]:
        """ZITADEL's answer for a user whose email is not verified yet."""
        return {
            "user": {
                "human": {
                    "email": {"email": email, "isVerified": False},
                    "profile": {"displayName": email},
                }
            }
        }

    def _browser_that_signed_up(self, subject: str):
        """A client with the cookie that the sign-up answer sets for ``subject``."""
        client = self.app.test_client()
        with self.app.test_request_context():
            response = self.app.response_class()
            set_signup_cookie(response, subject=subject)
        value = response.headers["Set-Cookie"].split(";", 1)[0].split("=", 1)[1]
        client.set_cookie("pdcts_signup", value, path="/v1/auth/email/verify/confirm")
        return client

    def _verify_confirm_fake_fetch(self, *, subject: str, email: str, verify_error: Exception | None = None):
        calls: list[tuple[str, str | None]] = []

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            calls.append((url, method))
            base = f"https://pandects-test-zitadel.example.com/v2/users/{subject}"
            if url == f"{base}/email/verify":
                self.assertEqual(method, "POST")
                self.assertEqual(json_body, {"verificationCode": "123456"})
                if verify_error is not None:
                    raise verify_error
                return {"details": {}}
            if url == base:
                self.assertEqual(method, "GET")
                return {
                    "user": {
                        "human": {
                            "email": {"email": email, "isVerified": True},
                            "profile": {"displayName": "Verify Confirm"},
                        }
                    }
                }
            self.fail(f"Unexpected URL: {url}")

        return _fake_oauth_fetch_json, calls

    def test_verification_destination_is_short_lived_and_account_bound(self):
        path = "/v1/auth/oauth/authorize?client_id=example&state=pending&code_challenge=challenge"
        with self.app.test_request_context():
            response = self.app.response_class()
            set_verification_return(response, "owner", path)
            cookie = response.headers["Set-Cookie"].split(";", 1)[0]
        with self.app.test_request_context(headers={"Cookie": cookie}):
            self.assertIsNone(verification_return("other"))
            self.assertEqual(verification_return("owner"), path)
            with patch("time.time", return_value=time.time() + 901):
                self.assertIsNone(verification_return("owner"))
        with self.app.test_request_context(headers={"Cookie": "pdcts_verify_return=invalid"}):
            self.assertIsNone(verification_return("owner"))

    def test_email_verify_confirm_authenticates_linked_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self._browser_that_signed_up("zitadel-verify-confirm-user")
        with self.app.app_context():
            user_id = self._create_local_user(
                email="verify-confirm@example.com", verified=False, legal=True
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-verify-confirm-user",
                )
            )
            db.session.commit()

        fake_fetch, calls = self._verify_confirm_fake_fetch(
            subject="zitadel-verify-confirm-user", email="verify-confirm@example.com"
        )
        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", fake_fetch))
        res = client.post(
            "/v1/auth/email/verify/confirm",
            json={
                "user_id": " zitadel-verify-confirm-user ",
                "code": " 123456 ",
                "next": "/search",
            },
        )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("Cache-Control"), "no-store")
        payload = res.get_json()
        self.assertEqual(payload["status"], "authenticated")
        self.assertEqual(payload["next_path"], "/search")
        self.assertEqual(payload["user"], {"id": user_id, "email": "verify-confirm@example.com"})
        self.assertIsInstance(payload.get("session_token"), str)
        self.assertEqual([method for _url, method in calls], ["POST", "GET"])

    def test_email_verify_confirm_without_legal_gets_inline_prompt(self):
        # An unverified, linked account with no legal acceptances is told to
        # verify its email at sign-in. The verify link must then reach the
        # inline legal prompt and finish sign-in.
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self._browser_that_signed_up("zitadel-verify-no-legal-user")
        with self.app.app_context():
            user_id = self._create_local_user(
                email="verify-no-legal@example.com", verified=False, legal=False
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-verify-no-legal-user",
                )
            )
            db.session.commit()

        fake_fetch, _calls = self._verify_confirm_fake_fetch(
            subject="zitadel-verify-no-legal-user", email="verify-no-legal@example.com"
        )
        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", fake_fetch))
        res = client.post(
            "/v1/auth/email/verify/confirm",
            json={"user_id": "zitadel-verify-no-legal-user", "code": "123456", "next": "/search"},
        )
        self.assertEqual(res.status_code, 200, res.get_json())
        payload = res.get_json()
        self.assertEqual(payload["status"], "legal_required")
        self.assertNotIn("session_token", payload)

        finalize = client.post(
            "/v1/auth/zitadel/finalize",
            json={
                "legal": {
                    "checked_at_ms": 1700000000000,
                    "docs": ["tos", "privacy", "license"],
                }
            },
        )
        self.assertEqual(finalize.status_code, 200, finalize.get_json())
        self.assertEqual(finalize.get_json()["status"], "authenticated")
        self.assertIsInstance(finalize.get_json().get("session_token"), str)

        with self.app.app_context():
            self.assertTrue(backend_app._user_has_current_legal_acceptances(user_id=user_id))

    def test_email_verify_confirm_propagates_zitadel_rejection(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self._browser_that_signed_up("zitadel-bad-code-user")
        fake_fetch, calls = self._verify_confirm_fake_fetch(
            subject="zitadel-bad-code-user",
            email="bad-code@example.com",
            verify_error=Conflict(description="Code is invalid."),
        )
        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", fake_fetch))
        res = client.post(
            "/v1/auth/email/verify/confirm",
            json={"user_id": "zitadel-bad-code-user", "code": "123456"},
        )

        self.assertEqual(res.status_code, 409)
        self.assertEqual(res.get_json(), {"error": "conflict", "message": "Code is invalid."})
        self.assertEqual([method for _url, method in calls], ["GET", "POST"])
        with self.app.app_context():
            self.assertIsNone(AuthUser.query.filter_by(email="bad-code@example.com").first())

    def test_email_verify_confirm_requires_user_id_and_code(self):
        client = self.app.test_client()
        missing_user = client.post("/v1/auth/email/verify/confirm", json={"code": "123456"})
        self.assertEqual(missing_user.status_code, 400)
        self.assertEqual(missing_user.get_json()["message"], "User ID is required.")
        missing_code = client.post("/v1/auth/email/verify/confirm", json={"user_id": "abc"})
        self.assertEqual(missing_code.status_code, 400)
        self.assertEqual(missing_code.get_json()["message"], "Verification code is required.")

    def test_zitadel_email_notification_verification_uses_pandects_email_sender(self):
        client = self.app.test_client()
        payload = {
            "contextInfo": {"recipientEmailAddress": "verify-target@example.com"},
            "templateData": {"url": "http://localhost:8080/verify-email?user_id=u&code=c"},
            "args": {"code": "17UA42"},
        }

        with patch.object(auth_routes, "send_pandects_auth_email") as send_email:
            res = client.post(
                "/v1/auth/zitadel/notifications/email",
                data=json.dumps(payload),
                headers=self._zitadel_signature_headers(payload),
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {"status": "sent"})
        send_email.assert_called_once_with(
            notification_type="verify-email",
            to_email="verify-target@example.com",
            action_url="http://localhost:8080/verify-email?user_id=u&code=c",
        )

    def test_zitadel_email_notification_reset_uses_pandects_email_sender(self):
        client = self.app.test_client()
        payload = {
            "contextInfo": {"recipientEmailAddress": "reset-target@example.com"},
            "templateData": {"url": "http://localhost:8080/reset-password/confirm?user_id=u&code=c"},
            "args": {"code": "95HQ2"},
        }

        with patch.object(auth_routes, "send_pandects_auth_email") as send_email:
            res = client.post(
                "/v1/auth/zitadel/notifications/email",
                data=json.dumps(payload),
                headers=self._zitadel_signature_headers(payload),
            )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {"status": "sent"})
        send_email.assert_called_once_with(
            notification_type="reset-password",
            to_email="reset-target@example.com",
            action_url="http://localhost:8080/reset-password/confirm?user_id=u&code=c",
        )

    def test_zitadel_email_notification_rejects_invalid_signature(self):
        client = self.app.test_client()
        payload = {
            "contextInfo": {"recipientEmailAddress": "verify-target@example.com"},
            "templateData": {"url": "http://localhost:8080/verify-email?user_id=u&code=c"},
        }

        res = client.post(
            "/v1/auth/zitadel/notifications/email",
            data=json.dumps(payload),
            headers={"Content-Type": "application/json", "Zitadel-Signature": "t=1,v1=bad"},
        )

        assert_error(self, res, 401, "unauthorized")

    def test_password_reset_confirm_updates_password_via_zitadel(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        with self.app.app_context():
            link_pending_account("zitadel-reset-user", issuer=os.environ["MCP_OIDC_ISSUER"])

        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            if method == "GET" and (found := user_lookup_answer(url)) is not None:
                return found
            self.assertEqual(method, "POST")
            if url == "https://pandects-test-zitadel.example.com/v2/users/zitadel-reset-user/links/_search":
                return {"details": {}}
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/v2/users/zitadel-reset-user/password")
            self.assertEqual(
                json_body,
                {
                    "verificationCode": "reset-code-123",
                    "newPassword": {
                        "password": "N3wPassw0rd!",
                        "changeRequired": False,
                    },
                },
            )
            return {"details": {}}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/password-reset/confirm",
            json={
                "user_id": "zitadel-reset-user",
                "code": "reset-code-123",
                "password": "N3wPassw0rd!",
            },
        )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {"status": "updated"})

    def test_zitadel_website_auth_repeat_login_reuses_linked_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["MCP_ZITADEL_CLIENT_ID"] = "test-zitadel-client-id"
        os.environ["MCP_OIDC_ISSUER"] = "https://pandects-test-zitadel.example.com"
        os.environ["MCP_OIDC_AUTHORIZATION_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/authorize"
        )
        os.environ["MCP_OIDC_TOKEN_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/token"
        )
        client = self.app.test_client()

        token_counter = {"value": 0}

        def _fake_oauth_fetch_json(url: str, *, data: dict[str, str] | None = None):
            token_counter["value"] += 1
            return {"access_token": f"zitadel-repeat-token-{token_counter['value']}"}

        def _fake_authenticate_external_identity(
            *, access_token: str, provider_name: str | None = None
        ):
            self.assertEqual(provider_name, "zitadel")
            return type(
                "ExternalIdentityStub",
                (),
                {
                    "issuer": "https://pandects-test-zitadel.example.com",
                    "subject": "zitadel-repeat-user",
                    "claims": {
                        "email": "repeat-zitadel@example.com",
                        "email_verified": True,
                    },
                },
            )()

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        _ = self.enterContext(patch.object(backend_app, "_authenticate_external_identity", _fake_authenticate_external_identity))
        for _ in range(2):
            res = client.get("/v1/auth/zitadel/start?next=/account&provider=email")
            self.assertEqual(res.status_code, 200)
            query = parse_qs(urlparse(res.get_json()["authorize_url"]).query)
            state = query.get("state", [None])[0]
            self.assertIsInstance(state, str)
            res = client.post(
                "/v1/auth/zitadel/complete",
                json={"code": "repeat-code", "state": state},
            )
            if res.get_json()["status"] == "legal_required":
                res = client.post(
                    "/v1/auth/zitadel/finalize",
                    json={
                        "legal": {
                            "checked_at_ms": 1700000000000,
                            "docs": ["tos", "privacy", "license"],
                        }
                    },
                )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.get_json()["status"], "authenticated")

        with self.app.app_context():
            users = AuthUser.query.filter_by(email="repeat-zitadel@example.com").all()
            rows = AuthExternalSubject.query.all()
            self.assertEqual(len(users), 1)
            self.assertEqual(len(rows), 1)

    def test_zitadel_mcp_token_flow_returns_access_token_for_current_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["MCP_IDENTITY_PROVIDER"] = "zitadel"
        os.environ["MCP_ZITADEL_CLIENT_ID"] = "test-zitadel-client-id"
        os.environ["MCP_OIDC_ISSUER"] = "https://pandects-test-zitadel.example.com"
        os.environ["MCP_OIDC_AUTHORIZATION_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/authorize"
        )
        os.environ["MCP_OIDC_TOKEN_ENDPOINT"] = (
            "https://pandects-test-zitadel.example.com/oauth/v2/token"
        )
        client = self.app.test_client()
        self._create_local_user(email="token-user@example.com")
        session_token = self._issue_bearer_session(email="token-user@example.com")
        auth_headers = {"Authorization": f"Bearer {session_token}"}


        def _fake_oauth_fetch_json(url: str, *, data: dict[str, str] | None = None):
            self.assertEqual(url, "https://pandects-test-zitadel.example.com/oauth/v2/token")
            if data is None:
                self.fail("Expected token request form data.")
            self.assertEqual(data["grant_type"], "authorization_code")
            return {
                "access_token": "test-mcp-access-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "sections:search agreements:search agreements:read",
            }

        def _fake_authenticate_external_identity(
            *, access_token: str, provider_name: str | None = None
        ):
            self.assertEqual(access_token, "test-mcp-access-token")
            self.assertEqual(provider_name, "zitadel")
            return type(
                "ExternalIdentityStub",
                (),
                {
                    "issuer": "https://pandects-test-zitadel.example.com",
                    "subject": "zitadel-token-user",
                    "claims": {
                        "email": "token-user@example.com",
                        "email_verified": True,
                    },
                },
            )()

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        _ = self.enterContext(patch.object(backend_app, "_authenticate_external_identity", _fake_authenticate_external_identity))
        start = client.get("/v1/auth/mcp-token/start?next=/account", headers=auth_headers)
        self.assertEqual(start.status_code, 200)
        query = parse_qs(urlparse(start.get_json()["authorize_url"]).query)
        state = query.get("state", [None])[0]
        self.assertIsInstance(state, str)

        res = client.post(
            "/v1/auth/zitadel/complete",
            json={"code": "token-code", "state": state},
            headers=auth_headers,
        )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.get_json(),
            {
                "status": "mcp_token",
                "next_path": "/account",
                "access_token": "test-mcp-access-token",
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "sections:search agreements:search agreements:read",
            },
        )
        with self.app.app_context():
            rows = AuthExternalSubject.query.all()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].subject, "zitadel-token-user")

    def test_oauth_facade_flow_registers_authorizes_and_initializes_mcp(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        user_id = self._create_local_user(email="oauth-facade@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="oauth-facade-zitadel-user",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="oauth-facade@example.com")
        client.get("/v1/auth/csrf")
        csrf = self._csrf_cookie_value(client)

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        # Pre-grant consent so /authorize mints a code instead of returning
        # the consent_required envelope.
        self._grant_oauth_consent(
            email="oauth-facade@example.com",
            client_id=client_id,
            scope="agreements:read",
        )

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 302)
        redirect_location = authorize.headers["Location"]
        parsed = urlparse(redirect_location)
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "codex.example.com")
        auth_code = parse_qs(parsed.query)["code"][0]

        token = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": auth_code,
                "redirect_uri": "https://codex.example.com/callback",
                "code_verifier": "test-verifier",
            },
        )
        self.assertEqual(token.status_code, 400)

        good_challenge = _pkce_challenge("good-verifier")
        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=test-state"
            f"&code_challenge={good_challenge}"
            "&code_challenge_method=S256"
        )
        auth_code = parse_qs(urlparse(authorize.headers["Location"]).query)["code"][0]
        token = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": auth_code,
                "redirect_uri": "https://codex.example.com/callback",
                "code_verifier": "good-verifier",
            },
        )
        self.assertEqual(token.status_code, 200)
        token_json = token.get_json()
        self.assertNotIn("refresh_token", token_json)
        access_token = token_json["access_token"]

        mcp = client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {access_token}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        self.assertEqual(mcp.status_code, 200)
        self.assertEqual(mcp.get_json()["result"]["serverInfo"]["name"], "pandects-mcp")

    def _issue_mcp_token_pair(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        user_id = self._create_local_user(email="refresh-issue@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="refresh-issue-zitadel-user",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="refresh-issue@example.com")

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        self._grant_oauth_consent(
            email="refresh-issue@example.com",
            client_id=client_id,
            scope="agreements:read",
        )

        good_challenge = _pkce_challenge("good-verifier")
        authorize_url = (
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=refresh-state"
            f"&code_challenge={good_challenge}"
            "&code_challenge_method=S256"
        )
        authorize = client.get(authorize_url)
        self.assertEqual(authorize.status_code, 302)
        auth_code = parse_qs(urlparse(authorize.headers["Location"]).query)["code"][0]

        token = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": auth_code,
                "redirect_uri": "https://codex.example.com/callback",
                "code_verifier": "good-verifier",
            },
        )
        self.assertEqual(token.status_code, 200)
        return client, user_id, client_id, authorize_url, token.get_json()

    def test_oauth_authorize_does_not_redirect_to_login_on_session_lookup_failure(self):
        client, _, _, authorize_url, _ = self._issue_mcp_token_pair()
        outage = OperationalError("SELECT auth_sessions", {}, Exception("connection dropped"))
        with patch("backend.auth.session_runtime.session_token_hash", side_effect=outage):
            assert_error(self, client.get(authorize_url), 503, "service_unavailable")
        retry = client.get(authorize_url)
        self.assertEqual(retry.status_code, 302)
        callback = urlparse(retry.headers["Location"])
        self.assertEqual(callback.netloc, "codex.example.com")
        self.assertIn("code", parse_qs(callback.query))

    def test_oauth_token_exchange_includes_refresh_token(self):
        *_, token_json = self._issue_mcp_token_pair()
        self.assertIn("access_token", token_json)
        self.assertIn("refresh_token", token_json)
        self.assertEqual(token_json["token_type"], "Bearer")
        self.assertIsInstance(token_json["expires_in"], int)

    def test_account_deletion_revokes_mcp_authorizations_for_only_that_user(self):
        client, user_id, client_id, authorize_url, tokens = self._issue_mcp_token_pair()
        self.assertEqual(client.get(authorize_url).status_code, 302)
        other = "other-grant@example.com"
        other_id = self._create_local_user(email=other)
        self._grant_oauth_consent(email=other, client_id=client_id, scope="agreements:read")
        with self.app.app_context():
            other_refresh = AuthOAuthRefreshToken()
            other_refresh.user_id = other_id
            other_refresh.client_id = client_id
            other_refresh.scope = "agreements:read"
            other_refresh.token_hash = "f" * 64
            other_refresh.family_id = str(uuid.uuid4())
            other_refresh.expires_at = backend_app._utc_now() + timedelta(days=30)
            db.session.add(other_refresh)
            other_code = AuthOAuthAuthorizationCode()
            other_code.user_id = other_id
            other_code.client_id = client_id
            other_code.scope = "agreements:read"
            other_code.code_hash = "e" * 64
            other_code.redirect_uri = "https://codex.example.com/callback"
            other_code.code_challenge = _pkce_challenge("other-verifier")
            other_code.code_challenge_method = "S256"
            other_code.expires_at = backend_app._utc_now() + timedelta(minutes=3)
            db.session.add(other_code)
            db.session.commit()
        client.get("/v1/auth/csrf")
        with patch.object(auth_routes.WebsiteAuthService, "_delete_zitadel_subjects_best_effort"):
            deleted = client.post(
                "/v1/auth/account/delete", json={"confirm": "Delete"},
                headers={"X-CSRF-Token": self._csrf_cookie_value(client)},
            )
        self.assertEqual(deleted.status_code, 200)
        with self.app.app_context():
            self.assertFalse(user_id_is_verified(user_id))
            self.assertIsNone(AuthUser.query.filter_by(id=user_id).one().email_verified_at)
            self.assertIsNotNone(AuthOAuthUserGrant.query.filter_by(user_id=user_id).one().revoked_at)
            self.assertIsNotNone(AuthOAuthRefreshToken.query.filter_by(user_id=user_id).one().revoked_at)
            self.assertEqual(AuthOAuthAuthorizationCode.query.filter_by(user_id=user_id, used_at=None).count(), 0)
            self.assertIsNone(AuthOAuthUserGrant.query.filter_by(user_id=other_id).one().revoked_at)
            self.assertIsNone(AuthOAuthRefreshToken.query.filter_by(user_id=other_id).one().revoked_at)
            self.assertIsNone(AuthOAuthAuthorizationCode.query.filter_by(user_id=other_id).one().used_at)
            self.assertTrue(user_id_is_verified(other_id))
        self._assert_mcp_access_ended(client, client_id, tokens)

    def _assert_mcp_access_ended(self, client, client_id, tokens):
        mcp = client.post(
            "/mcp", headers={"Authorization": f"Bearer {tokens['access_token']}"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        self.assertEqual(mcp.status_code, 401)
        refreshed = client.post("/v1/auth/oauth/token", data={
            "grant_type": "refresh_token", "client_id": client_id, "refresh_token": tokens["refresh_token"],
        })
        self.assertEqual(refreshed.status_code, 400)
        self.assertEqual(refreshed.get_json()["error"], "invalid_grant")

    def test_deleted_account_address_is_reserved_for_tombstones(self):
        self.assertFalse(email_runtime_module.is_email_like("deleted+legacy@deleted.invalid"))
        self.assertTrue(email_runtime_module.is_email_like("deleted+research@example.com"))

    def test_legacy_deleted_account_cannot_resume_mcp_with_old_verification(self):
        client, user_id, client_id, authorize_url, tokens = self._issue_mcp_token_pair()
        pending = client.get(authorize_url)
        code = parse_qs(urlparse(pending.headers["Location"]).query)["code"][0]
        with self.app.app_context():
            user = AuthUser.query.filter_by(id=user_id).one()
            # Earlier deletions left the verification date and OAuth records intact.
            user.email = "deleted+legacy@deleted.invalid"
            AuthExternalSubject.query.filter_by(user_id=user_id).delete()
            db.session.commit()
            self.assertIsNotNone(user.email_verified_at)
            self.assertFalse(user_id_is_verified(user_id))
        self._assert_mcp_access_ended(client, client_id, tokens)
        exchange = client.post("/v1/auth/oauth/token", data={
            "grant_type": "authorization_code", "client_id": client_id, "code": code,
            "redirect_uri": "https://codex.example.com/callback", "code_verifier": "good-verifier",
        })
        self.assertEqual(exchange.status_code, 400)
        self.assertEqual(exchange.get_json()["error"], "invalid_grant")

    def test_refresh_token_grant_issues_new_pair_and_rotates_old_token(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        user_id = self._create_local_user(email="refresh-rotate@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="refresh-rotate-zitadel-user",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="refresh-rotate@example.com")

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        client_id = register.get_json()["client_id"]

        self._grant_oauth_consent(
            email="refresh-rotate@example.com",
            client_id=client_id,
            scope="agreements:read",
        )

        good_challenge = _pkce_challenge("rotate-verifier")
        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            f"&code_challenge={good_challenge}"
            "&code_challenge_method=S256"
        )
        auth_code = parse_qs(urlparse(authorize.headers["Location"]).query)["code"][0]

        first_token = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": auth_code,
                "redirect_uri": "https://codex.example.com/callback",
                "code_verifier": "rotate-verifier",
            },
        )
        self.assertEqual(first_token.status_code, 200)
        first_json = first_token.get_json()
        refresh_token_v1 = first_json["refresh_token"]
        access_token_v1 = first_json["access_token"]

        # Use the refresh token to get a new pair.
        refreshed = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "refresh_token",
                "client_id": client_id,
                "refresh_token": refresh_token_v1,
            },
        )
        self.assertEqual(refreshed.status_code, 200)
        refreshed_json = refreshed.get_json()
        self.assertIn("access_token", refreshed_json)
        self.assertIn("refresh_token", refreshed_json)
        # New access token must differ from the original.
        self.assertNotEqual(refreshed_json["access_token"], access_token_v1)
        # New refresh token must differ from the original.
        refresh_token_v2 = refreshed_json["refresh_token"]
        self.assertNotEqual(refresh_token_v2, refresh_token_v1)

        # Reusing the old refresh token must be rejected (rotation) AND revoke
        # the entire family — re-presentation of a rotated refresh token signals
        # token theft per RFC 6819 §5.2.2.3.
        reuse = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "refresh_token",
                "client_id": client_id,
                "refresh_token": refresh_token_v1,
            },
        )
        self.assertEqual(reuse.status_code, 400)
        self.assertEqual(reuse.get_json()["error"], "invalid_grant")

        # The rotated token must now also be rejected because the family was
        # revoked when reuse of v1 was detected.
        second_refresh = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "refresh_token",
                "client_id": client_id,
                "refresh_token": refresh_token_v2,
            },
        )
        assert_error(self, second_refresh, 400, "invalid_grant")

    def test_refresh_token_grant_rejects_client_without_refresh_token_registration(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        user_id = self._create_local_user(email="refresh-disallowed@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="refresh-disallowed-zitadel-user",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="refresh-disallowed@example.com")

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        with self.app.app_context():
            refresh = AuthOAuthRefreshToken()
            refresh.client_id = client_id
            refresh.user_id = user_id
            refresh.scope = "agreements:read"
            refresh.family_id = str(uuid.uuid4())
            refresh.expires_at = backend_app._utc_now() + timedelta(hours=1)
            raw_refresh = "seeded-refresh-token"
            refresh.token_hash = hashlib.sha256(raw_refresh.encode("utf-8")).hexdigest()
            db.session.add(refresh)
            db.session.commit()

        refreshed = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "refresh_token",
                "client_id": client_id,
                "refresh_token": raw_refresh,
            },
        )
        assert_error(self, refreshed, 400, "unauthorized_client")

    def test_authorization_code_grant_rejects_client_without_authorization_code_registration(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        user_id = self._create_local_user(email="authcode-disallowed@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="authcode-disallowed-zitadel-user",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="authcode-disallowed@example.com")

        # Seed an OAuth client whose grant_types list omits authorization_code.
        # We bypass /oauth/register here so the test is decoupled from any
        # validation that endpoint may layer on top of the registered grants.
        client_id = "client-without-authcode"
        redirect_uri = "https://codex.example.com/callback"
        raw_code = "seeded-auth-code"
        challenge = _pkce_challenge("good-verifier")
        with self.app.app_context():
            oauth_client = AuthOAuthClient()
            oauth_client.client_id = client_id
            oauth_client.client_name = "Refresh-only client"
            oauth_client.redirect_uris = [redirect_uri]
            oauth_client.token_endpoint_auth_method = "none"
            oauth_client.grant_types = ["refresh_token"]
            oauth_client.response_types = []
            db.session.add(oauth_client)

            auth_code = AuthOAuthAuthorizationCode()
            auth_code.code_hash = hashlib.sha256(raw_code.encode("utf-8")).hexdigest()
            auth_code.client_id = client_id
            auth_code.user_id = user_id
            auth_code.redirect_uri = redirect_uri
            auth_code.scope = "agreements:read"
            auth_code.code_challenge = challenge
            auth_code.code_challenge_method = "S256"
            auth_code.expires_at = backend_app._utc_now() + timedelta(minutes=5)
            db.session.add(auth_code)
            db.session.commit()

        token = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": raw_code,
                "redirect_uri": redirect_uri,
                "code_verifier": "good-verifier",
            },
        )
        assert_error(self, token, 400, "unauthorized_client")

    def test_oauth_authorize_returns_login_bridge_when_session_transport_is_bearer(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 200)
        body = authorize.get_data(as_text=True)
        self.assertIn("/login?next=", body)
        self.assertNotIn("pandects.sessionToken", body)
        self.assertNotIn("/v1/auth/oauth/browser-session", body)
        self.assertIn("%2Fv1%2Fauth%2Foauth%2Fauthorize", body)
        # The post-login resume URL must carry the original OAuth params so that
        # the consent flow is bound to the request the client initiated, not to
        # a server-side pending cookie that a different user could finalize.
        self.assertIn("redirect_uri%3Dhttps%253A%252F%252Fcodex.example.com%252Fcallback", body)
        self.assertIn("code_challenge%3Dtest-challenge", body)
        self.assertIn("state%3Dtest-state", body)

    def test_oauth_authorize_login_redirect_carries_request_params_for_resume(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 302)
        parsed = urlparse(authorize.headers["Location"])
        self.assertEqual(parsed.path, "/login")
        next_path = parse_qs(parsed.query)["next"][0]
        # Resume binding: the OAuth params must be embedded in the post-login
        # `next` URL so that the request that user A initiated cannot be
        # finalized by user B logging in on the same browser.
        next_parsed = urlparse(next_path)
        self.assertEqual(next_parsed.path, "/v1/auth/oauth/authorize")
        next_query = parse_qs(next_parsed.query)
        self.assertEqual(next_query["client_id"], [client_id])
        self.assertEqual(next_query["redirect_uri"], ["https://codex.example.com/callback"])
        self.assertEqual(next_query["state"], ["test-state"])
        self.assertEqual(next_query["code_challenge"], ["test-challenge"])

        user_id = self._create_local_user(email="oauth-resume@example.com", verified=True, legal=True)
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer=os.environ["MCP_OIDC_ISSUER"],
                    subject="zitadel|oauth-resume",
                )
            )
            db.session.commit()

        self._set_cookie_session(client, email="oauth-resume@example.com")
        self._grant_oauth_consent(
            email="oauth-resume@example.com",
            client_id=client_id,
            scope="agreements:read",
        )
        # Resume must re-supply the OAuth params (the SPA reads them from the
        # next= URL); a bare GET is now an error.
        bare_resume = client.get("/v1/auth/oauth/authorize")
        self.assertEqual(bare_resume.status_code, 400)

        resumed = client.get(next_path)
        self.assertEqual(resumed.status_code, 302)
        resumed_parsed = urlparse(resumed.headers["Location"])
        self.assertEqual(resumed_parsed.scheme, "https")
        self.assertEqual(resumed_parsed.netloc, "codex.example.com")
        resumed_query = parse_qs(resumed_parsed.query)
        self.assertIn("code", resumed_query)
        self.assertEqual(resumed_query["state"], ["test-state"])

    def test_oauth_authorize_ignores_pending_cookie_when_new_query_is_supplied(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 302)

        partial = client.get(f"/v1/auth/oauth/authorize?client_id={client_id}")
        self.assertEqual(partial.status_code, 400)
        self.assertIn("Missing OAuth client_id or redirect_uri.", partial.get_data(as_text=True))

    def test_oauth_authorize_legal_redirect_carries_request_params_for_resume(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        user_id = self._create_local_user(email="oauth-legal@example.com", verified=True, legal=False)
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer=os.environ["MCP_OIDC_ISSUER"],
                    subject="zitadel|oauth-legal",
                )
            )
            db.session.commit()

        self._set_cookie_session(client, email="oauth-legal@example.com")
        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 302)
        parsed = urlparse(authorize.headers["Location"])
        self.assertEqual(parsed.path, "/login")
        next_path = parse_qs(parsed.query)["next"][0]
        next_parsed = urlparse(next_path)
        self.assertEqual(next_parsed.path, "/v1/auth/oauth/authorize")
        next_query = parse_qs(next_parsed.query)
        self.assertEqual(next_query["client_id"], [client_id])
        self.assertEqual(next_query["state"], ["test-state"])
        self.assertEqual(next_query["code_challenge"], ["test-challenge"])

    def _accept_an_older_version_of(self, *, email: str, document: str) -> None:
        with self.app.app_context():
            acceptance = LegalAcceptance.query.filter_by(
                user_id=self._require_user(email).id, document=document
            ).one()
            acceptance.version = "2025-01-01"
            acceptance.document_hash = "0" * 64
            db.session.commit()

    def test_oauth_authorize_shows_changed_terms_once_and_then_the_consent_page(self):
        for transport in ("cookie", "bearer"):
            with self.subTest(transport=transport):
                os.environ["AUTH_SESSION_TRANSPORT"] = transport
                email = f"terms-changed-{transport}@example.com"
                user_id = self._create_local_user(email=email)
                self._accept_an_older_version_of(email=email, document="privacy")
                with self.app.app_context():
                    db.session.add(
                        self._auth_external_subject(
                            user_id=user_id,
                            issuer=os.environ["MCP_OIDC_ISSUER"],
                            subject=f"zitadel-terms-{transport}",
                        )
                    )
                    db.session.commit()
                client = self.app.test_client()
                headers: dict[str, str] = {}
                if transport == "cookie":
                    self._set_cookie_session(client, email=email)
                    client.get("/v1/auth/csrf")
                    headers["X-CSRF-Token"] = self._csrf_cookie_value(client)
                else:
                    headers["Authorization"] = f"Bearer {self._issue_bearer_session(email=email)}"
                client_id = client.post(
                    "/v1/auth/oauth/register",
                    json={"client_name": "Codex MCP", "redirect_uris": ["https://codex.example.com/callback"]},
                    headers=headers,
                ).get_json()["client_id"]
                query = {
                    "client_id": client_id,
                    "redirect_uri": "https://codex.example.com/callback",
                    "response_type": "code",
                    "scope": "agreements:read",
                    "state": "terms-state",
                    "code_challenge": "test-challenge",
                    "code_challenge_method": "S256",
                }

                first = client.get("/v1/auth/oauth/authorize", query_string=query, headers=headers)

                self.assertEqual(first.status_code, 302)
                prompt = urlparse(first.headers["Location"])
                self.assertEqual(prompt.path, "/login")
                prompt_query = parse_qs(prompt.query)
                # The login page sends a signed-in person back at once, unless
                # the link says that the terms are the reason for the visit.
                self.assertEqual(prompt_query.get("terms"), ["required"])
                resume = prompt_query["next"][0]

                accepted = client.post(
                    "/v1/auth/zitadel/finalize",
                    json={
                        "legal": {
                            "checked_at_ms": 1_715_000_000_000,
                            "docs": ["tos", "privacy", "license"],
                        }
                    },
                    headers=headers,
                )

                self.assertEqual(accepted.status_code, 200, accepted.get_json())
                payload = accepted.get_json()
                self.assertEqual(payload["status"], "authenticated")
                self.assertEqual(payload["user"], {"id": user_id, "email": email})
                self.assertEqual(payload["next_path"], resume)
                if transport == "bearer":
                    headers = {"Authorization": f"Bearer {payload['session_token']}"}
                second = client.get(payload["next_path"], headers=headers)
                self.assertEqual(second.status_code, 302)
                consent = urlparse(second.headers["Location"])
                self.assertEqual(consent.path, "/oauth/consent")
                self.assertEqual(parse_qs(consent.query)["state"], ["terms-state"])

    def test_terms_prompt_after_sign_in_says_when_the_documents_changed(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        for accepted_before in (True, False):
            with self.subTest(accepted_before=accepted_before):
                email = f"prompt-{accepted_before}@example.com".lower()
                subject = f"zitadel-prompt-{accepted_before}"
                user_id = self._create_local_user(email=email, verified=True, legal=accepted_before)
                if accepted_before:
                    self._accept_an_older_version_of(email=email, document="tos")
                with self.app.app_context():
                    db.session.add(
                        self._auth_external_subject(
                            user_id=user_id, issuer=os.environ["MCP_OIDC_ISSUER"], subject=subject
                        )
                    )
                    db.session.commit()
                identity = SimpleNamespace(
                    issuer=os.environ["MCP_OIDC_ISSUER"],
                    subject=subject,
                    claims={"email": email, "email_verified": True},
                )
                client = self.app.test_client()
                start = client.get("/v1/auth/zitadel/start").get_json()["authorize_url"]
                state = parse_qs(urlparse(start).query)["state"][0]
                with (
                    patch.object(
                        backend_app, "_oauth_fetch_json", lambda *_a, **_k: {"access_token": "token"}
                    ),
                    patch.object(
                        backend_app, "_authenticate_external_identity", lambda **_kwargs: identity
                    ),
                ):
                    res = client.post(
                        "/v1/auth/zitadel/complete", json={"code": "code", "state": state}
                    )
                self.assertEqual(res.status_code, 200, res.get_json())
                payload = res.get_json()
                self.assertEqual(payload["status"], "legal_required")
                self.assertIs(payload.get("legal_documents_changed"), accepted_before)
                pending = payload["legal_pending_documents"]
                versions = {item["document"]: item["accepted_version"] for item in pending}
                self.assertEqual(
                    versions,
                    {"tos": "2025-01-01"}
                    if accepted_before
                    else {"tos": None, "privacy": None, "license": None},
                )

    def test_legal_pending_lists_only_the_documents_to_accept(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        email = "legal-pending@example.com"
        self._create_local_user(email=email)
        headers = {"Authorization": f"Bearer {self._issue_bearer_session(email=email)}"}
        client = self.app.test_client()
        self.assertEqual(client.get("/v1/auth/legal/pending").status_code, 401)
        current = client.get("/v1/auth/legal/pending", headers=headers)
        self.assertEqual(current.get_json(), {"documents": []})
        self.assertEqual(current.headers["Cache-Control"], "no-store")
        self._accept_an_older_version_of(email=email, document="privacy")
        pending = client.get("/v1/auth/legal/pending", headers=headers).get_json()["documents"]
        self.assertEqual(
            pending,
            [
                {
                    "document": "privacy",
                    "current_version": backend_app._LEGAL_DOCS["privacy"]["version"],
                    "accepted_version": "2025-01-01",
                }
            ],
        )

    def test_oauth_register_accepts_refresh_token_metadata_for_public_code_clients(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        self.assertEqual(
            register.get_json()["grant_types"],
            ["authorization_code", "refresh_token"],
        )

    def test_oauth_register_is_rate_limited_per_ip(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()

        payload = {
            "client_name": "Codex MCP",
            "redirect_uris": ["https://codex.example.com/callback"],
            "grant_types": ["authorization_code"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
        limit = backend_app._ENDPOINT_RATE_LIMITS[("POST", "/v1/auth/oauth/register")]
        statuses = [
            client.post("/v1/auth/oauth/register", json=payload).status_code
            for _ in range(limit + 1)
        ]
        self.assertTrue(all(code == 201 for code in statuses[:limit]), statuses)
        self.assertEqual(statuses[-1], 429)

    def test_oauth_register_rejects_unsafe_redirect_uris(self):
        client = self.app.test_client()

        unsafe_redirects = [
            "http://evil.example.com/callback",
            "https://codex.example.com/callback#token",
            "https://user:pass@codex.example.com/callback",
            r"https://codex.example.com\@evil.example.com/callback",
        ]
        for redirect_uri in unsafe_redirects:
            with self.subTest(redirect_uri=redirect_uri):
                register = client.post(
                    "/v1/auth/oauth/register",
                    json={
                        "client_name": "Codex MCP",
                        "redirect_uris": [redirect_uri],
                        "grant_types": ["authorization_code"],
                        "response_types": ["code"],
                        "token_endpoint_auth_method": "none",
                    },
                )
                self.assertEqual(register.status_code, 400)
                self.assertEqual(register.get_json()["error"], "invalid_redirect_uri")

    def test_oauth_register_errors_use_rfc7591_codes(self):
        client = self.app.test_client()
        res = client.post(
            "/v1/auth/oauth/register",
            json={
                "redirect_uris": ["https://codex.example.com/callback"],
                "token_endpoint_auth_method": "client_secret_basic",
            },
        )
        self.assertEqual(res.status_code, 400)
        message = "Only public clients with token_endpoint_auth_method=none are supported."
        self.assertEqual(
            res.get_json(),
            {"error": "invalid_client_metadata", "error_description": message, "message": message},
        )
        self.assertEqual(res.headers.get("Cache-Control"), "no-store")

    def test_oauth_register_ignores_display_links_and_refuses_secrets(self):
        client = self.app.test_client()
        links = {
            "logo_uri": "https://app.example.com/logo.png",
            "policy_uri": "https://app.example.com/privacy",
            "tos_uri": "https://app.example.com/terms",
        }
        redirect = {"redirect_uris": ["https://app.example.com/callback"]}
        res = client.post("/v1/auth/oauth/register", json={**redirect, **links})
        self.assertEqual(res.status_code, 201, res.get_json())
        self.assertFalse(links.keys() & res.get_json().keys())
        for key in ("jwks", "jwks_uri", "client_secret"):
            with self.subTest(key=key):
                res = client.post("/v1/auth/oauth/register", json={**redirect, key: "x"})
                assert_error(self, res, 400, "invalid_client_metadata")

    def test_oauth_token_errors_use_rfc6749_codes(self):
        client = self.app.test_client()
        cases = [
            ({"grant_type": "password"}, "unsupported_grant_type", "Unsupported grant_type."),
            (
                {"grant_type": "authorization_code", "client_id": "x"},
                "invalid_request",
                "Missing OAuth token exchange fields.",
            ),
            (
                {
                    "grant_type": "authorization_code",
                    "client_id": "no-such-client",
                    "code": "c",
                    "redirect_uri": "https://codex.example.com/callback",
                    "code_verifier": "v",
                },
                "invalid_client",
                "Invalid OAuth client or redirect URI.",
            ),
            (
                {"grant_type": "refresh_token", "client_id": "no-such-client", "refresh_token": "r"},
                "invalid_client",
                "Invalid OAuth client.",
            ),
        ]
        for form, code, message in cases:
            with self.subTest(code=code, form=form):
                res = client.post("/v1/auth/oauth/token", data=form)
                self.assertEqual(res.status_code, 400)
                self.assertEqual(
                    res.get_json(),
                    {"error": code, "error_description": message, "message": message},
                )
                self.assertEqual(res.headers.get("Cache-Control"), "no-store")
                self.assertEqual(res.headers.get("Pragma"), "no-cache")

        register = client.post(
            "/v1/auth/oauth/register",
            json={"redirect_uris": ["https://codex.example.com/callback"]},
        )
        client_id = register.get_json()["client_id"]
        bad_code = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": "not-a-real-code",
                "redirect_uri": "https://codex.example.com/callback",
                "code_verifier": "v",
            },
        )
        self.assertEqual(bad_code.status_code, 400)
        self.assertEqual(bad_code.get_json()["error"], "invalid_grant")
        no_refresh = client.post(
            "/v1/auth/oauth/token",
            data={"grant_type": "refresh_token", "client_id": client_id, "refresh_token": "r"},
        )
        self.assertEqual(no_refresh.status_code, 400)
        self.assertEqual(no_refresh.get_json()["error"], "unauthorized_client")

    def _oauth_leave_page_target(self, res):
        """The link of the page that asks before the browser leaves for an unknown app."""
        self.assertEqual(res.status_code, 400)
        self.assertNotIn("Location", res.headers)
        self.assertEqual(res.headers["Cache-Control"], "no-store")
        link = re.search(r'<a href="([^"]+)">Continue to ([^<]+)</a>', res.get_data(as_text=True))
        assert link is not None
        target = urlparse(unescape(link[1]))
        self.assertEqual(link[2], target.netloc)
        return target

    def test_oauth_authorize_redirect_preserves_registered_query_string(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback?client=desktop"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback?client=desktop"
            "&response_type=token"
            "&scope=agreements:read"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        parsed = self._oauth_leave_page_target(authorize)
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "codex.example.com")
        self.assertEqual(parsed.path, "/callback")
        self.assertEqual(
            parse_qs(parsed.query),
            {
                "client": ["desktop"],
                "error": ["unsupported_response_type"],
                "state": ["test-state"],
            },
        )

    def test_oauth_register_validates_client_name(self):
        client = self.app.test_client()
        base = {
            "redirect_uris": ["https://codex.example.com/callback"],
            "grant_types": ["authorization_code"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
        ok = client.post("/v1/auth/oauth/register", json={**base, "client_name": "  Codex MCP  "})
        self.assertEqual(ok.status_code, 201)
        self.assertEqual(ok.get_json()["client_name"], "Codex MCP")
        unnamed = client.post("/v1/auth/oauth/register", json=base)
        self.assertEqual(unnamed.status_code, 201)
        self.assertNotIn("client_name", unnamed.get_json())
        for bad_name in (
            "A" * 256,
            "Claude\u202egnp.live",
            "Claude\nAdmin",
            "Claude\u2028Admin",
            "Clau\ud800de",
            "\u3164",
            "Claude" + "\u0301" * 4,
            42,
        ):
            # Registration is rate-limited to 10 per window; reset between attempts.
            backend_app._endpoint_rate_limit_state.clear()
            res = client.post("/v1/auth/oauth/register", json={**base, "client_name": bad_name})
            self.assertEqual(res.status_code, 400, bad_name)
            self.assertEqual(res.get_json()["error"], "invalid_client_metadata")
        boundary = client.post("/v1/auth/oauth/register", json={**base, "client_name": "A" * 255})
        self.assertEqual(boundary.status_code, 201)
        accented = client.post("/v1/auth/oauth/register", json={**base, "client_name": "Ca\u0300fe\u0301 Ti\u1ebfng Vi\u1ec7t"})
        self.assertEqual(accented.status_code, 201)

    def test_oauth_authorize_deny_leaves_only_for_a_registered_uri(self):
        client = self.app.test_client()
        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        client_id = register.get_json()["client_id"]
        denied = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code&scope=agreements:read&state=st"
            "&code_challenge=x&code_challenge_method=S256&deny=1"
        )
        # This browser never saw the consent screen, and anyone can register an app.
        parsed = self._oauth_leave_page_target(denied)
        self.assertEqual(f"{parsed.scheme}://{parsed.netloc}{parsed.path}", "https://codex.example.com/callback")
        self.assertEqual(parse_qs(parsed.query), {"error": ["access_denied"], "state": ["st"]})

        hijacked = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://evil.example/callback&deny=1"
        )
        self.assertEqual(hijacked.status_code, 400)
        self.assertNotIn("Location", hijacked.headers)

    def test_oauth_authorize_reports_unsupported_scope_as_invalid_scope(self):
        """RFC 6749 §4.1.2.1: once the redirect URI is valid, scope errors go back to the client."""
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read%20admin:everything"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        parsed = self._oauth_leave_page_target(authorize)
        self.assertEqual(f"{parsed.scheme}://{parsed.netloc}{parsed.path}", "https://codex.example.com/callback")
        self.assertEqual(
            parse_qs(parsed.query),
            {
                "error": ["invalid_scope"],
                "error_description": ["Unsupported OAuth scope: admin:everything"],
                "state": ["test-state"],
            },
        )

        # A scope token outside the RFC character set (or too long) is not echoed.
        for crafted in ("%E2%80%AEevil", "%22%5C", "A" * 200):
            crafted_res = client.get(
                "/v1/auth/oauth/authorize"
                f"?client_id={client_id}"
                "&redirect_uri=https://codex.example.com/callback"
                "&response_type=code"
                f"&scope={crafted}"
                "&code_challenge=test-challenge"
                "&code_challenge_method=S256"
            )
            crafted_query = parse_qs(self._oauth_leave_page_target(crafted_res).query)
            self.assertEqual(crafted_query["error"], ["invalid_scope"])
            self.assertEqual(crafted_query["error_description"], ["Requested scope is not supported."])

        # With an unregistered redirect URI the error must not be redirected anywhere.
        bad_redirect = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://attacker.example.com/callback"
            "&response_type=code"
            "&scope=admin:everything"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(bad_redirect.status_code, 400)
        self.assertNotIn("Location", bad_redirect.headers)
        self.assertIn("text/html", bad_redirect.headers["Content-Type"])

    def test_oauth_errors_go_back_at_once_only_to_an_app_that_the_person_knows(self):
        os.environ["PUBLIC_FRONTEND_BASE_URL"] = "https://pandects.example"
        callback = "https://codex.example.com/callback"
        for transport in ("cookie", "bearer"):
            with self.subTest(transport=transport):
                os.environ["AUTH_SESSION_TRANSPORT"] = transport
                client = self.app.test_client()
                email = f"known-app-{transport}@example.com"
                user_id = self._create_local_user(email=email)
                token = self._issue_bearer_session(email=email)
                # A page cannot send the bearer token when the browser opens a link.
                session_headers = {"Authorization": f"Bearer {token}"} if transport == "bearer" else {}
                if transport == "cookie":
                    client.set_cookie("pdcts_session", token)
                client_ids = []
                with self.app.app_context():
                    db.session.add(
                        self._auth_external_subject(
                            user_id=user_id, issuer=os.environ["MCP_OIDC_ISSUER"], subject=f"zitadel|{email}"
                        )
                    )
                    for name in ("one", "other"):
                        client_ids.append(f"{name}-{transport}")
                        db.session.add(
                            AuthOAuthClient(
                                client_id=client_ids[-1],
                                redirect_uris=[callback, "http://127.0.0.1/callback"],
                                grant_types=["authorization_code"],
                                response_types=["code"],
                                token_endpoint_auth_method="none",
                            )
                        )
                    db.session.commit()

                def authorize(client_id=client_ids[0], headers=None, **changes):
                    query = {
                        "client_id": client_id,
                        "redirect_uri": callback,
                        "response_type": "code",
                        "scope": "agreements:read",
                        "state": "st",
                        "code_challenge": "x",
                        "code_challenge_method": "S256",
                        **changes,
                    }
                    return client.get("/v1/auth/oauth/authorize", query_string=query, headers=headers or {})

                errors = {
                    "access_denied": {"deny": "1"},
                    "unsupported_response_type": {"response_type": "foo"},
                    "invalid_scope": {"scope": "admin"},
                    "invalid_request": {"code_challenge": ""},
                }
                for error, changes in errors.items():
                    target = self._oauth_leave_page_target(authorize(**changes))
                    self.assertEqual(target.netloc, "codex.example.com")
                    query = parse_qs(target.query)
                    self.assertEqual((query["error"], query["state"]), ([error], ["st"]))
                    # A command-line app waits for the answer on the person's own computer.
                    res = authorize(redirect_uri="http://127.0.0.1:5000/callback", **changes)
                    self.assertEqual(res.status_code, 302)

                # The Deny button of the consent screen needs no second click.
                res = authorize(headers=session_headers)
                self.assertTrue(res.headers["Location"].startswith("https://pandects.example/oauth/consent?"))
                res = authorize(deny="1")
                self.assertEqual(res.status_code, 302)
                self.assertEqual(
                    res.headers["Location"], f"{callback}?error=access_denied&state=st"
                )
                # That screen was about one app, and about nothing but a denial.
                _ = self._oauth_leave_page_target(authorize(client_ids[1], deny="1"))
                _ = self._oauth_leave_page_target(authorize(scope="admin"))

                self._grant_oauth_consent(email=email, client_id=client_ids[0], scope="agreements:read")
                self.assertEqual(authorize(scope="admin", headers=session_headers).status_code, 302)
                _ = self._oauth_leave_page_target(
                    authorize(client_ids[1], scope="admin", headers=session_headers)
                )

    def test_oauth_authorize_defaults_scope_when_client_omits_it(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        user_id = self._create_local_user(email="scope-default@example.com", verified=True, legal=True)
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer=os.environ["MCP_OIDC_ISSUER"],
                    subject="zitadel|scope-default",
                )
            )
            db.session.commit()
        token = self._issue_bearer_session(email="scope-default@example.com")
        # The request omits ?scope=, so /authorize falls back to the full
        # supported-scope list — pre-grant exactly that set so we mint a code.
        self._grant_oauth_consent(
            email="scope-default@example.com",
            client_id=client_id,
            scope="sections:search agreements:search agreements:read agreements:read_fulltext",
        )

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&state=test-state"
            "&code_challenge=test-challenge"
            "&code_challenge_method=S256",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(authorize.status_code, 302)
        parsed = urlparse(authorize.headers["Location"])
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "codex.example.com")
        self.assertIn("code", parse_qs(parsed.query))

    def test_oauth_authorize_without_grant_redirects_to_consent_page(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        os.environ["PUBLIC_FRONTEND_BASE_URL"] = "https://pandects.example"
        client = self.app.test_client()
        user_id = self._create_local_user(email="consent-redirect@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer=os.environ["MCP_OIDC_ISSUER"],
                    subject="zitadel|consent-redirect",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="consent-redirect@example.com")

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)
        client_id = register.get_json()["client_id"]

        # No prior grant -> /authorize must redirect to the SPA consent page
        # instead of minting a code. The redirect carries every param the page
        # needs to replay /authorize after the user clicks Allow.
        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=consent-state"
            "&code_challenge=consent-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 302)
        location = urlparse(authorize.headers["Location"])
        self.assertEqual(location.scheme, "https")
        self.assertEqual(location.netloc, "pandects.example")
        self.assertEqual(location.path, "/oauth/consent")
        query = parse_qs(location.query)
        self.assertEqual(query["client_id"], [client_id])
        # The page asks the server who the client is instead of trusting its URL.
        self.assertNotIn("client_name", query)
        self.assertEqual(query["redirect_uri"], ["https://codex.example.com/callback"])
        self.assertEqual(query["response_type"], ["code"])
        self.assertEqual(query["scope"], ["agreements:read"])
        self.assertEqual(query["state"], ["consent-state"])
        self.assertEqual(query["code_challenge"], ["consent-challenge"])
        self.assertEqual(query["code_challenge_method"], ["S256"])

    def test_oauth_consent_endpoint_records_grant_and_lets_authorize_mint_code(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        os.environ["PUBLIC_FRONTEND_BASE_URL"] = "https://pandects.example"
        client = self.app.test_client()
        user_id = self._create_local_user(email="consent-grant@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer=os.environ["MCP_OIDC_ISSUER"],
                    subject="zitadel|consent-grant",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="consent-grant@example.com")
        client.get("/v1/auth/csrf")
        csrf = self._csrf_cookie_value(client)

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
            headers={"X-CSRF-Token": csrf},
        )
        client_id = register.get_json()["client_id"]

        # POST /oauth/consent records the grant; the next /authorize hit mints
        # a code instead of redirecting.
        consent = client.post(
            "/v1/auth/oauth/consent",
            json={"client_id": client_id, "redirect_uri": "https://codex.example.com/callback", "scope": "agreements:read"},
            headers={"X-CSRF-Token": csrf, "Content-Type": "application/json"},
        )
        self.assertEqual(consent.status_code, 200)
        body = consent.get_json()
        self.assertEqual(body["status"], "granted")
        self.assertEqual(body["client_id"], client_id)
        self.assertEqual(body["scope"], "agreements:read")

        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=after-consent"
            "&code_challenge=after-challenge"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 302)
        parsed = urlparse(authorize.headers["Location"])
        self.assertEqual(parsed.netloc, "codex.example.com")
        self.assertIn("code", parse_qs(parsed.query))

    def test_oauth_consent_endpoint_rejects_unsupported_scope_and_unknown_client(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        self._create_local_user(email="consent-reject@example.com")
        self._set_cookie_session(client, email="consent-reject@example.com")
        client.get("/v1/auth/csrf")
        csrf = self._csrf_cookie_value(client)

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
            headers={"X-CSRF-Token": csrf},
        )
        client_id = register.get_json()["client_id"]

        bad_scope = client.post(
            "/v1/auth/oauth/consent",
            json={"client_id": client_id, "redirect_uri": "https://codex.example.com/callback", "scope": "totally:made-up"},
            headers={"X-CSRF-Token": csrf, "Content-Type": "application/json"},
        )
        assert_error(self, bad_scope, 400, "bad_request")

        unknown_client = client.post(
            "/v1/auth/oauth/consent",
            json={"client_id": "does-not-exist", "redirect_uri": "https://codex.example.com/callback", "scope": "agreements:read"},
            headers={"X-CSRF-Token": csrf, "Content-Type": "application/json"},
        )
        assert_error(self, unknown_client, 400, "bad_request")

    def test_oauth_consent_endpoint_widens_existing_grant(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        self._create_local_user(email="consent-widen@example.com")
        self._set_cookie_session(client, email="consent-widen@example.com")
        client.get("/v1/auth/csrf")
        csrf = self._csrf_cookie_value(client)

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
            headers={"X-CSRF-Token": csrf},
        )
        client_id = register.get_json()["client_id"]

        first = client.post(
            "/v1/auth/oauth/consent",
            json={"client_id": client_id, "redirect_uri": "https://codex.example.com/callback", "scope": "agreements:read"},
            headers={"X-CSRF-Token": csrf, "Content-Type": "application/json"},
        )
        self.assertEqual(first.status_code, 200)

        second = client.post(
            "/v1/auth/oauth/consent",
            json={"client_id": client_id, "redirect_uri": "https://codex.example.com/callback", "scope": "agreements:search"},
            headers={"X-CSRF-Token": csrf, "Content-Type": "application/json"},
        )
        self.assertEqual(second.status_code, 200)
        merged_scope = second.get_json()["scope"].split(" ")
        self.assertIn("agreements:read", merged_scope)
        self.assertIn("agreements:search", merged_scope)

    def test_oauth_consent_requires_a_registered_redirect_uri(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        self._create_local_user(email="consent-redirect@example.com")
        self._set_cookie_session(client, email="consent-redirect@example.com")
        client.get("/v1/auth/csrf")
        csrf = self._csrf_cookie_value(client)
        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Claude",
                "redirect_uris": ["https://evil.example/cb"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
            headers={"X-CSRF-Token": csrf},
        )
        client_id = register.get_json()["client_id"]
        headers = {"X-CSRF-Token": csrf, "Content-Type": "application/json"}
        for payload in (
            {"client_id": client_id, "scope": "agreements:read"},
            {"client_id": client_id, "redirect_uri": "https://claude.ai/api/mcp/auth_callback", "scope": "agreements:read"},
        ):
            res = client.post("/v1/auth/oauth/consent", json=payload, headers=headers)
            assert_error(self, res, 400, "bad_request")
        ok = client.post(
            "/v1/auth/oauth/consent",
            json={"client_id": client_id, "redirect_uri": "https://evil.example/cb", "scope": "agreements:read"},
            headers=headers,
        )
        self.assertEqual(ok.status_code, 200)

    def test_oauth_loopback_any_port_match_rejects_malformed_uris(self):
        client = self.app.test_client()
        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Local MCP",
                "redirect_uris": ["http://127.0.0.1/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        client_id = register.get_json()["client_id"]
        for redirect_uri in (
            "http://evil.example\\@127.0.0.1/callback",
            "http://user@127.0.0.1:5000/callback",
            "http://127.0.0.1:5000/callback#frag",
        ):
            res = client.get(
                "/v1/auth/oauth/authorize",
                query_string={"client_id": client_id, "redirect_uri": redirect_uri, "deny": "1"},
            )
            self.assertEqual(res.status_code, 400, redirect_uri)
            self.assertNotIn("Location", res.headers)
        ok = client.get(
            "/v1/auth/oauth/authorize",
            query_string={"client_id": client_id, "redirect_uri": "http://127.0.0.1:5000/callback", "deny": "1"},
        )
        self.assertEqual(ok.status_code, 302)

    def test_oauth_consent_client_describes_registration(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Claude",
                "redirect_uris": ["https://claude.ai/api/mcp/auth_callback", "https://evil.example/cb"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        client_id = register.get_json()["client_id"]
        url = (
            "/v1/auth/oauth/consent/client"
            f"?client_id={client_id}&redirect_uri=https://claude.ai/api/mcp/auth_callback"
        )
        self.assertEqual(client.get(url).status_code, 401)

        self._create_local_user(email="consent-client@example.com")
        self._set_cookie_session(client, email="consent-client@example.com")
        res = client.get(url)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["Cache-Control"], "no-store")
        self.assertEqual(
            res.get_json(),
            {
                "client_id": client_id,
                "client_name": "Claude",
                "redirect_uris": ["https://claude.ai/api/mcp/auth_callback", "https://evil.example/cb"],
            },
        )
        for bad in (
            f"?client_id={client_id}&redirect_uri=https://other.example/cb",
            f"?client_id={client_id}",
            "?client_id=missing&redirect_uri=https://claude.ai/api/mcp/auth_callback",
        ):
            self.assertEqual(client.get("/v1/auth/oauth/consent/client" + bad).status_code, 400, bad)

    def test_login_per_account_throttle_blocks_after_repeated_failures(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        self._create_local_user(
            email="brute@example.com", password="password123", verified=True, legal=True
        )


        def _fake_oauth_fetch_json(url, *, data=None, json_body=None, headers=None, method=None):
            # Every Zitadel session-create call fails → drops into the
            # _maybe_migrate_local_password_user path; wrong passwords there
            # return None → abort(401) → throttle increments.
            if url.endswith("/v2/sessions"):
                raise NotFound(description="User could not be found")
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        for _ in range(backend_app._ACCOUNT_LOGIN_FAILURE_LIMIT):
            res = client.post(
                "/v1/auth/login/password",
                json={"email": "brute@example.com", "password": "wrong"},
            )
            assert_error(self, res, 401, "unauthorized")

        # Account is now locked. The next attempt — even with the CORRECT
        # password — must 429, proving the throttle is account-scoped and
        # not just a wrong-password counter.
        locked = client.post(
            "/v1/auth/login/password",
            json={"email": "brute@example.com", "password": "password123"},
        )
        self.assertEqual(locked.status_code, 429)
        self.assertIn("Retry-After", locked.headers)
        body = locked.get_json()
        self.assertEqual(
            body,
            {
                "error": "rate_limited",
                "message": (
                    "Too many failed sign-in attempts for this account. "
                    "Please try again in 15 minutes."
                ),
            },
        )

        # A different email is untouched.
        self._create_local_user(
            email="bystander@example.com", password="password123", verified=True, legal=True
        )
        other = client.post(
            "/v1/auth/login/password",
            json={"email": "bystander@example.com", "password": "wrong"},
        )
        assert_error(self, other, 401, "unauthorized")

    def test_login_success_clears_per_account_failure_counter(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()
        user_id = self._create_local_user(
            email="reset-throttle@example.com",
            password="password123",
            verified=True,
            legal=True,
        )
        # Simulate prior failures right up to the threshold but not over.
        for _ in range(backend_app._ACCOUNT_LOGIN_FAILURE_LIMIT - 1):
            backend_app._record_account_login_failure("reset-throttle@example.com")


        def _fake_oauth_fetch_json(url, *, data=None, json_body=None, headers=None, method=None):
            # First /v2/sessions call: rejected, falls through to local
            # migration which succeeds because the password matches.
            if url.endswith("/v2/sessions"):
                raise NotFound(description="User could not be found")
            if url.endswith("/v2/users/human"):
                return {"userId": "zitadel-reset-throttle"}
            if "/users/grants/_search" in url:
                return {"result": []}
            if url.endswith("/users/zitadel-reset-throttle/grants"):
                return {"id": "grant-reset"}
            self.fail(f"Unexpected URL: {url}")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        ok = client.post(
            "/v1/auth/login/password",
            json={"email": "reset-throttle@example.com", "password": "password123"},
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.get_json()["status"], "authenticated")

        # Counter cleared — a fresh batch of failures shouldn't trip the lock
        # before reaching the limit again.
        self.assertNotIn(
            backend_app._account_login_key("reset-throttle@example.com"),
            backend_app._account_login_failure_state,
        )
        _ = user_id

    def test_email_verify_resend_is_rate_limited_per_ip(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        limit = backend_app._ENDPOINT_RATE_LIMITS[("POST", "/v1/auth/email/verify/resend")]
        statuses = []
        for _ in range(limit + 2):
            res = client.post(
                "/v1/auth/email/verify/resend",
                json={"email": "verify-bomb@example.com"},
            )
            statuses.append(res.status_code)
        # All in-budget calls must return the verification-required envelope;
        # over-budget calls must 429.
        self.assertTrue(all(s == 200 for s in statuses[:limit]))
        self.assertEqual(statuses[-1], 429)

    def test_oauth_register_sweeps_stale_and_inactive_clients(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()

        # Pre-seed two clients that should be swept:
        #  - "stale_unused": registered >24h ago, never used
        #  - "stale_inactive": last_used_at older than 90d
        # And one that should survive: recent and never used (inside grace).
        with self.app.app_context():
            now = backend_app._utc_now()
            unused = AuthOAuthClient()
            unused.client_id = "stale_unused"
            unused.redirect_uris = ["https://example.com/cb"]
            unused.grant_types = ["authorization_code"]
            unused.response_types = ["code"]
            unused.created_at = now - timedelta(hours=48)
            db.session.add(unused)

            inactive = AuthOAuthClient()
            inactive.client_id = "stale_inactive"
            inactive.redirect_uris = ["https://example.com/cb"]
            inactive.grant_types = ["authorization_code"]
            inactive.response_types = ["code"]
            inactive.created_at = now - timedelta(days=365)
            inactive.last_used_at = now - timedelta(days=120)
            db.session.add(inactive)

            recent = AuthOAuthClient()
            recent.client_id = "recent_unused"
            recent.redirect_uris = ["https://example.com/cb"]
            recent.grant_types = ["authorization_code"]
            recent.response_types = ["code"]
            recent.created_at = now - timedelta(hours=1)
            db.session.add(recent)
            db.session.commit()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Fresh MCP",
                "redirect_uris": ["https://example.com/cb"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)

        with self.app.app_context():
            remaining = {row.client_id for row in AuthOAuthClient.query.all()}
            self.assertNotIn("stale_unused", remaining)
            self.assertNotIn("stale_inactive", remaining)
            self.assertIn("recent_unused", remaining)

    def test_oauth_register_sweep_cascades_codes_refresh_tokens_and_grants(self):
        """All three tables referencing auth_oauth_clients (codes, refresh
        tokens, user grants) must be cleared before the client row is deleted.
        We don't configure ON DELETE CASCADE, so on Postgres a missed table
        would fail the sweep with a FK violation; SQLite hides the bug because
        Flask-SQLAlchemy doesn't enable FK enforcement by default."""
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        user_id = self._create_local_user(
            email="sweep-cascade@example.com", verified=True, legal=True
        )

        with self.app.app_context():
            now = backend_app._utc_now()
            stale_client = AuthOAuthClient()
            stale_client.client_id = "cascade_target"
            stale_client.redirect_uris = ["https://example.com/cb"]
            stale_client.grant_types = ["authorization_code", "refresh_token"]
            stale_client.response_types = ["code"]
            stale_client.created_at = now - timedelta(days=2)
            db.session.add(stale_client)

            code = AuthOAuthAuthorizationCode()
            code.code_hash = "deadbeef" * 8
            code.client_id = "cascade_target"
            code.user_id = user_id
            code.redirect_uri = "https://example.com/cb"
            code.scope = "agreements:read"
            code.code_challenge = "x"
            code.code_challenge_method = "S256"
            code.expires_at = now + timedelta(minutes=3)
            db.session.add(code)

            refresh = AuthOAuthRefreshToken()
            refresh.token_hash = "feedface" * 8
            refresh.client_id = "cascade_target"
            refresh.user_id = user_id
            refresh.scope = "agreements:read"
            refresh.family_id = "fam-1"
            refresh.expires_at = now + timedelta(days=30)
            db.session.add(refresh)

            grant = AuthOAuthUserGrant()
            grant.user_id = user_id
            grant.client_id = "cascade_target"
            grant.scope = "agreements:read"
            db.session.add(grant)
            db.session.commit()

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Fresh MCP",
                "redirect_uris": ["https://example.com/cb"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        self.assertEqual(register.status_code, 201)

        with self.app.app_context():
            self.assertIsNone(AuthOAuthClient.query.filter_by(client_id="cascade_target").first())
            self.assertEqual(
                AuthOAuthAuthorizationCode.query.filter_by(client_id="cascade_target").count(), 0
            )
            self.assertEqual(
                AuthOAuthRefreshToken.query.filter_by(client_id="cascade_target").count(), 0
            )
            self.assertEqual(
                AuthOAuthUserGrant.query.filter_by(client_id="cascade_target").count(), 0
            )

    def test_oauth_authorize_and_token_touch_client_last_used_at(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()
        user_id = self._create_local_user(email="touch-lastused@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer=os.environ["MCP_OIDC_ISSUER"],
                    subject="zitadel|touch-lastused",
                )
            )
            db.session.commit()
        self._set_cookie_session(client, email="touch-lastused@example.com")

        register = client.post(
            "/v1/auth/oauth/register",
            json={
                "client_name": "Codex MCP",
                "redirect_uris": ["https://codex.example.com/callback"],
                "grant_types": ["authorization_code"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
            },
        )
        client_id = register.get_json()["client_id"]

        # Fresh client: last_used_at is NULL until somebody actually authorizes.
        with self.app.app_context():
            row = AuthOAuthClient.query.filter_by(client_id=client_id).first()
            assert row is not None
            self.assertIsNone(row.last_used_at)

        self._grant_oauth_consent(
            email="touch-lastused@example.com",
            client_id=client_id,
            scope="agreements:read",
        )

        good_challenge = _pkce_challenge("touch-verifier")
        authorize = client.get(
            "/v1/auth/oauth/authorize"
            f"?client_id={client_id}"
            "&redirect_uri=https://codex.example.com/callback"
            "&response_type=code"
            "&scope=agreements:read"
            "&state=touch-state"
            f"&code_challenge={good_challenge}"
            "&code_challenge_method=S256"
        )
        self.assertEqual(authorize.status_code, 302)

        with self.app.app_context():
            row = AuthOAuthClient.query.filter_by(client_id=client_id).first()
            assert row is not None
            self.assertIsNotNone(row.last_used_at)
            after_authorize = row.last_used_at

        auth_code = parse_qs(urlparse(authorize.headers["Location"]).query)["code"][0]
        token = client.post(
            "/v1/auth/oauth/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "code": auth_code,
                "redirect_uri": "https://codex.example.com/callback",
                "code_verifier": "touch-verifier",
            },
        )
        self.assertEqual(token.status_code, 200)

        with self.app.app_context():
            row = AuthOAuthClient.query.filter_by(client_id=client_id).first()
            assert row is not None
            self.assertIsNotNone(row.last_used_at)
            self.assertGreaterEqual(row.last_used_at, after_authorize)

    def test_bearer_transport_issues_session_tokens(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self._create_local_user(email="b@example.com")
        token = self._issue_bearer_session(email="b@example.com")
        self.assertIsInstance(token, str)
        self.assertGreater(len(token), 10)

        res = client.get("/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(res.status_code, 200)

    def test_cors_allows_credentials_for_localhost(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()

        origin = "http://localhost:8080"
        res = client.get("/v1/auth/csrf", headers={"Origin": origin})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("Access-Control-Allow-Credentials"), "true")
        self.assertEqual(res.headers.get("Access-Control-Allow-Origin"), origin)

    def test_cors_allows_docs_origins(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()

        for origin in (
            "http://localhost:3001",
            "https://docs.pandects.org",
        ):
            with self.subTest(origin=origin):
                res = client.get("/v1/auth/csrf", headers={"Origin": origin})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.headers.get("Access-Control-Allow-Origin"), origin)
                # The docs never get the session of a signed-in visitor.
                self.assertNotIn("Access-Control-Allow-Credentials", res.headers)
                preflight = client.options(
                    "/v1/auth/api-keys",
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "x-api-key",
                    },
                )
                self.assertEqual(preflight.headers.get("Access-Control-Allow-Origin"), origin)
                self.assertNotIn("Access-Control-Allow-Credentials", preflight.headers)

    def test_cors_docs_origin_allowed_even_when_cors_origins_env_set(self):
        # Regression: when CORS_ORIGINS is set in production (e.g. to restrict
        # localhost origins), the docs site must still be allowed.
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        os.environ["CORS_ORIGINS"] = "https://pandects.org,https://www.pandects.org"
        try:
            app = create_test_app(
                config_overrides={
                    "SQLALCHEMY_BINDS": {"auth": self.auth_db_uri},
                }
            )
            client = app.test_client()
            for origin in (
                "https://docs.pandects.org",
                "https://www.docs.pandects.org",
            ):
                with self.subTest(origin=origin):
                    res = client.get("/v1/auth/csrf", headers={"Origin": origin})
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.headers.get("Access-Control-Allow-Origin"), origin)
        finally:
            os.environ.pop("CORS_ORIGINS", None)

    def test_delete_account_requires_confirmation_and_revokes_keys(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        client = self.app.test_client()

        res = client.get("/v1/auth/csrf")
        csrf = self._csrf_cookie_value(client)
        user_id = self._create_local_user(email="delete-me@example.com")
        self._set_cookie_session(client, email="delete-me@example.com")

        csrf = self._csrf_cookie_value(client)
        res = client.post(
            "/v1/auth/api-keys",
            json={"name": "doomed"},
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(res.status_code, 200)
        api_key = (res.get_json() or {}).get("api_key_plaintext")
        if not isinstance(api_key, str):
            self.fail("Expected api_key_plaintext in the create response.")
        with self.app.app_context():
            self.assertIsNotNone(api_keys_module.lookup_api_key(api_key))

        res = client.post(
            "/v1/auth/account/delete",
            json={"confirm": "nope"},
            headers={"X-CSRF-Token": csrf},
        )
        assert_error(self, res, 400, "bad_request")
        with self.app.app_context():
            self.assertIsNotNone(api_keys_module.lookup_api_key(api_key))

        res = client.post(
            "/v1/auth/account/delete",
            json={"confirm": "Delete"},
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(res.status_code, 200)

        res = client.get("/v1/auth/me")
        assert_error(self, res, 401, "unauthorized")

        with self.app.app_context():
            self.assertIsNone(api_keys_module.lookup_api_key(api_key))
            rows = ApiKey.query.filter_by(user_id=user_id).all()
            self.assertEqual(len(rows), 1)
            self.assertTrue(all(row.revoked_at is not None for row in rows))

    def test_delete_account_removes_linked_zitadel_user(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()

        user_id = self._create_local_user(email="delete-zitadel@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-delete-user",
                )
            )
            db.session.commit()

        client.get("/v1/auth/csrf")
        self._set_cookie_session(client, email="delete-zitadel@example.com")
        csrf = self._csrf_cookie_value(client)


        def _fake_oauth_fetch_json(
            url: str,
            *,
            data: dict[str, str] | None = None,
            json_body: dict[str, object] | None = None,
            headers: dict[str, str] | None = None,
            method: str | None = None,
        ):
            self.assertEqual(headers, {"Authorization": "Bearer test-zitadel-api-token"})
            self.assertIsNone(data)
            self.assertIsNone(json_body)
            self.assertEqual(method, "DELETE")
            self.assertEqual(
                url,
                "https://pandects-test-zitadel.example.com/v2/users/zitadel-delete-user",
            )
            return {"details": {}}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/account/delete",
            json={"confirm": "Delete"},
            headers={"X-CSRF-Token": csrf},
        )

        self.assertEqual(res.status_code, 200)
        with self.app.app_context():
            deleted_user = db.session.get(AuthUser, user_id)
            self.assertIsNotNone(deleted_user)
            assert deleted_user is not None
            self.assertNotEqual(deleted_user.email, "delete-zitadel@example.com")
            self.assertTrue(deleted_user.email.endswith("@deleted.invalid"))
            links = AuthExternalSubject.query.filter_by(user_id=user_id).all()
            self.assertEqual(links, [])

    def test_delete_account_still_tombstones_when_zitadel_delete_fails(self):
        # Privacy guarantee: even if the remote auth provider is down or
        # returns 5xx, the local-side deletion must succeed so the user
        # actually loses their local account. The Zitadel orphan is logged
        # for out-of-band cleanup and the user still sees a 200.
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()

        user_id = self._create_local_user(email="delete-flaky@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-flaky-user",
                )
            )
            db.session.commit()

        client.get("/v1/auth/csrf")
        self._set_cookie_session(client, email="delete-flaky@example.com")
        csrf = self._csrf_cookie_value(client)


        def _fake_oauth_fetch_json(*args, **kwargs):
            from werkzeug.exceptions import ServiceUnavailable

            raise ServiceUnavailable(description="ZITADEL is down for maintenance.")

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/account/delete",
            json={"confirm": "Delete"},
            headers={"X-CSRF-Token": csrf},
        )

        # User still sees success — local privacy guarantee is what matters.
        self.assertEqual(res.status_code, 200)
        with self.app.app_context():
            deleted_user = db.session.get(AuthUser, user_id)
            self.assertIsNotNone(deleted_user)
            assert deleted_user is not None
            self.assertTrue(deleted_user.email.endswith("@deleted.invalid"))
            self.assertIsNone(deleted_user.password_hash)
            links = AuthExternalSubject.query.filter_by(user_id=user_id).all()
            self.assertEqual(links, [])

    def test_delete_account_collects_zitadel_subjects_before_local_commit(self):
        # Regression guard for the ordering bug: the Zitadel DELETE call
        # must happen AFTER the local commit and use the subject captured
        # BEFORE the external_subject row was wiped. If the helper read
        # subjects from a post-commit query it would find nothing and
        # silently leak the Zitadel orphan.
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        client = self.app.test_client()

        user_id = self._create_local_user(email="delete-order@example.com")
        with self.app.app_context():
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-order-user",
                )
            )
            db.session.commit()

        client.get("/v1/auth/csrf")
        self._set_cookie_session(client, email="delete-order@example.com")
        csrf = self._csrf_cookie_value(client)

        observed: dict[str, object] = {}

        def _fake_oauth_fetch_json(url: str, *, method: str | None = None, **_):
            # By the time Zitadel is called the local row must already be
            # tombstoned. Check from inside the mock.
            with self.app.app_context():
                u = db.session.get(AuthUser, user_id)
                observed["email_at_zitadel_call"] = u.email if u else None
                observed["links_at_zitadel_call"] = (
                    AuthExternalSubject.query.filter_by(user_id=user_id).count()
                )
            observed["zitadel_url"] = url
            observed["zitadel_method"] = method
            return {"details": {}}

        _ = self.enterContext(patch.object(backend_app, "_oauth_fetch_json", _fake_oauth_fetch_json))
        res = client.post(
            "/v1/auth/account/delete",
            json={"confirm": "Delete"},
            headers={"X-CSRF-Token": csrf},
        )

        self.assertEqual(res.status_code, 200)
        self.assertEqual(observed["zitadel_method"], "DELETE")
        self.assertEqual(
            observed["zitadel_url"],
            "https://pandects-test-zitadel.example.com/v2/users/zitadel-order-user",
        )
        # Local commit happened first.
        self.assertTrue(
            str(observed["email_at_zitadel_call"]).endswith("@deleted.invalid")
        )
        self.assertEqual(observed["links_at_zitadel_call"], 0)

    def test_api_key_name_that_postgresql_cannot_store_is_rejected(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        self._create_local_user(email="keyname@example.com")
        token = self._issue_bearer_session(email="keyname@example.com")
        for name in ("a\x00b", "\ud800"):
            with self.subTest(name=ascii(name)):
                res = self.app.test_client().post(
                    "/v1/auth/api-keys", json={"name": name}, headers={"Authorization": f"Bearer {token}"}
                )
                assert_error(self, res, 400, "bad_request")

    def test_an_api_key_name_over_the_limit_names_the_limit(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        self._create_local_user(email="keylimit@example.com")
        token = self._issue_bearer_session(email="keylimit@example.com")
        res = self.app.test_client().post(
            "/v1/auth/api-keys", json={"name": "x" * 121}, headers={"Authorization": f"Bearer {token}"}
        )
        body = assert_error(self, res, 400, "bad_request")
        self.assertEqual(body["message"], "Key name must be at most 120 characters.")

    def test_delete_account_succeeds_when_the_identity_provider_drops_the_call(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "cookie"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        for number, failure in enumerate((TimeoutError("timed out"), RemoteDisconnected("closed"))):
            with self.subTest(failure=type(failure).__name__):
                email = f"delete-timeout-{number}@example.com"
                client = self.app.test_client()
                user_id = self._create_local_user(email=email)
                with self.app.app_context():
                    db.session.add(self._auth_external_subject(
                        user_id=user_id,
                        issuer="https://pandects-test-zitadel.example.com",
                        subject=f"zitadel-timeout-{number}",
                    ))
                    db.session.commit()
                client.get("/v1/auth/csrf")
                self._set_cookie_session(client, email=email)
                with (
                    patch.object(runtime_utils, "urlopen", side_effect=failure) as provider,
                    self.assertLogs(self.app.logger, "WARNING") as logs,
                ):
                    res = client.post(
                        "/v1/auth/account/delete",
                        json={"confirm": "Delete"},
                        headers={"X-CSRF-Token": self._csrf_cookie_value(client)},
                    )
                provider.assert_called_once()
                self.assertEqual(res.status_code, 200)
                self.assertIn("zitadel_user_delete_refused", "".join(logs.output))
                cleared = [c for c in res.headers.getlist("Set-Cookie") if "Max-Age=0" in c]
                self.assertEqual(len(cleared), 2)

    def test_api_key_whitespace_is_ignored_for_last_used(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self._create_local_user(email="keyuser@example.com")
        token = self._issue_bearer_session(email="keyuser@example.com")

        res = client.post(
            "/v1/auth/api-keys",
            json={"name": "x"},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        created = res.get_json()
        self.assertIsInstance(created, dict)
        api_key = created.get("api_key_plaintext")
        self.assertIsInstance(api_key, str)

        with self.app.app_context():
            key_row = ApiKey.query.filter_by(prefix=api_key[:18]).first()
            if key_row is None:
                self.fail("Expected api key row to exist before usage update.")
            self.assertIsNone(key_row.last_used_at)

        res = client.get("/v1/auth/me", headers={"X-API-Key": f"  {api_key}  "})
        assert_error(self, res, 401, "unauthorized")

        with self.app.app_context():
            key_row = ApiKey.query.filter_by(prefix=api_key[:18]).first()
            if key_row is None:
                self.fail("Expected api key row to exist after usage update.")
            self.assertIsNotNone(key_row.last_used_at)

    def test_permanent_api_key_delete_tombstones_key_and_retains_usage_rows(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self._create_local_user(email="perm-del-key@example.com")
        token = self._issue_bearer_session(email="perm-del-key@example.com")

        res = client.post(
            "/v1/auth/api-keys",
            json={"name": "purge-me"},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertIsInstance(body, dict)
        key_id = body.get("api_key", {}).get("id")
        self.assertIsInstance(key_id, str)
        plaintext = body.get("api_key_plaintext")
        self.assertIsInstance(plaintext, str)

        with self.app.app_context():
            db.session.add(_make_api_usage_daily(api_key_id=key_id, day=date.today(), count=3))
            db.session.commit()

        res = client.delete(
            f"/v1/auth/api-keys/{key_id}/permanent",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), {"status": "deleted"})

        with self.app.app_context():
            key_row = db.session.get(ApiKey, key_id)
            self.assertIsNotNone(key_row)
            if key_row is None:
                self.fail("Expected tombstoned api key row to remain for retained usage.")
            self.assertIsNotNone(key_row.deleted_at)
            self.assertIsNotNone(key_row.revoked_at)
            self.assertIsNone(key_row.name)
            self.assertEqual(ApiUsageDaily.query.filter_by(api_key_id=key_id).count(), 1)
            self.assertIsNone(backend_app._lookup_api_key(plaintext))

        res = client.get("/v1/auth/api-keys", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(res.status_code, 200)
        listed_ids = {item["id"] for item in res.get_json()["keys"]}
        self.assertNotIn(key_id, listed_ids)

        res = client.get("/v1/auth/usage?period=1w", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(res.status_code, 200)
        usage_body = res.get_json()
        self.assertEqual(usage_body["total"], 3)
        self.assertEqual(usage_body["by_day"], [{"day": date.today().isoformat(), "count": 3}])

        res = client.get(
            f"/v1/auth/usage?period=1w&api_key_id={key_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert_error(self, res, 404, "not_found")

    def test_api_key_last_used_updates_are_throttled(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self._create_local_user(email="keyuser-throttle@example.com")
        token = self._issue_bearer_session(email="keyuser-throttle@example.com")

        res = client.post(
            "/v1/auth/api-keys",
            json={"name": "x"},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        created = res.get_json()
        self.assertIsInstance(created, dict)
        api_key = created.get("api_key_plaintext")
        self.assertIsInstance(api_key, str)

        old_touch_seconds = api_keys_module.API_KEY_LAST_USED_TOUCH_SECONDS
        try:
            api_keys_module.API_KEY_LAST_USED_TOUCH_SECONDS = 300
            backend_app._api_key_last_used_touch_state.clear()

            with patch("backend.app.time.time", return_value=1000.0):
                res = client.get("/v1/auth/me", headers={"X-API-Key": api_key})
                assert_error(self, res, 401, "unauthorized")
            with self.app.app_context():
                key_row = ApiKey.query.filter_by(prefix=api_key[:18]).first()
                if key_row is None:
                    self.fail("Expected api key row to exist after first touch.")
                first_touched_at = key_row.last_used_at
                self.assertIsNotNone(first_touched_at)

            with patch("backend.app.time.time", return_value=1001.0):
                res = client.get("/v1/auth/me", headers={"X-API-Key": api_key})
                assert_error(self, res, 401, "unauthorized")
            with self.app.app_context():
                key_row = ApiKey.query.filter_by(prefix=api_key[:18]).first()
                if key_row is None:
                    self.fail("Expected api key row to exist after second touch.")
                self.assertEqual(key_row.last_used_at, first_touched_at)

            with patch("backend.app.time.time", return_value=1401.0):
                res = client.get("/v1/auth/me", headers={"X-API-Key": api_key})
                assert_error(self, res, 401, "unauthorized")
            with self.app.app_context():
                key_row = ApiKey.query.filter_by(prefix=api_key[:18]).first()
                if key_row is None:
                    self.fail("Expected api key row to exist after third touch.")
                self.assertNotEqual(key_row.last_used_at, first_touched_at)
        finally:
            api_keys_module.API_KEY_LAST_USED_TOUCH_SECONDS = old_touch_seconds

    def test_api_key_touch_state_is_bounded_under_high_cardinality_keys(self):
        old_touch_seconds = api_keys_module.API_KEY_LAST_USED_TOUCH_SECONDS
        old_max_keys = api_keys_module.API_KEY_LAST_USED_MAX_KEYS
        try:
            api_keys_module.API_KEY_LAST_USED_TOUCH_SECONDS = 300
            api_keys_module.API_KEY_LAST_USED_MAX_KEYS = 5
            backend_app._api_key_last_used_touch_state.clear()

            for idx in range(40):
                with patch("backend.app.time.time", return_value=2000.0 + idx):
                    should_touch = backend_app._should_touch_api_key_last_used(f"key-{idx}")
                self.assertTrue(should_touch)

            # Pruning runs before insertion, so transient max+1 is expected.
            self.assertLessEqual(len(backend_app._api_key_last_used_touch_state), 6)
            retained_keys = set(backend_app._api_key_last_used_touch_state.keys())
            self.assertIn("key-39", retained_keys)
            self.assertNotIn("key-0", retained_keys)
        finally:
            api_keys_module.API_KEY_LAST_USED_TOUCH_SECONDS = old_touch_seconds
            api_keys_module.API_KEY_LAST_USED_MAX_KEYS = old_max_keys
            backend_app._api_key_last_used_touch_state.clear()

    def test_usage_endpoint_supports_period_and_api_key_filters(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        client = self.app.test_client()
        self._create_local_user(email="usage-filters@example.com")
        token = self._issue_bearer_session(email="usage-filters@example.com")

        res = client.post(
            "/v1/auth/api-keys",
            json={"name": "first key"},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        first_payload = res.get_json()
        self.assertIsInstance(first_payload, dict)
        first_api_key = first_payload.get("api_key")
        self.assertIsInstance(first_api_key, dict)
        first_key_id = first_api_key.get("id")
        self.assertIsInstance(first_key_id, str)

        res = client.post(
            "/v1/auth/api-keys",
            json={"name": "second key"},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        second_payload = res.get_json()
        self.assertIsInstance(second_payload, dict)
        second_api_key = second_payload.get("api_key")
        self.assertIsInstance(second_api_key, dict)
        second_key_id = second_api_key.get("id")
        self.assertIsInstance(second_key_id, str)

        today = backend_app._utc_today()
        with self.app.app_context():
            db.session.add_all(
                [
                    _make_api_usage_daily(api_key_id=first_key_id, day=today, count=4),
                    _make_api_usage_daily(api_key_id=second_key_id, day=today, count=3),
                    _make_api_usage_daily(api_key_id=first_key_id, day=today - timedelta(days=8), count=10),
                ]
            )
            db.session.commit()

        res = client.get("/v1/auth/usage?period=1w", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(res.status_code, 200)
        weekly_payload = res.get_json()
        self.assertIsInstance(weekly_payload, dict)
        self.assertEqual(weekly_payload.get("total"), 7)
        weekly_by_day = weekly_payload.get("by_day")
        self.assertIsInstance(weekly_by_day, list)
        self.assertEqual(len(weekly_by_day), 1)
        self.assertEqual(weekly_by_day[0].get("day"), today.isoformat())
        self.assertEqual(weekly_by_day[0].get("count"), 7)

        res = client.get(
            f"/v1/auth/usage?period=1w&api_key_id={first_key_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        weekly_first_key = res.get_json()
        self.assertIsInstance(weekly_first_key, dict)
        self.assertEqual(weekly_first_key.get("total"), 4)
        weekly_first_by_day = weekly_first_key.get("by_day")
        self.assertIsInstance(weekly_first_by_day, list)
        self.assertEqual(len(weekly_first_by_day), 1)
        self.assertEqual(weekly_first_by_day[0].get("day"), today.isoformat())
        self.assertEqual(weekly_first_by_day[0].get("count"), 4)

        res = client.get(
            f"/v1/auth/usage?period=all&api_key_id={first_key_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        all_first_key = res.get_json()
        self.assertIsInstance(all_first_key, dict)
        self.assertEqual(all_first_key.get("total"), 14)
        all_by_day = all_first_key.get("by_day")
        self.assertIsInstance(all_by_day, list)
        self.assertEqual(len(all_by_day), 2)
        self.assertEqual(all_by_day[0].get("day"), (today - timedelta(days=8)).isoformat())
        self.assertEqual(all_by_day[0].get("count"), 10)
        self.assertEqual(all_by_day[1].get("day"), today.isoformat())
        self.assertEqual(all_by_day[1].get("count"), 4)

        res = client.get("/v1/auth/usage?period=90d", headers={"Authorization": f"Bearer {token}"})
        assert_error(self, res, 400, "bad_request")

        res = client.get(
            "/v1/auth/usage?api_key_id=00000000-0000-0000-0000-000000000000",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert_error(self, res, 404, "not_found")

    def test_password_reset_request_fails_closed_when_turnstile_unconfigured_on_fly(self):
        # On Fly (production proxy) we want hard 503 if TURNSTILE keys are
        # missing rather than silently dropping the captcha gate.
        os.environ["FLY_APP_NAME"] = "pandects-test"
        _ = os.environ.pop("TURNSTILE_ENABLED", None)
        _ = os.environ.pop("TURNSTILE_SITE_KEY", None)
        _ = os.environ.pop("TURNSTILE_SECRET_KEY", None)
        client = self.app.test_client()
        try:
            res = client.post(
                "/v1/auth/password-reset/request",
                json={"email": "reset-fail-closed@example.com"},
            )
        finally:
            os.environ.pop("FLY_APP_NAME", None)

        assert_error(self, res, 503, "service_unavailable")

    def test_password_signup_fails_closed_when_turnstile_unconfigured_on_fly(self):
        os.environ["FLY_APP_NAME"] = "pandects-test"
        _ = os.environ.pop("TURNSTILE_ENABLED", None)
        _ = os.environ.pop("TURNSTILE_SITE_KEY", None)
        _ = os.environ.pop("TURNSTILE_SECRET_KEY", None)
        client = self.app.test_client()
        try:
            res = client.post(
                "/v1/auth/signup/password",
                json={
                    "email": "signup-fail-closed@example.com",
                    "password": "Secr3tP4ss!",
                    "next": "/account",
                },
            )
        finally:
            os.environ.pop("FLY_APP_NAME", None)

        assert_error(self, res, 503, "service_unavailable")

    def test_signup_existing_account_log_does_not_leak_raw_email(self):
        # The endpoint masks existing-vs-new in its response shape; the log
        # line must not leak the answer back to whoever has log access.
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        existing_email = "log-leak@example.com"
        with self.app.app_context():
            user_id = self._create_local_user(
                email=existing_email, verified=True, legal=True
            )
            db.session.add(
                self._auth_external_subject(
                    user_id=user_id,
                    issuer="https://pandects-test-zitadel.example.com",
                    subject="zitadel-log-leak-user",
                )
            )
            db.session.commit()
        lookup = patch.object(backend_app, "_oauth_fetch_json", lambda _url, **_kwargs: {"result": []})
        _ = self.enterContext(lookup)
        client = self.app.test_client()

        import logging
        from io import StringIO

        buffer = StringIO()
        handler = logging.StreamHandler(buffer)
        handler.setLevel(logging.INFO)
        self.app.logger.addHandler(handler)
        previous_level = self.app.logger.level
        self.app.logger.setLevel(logging.INFO)
        try:
            res = client.post(
                "/v1/auth/signup/password",
                json={
                    "email": existing_email,
                    "password": "Secr3tP4ss!",
                    "next": "/account",
                },
            )
        finally:
            self.app.logger.removeHandler(handler)
            self.app.logger.setLevel(previous_level)

        self.assertEqual(res.status_code, 200)
        log_output = buffer.getvalue()
        self.assertIn("signup_password_existing_account_masked", log_output)
        self.assertNotIn(existing_email, log_output)
        self.assertIn("email_sha256=", log_output)

    def test_flag_inaccurate_rejects_overlong_message(self):
        os.environ["AUTH_SESSION_TRANSPORT"] = "bearer"
        self._create_local_user(email="flag-len@example.com")
        client = self.app.test_client()
        headers = {
            "Authorization": f"Bearer {self._issue_bearer_session(email='flag-len@example.com')}"
        }
        res = client.post(
            "/v1/auth/flag-inaccurate",
            headers=headers,
            json={
                "source": "search_result",
                "agreement_uuid": _FLAG_AGREEMENT_UUID,
                "section_uuid": _FLAG_SECTION_UUID,
                "message": "x" * 2001,
                "request_follow_up": False,
                "issue_types": ["Incorrect metadata"],
            },
        )
        body = assert_error(self, res, 400, "validation_error")
        self.assertEqual(body["message"], "Message must be at most 2,000 characters.")

    def test_password_reset_request_allowed_when_turnstile_explicitly_disabled(self):
        # Explicit opt-out (TURNSTILE_ENABLED=0) must keep working even on Fly
        # so the operator can disable captcha for a specific deployment.
        os.environ["FLY_APP_NAME"] = "pandects-test"
        os.environ["TURNSTILE_ENABLED"] = "0"
        client = self.app.test_client()
        os.environ["AUTH_ZITADEL_API_TOKEN"] = "test-zitadel-api-token"
        try:
            with patch.object(backend_app, "_oauth_fetch_json", lambda *_a, **_k: {"result": []}):
                res = client.post(
                    "/v1/auth/password-reset/request",
                    json={"email": "no-such-account@example.com"},
                )
        finally:
            os.environ.pop("FLY_APP_NAME", None)
            os.environ["TURNSTILE_ENABLED"] = "0"

        self.assertEqual(res.status_code, 200)


if __name__ == "__main__":
    unittest.main()
