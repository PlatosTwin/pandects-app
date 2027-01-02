"""DELETE /v1/auth/api-keys/<id>: revoke your own key, and only your own key."""

import unittest
import uuid

from backend.tests.support.app_case import AuthDbTestCase

# backend.app reads the env at import, so the test support above comes first.
import backend.app as backend_app
from backend.app import db
from backend.auth import api_keys as api_keys_module
from backend.models.auth import ApiKey, AuthUser, LegalAcceptance


class ApiKeyRevokeTests(AuthDbTestCase):
    def _create_user_token(self) -> str:
        with self.app.app_context():
            user = AuthUser()
            user.email = f"key-owner-{uuid.uuid4().hex}@example.com"
            user.password_hash = None
            user.email_verified_at = backend_app._utc_now()
            db.session.add(user)
            db.session.flush()
            for doc, meta in backend_app._LEGAL_DOCS.items():
                acceptance = LegalAcceptance()
                acceptance.user_id = user.id
                acceptance.document = doc
                acceptance.version = meta["version"]
                acceptance.document_hash = meta["sha256"]
                acceptance.checked_at = backend_app._utc_now()
                acceptance.submitted_at = acceptance.checked_at
                db.session.add(acceptance)
            db.session.commit()
            with self.app.test_request_context("/v1/auth/zitadel/complete", method="POST"):
                return backend_app._issue_session_token(user.id)

    def _create_key(self, token: str) -> tuple[str, str]:
        res = self.client.post(
            "/v1/auth/api-keys",
            json={"name": "revoke-me"},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(res.status_code, 200)
        payload = res.get_json() or {}
        return payload["api_key"]["id"], payload["api_key_plaintext"]

    def _delete(self, token: str, key_id: str):
        return self.client.delete(f"/v1/auth/api-keys/{key_id}", headers={"Authorization": f"Bearer {token}"})

    def _listed(self, token: str) -> dict[str, dict[str, object]]:
        res = self.client.get("/v1/auth/api-keys", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(res.status_code, 200)
        return {key["id"]: key for key in (res.get_json() or {})["keys"]}

    def _key_resolves(self, plaintext: str) -> bool:
        with self.app.app_context():
            return api_keys_module.lookup_api_key(plaintext) is not None

    def test_owner_revokes_key_and_it_stops_resolving(self) -> None:
        token = self._create_user_token()
        key_id, plaintext = self._create_key(token)
        self.assertTrue(self._key_resolves(plaintext))
        self.assertIsNone(self._listed(token)[key_id]["revoked_at"])

        res = self._delete(token, key_id)
        self.assertEqual(res.status_code, 200)
        self.assertEqual((res.get_json() or {}).get("status"), "revoked")
        self.assertEqual(res.headers.get("Cache-Control"), "no-store")

        self.assertFalse(self._key_resolves(plaintext))
        listed = self._listed(token)[key_id]
        self.assertIsInstance(listed["revoked_at"], str)
        with self.app.app_context():
            row = db.session.get(ApiKey, key_id)
            assert row is not None
            self.assertIsNotNone(row.revoked_at)
            self.assertIsNone(row.deleted_at)

    def test_revoking_twice_keeps_the_first_timestamp(self) -> None:
        token = self._create_user_token()
        key_id, _plaintext = self._create_key(token)
        self.assertEqual(self._delete(token, key_id).status_code, 200)
        first = self._listed(token)[key_id]["revoked_at"]
        self.assertEqual(self._delete(token, key_id).status_code, 200)
        self.assertEqual(self._listed(token)[key_id]["revoked_at"], first)

    def test_other_user_cannot_revoke_the_key(self) -> None:
        owner_token = self._create_user_token()
        key_id, plaintext = self._create_key(owner_token)
        other_token = self._create_user_token()

        res = self._delete(other_token, key_id)
        self.assertEqual(res.status_code, 404)
        self.assertEqual((res.get_json() or {}).get("error"), "not_found")
        self.assertTrue(self._key_resolves(plaintext))
        self.assertIsNone(self._listed(owner_token)[key_id]["revoked_at"])

    def test_unknown_and_malformed_ids_are_404(self) -> None:
        token = self._create_user_token()
        for key_id in (str(uuid.uuid4()), "not-a-uuid"):
            with self.subTest(key_id=key_id):
                res = self._delete(token, key_id)
                self.assertEqual(res.status_code, 404)

    def test_revoke_requires_a_session(self) -> None:
        token = self._create_user_token()
        key_id, plaintext = self._create_key(token)
        res = self.client.delete(f"/v1/auth/api-keys/{key_id}")
        self.assertEqual(res.status_code, 401)
        self.assertTrue(self._key_resolves(plaintext))


if __name__ == "__main__":
    unittest.main()
