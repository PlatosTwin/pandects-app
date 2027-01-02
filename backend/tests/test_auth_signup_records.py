"""What is recorded for a sign-up: the sign-on event, where the person came from, and the terms."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import json
from unittest.mock import patch
from urllib.parse import quote

from backend.auth import email_runtime
from backend.models.auth import AuthSignonEvent, AuthSignupAttribution, AuthUser, LegalAcceptance
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_PASSWORD = "a-good-password-1"
_STRANGER_PASSWORD = "stranger-password-2"


class SignupRecordTests(AuthFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.operator_notices = self.enterContext(patch.object(email_runtime, "send_resend_text_email"))

    def _visitor(self, source: str) -> Browser:
        browser = Browser(self)
        browser.client.set_cookie("pdcts_attr", quote(json.dumps({"s": source})))
        return browser

    def _events(self) -> list[tuple[str, str]]:
        with self.app.app_context():
            events = AuthSignonEvent.query.order_by(AuthSignonEvent.id).all()
            return [(event.provider, event.action) for event in events]

    def _sources(self) -> list[str]:
        with self.app.app_context():
            return [row.utm_source for row in AuthSignupAttribution.query.all()]

    def _acceptance_addresses(self) -> set[str]:
        with self.app.app_context():
            user = AuthUser.query.filter_by(email=EMAIL).one()
            rows = LegalAcceptance.query.filter_by(user_id=user.id).all()
            self.assertEqual(sorted(row.document for row in rows), ["license", "privacy", "tos"])
            return {row.ip_address for row in rows}

    # -- the register event and the source ---------------------------------------------

    def test_a_sign_up_with_a_password_is_recorded_once(self) -> None:
        owner = self._visitor("newsletter")
        mail = owner.sign_up_and_get_email(_PASSWORD)
        self.assertEqual(self.finish(owner, owner.open_link(mail)), EMAIL)
        self.assertEqual(self._events(), [("zitadel", "register")])
        self.assertEqual(self._sources(), ["newsletter"])
        self.operator_notices.assert_called_once()

        self.assertEqual(self.finish(owner, owner.sign_in(_PASSWORD)), EMAIL)
        self.assertEqual(self._events(), [("zitadel", "register"), ("zitadel", "login")])
        self.operator_notices.assert_called_once()

    def test_the_source_is_that_of_the_browser_that_signed_up(self) -> None:
        mail = self._visitor("newsletter").sign_up_and_get_email(_PASSWORD)
        phone = self._visitor("other")
        self.assertEqual(self.finish(phone, phone.open_link(mail, _PASSWORD)), EMAIL)
        self.assertEqual(self._events(), [("zitadel", "register")])
        self.assertEqual(self._sources(), ["newsletter"])

    def test_google_is_recorded_once_for_a_new_and_a_pending_account(self) -> None:
        for pending in (False, True):
            with self.subTest(pending=pending):
                self.start_over()
                self.operator_notices.reset_mock()
                owner = self._visitor("newsletter")
                if pending:
                    _ = owner.sign_up_and_get_email(_PASSWORD)
                self.assertEqual(self.finish(owner, owner.sign_in_with_google()), EMAIL)
                self.assertEqual(self._events(), [("zitadel", "register")])
                self.assertEqual(self._sources(), ["newsletter"])
                self.operator_notices.assert_called_once()

    # -- who accepted the terms ----------------------------------------------------------

    def test_a_strangers_acceptance_does_not_count_for_the_owner(self) -> None:
        for way in ("link", "google"):
            with self.subTest(way=way):
                self.start_over()
                mail = Browser(self).sign_up_and_get_email(_STRANGER_PASSWORD)
                owner = Browser(self)
                res = owner.open_link(mail, _PASSWORD) if way == "link" else owner.sign_in_with_google()
                self.assertEqual(res.get_json()["status"], "legal_required")
                self.assertIs(res.get_json()["legal_documents_changed"], False)
                self.assertEqual(self.finish(owner, res), EMAIL)
                self.assertEqual(self._acceptance_addresses(), {owner.address})

    def test_the_owners_own_sign_up_replaces_a_strangers_acceptance(self) -> None:
        _ = Browser(self).sign_up_and_get_email(_STRANGER_PASSWORD)
        owner = Browser(self)
        res = owner.open_link(owner.sign_up_and_get_email(_PASSWORD))
        self.assertEqual(res.get_json()["status"], "authenticated")
        self.assertEqual(self._acceptance_addresses(), {owner.address})

    def test_a_strangers_older_prompt_does_not_replace_the_owners_acceptance(self) -> None:
        stranger, owner = Browser(self), Browser(self)
        self.assertEqual(stranger.sign_up(_STRANGER_PASSWORD).status_code, 200)
        _ = owner.sign_up_and_get_email(_PASSWORD)

        self.assert_only_told_to_check_email(stranger.accept_terms())

        self.assertEqual(self._acceptance_addresses(), {owner.address})
        res = owner.open_link(self.zitadel.outbox[-1])
        self.assertEqual(res.get_json()["status"], "authenticated")
        self.assertEqual(self._acceptance_addresses(), {owner.address})

    def test_a_strangers_acceptance_does_not_stand_in_for_one_the_owner_did_not_give(self) -> None:
        for stranger_accepts_first in (True, False):
            with self.subTest(stranger_accepts_first=stranger_accepts_first):
                self.start_over()
                stranger, owner = Browser(self), Browser(self)
                self.assertEqual(stranger.sign_up(_STRANGER_PASSWORD).status_code, 200)
                if stranger_accepts_first:
                    self.assertEqual(stranger.accept_terms().status_code, 200)
                self.assertEqual(owner.sign_up(_PASSWORD).status_code, 200)
                if stranger_accepts_first:
                    self.assertEqual(
                        stranger.post("/v1/auth/email/verify/resend", {"email": EMAIL}).status_code, 200
                    )
                else:
                    self.assertEqual(stranger.accept_terms().status_code, 200)

                res = owner.open_link(self.zitadel.outbox[-1])

                self.assertEqual(res.get_json()["status"], "legal_required")
                self.assertEqual(self.finish(owner, res), EMAIL)
                self.assertEqual(self._acceptance_addresses(), {owner.address})
