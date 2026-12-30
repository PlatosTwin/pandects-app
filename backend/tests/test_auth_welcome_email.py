"""The welcome email goes out once, when the address of a new account is verified."""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

from unittest.mock import patch

from werkzeug.exceptions import ServiceUnavailable

from backend.auth import email_runtime
from backend.tests.support.auth_flow_case import EMAIL, AuthFlowTestCase, Browser

_PASSWORD = "first-password-1"
_NEW_PASSWORD = "second-password-2"


class WelcomeEmailTests(AuthFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.welcome = self.enterContext(patch.object(email_runtime, "send_welcome_email", autospec=True))
        self.notice = self.enterContext(patch.object(email_runtime, "send_resend_text_email", autospec=True))

    def _sign_up(self, browser: Browser) -> None:
        res = browser.post(
            "/v1/auth/signup/password",
            {"email": EMAIL, "password": _PASSWORD, "first_name": "Ada", "last_name": "Lovelace"},
        )
        self.assertEqual(res.get_json()["status"], "legal_required")
        self.assertEqual(browser.accept_terms().get_json()["status"], "verification_required")

    def test_it_waits_for_the_verified_address_and_goes_out_once(self) -> None:
        browser = Browser(self)
        self._sign_up(browser)
        self.welcome.assert_not_called()
        # The maintainer still hears of the sign-up at once.
        self.notice.assert_called_once()
        self.assertIn("Full name: Ada Lovelace", self.notice.call_args.kwargs["text"])

        mail = self.zitadel.last_email()
        self.assertEqual(self.finish(browser, browser.open_link(mail)), EMAIL)
        self.welcome.assert_called_once_with(to_email=EMAIL, name="Ada Lovelace")

        self.assert_no_session(browser.open_link(mail))
        self.assertEqual(self.finish(browser, browser.sign_in(_PASSWORD)), EMAIL)
        self.assertEqual(self.finish(browser, browser.sign_in_with_google()), EMAIL)
        self.welcome.assert_called_once()
        self.notice.assert_called_once()

    def test_a_password_reset_before_or_after_the_verification_sends_no_other_one(self) -> None:
        browser = Browser(self)
        self._sign_up(browser)
        verify = self.zitadel.last_email()

        def reset(password: str) -> None:
            res = browser.post("/v1/auth/password-reset/request", {"email": EMAIL})
            self.assertEqual(res.status_code, 200, res.get_json())
            mail = self.zitadel.last_email("reset-password")
            res = browser.post(
                "/v1/auth/password-reset/confirm",
                {"user_id": mail.user_id, "code": mail.code, "password": password},
            )
            self.assertEqual(res.status_code, 200, res.get_json())

        reset(_NEW_PASSWORD)
        self.assert_no_session(browser.sign_in(_NEW_PASSWORD))
        self.welcome.assert_not_called()

        self.assertEqual(self.finish(browser, browser.open_link(verify)), EMAIL)
        self.welcome.assert_called_once()
        reset(_PASSWORD)
        self.assertEqual(self.finish(browser, browser.sign_in(_PASSWORD)), EMAIL)
        self.welcome.assert_called_once()

    def test_google_opens_a_new_or_a_pending_account_with_one_welcome(self) -> None:
        for pending in (False, True):
            with self.subTest(pending=pending):
                self.start_over()
                self.welcome.reset_mock()
                browser = Browser(self)
                if pending:
                    self._sign_up(browser)
                    self.welcome.assert_not_called()
                self.assertEqual(self.finish(browser, browser.sign_in_with_google()), EMAIL)
                self.welcome.assert_called_once()
                self.assertEqual(self.finish(browser, browser.sign_in_with_google()), EMAIL)
                self.welcome.assert_called_once()

    def test_a_failed_welcome_does_not_stop_the_verification(self) -> None:
        browser = Browser(self)
        self._sign_up(browser)
        self.welcome.side_effect = ServiceUnavailable()
        with self.assertLogs(self.app.logger, "ERROR") as logs:
            res = browser.open_link(self.zitadel.last_email())
        self.assertIn("Welcome email failed.", logs.output[0])
        self.assertEqual(self.finish(browser, res), EMAIL)


class GreetingNameTests(AuthFlowTestCase):
    def _greeting(self, name: str | None) -> str:
        with (
            self.app.app_context(),
            patch.object(email_runtime, "render_react_email_template", return_value=("<p>x</p>", "x")) as render,
            patch.object(email_runtime, "send_resend_html_email"),
        ):
            # The base class replaces the module's function, so call the original.
            _SEND_WELCOME_EMAIL(to_email="to@example.com", name=name)
        return render.call_args.kwargs["props"]["NAME"]

    def test_a_plain_name_is_used(self) -> None:
        for name, greeting in (
            ("Ada Lovelace", "Ada"),
            ("  O'Brien  ", "O'Brien"),
            ("Jean-Luc St. John, Jr.", "Jean-Luc"),
            ("J.R. Smith", "J.R."),
            ("Lovelace, Ada", "Lovelace"),
            ("Zoë", "Zoë"),
            ("अनिता शर्मा", "अनिता"),
            ("李 小龍", "李"),
            ("Jane Doe, LL.M.", "Jane"),
            ("Jane Doe, Ph.D.", "Jane"),
            ("Jane Doe, B.Sc., Pharm.D.", "Jane"),
            ("John Smith 3rd", "John"),
            ("Jane Doe (Janie)", "Jane"),
            ('Robert "Bob" Smith', "Robert"),
            ("Jean\u2011Luc", "Jean\u2011Luc"),
            ("O\u2018Brien", "O\u2018Brien"),
            ("Gal·la Placidia", "Gal·la"),
            ("マイケル・ジョーダン", "マイケル・ジョーダン"),
            ("امیر\u200cحسین رضایی", "امیر\u200cحسین"),
        ):
            with self.subTest(name=name):
                self.assertEqual(self._greeting(name), greeting)

    def test_text_that_is_not_a_name_is_left_out(self) -> None:
        for name in (
            None,
            " ",
            "https://example.com/prize",
            "example.com",
            "Visit www.example.com",
            "Ada example.com",
            "ada@example.com",
            "Ada ada@example.com",
            "Ada example\u3002com",
            "Ada http://1.2.3.4",
            "Ada example.com/prize",
            "\u200cAda\u200d",
            "3rd",
            "<b>Ada</b>",
            "$500",
            "-",
            "A" * 41,
        ):
            with self.subTest(name=name):
                self.assertEqual(self._greeting(name), "there")


_SEND_WELCOME_EMAIL = email_runtime.send_welcome_email
