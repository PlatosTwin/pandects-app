import os
import tempfile
import unittest


def _set_default_env() -> None:
    os.environ.setdefault("SKIP_MAIN_DB_REFLECTION", "1")
    os.environ.setdefault("TEMPORARY_ACCESS_LOCKDOWN", "0")
    os.environ.setdefault("MARIADB_USER", "root")
    os.environ.setdefault("MARIADB_PASSWORD", "password")
    os.environ.setdefault("MARIADB_HOST", "127.0.0.1")
    os.environ.setdefault("MARIADB_DATABASE", "pdx")
    os.environ.setdefault("AUTH_SECRET_KEY", "test-auth-secret")
    os.environ.setdefault("PUBLIC_API_BASE_URL", "http://localhost:5000")
    os.environ.setdefault("PUBLIC_FRONTEND_BASE_URL", "http://localhost:8080")
    os.environ.setdefault("GOOGLE_OAUTH_CLIENT_ID", "test-google-client-id")
    os.environ.setdefault("GOOGLE_OAUTH_CLIENT_SECRET", "test-google-client-secret")
    os.environ.setdefault("AUTH_SESSION_TRANSPORT", "bearer")


# Env must be set before importing backend.app — module load triggers
# create_app(), which otherwise tries to connect to a real Postgres host.
_set_default_env()
_AUTH_DB_TEMP = tempfile.NamedTemporaryFile(
    prefix="pandects_auth_routes_",
    suffix=".sqlite",
    delete=False,
)
_AUTH_DB_TEMP.close()
os.environ.setdefault("AUTH_DATABASE_URI", f"sqlite:///{_AUTH_DB_TEMP.name}")

from backend.app import api, create_test_app, db  # noqa: E402


class RouteContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_test_app(
            config_overrides={
                "SQLALCHEMY_BINDS": {"auth": f"sqlite:///{_AUTH_DB_TEMP.name}"},
            }
        )
        with cls.app.app_context():
            db.create_all(bind_key="auth")

    def test_key_routes_are_registered(self) -> None:
        rules = {rule.rule for rule in self.app.url_map.iter_rules()}
        expected = {
            "/v1/sections",
            "/v1/tax-clauses",
            "/v1/agreements",
            "/v1/agreements/<string:agreement_uuid>",
            "/v1/agreements/<string:agreement_uuid>/tax-clauses",
            "/v1/sections/<string:section_uuid>",
            "/v1/sections/<string:section_uuid>/tax-clauses",
            "/v1/taxonomy",
            "/v1/taxonomy/tax-clauses",
            "/v1/naics",
            "/v1/counsel",
            "/v1/agreement-trends",
            "/v1/dumps",
            "/v1/auth/login/password",
            "/v1/auth/signup/password",
            "/v1/auth/password-reset/request",
            "/v1/auth/password-reset/confirm",
            "/v1/auth/zitadel/start",
            "/v1/auth/zitadel/complete",
            "/v1/auth/zitadel/finalize",
            "/v1/auth/zitadel/notifications/email",
            "/v1/auth/oauth/register",
            "/v1/auth/oauth/authorize",
            "/v1/auth/oauth/token",
            "/v1/auth/oauth/consent",
            "/v1/auth/email/verify/resend",
            "/v1/me/favorites",
            "/v1/me/favorites/agreement-metadata",
            "/v1/me/favorites/section-details",
        }
        for route in expected:
            self.assertIn(route, rules)

    def test_operation_ids_remain_stable(self) -> None:
        with self.app.test_request_context():
            spec = api.spec
            if spec is None:
                self.fail("Expected API spec to be initialized")
            spec_dict = spec.to_dict()
        paths = spec_dict.get("paths", {})
        self.assertEqual(paths["/v1/sections"]["get"]["operationId"], "listSections")
        self.assertEqual(paths["/v1/tax-clauses"]["get"]["operationId"], "listTaxClauses")
        self.assertEqual(paths["/v1/agreements"]["get"]["operationId"], "listAgreements")
        self.assertEqual(paths["/v1/taxonomy"]["get"]["operationId"], "getTaxonomy")
        self.assertEqual(paths["/v1/taxonomy/tax-clauses"]["get"]["operationId"], "getTaxClauseTaxonomy")
        self.assertEqual(paths["/v1/naics"]["get"]["operationId"], "getNaics")
        self.assertEqual(paths["/v1/counsel"]["get"]["operationId"], "getCounsel")
        self.assertEqual(paths["/v1/dumps"]["get"]["operationId"], "listDumps")


def tearDownModule() -> None:
    os.unlink(_AUTH_DB_TEMP.name)


if __name__ == "__main__":
    unittest.main()
