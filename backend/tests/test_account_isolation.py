"""One signed-in person never reads or changes what belongs to another.

Each row below is a request that names the ids of another person. The checks are
the same for every row: the answer shows nothing of that person, and nothing of
theirs changes.
"""

from __future__ import annotations

from backend.tests.support import env as env  # noqa: F401  (installs the env guard)

import json
from typing import Any
from urllib.parse import urlparse

from backend.core.rate_limit import reset_rate_limit_state
from backend.extensions import db
from backend.models.auth import ApiUsageDaily, AuthOAuthUserGrant
from backend.tests.support.auth_flow_case import AuthFlowTestCase, Browser

_ITEM = "11111111-1111-1111-1111-111111111111"
_ITEM_OF_OTHER = "22222222-2222-2222-2222-222222222222"
_REDIRECT_URI = "https://app.example.com/callback"
_SCOPE = "agreements:read"

# "{favorite}" and the like are ids of the owner. "{own_favorite}" and the like
# belong to the person who sends the request.
_REFUSED: list[tuple[str, str, dict[str, object] | None]] = [
    ("PATCH", "/v1/me/favorites/{favorite}", {"note": "changed"}),
    ("PATCH", "/v1/me/favorites/{own_favorite}", {"project_id": "{project}"}),
    ("GET", "/v1/me/favorites/{favorite}/tags", None),
    ("PUT", "/v1/me/favorites/{favorite}/tags", {"tag_ids": []}),
    ("PUT", "/v1/me/favorites/{favorite}/tags", {"tag_ids": ["{own_tag}"]}),
    ("PUT", "/v1/me/favorites/{own_favorite}/tags", {"tag_ids": ["{tag}"]}),
    ("PUT", "/v1/me/favorites/{favorite}/projects", {"project_ids": ["{own_project}"]}),
    ("PUT", "/v1/me/favorites/{own_favorite}/projects", {"project_ids": ["{project}"]}),
    (
        "POST",
        "/v1/me/favorites",
        {"item_type": "agreement", "item_uuid": _ITEM, "project_id": "{project}"},
    ),
    (
        "POST",
        "/v1/me/favorites/bulk-tags",
        {"favorite_ids": ["{favorite}"], "tag_ids": ["{own_tag}"], "action": "add"},
    ),
    (
        "POST",
        "/v1/me/favorites/bulk-tags",
        {"favorite_ids": ["{own_favorite}", "{favorite}"], "tag_ids": ["{own_tag}"], "action": "add"},
    ),
    (
        "POST",
        "/v1/me/favorites/bulk-tags",
        {"favorite_ids": ["{own_favorite}"], "tag_ids": ["{tag}"], "action": "add"},
    ),
    (
        "POST",
        "/v1/me/favorites/bulk-copy",
        {"favorite_ids": ["{own_favorite}"], "project_ids": ["{project}"]},
    ),
    ("PATCH", "/v1/me/tags/{tag}", {"name": "changed"}),
    ("DELETE", "/v1/me/tags/{tag}", None),
    ("PATCH", "/v1/me/favorite-projects/{project}", {"name": "changed"}),
    ("DELETE", "/v1/me/favorite-projects/{own_project}?reassign_project_id={project}", None),
    ("DELETE", "/v1/me/favorite-projects/{project}?reassign_project_id={own_project}", None),
    ("DELETE", "/v1/auth/api-keys/{api_key}", None),
    ("DELETE", "/v1/auth/api-keys/{api_key}/permanent", None),
    ("GET", "/v1/auth/usage?period=all&api_key_id={api_key}", None),
    ("DELETE", "/v1/auth/external-subjects/{external_subject}", None),
]

# These answer 200, with only what belongs to the person who asks.
_FILTERED: list[tuple[str, dict[str, object]]] = [
    ("/v1/me/favorites?project_id={project}", {"favorites": []}),
    ("/v1/me/favorites?tag_ids={tag}", {"favorites": []}),
    (f"/v1/me/favorites/exists?item_type=agreement&item_uuids={_ITEM}", {"favorites": {}}),
]
_LISTS = (
    "/v1/me/favorites",
    "/v1/me/favorite-projects",
    "/v1/me/tags",
    "/v1/auth/api-keys",
    "/v1/auth/external-subjects",
)
_USAGE = "/v1/auth/usage?period=all"


class AccountIsolationTests(AuthFlowTestCase):
    def _sign_in(self, name: str) -> Any:
        browser = Browser(self)
        res = browser.sign_in_with_google(sub=f"google-{name}", email=f"{name}@example.com")
        self.assertEqual(res.get_json()["status"], "legal_required", res.get_json())
        token = browser.accept_terms().get_json()["session_token"]
        browser.client.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {token}"
        return browser.client

    def _fill(self, client: Any, name: str, item: str, *, requests: int) -> dict[str, str]:
        """Give an account one of everything, and return the ids."""

        def created(path: str, body: dict[str, object], key: str) -> str:
            res = client.post(path, json=body)
            self.assertIn(res.status_code, (200, 201), res.get_json())
            return res.get_json()[key]["id"]

        project = created("/v1/me/favorite-projects", {"name": f"project-{name}"}, "project")
        tag = created("/v1/me/tags", {"name": f"tag-{name}"}, "tag")
        favorite = created(
            "/v1/me/favorites",
            {"item_type": "agreement", "item_uuid": item, "project_id": project, "note": f"note-{name}"},
            "favorite",
        )
        res = client.put(f"/v1/me/favorites/{favorite}/tags", json={"tag_ids": [tag]})
        self.assertEqual(res.status_code, 200, res.get_json())
        api_key = created("/v1/auth/api-keys", {"name": f"key-{name}"}, "api_key")
        with self.app.app_context():
            usage = ApiUsageDaily()
            usage.api_key_id, usage.day, usage.count = api_key, self._today(), requests
            db.session.add(usage)
            db.session.commit()
        links = client.get("/v1/auth/external-subjects").get_json()["links"]
        return {
            "project": project,
            "tag": tag,
            "favorite": favorite,
            "api_key": api_key,
            "external_subject": str(links[0]["id"]),
            "subject": links[0]["subject"],
        }

    @staticmethod
    def _today() -> Any:
        import backend.app as backend_app

        return backend_app._utc_today()

    @staticmethod
    def _everything_of(client: Any) -> dict[str, object]:
        reset_rate_limit_state()
        return {path: client.get(path).get_json() for path in (*_LISTS, _USAGE)}

    def test_another_persons_ids_give_nothing_and_change_nothing(self) -> None:
        owner, other = self._sign_in("owner"), self._sign_in("other")
        owner_ids = self._fill(owner, "owner", _ITEM, requests=7)
        own_ids = self._fill(other, "other", _ITEM_OF_OTHER, requests=11)
        ids = owner_ids | {f"own_{key}": value for key, value in own_ids.items()}
        private = ["-owner", "owner@example.com", _ITEM] + [
            value for key, value in owner_ids.items() if key != "external_subject"
        ]

        def fill(text: str) -> str:
            for key, value in ids.items():
                text = text.replace(f"{{{key}}}", value)
            return text

        owner_before, other_before = self._everything_of(owner), self._everything_of(other)
        for path in _LISTS:
            # The last check proves something only if the owner has data here.
            self.assertTrue(any(value in json.dumps(owner_before[path]) for value in private), path)

        for method, path, body in _REFUSED:
            with self.subTest(request=f"{method} {path}", body=body):
                res = other.open(
                    fill(path), method=method, json=None if body is None else json.loads(fill(json.dumps(body)))
                )
                self.assertIn(res.status_code, (400, 404), res.get_json())
                self.assertEqual(set(res.get_json()), {"error", "message"})
                self.assertEqual(self._everything_of(owner), owner_before)
                self.assertEqual(self._everything_of(other), other_before)
        for path, answer in _FILTERED:
            with self.subTest(request=f"GET {path}"):
                self.assertEqual(other.get(fill(path)).get_json(), answer)
                self.assertNotEqual(owner.get(fill(path)).get_json(), answer)
        for path in _LISTS:
            with self.subTest(request=f"GET {path}"):
                shown = json.dumps(other_before[path])
                self.assertEqual([value for value in private if value in shown], [])
        self.assertEqual([owner.get(_USAGE).get_json()["total"], other.get(_USAGE).get_json()["total"]], [7, 11])

        # Both may save the same agreement. Each has a favorite of their own.
        saved = other.post("/v1/me/favorites", json={"item_type": "agreement", "item_uuid": _ITEM})
        self.assertNotEqual(saved.get_json()["favorite"]["id"], owner_ids["favorite"])
        self.assertEqual(self._everything_of(owner), owner_before)

    def test_one_persons_mcp_consent_gives_no_code_to_another(self) -> None:
        owner, other = self._sign_in("owner"), self._sign_in("other")
        client_id = owner.post(
            "/v1/auth/oauth/register",
            json={"client_name": "App", "redirect_uris": [_REDIRECT_URI], "token_endpoint_auth_method": "none"},
        ).get_json()["client_id"]

        def authorize(client: Any) -> str:
            res = client.get(
                "/v1/auth/oauth/authorize",
                query_string={
                    "client_id": client_id,
                    "redirect_uri": _REDIRECT_URI,
                    "response_type": "code",
                    "scope": _SCOPE,
                    "code_challenge": "test-challenge",
                    "code_challenge_method": "S256",
                },
            )
            return urlparse(res.headers["Location"]).path

        consent = {"client_id": client_id, "redirect_uri": _REDIRECT_URI, "scope": _SCOPE}
        self.assertEqual(owner.post("/v1/auth/oauth/consent", json=consent).status_code, 200)

        self.assertEqual(authorize(owner), "/callback")
        self.assertEqual(authorize(other), "/oauth/consent")
        self.assertEqual(other.post("/v1/auth/oauth/consent", json=consent).status_code, 200)
        self.assertEqual(authorize(other), "/callback")
        with self.app.app_context():
            self.assertEqual(AuthOAuthUserGrant.query.count(), 2)
