import dataclasses
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier
from typing import Any, cast
from unittest.mock import patch
from xml.etree import ElementTree

from flask import Flask
from sqlalchemy import event, text

from backend.tests.support.app_case import AuthDbTestCase, MainDbTestCase
from backend.tests.support.main_dataset import MainRoutesTestCase
from backend.tests.support.assertions import assert_error
from backend.auth.session_runtime import AccessContext
from backend.extensions import db
from backend.models.auth import AuthUser, FavoriteProject, FavoriteProjectAssignment
from backend.routes import favorites as favorites_routes
from backend.routes.favorites import register_favorites_routes
from backend.services import favorites_service
import backend.app as backend_app


class _BearerClientMixin:
    app: Flask

    def _create_user_and_bearer(self, email: str = "u@example.com") -> str:
        with self.app.app_context():
            user = AuthUser()
            user.email = email
            user.password_hash = backend_app.generate_password_hash("password123")
            user.email_verified_at = backend_app._utc_now()
            db.session.add(user)
            db.session.commit()
            with self.app.test_request_context("/v1/me/favorites"):
                return backend_app._issue_session_token(user.id)

    def _client_with_bearer(self):
        token = self._create_user_and_bearer()
        client = self.app.test_client()
        client.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {token}"
        return client


class FavoritesRoutesTests(_BearerClientMixin, AuthDbTestCase):
    def _client_with_verified_non_user_tier(self, tier: str = "api_key"):
        user = AuthUser()
        user.id = "verified-non-user"
        user.email = "tiered@example.com"
        user.email_verified_at = backend_app._utc_now()

        test_app = Flask(__name__)
        test_app.config.update(
            TESTING=True,
            SQLALCHEMY_DATABASE_URI="sqlite:///:memory:",
            SQLALCHEMY_BINDS={"auth": self.auth_db_uri},
            SQLALCHEMY_TRACK_MODIFICATIONS=False,
        )
        db.init_app(test_app)
        register_favorites_routes(
            test_app,
            deps=dataclasses.replace(
                backend_app._build_favorites_deps(),
                _require_auth_db=lambda: None,
                _require_verified_user=lambda: (
                    user,
                    AccessContext(tier=tier, user_id=user.id),
                ),
            ),
        )
        return test_app.test_client()

    def test_an_account_can_save_only_so_much(self):
        client = self._client_with_bearer()

        def star(index: int, **extra: object):
            return client.post(
                "/v1/me/favorites", json={"item_type": "section", "item_uuid": f"s-{index}", **extra}
            )

        with patch.object(favorites_service, "MAX_FAVORITES", 2):
            self.assertEqual([star(index).status_code for index in range(3)], [201, 201, 409])
            # An item that is already saved can still change.
            self.assertEqual(star(1, note="new note").status_code, 200)
        self.assertEqual(star(3).status_code, 201)
        with patch.object(favorites_service, "MAX_TAGS", 1):
            codes = [client.post("/v1/me/tags", json={"name": name}).status_code for name in ("a", "b", "a")]
        self.assertEqual(codes, [201, 409, 200])
        with patch.object(favorites_service, "MAX_PROJECTS", 2):  # One is the default project.
            codes = [client.post("/v1/me/favorite-projects", json={"name": name}).status_code for name in ("a", "b")]
        self.assertEqual(codes, [201, 409])

    def test_notes_and_excerpts_have_size_limits(self):
        client = self._client_with_bearer()
        body: dict[str, object] = {"item_type": "section", "item_uuid": "s-1"}
        res = client.post("/v1/me/favorites", json={**body, "note": "x" * 10_001})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.get_json()["message"], "Note must be at most 10,000 characters.")
        res = client.post("/v1/me/favorites", json={**body, "context": {"a": "x" * 50_001}})
        self.assertEqual(res.status_code, 400)

        with patch.object(favorites_service, "MAX_SAVED_BYTES", 100):
            res = client.post("/v1/me/favorites", json={**body, "note": "x" * 90})
            self.assertEqual(res.status_code, 201)
            path = f"/v1/me/favorites/{res.get_json()['favorite']['id']}"
            self.assertEqual(client.patch(path, json={"note": "x" * 120}).status_code, 409)
            again = client.post("/v1/me/favorites", json={"item_type": "section", "item_uuid": "s-2", "note": "x" * 20})
            self.assertEqual(again.status_code, 409)
            saved = client.get("/v1/me/favorites").get_json()["favorites"]
            self.assertEqual([fav["note"] for fav in saved], ["x" * 90])
            self.assertEqual(client.patch(path, json={"note": "short"}).status_code, 200)

    def test_the_size_limit_counts_bytes_and_lets_a_full_account_shrink(self):
        client = self._client_with_bearer()

        def save(note: str, item: str = "s-1"):
            return client.post("/v1/me/favorites", json={"item_type": "section", "item_uuid": item, "note": note})

        with patch.object(favorites_service, "MAX_SAVED_BYTES", 100):
            self.assertEqual(save("😀" * 30).status_code, 409)
            res = save("x" * 30)
            self.assertEqual(res.status_code, 201)
            path = f"/v1/me/favorites/{res.get_json()['favorite']['id']}"
            self.assertEqual(client.patch(path, json={"note": "😀" * 30}).status_code, 409)
            self.assertEqual(save("😀" * 30).status_code, 409)
            # The list sends a control character as six bytes.
            self.assertEqual(save("a" + "\x01" * 29).status_code, 409)
            self.assertEqual(client.patch(path, json={"note": "a" + "\x01" * 29}).status_code, 409)
        with patch.object(favorites_service, "MAX_SAVED_BYTES", 10):
            self.assertEqual(save("x" * 31).status_code, 409)
            self.assertEqual(save("x" * 29).status_code, 200)
            self.assertEqual(client.patch(path, json={"note": "x" * 28}).status_code, 200)

    def test_an_account_has_a_limit_of_tags_on_favorites(self):
        client = self._client_with_bearer()
        tags = [client.post("/v1/me/tags", json={"name": name}).get_json()["tag"]["id"] for name in "abc"]
        ids = [
            client.post("/v1/me/favorites", json={"item_type": "section", "item_uuid": item}).get_json()["favorite"]["id"]
            for item in ("s-1", "s-2")
        ]

        def put(favorite_id: str, *tag_ids: str) -> int:
            return client.put(f"/v1/me/favorites/{favorite_id}/tags", json={"tag_ids": tag_ids}).status_code

        def bulk(action: str, *tag_ids: str) -> int:
            body = {"favorite_ids": ids, "tag_ids": tag_ids, "action": action}
            return client.post("/v1/me/favorites/bulk-tags", json=body).status_code

        def count() -> int:
            return sum(len(fav["tags"]) for fav in client.get("/v1/me/favorites").get_json()["favorites"])

        self.assertEqual(put(ids[0], tags[0], tags[1]), 200)
        with patch.object(favorites_service, "MAX_TAG_ASSIGNMENTS", 2):
            self.assertEqual([put(ids[1], tags[0]), put(ids[0], *tags), bulk("add", tags[2])], [409, 409, 409])
            self.assertEqual(count(), 2)
            # A swap and a tag that is already there add nothing.
            self.assertEqual(put(ids[0], tags[1], tags[2]), 200)
        with patch.object(favorites_service, "MAX_TAG_ASSIGNMENTS", 1):
            self.assertEqual(put(ids[0], tags[0], tags[1]), 200)
            self.assertEqual(bulk("remove", tags[0]), 200)
            self.assertEqual(count(), 1)
            self.assertEqual(put(ids[0]), 200)
            self.assertEqual(put(ids[1], tags[0]), 200)

    def test_an_account_has_a_limit_of_favorites_in_projects(self):
        client = self._client_with_bearer()
        projects = [
            client.post("/v1/me/favorite-projects", json={"name": name}).get_json()["project"]["id"] for name in "abc"
        ]

        def save(item: str, project_id: str):
            return client.post(
                "/v1/me/favorites", json={"item_type": "section", "item_uuid": item, "project_id": project_id}
            )

        favorite_id = save("s-1", projects[0]).get_json()["favorite"]["id"]
        path = f"/v1/me/favorites/{favorite_id}"

        def put(*project_ids: str) -> int:
            return client.put(f"{path}/projects", json={"project_ids": project_ids}).status_code

        def copy(*project_ids: str) -> int:
            body = {"favorite_ids": [favorite_id], "project_ids": project_ids}
            return client.post("/v1/me/favorites/bulk-copy", json=body).status_code

        def saved() -> list[set[str]]:
            return [set(fav["project_ids"]) for fav in client.get("/v1/me/favorites").get_json()["favorites"]]

        self.assertEqual(put(*projects[:2]), 200)
        with patch.object(favorites_service, "MAX_PROJECT_ASSIGNMENTS", 2):
            self.assertEqual([put(*projects), copy(projects[2])], [409, 409])
            self.assertEqual(client.patch(path, json={"project_id": projects[2]}).status_code, 409)
            self.assertEqual(save("s-1", projects[2]).status_code, 409)
            self.assertEqual(save("s-2", projects[0]).status_code, 409)
            self.assertEqual(saved(), [set(projects[:2])])
            self.assertEqual([put(*projects[1:]), copy(projects[1])], [200, 200])
            self.assertEqual(save("s-1", projects[1]).status_code, 200)
        with patch.object(favorites_service, "MAX_PROJECT_ASSIGNMENTS", 0):
            self.assertEqual(client.delete(f"/v1/me/favorite-projects/{projects[2]}").status_code, 200)
            self.assertEqual(put(projects[1]), 200)
            self.assertEqual(client.delete(path).status_code, 200)

    def test_the_list_keeps_order_and_characters_across_batches(self):
        client = self._client_with_bearer()
        for index in range(5):
            res = client.post(
                "/v1/me/favorites",
                json={"item_type": "section", "item_uuid": f"s-{index}", "note": f"😀 {index}"},
            )
            self.assertEqual(res.status_code, 201)
        # Saved before the API refused half of a surrogate pair.
        with self.app.app_context(), db.engines["auth"].begin() as conn:
            conn.execute(text("""UPDATE favorites SET context = '{"target": "\\ud800"}' WHERE item_uuid = 's-0'"""))
        with patch.object(favorites_service, "_LIST_BATCH", 2):
            res = client.get("/v1/me/favorites")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.content_type, "application/json")
        self.assertEqual(res.headers["Cache-Control"], "no-store")
        self.assertIn("😀 4".encode(), res.data)
        favorites = res.get_json()["favorites"]
        self.assertEqual([fav["note"] for fav in favorites], [f"😀 {index}" for index in (4, 3, 2, 1, 0)])
        self.assertEqual(favorites[-1]["context"], {"target": "\ud800"})

    def test_bulk_tags_answer_keeps_characters_across_batches(self):
        client = self._client_with_bearer()
        ids = [
            client.post("/v1/me/favorites", json={"item_type": "section", "item_uuid": item}).get_json()["favorite"]["id"]
            for item in ("s-1", "s-2", "s-3")
        ]
        tag = client.post("/v1/me/tags", json={"name": "😀 \"x\""}).get_json()["tag"]
        body = {"favorite_ids": ids, "tag_ids": [tag["id"]], "action": "add"}
        with patch.object(favorites_service, "_LIST_BATCH", 2):
            res = client.post("/v1/me/favorites/bulk-tags", json=body)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.content_type, "application/json")
        self.assertEqual(res.headers["Cache-Control"], "no-store")
        self.assertIn("😀".encode(), res.data)
        answer = res.get_json()
        self.assertCountEqual(answer.pop("favorite_ids"), ids)
        shown = {"id": tag["id"], "name": "😀 \"x\"", "color": "slate"}
        self.assertEqual(
            answer,
            {
                "action": "add",
                "tag_ids": [tag["id"]],
                "updated": 3,
                "tags_by_favorite": {favorite_id: [shown] for favorite_id in ids},
            },
        )

    def test_a_worker_makes_one_large_answer_at_a_time(self):
        client = self._client_with_bearer()
        ids = [
            client.post("/v1/me/favorites", json={"item_type": "section", "item_uuid": item}).get_json()["favorite"]["id"]
            for item in ("s-1", "s-2")
        ]
        tag = client.post("/v1/me/tags", json={"name": "Read"}).get_json()["tag"]["id"]

        def bulk(action: str, *favorite_ids: str):
            body = {"favorite_ids": favorite_ids, "tag_ids": [tag], "action": action}
            return client.post("/v1/me/favorites/bulk-tags", json=body)

        with patch.object(favorites_routes, "_TURN_WAIT_SECONDS", 0), favorites_routes._large_answer_turn:
            res = client.get("/v1/me/favorites")
            self.assertEqual(res.status_code, 503)
            self.assertEqual(res.headers["Retry-After"], "5")
            self.assertEqual(client.get("/v1/me/tags").status_code, 200)
            # A bulk change is refused before it saves. One favorite is a small answer and goes on.
            self.assertEqual([bulk("add", *ids).status_code, bulk("add", ids[0]).status_code], [503, 200])
        favorites = client.get("/v1/me/favorites").get_json()["favorites"]
        self.assertEqual({fav["id"]: len(fav["tags"]) for fav in favorites}, {ids[0]: 1, ids[1]: 0})
        # A request that fails gives its turn back.
        with patch.object(favorites_service, "list_favorites", side_effect=favorites_service.SQLAlchemyError):
            self.assertEqual(client.get("/v1/me/favorites").status_code, 503)
        self.assertEqual(client.get("/v1/me/favorites").status_code, 200)

    def test_a_long_section_is_starred_without_its_text(self):
        client = self._client_with_bearer()
        context = {"section_title": "Definitions", "xml": "x" * 60_000}
        res = client.post(
            "/v1/me/favorites", json={"item_type": "section", "item_uuid": "s-1", "context": context}
        )
        self.assertEqual(res.status_code, 201)
        saved = client.get("/v1/me/favorites").get_json()["favorites"]
        self.assertEqual([fav["context"] for fav in saved], [{"section_title": "Definitions"}])

    def test_unauthenticated_listing_returns_401(self):
        client = self.app.test_client()
        res = client.get("/v1/me/favorites")
        assert_error(self, res, 401, "unauthorized")

    def test_api_key_access_is_forbidden(self):
        with self.app.app_context():
            user = AuthUser()
            user.email = "api-key@example.com"
            user.password_hash = backend_app.generate_password_hash("password123")
            user.email_verified_at = backend_app._utc_now()
            db.session.add(user)
            db.session.commit()
            _, api_key = backend_app._create_api_key(user_id=user.id, name="favorites")
        client = self.app.test_client()
        res = client.get("/v1/me/favorites", headers={"X-API-Key": api_key})
        self.assertIn(res.status_code, {401, 403})

    def test_verified_api_key_tier_is_rejected_for_listing(self):
        client = self._client_with_verified_non_user_tier()
        res = client.get("/v1/me/favorites")
        self.assertEqual(res.status_code, 403)
        self.assertIn("signed-in user session", res.get_data(as_text=True))

    def test_verified_non_user_tier_is_rejected_for_agreement_metadata(self):
        client = self._client_with_verified_non_user_tier()
        res = client.post(
            "/v1/me/favorites/agreement-metadata",
            json={"agreement_uuids": ["66666666-6666-6666-6666-666666666666"]},
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("signed-in user session", res.get_data(as_text=True))

    def test_verified_non_user_tier_is_rejected_for_section_details(self):
        client = self._client_with_verified_non_user_tier()
        res = client.post(
            "/v1/me/favorites/section-details",
            json={"section_uuids": ["77777777-7777-7777-7777-777777777777"]},
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("signed-in user session", res.get_data(as_text=True))

    def test_verified_non_user_tier_is_rejected_for_create(self):
        client = self._client_with_verified_non_user_tier(tier="mcp")
        res = client.post(
            "/v1/me/favorites",
            json={
                "item_type": "agreement",
                "item_uuid": "66666666-6666-6666-6666-666666666666",
            },
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("signed-in user session", res.get_data(as_text=True))

    def test_listing_creates_default_project_lazily(self):
        client = self._client_with_bearer()
        res = client.get("/v1/me/favorite-projects")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        projects = cast(list[dict[str, object]], body["projects"])
        self.assertEqual(len(projects), 1)
        self.assertEqual(projects[0]["name"], "Scratchpad")
        self.assertTrue(projects[0]["is_default"])

    def test_listing_projects_repairs_membership_without_per_favorite_queries(self):
        client = self._client_with_bearer()
        favorite_ids: list[str] = []
        for index in range(8):
            result = client.post("/v1/me/favorites", json={
                "item_type": "agreement", "item_uuid": f"11111111-1111-1111-1111-11111111111{index}"
            })
            favorite_ids.append(result.get_json()["favorite"]["id"])
        with self.app.app_context():
            FavoriteProjectAssignment.query.filter_by(favorite_id=favorite_ids[0]).delete()
            db.session.commit()
            engine = db.engines["auth"]
        statements: list[str] = []

        def record(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
            if "favorite_project_assignments" in statement and statement.lstrip().startswith("SELECT"):
                statements.append(statement)

        event.listen(engine, "before_cursor_execute", record)
        try:
            self.assertEqual(client.get("/v1/me/favorite-projects").status_code, 200)
        finally:
            event.remove(engine, "before_cursor_execute", record)
        self.assertLessEqual(len(statements), 1)
        with self.app.app_context():
            self.assertEqual(FavoriteProjectAssignment.query.count(), len(favorite_ids))

    def test_create_then_idempotent_then_list(self):
        client = self._client_with_bearer()
        item_uuid = "11111111-1111-1111-1111-111111111111"

        res = client.post(
            "/v1/me/favorites",
            json={
                "item_type": "section",
                "item_uuid": item_uuid,
                "context": {"page": "/search?q=x"},
            },
        )
        self.assertEqual(res.status_code, 201)
        body = res.get_json()
        self.assertTrue(body["created"])
        self.assertEqual(body["favorite"]["item_type"], "section")
        first_id = body["favorite"]["id"]

        res = client.post(
            "/v1/me/favorites",
            json={
                "item_type": "section",
                "item_uuid": item_uuid,
                "note": "second pass",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertFalse(body["created"])
        self.assertEqual(body["favorite"]["id"], first_id)
        self.assertEqual(body["favorite"]["note"], "second pass")

        res = client.get("/v1/me/favorites")
        self.assertEqual(res.status_code, 200)
        favs = cast(list[dict[str, object]], res.get_json()["favorites"])
        self.assertEqual(len(favs), 1)
        self.assertEqual(favs[0]["id"], first_id)

    def _race_inserts(self, tables: tuple[str, ...], send: Callable[[], int]) -> list[int]:
        with self.app.app_context():
            engine = db.engines["auth"]
        together = Barrier(2, timeout=5)

        def synchronize(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
            if any(statement.startswith(f"INSERT INTO {table} ") for table in tables):
                _ = together.wait()

        event.listen(engine, "before_cursor_execute", synchronize)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                requests = [pool.submit(send) for _ in range(2)]
                return sorted(request.result() for request in requests)
        finally:
            event.remove(engine, "before_cursor_execute", synchronize)

    def test_two_tabs_can_repair_the_same_missing_project_membership(self):
        token = self._create_user_and_bearer()
        headers = {"Authorization": f"Bearer {token}"}
        saved = self.app.test_client().post(
            "/v1/me/favorites?view=minimal",
            headers=headers,
            json={"item_type": "section", "item_uuid": "11111111-1111-1111-1111-111111111111"},
        )
        self.assertEqual(saved.status_code, 201)
        with self.app.app_context():
            FavoriteProjectAssignment.query.delete()
            db.session.commit()

        def load() -> int:
            return self.app.test_client().get("/v1/me/favorite-projects", headers=headers).status_code

        self.assertEqual(self._race_inserts(("favorite_project_assignments",), load), [200, 200])
        with self.app.app_context():
            self.assertEqual(FavoriteProjectAssignment.query.count(), 1)

    def test_two_tabs_can_save_the_first_favorite_at_the_same_time(self):
        token = self._create_user_and_bearer()

        def save() -> int:
            return self.app.test_client().post(
                "/v1/me/favorites?view=minimal",
                headers={"Authorization": f"Bearer {token}"},
                json={"item_type": "section", "item_uuid": "11111111-1111-1111-1111-111111111111"},
            ).status_code

        self.assertEqual(self._race_inserts(("favorite_projects", "favorites"), save), [200, 201])
        with self.app.app_context():
            self.assertEqual(FavoriteProject.query.count(), 1)
            self.assertEqual(FavoriteProjectAssignment.query.count(), 1)

    def test_two_tabs_can_use_one_new_name_at_the_same_time(self):
        headers = {"Authorization": f"Bearer {self._create_user_and_bearer()}"}
        # A person's first project request also creates the default project.
        _ = self.app.test_client().get("/v1/me/favorite-projects", headers=headers)
        answers: list[dict[str, Any]] = []

        def create(path: str) -> Callable[[], int]:
            def send() -> int:
                res = self.app.test_client().post(path, headers=headers, json={"name": "Escrow"})
                answers.append(cast(dict[str, Any], res.get_json()))
                return res.status_code

            return send

        self.assertEqual(self._race_inserts(("favorite_tags",), create("/v1/me/tags")), [200, 201])
        self.assertEqual(answers[0]["tag"], answers[1]["tag"])
        self.assertEqual(sorted(answer["created"] for answer in answers), [False, True])
        # A project name that is taken gets the same answer as without a race.
        self.assertEqual(
            self._race_inserts(("favorite_projects",), create("/v1/me/favorite-projects")), [201, 409]
        )

    def test_resaving_from_another_tab_keeps_the_favorites_projects(self):
        client = self._client_with_bearer()
        project = client.post("/v1/me/favorite-projects", json={"name": "Review"}).get_json()["project"]
        item = {"item_type": "agreement", "item_uuid": "11111111-1111-1111-1111-111111111111"}
        first = client.post("/v1/me/favorites", json={**item, "project_id": project["id"], "note": "Review"})
        self.assertEqual(first.status_code, 201)

        saved = client.post("/v1/me/favorites", json=item)
        self.assertEqual(saved.status_code, 200)
        favorite = saved.get_json()["favorite"]
        self.assertEqual(favorite["project_id"], project["id"])
        self.assertEqual(favorite["project_ids"], [project["id"]])
        self.assertEqual(favorite["note"], "Review")

        # Explicitly resetting the primary project must also update membership.
        reset = client.patch(f"/v1/me/favorites/{favorite['id']}", json={"project_id": None})
        result = reset.get_json()["favorite"]
        self.assertNotEqual(result["project_id"], project["id"])
        self.assertEqual(set(result["project_ids"]), {project["id"], result["project_id"]})

    def test_deleting_renamed_default_keeps_projects_and_saves_working(self):
        client = self._client_with_bearer()
        path = "/v1/me/favorite-projects"
        default = client.get(path).get_json()["projects"][0]
        project_path = f"{path}/{default['id']}"
        self.assertEqual(client.patch(project_path, json={"name": "Personal"}).status_code, 200)
        replacement = client.post(path, json={"name": default["name"]}).get_json()["project"]
        self.assertEqual(client.delete(project_path).status_code, 200)
        projects = client.get(path)
        self.assertEqual(projects.status_code, 200)
        self.assertEqual(projects.get_json()["projects"], [{**replacement, "is_default": True}])
        saved = client.post("/v1/me/favorites", json={
            "item_type": "section", "item_uuid": "11111111-1111-1111-1111-111111111111",
        })
        self.assertEqual(saved.status_code, 201)
        self.assertEqual(saved.get_json()["favorite"]["project_id"], replacement["id"])

    def test_existing_scratchpad_without_a_default_can_be_reused(self):
        client = self._client_with_bearer()
        path = "/v1/me/favorite-projects"
        scratchpad = client.get(path).get_json()["projects"][0]
        with self.app.app_context():
            FavoriteProject.query.update({"is_default": False})
            db.session.commit()
        projects = client.get(path)
        self.assertEqual(projects.status_code, 200)
        self.assertEqual(projects.get_json()["projects"], [scratchpad])

    def test_create_minimal_response_skips_rich_fields(self):
        client = self._client_with_bearer()
        item_uuid = "22222222-2222-2222-2222-222222222222"
        res = client.post(
            "/v1/me/favorites?view=minimal",
            json={"item_type": "agreement", "item_uuid": item_uuid},
        )
        self.assertEqual(res.status_code, 201)
        body = res.get_json()
        self.assertTrue(body["created"])
        favorite = cast(dict[str, object], body["favorite"])
        self.assertEqual(favorite["item_type"], "agreement")
        self.assertEqual(favorite["item_uuid"], item_uuid)
        self.assertNotIn("agreement_uuid", favorite)
        self.assertNotIn("tags", favorite)

    def test_excerpts_are_independent_favorites_with_a_shared_source(self):
        client = self._client_with_bearer()
        context = {
            "agreement_uuid": "11111111-1111-1111-1111-111111111111",
            "section_uuid": "22222222-2222-2222-2222-222222222222",
            "section_title": "Conditions",
            "quote": "Clause (a)\n  shall survive.",
            "target": "Acme",
            "acquirer": None,
        }
        payload = {
            "item_type": "excerpt",
            "item_uuid": "33333333-3333-3333-3333-333333333333",
            "context": context,
            "note": "  Compare  ",
        }
        first = client.post("/v1/me/favorites?view=minimal", json=payload)
        self.assertEqual(first.status_code, 201)
        favorite = first.get_json()["favorite"]
        self.assertEqual(favorite["note"], "Compare")
        self.assertEqual(favorite["context"], context)
        path = f"/v1/me/favorites/{favorite['id']}"
        self.assertEqual(client.post("/v1/me/favorites", json=payload).status_code, 200)

        second = client.post(
            "/v1/me/favorites",
            json={
                "item_type": "excerpt",
                "item_uuid": "44444444-4444-4444-4444-444444444444",
                "context": {**context, "quote": "文" * 20_000},
            },
        )
        self.assertEqual(second.status_code, 201)
        self.assertIsNone(second.get_json()["favorite"]["note"])
        client.patch(path, json={"note": "Reviewed"})
        tag = client.post("/v1/me/tags", json={"name": "Review"}).get_json()["tag"]
        client.put(f"{path}/tags", json={"tag_ids": [tag["id"]]})
        items = client.get("/v1/me/favorites?item_type=excerpt").get_json()["favorites"]
        self.assertEqual(len(items), 2)
        saved = next(item for item in items if item["id"] == favorite["id"])
        self.assertEqual(saved["agreement_uuid"], context["agreement_uuid"])
        self.assertEqual(saved["context"], context)
        self.assertEqual(saved["note"], "Reviewed")
        self.assertEqual([t["name"] for t in saved["tags"]], ["Review"])
        sections = client.get("/v1/me/favorites?item_type=section").get_json()["favorites"]
        self.assertEqual(sections, [])

        other_reader = self.app.test_client()
        other_token = self._create_user_and_bearer(email="reader@example.com")
        other_reader.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {other_token}"
        other_items = other_reader.get("/v1/me/favorites?item_type=excerpt").get_json()
        self.assertEqual(other_items["favorites"], [])
        assert_error(self, other_reader.patch(path, json={"note": "Changed"}), 404, "not_found")

    def test_excerpt_retains_exact_word_offsets(self):
        client = self._client_with_bearer()
        point = {"kind": "paragraph", "key": "frontMatter/0", "offset": 8}
        location = {"region": "frontMatter", "start": point, "end": {**point, "offset": 11}}
        context = {
            "agreement_uuid": "11111111-1111-1111-1111-111111111111",
            "quote": "the",
            "location": location,
        }
        payload = {
            "item_type": "excerpt",
            "item_uuid": "22222222-2222-2222-2222-222222222222",
            "context": context,
        }
        for invalid in (
            None, {**point, "offset": -1}, {**point, "offset": 1.5},
            {**point, "kind": "selector"}, {**point, "key": "x" * 129},
        ):
            bad = {**context, "location": {**location, "start": invalid}}
            res = client.post("/v1/me/favorites", json={**payload, "context": bad})
            assert_error(self, res, 400, "validation_error")
        self.assertEqual(client.post("/v1/me/favorites?view=minimal", json=payload).status_code, 201)
        items = client.get("/v1/me/favorites?item_type=excerpt").get_json()["favorites"]
        self.assertEqual(items[0]["context"], payload["context"])
        other = {**context, "agreement_uuid": "44444444-4444-4444-4444-444444444444"}
        other_payload = {**payload, "item_uuid": "33333333-3333-3333-3333-333333333333", "context": other}
        self.assertEqual(client.post("/v1/me/favorites", json=other_payload).status_code, 201)
        query = {"item_type": "excerpt", "excerpt_agreement_uuid": context["agreement_uuid"]}
        scoped = client.get("/v1/me/favorites", query_string=query).get_json()["favorites"]
        self.assertEqual(scoped, items)
        self.assertEqual(len(client.get("/v1/me/favorites?item_type=excerpt").get_json()["favorites"]), 2)
        self.assertEqual(client.get("/v1/me/favorites?excerpt_agreement_uuid=x").status_code, 400)

    def test_excerpt_accepts_short_hex_only_for_the_section(self):
        client = self._client_with_bearer()
        context = {"agreement_uuid": "11111111-1111-1111-1111-111111111111", "quote": "Text"}
        for i, short in enumerate(("0123456789abcdef", "0123456789ABCDEF")):
            payload = {"item_type": "excerpt", "item_uuid": f"22222222-2222-2222-2222-22222222222{i}"}
            for invalid in (
                {**payload, "item_uuid": short, "context": context},
                {**payload, "context": {**context, "agreement_uuid": short}},
                {**payload, "context": {**context, "section_uuid": short + "\n"}},
            ):
                assert_error(self, client.post("/v1/me/favorites", json=invalid), 400, "validation_error")
            result = client.post("/v1/me/favorites?view=minimal", json={
                **payload, "context": {**context, "section_uuid": short},
            })
            self.assertEqual(result.status_code, 201)

    def test_excerpt_requires_a_valid_source_and_bounded_quote(self):
        client = self._client_with_bearer()
        context = {"agreement_uuid": "11111111-1111-1111-1111-111111111111", "quote": "Text"}
        payload = {
            "item_type": "excerpt",
            "item_uuid": "22222222-2222-2222-2222-222222222222",
        }
        for invalid in (
            payload,
            {**payload, "context": None},
            {**payload, "context": context, "item_uuid": "bad-id"},
            {**payload, "context": {"quote": "No source"}},
            {**payload, "context": {**context, "agreement_uuid": "bad-source"}},
            {**payload, "context": {**context, "section_uuid": "bad-section"}},
            {**payload, "context": {**context, "target": ["not text"]}},
            {**payload, "context": {**context, "section_title": "x" * 1001}},
            {**payload, "context": {**context, "unknown": "unexpected"}},
            *(
                {**payload, "context": {**context, "quote": quote}}
                for quote in (None, 42, "", " \n\t ", "\x00", "x" * 20_001)
            ),
        ):
            res = client.post("/v1/me/favorites", json=invalid)
            assert_error(self, res, 400, "validation_error")
        self.assertEqual(client.get("/v1/me/favorites").get_json()["favorites"], [])
        self.assertEqual(
            client.post("/v1/me/favorites", json={**payload, "context": context}).status_code,
            201,
        )

    def test_exists_lookup(self):
        client = self._client_with_bearer()
        starred = "22222222-2222-2222-2222-222222222222"
        not_starred = "33333333-3333-3333-3333-333333333333"
        client.post(
            "/v1/me/favorites",
            json={"item_type": "agreement", "item_uuid": starred},
        )
        res = client.get(
            f"/v1/me/favorites/exists?item_type=agreement&item_uuids={starred},{not_starred}"
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertIn(starred, body["favorites"])
        self.assertNotIn(not_starred, body["favorites"])

    def test_patch_note_and_delete(self):
        client = self._client_with_bearer()
        res = client.post(
            "/v1/me/favorites",
            json={
                "item_type": "tax_clause",
                "item_uuid": "44444444-4444-4444-4444-444444444444",
            },
        )
        favorite_id = res.get_json()["favorite"]["id"]

        res = client.patch(
            f"/v1/me/favorites/{favorite_id}", json={"note": "  hello  "}
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["favorite"]["note"], "hello")

        res = client.delete(f"/v1/me/favorites/{favorite_id}")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.get_json()["deleted"])

        res = client.get("/v1/me/favorites")
        self.assertEqual(res.get_json()["favorites"], [])

    def test_a_stale_tab_cannot_overwrite_a_newer_note(self):
        client = self._client_with_bearer()
        favorite = client.post(
            "/v1/me/favorites", json={"item_type": "agreement", "item_uuid": "a", "note": "First"}
        ).get_json()["favorite"]
        other = client.post("/v1/me/favorite-projects", json={"name": "Other"}).get_json()["project"]["id"]
        path = f"/v1/me/favorites/{favorite['id']}"

        def save(**body: object):
            return client.patch(path, json=body)

        self.assertEqual(save(note="Second", base_note="First").status_code, 200)
        # A save repeated after a lost answer is not a conflict.
        self.assertEqual(save(note="Second", base_note="First").status_code, 200)
        res = save(note="Stale", base_note="First", project_id=other)
        self.assertEqual(res.status_code, 409)
        body = res.get_json()
        self.assertEqual(body["error"], "note_conflict")
        self.assertEqual(body["favorite"]["note"], "Second")
        self.assertEqual(body["favorite"]["project_ids"], favorite["project_ids"])
        self.assertEqual(client.get("/v1/me/favorites").get_json()["favorites"][0], body["favorite"])
        # Tag and project changes do not make a note edit stale.
        tag = client.post("/v1/me/tags", json={"name": "Review"}).get_json()["tag"]["id"]
        self.assertEqual(client.put(f"{path}/tags", json={"tag_ids": [tag]}).status_code, 200)
        self.assertEqual(save(note=None, base_note="Second").status_code, 200)
        self.assertEqual(save(note="Again", base_note="Second").status_code, 409)
        self.assertEqual(save(note="Again", base_note=None).status_code, 200)
        # A client that sends no base note still saves.
        self.assertEqual(save(note="Old client").get_json()["favorite"]["note"], "Old client")

    def test_two_tabs_cannot_both_save_over_the_same_note(self):
        headers = {"Authorization": f"Bearer {self._create_user_and_bearer()}"}
        client = self.app.test_client()
        client.environ_base["HTTP_AUTHORIZATION"] = headers["Authorization"]
        favorite = client.post(
            "/v1/me/favorites", json={"item_type": "agreement", "item_uuid": "a", "note": "First"}
        ).get_json()["favorite"]
        path = f"/v1/me/favorites/{favorite['id']}"
        ready = Barrier(2)
        save_note = favorites_service._save_note_if_unchanged

        def together(*args: Any, **kwargs: Any) -> bool:
            ready.wait(timeout=5)
            return save_note(*args, **kwargs)

        with patch.object(favorites_service, "_save_note_if_unchanged", together):
            with ThreadPoolExecutor(2) as pool:
                results = list(pool.map(
                    lambda text: self.app.test_client().patch(
                        path, json={"note": text, "base_note": "First"}, headers=headers
                    ),
                    ("A", "B"),
                ))
        self.assertEqual(sorted(res.status_code for res in results), [200, 409])
        saved = {res.get_json()["favorite"]["note"] for res in results}
        self.assertEqual(saved, {client.get("/v1/me/favorites").get_json()["favorites"][0]["note"]})

    def test_user_isolation(self):
        client_a = self._client_with_bearer()
        token_b = self._create_user_and_bearer(email="b@example.com")
        client_b = self.app.test_client()
        client_b.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {token_b}"

        res = client_a.post(
            "/v1/me/favorites",
            json={
                "item_type": "agreement",
                "item_uuid": "55555555-5555-5555-5555-555555555555",
            },
        )
        favorite_id = res.get_json()["favorite"]["id"]

        res = client_b.get("/v1/me/favorites")
        self.assertEqual(res.get_json()["favorites"], [])
        res = client_b.delete(f"/v1/me/favorites/{favorite_id}")
        assert_error(self, res, 404, "not_found")

    def test_tag_create_list_and_assign(self):
        client = self._client_with_bearer()

        res = client.get("/v1/me/tags")
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["tags"], [])
        self.assertIn("blue", body["available_colors"])

        res = client.post("/v1/me/tags", json={"name": "Important", "color": "red"})
        self.assertEqual(res.status_code, 201)
        red_tag = res.get_json()["tag"]
        self.assertEqual(red_tag["name"], "Important")

        res = client.post("/v1/me/tags", json={"name": "Watch", "color": "amber"})
        amber_tag = res.get_json()["tag"]

        res = client.post("/v1/me/tags", json={"name": "X", "color": "puce"})
        self.assertEqual(res.status_code, 400)

        res = client.post("/v1/me/tags", json={"name": "Important", "color": "red"})
        self.assertEqual(res.status_code, 200)
        self.assertFalse(res.get_json()["created"])

        res = client.post(
            "/v1/me/favorites",
            json={
                "item_type": "agreement",
                "item_uuid": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            },
        )
        favorite_id = res.get_json()["favorite"]["id"]

        res = client.put(
            f"/v1/me/favorites/{favorite_id}/tags",
            json={"tag_ids": [red_tag["id"], amber_tag["id"]]},
        )
        self.assertEqual(res.status_code, 200)
        names = sorted(t["name"] for t in res.get_json()["tags"])
        self.assertEqual(names, ["Important", "Watch"])

        # List favorites includes the tags
        favs = client.get("/v1/me/favorites").get_json()["favorites"]
        self.assertEqual(len(favs), 1)
        self.assertEqual(
            sorted(t["name"] for t in favs[0]["tags"]),
            ["Important", "Watch"],
        )

        # Filter favorites by tag_ids
        favs = client.get(
            f"/v1/me/favorites?tag_ids={red_tag['id']}"
        ).get_json()["favorites"]
        self.assertEqual(len(favs), 1)

        # tag that nothing matches
        res = client.post("/v1/me/tags", json={"name": "Other", "color": "blue"})
        other_id = res.get_json()["tag"]["id"]
        favs = client.get(
            f"/v1/me/favorites?tag_ids={other_id}"
        ).get_json()["favorites"]
        self.assertEqual(favs, [])

        # Replace assignments with a single tag
        res = client.put(
            f"/v1/me/favorites/{favorite_id}/tags",
            json={"tag_ids": [red_tag["id"]]},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.get_json()["tags"]), 1)

        # Delete a tag also removes it from the favorite
        res = client.delete(f"/v1/me/tags/{red_tag['id']}")
        self.assertEqual(res.status_code, 200)
        favs = client.get("/v1/me/favorites").get_json()["favorites"]
        self.assertEqual(favs[0]["tags"], [])

        # Delete the favorite cleans up assignments — re-assign first
        res = client.put(
            f"/v1/me/favorites/{favorite_id}/tags",
            json={"tag_ids": [amber_tag["id"]]},
        )
        self.assertEqual(res.status_code, 200)
        res = client.delete(f"/v1/me/favorites/{favorite_id}")
        self.assertEqual(res.status_code, 200)
        # Tag still exists, no orphan rows
        with self.app.app_context():
            engine = db.engines["auth"]
            with engine.begin() as conn:
                row = conn.execute(
                    text("SELECT COUNT(*) FROM favorite_tag_assignments")
                ).scalar()
                self.assertEqual(row, 0)

    def test_tag_filter_needs_every_tag_and_takes_at_most_twenty(self):
        client = self._client_with_bearer()
        red, blue = (
            client.post("/v1/me/tags", json={"name": name}).get_json()["tag"]["id"] for name in ("Red", "Blue")
        )
        for item, tags in (("one", [red]), ("both", [red, blue]), ("none", [])):
            res = client.post("/v1/me/favorites", json={"item_type": "section", "item_uuid": item})
            path = f"/v1/me/favorites/{res.get_json()['favorite']['id']}/tags"
            self.assertEqual(client.put(path, json={"tag_ids": tags}).status_code, 200)

        def found(*tag_ids: str) -> set[str]:
            res = client.get(f"/v1/me/favorites?tag_ids={','.join(tag_ids)}")
            self.assertEqual(res.status_code, 200)
            return {fav["item_uuid"] for fav in res.get_json()["favorites"]}

        self.assertEqual(found(), {"one", "both", "none"})
        self.assertEqual(found(red), {"one", "both"})
        self.assertEqual(found(red, red), {"one", "both"})
        self.assertEqual(found(red, blue), {"both"})
        self.assertEqual(found(red, "unknown"), set())
        self.assertEqual(found(*[red] * 30), {"one", "both"})
        many = ",".join(f"tag-{index}" for index in range(21))
        res = client.get(f"/v1/me/favorites?tag_ids={many}")
        assert_error(self, res, 400, "bad_request")

    def test_tag_user_isolation(self):
        client_a = self._client_with_bearer()
        token_b = self._create_user_and_bearer(email="b@example.com")
        client_b = self.app.test_client()
        client_b.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {token_b}"

        res = client_a.post("/v1/me/tags", json={"name": "Mine", "color": "red"})
        a_tag_id = res.get_json()["tag"]["id"]

        # B can't update or delete A's tag
        res = client_b.patch(f"/v1/me/tags/{a_tag_id}", json={"color": "blue"})
        self.assertEqual(res.status_code, 404)
        res = client_b.delete(f"/v1/me/tags/{a_tag_id}")
        self.assertEqual(res.status_code, 404)

        # B can't assign A's tag to a B-owned favorite
        res = client_b.post(
            "/v1/me/favorites",
            json={
                "item_type": "agreement",
                "item_uuid": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            },
        )
        b_fav_id = res.get_json()["favorite"]["id"]
        res = client_b.put(
            f"/v1/me/favorites/{b_fav_id}/tags",
            json={"tag_ids": [a_tag_id]},
        )
        assert_error(self, res, 404, "not_found")

    def test_bulk_add_and_remove_tags(self):
        client = self._client_with_bearer()

        res = client.post("/v1/me/tags", json={"name": "Review", "color": "blue"})
        review_tag = res.get_json()["tag"]
        res = client.post("/v1/me/tags", json={"name": "Urgent", "color": "red"})
        urgent_tag = res.get_json()["tag"]

        fav_ids: list[str] = []
        for idx in range(2):
            res = client.post(
                "/v1/me/favorites",
                json={
                    "item_type": "agreement",
                    "item_uuid": f"dddddddd-dddd-dddd-dddd-ddddddddddd{idx}",
                },
            )
            self.assertEqual(res.status_code, 201)
            fav_ids.append(res.get_json()["favorite"]["id"])

        res = client.post(
            "/v1/me/favorites/bulk-tags",
            json={
                "favorite_ids": fav_ids,
                "tag_ids": [review_tag["id"], urgent_tag["id"]],
                "action": "add",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["updated"], 2)
        for favorite_id in fav_ids:
            self.assertEqual(
                sorted(tag["name"] for tag in body["tags_by_favorite"][favorite_id]),
                ["Review", "Urgent"],
            )

        res = client.post(
            "/v1/me/favorites/bulk-tags",
            json={
                "favorite_ids": fav_ids,
                "tag_ids": [urgent_tag["id"]],
                "action": "remove",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        for favorite_id in fav_ids:
            self.assertEqual(
                [tag["name"] for tag in body["tags_by_favorite"][favorite_id]],
                ["Review"],
            )

    def test_bulk_tags_user_isolation(self):
        client_a = self._client_with_bearer()
        token_b = self._create_user_and_bearer(email="b@example.com")
        client_b = self.app.test_client()
        client_b.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {token_b}"

        res = client_a.post("/v1/me/tags", json={"name": "Mine", "color": "blue"})
        a_tag_id = res.get_json()["tag"]["id"]
        res = client_b.post(
            "/v1/me/favorites",
            json={
                "item_type": "agreement",
                "item_uuid": "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee",
            },
        )
        b_fav_id = res.get_json()["favorite"]["id"]

        res = client_b.post(
            "/v1/me/favorites/bulk-tags",
            json={
                "favorite_ids": [b_fav_id],
                "tag_ids": [a_tag_id],
                "action": "add",
            },
        )
        assert_error(self, res, 404, "not_found")

    def test_bulk_actions_batch_queries_and_ignore_duplicate_assignments(self):
        client = self._client_with_bearer()
        original = client.get("/v1/me/favorite-projects").get_json()["projects"][0]["id"]
        first, second = [
            client.post("/v1/me/favorite-projects", json={"name": name}).get_json()["project"]["id"]
            for name in ("Review", "Research")
        ]
        tag = client.post("/v1/me/tags", json={"name": "Read"}).get_json()["tag"]["id"]
        ids = [
            client.post("/v1/me/favorites", json={
                "item_type": "agreement", "item_uuid": f"11111111-1111-1111-1111-{i:012d}",
            }).get_json()["favorite"]["id"]
            for i in range(12)
        ]
        with self.app.app_context():
            engine = db.engines["auth"]

        def bulk(path: str, **params: object):
            statements: list[str] = []

            def record(_conn: object, _cursor: object, statement: str, *_args: object) -> None:
                if "favorite" in statement.lower():
                    statements.append(statement)

            event.listen(engine, "before_cursor_execute", record)
            try:
                response = client.post(
                    f"/v1/me/favorites/bulk-{path}",
                    json={"favorite_ids": [*ids, ids[0]], **params},
                )
            finally:
                event.remove(engine, "before_cursor_execute", record)
            self.assertEqual(response.status_code, 200)
            self.assertLessEqual(len(statements), 7, statements)
            body = response.get_json()
            self.assertCountEqual(body["favorite_ids"], ids)
            return body

        for _ in range(2):
            copied = bulk("copy", project_ids=[first, original, second, first])
            self.assertEqual(copied["copied"], len(ids))
            self.assertEqual(copied["project_ids"], [first, original, second, first])
        for fav in client.get("/v1/me/favorites").get_json()["favorites"]:
            self.assertEqual(fav["project_id"], original)
            self.assertCountEqual(fav["project_ids"], [first, second, original])

        moved = bulk("move", project_id=second)
        self.assertEqual(moved["moved"], len(ids))
        self.assertEqual(moved["project_id"], second)
        for fav in client.get("/v1/me/favorites").get_json()["favorites"]:
            self.assertEqual(fav["project_id"], second)
            self.assertEqual(fav["project_ids"], [second])

        for operation in ("add", "add", "remove"):
            tagged = bulk("tags", action=operation, tag_ids=[tag, tag])
            self.assertEqual(tagged["updated"], len(ids))
            self.assertEqual(tagged["tag_ids"], [tag])
            for favorite_id in ids:
                tags = tagged["tags_by_favorite"][favorite_id]
                self.assertEqual([item["id"] for item in tags], [tag] if operation == "add" else [])

    def test_bulk_project_changes_reject_mixed_ownership_before_writing(self):
        client = self._client_with_bearer()
        other = self.app.test_client()
        token = self._create_user_and_bearer(email="other@example.com")
        other.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {token}"
        item = {"item_type": "agreement", "item_uuid": "11111111-1111-1111-1111-111111111111"}
        mine, theirs = [
            c.post("/v1/me/favorites", json=item).get_json()["favorite"]["id"]
            for c in (client, other)
        ]
        project, foreign = [
            c.post("/v1/me/favorite-projects", json={"name": "Review"}).get_json()["project"]["id"]
            for c in (client, other)
        ]
        before = client.get("/v1/me/favorites").get_json()
        for path, favorites, params in (
            ("copy", [mine, theirs], {"project_ids": [project]}),
            ("copy", [mine], {"project_ids": [project, foreign]}),
            ("move", [mine, theirs], {"project_id": project}),
            ("move", [mine], {"project_id": foreign}),
        ):
            res = client.post(
                f"/v1/me/favorites/bulk-{path}", json={"favorite_ids": favorites, **params}
            )
            assert_error(self, res, 404, "not_found")
            self.assertEqual(client.get("/v1/me/favorites").get_json(), before)

    def test_a_name_over_its_limit_names_the_field_and_the_limit(self):
        client = self._client_with_bearer()
        project = client.get("/v1/me/favorite-projects").get_json()["projects"][0]
        tag = client.post("/v1/me/tags", json={"name": "x" * 64}).get_json()["tag"]
        self.assertEqual(client.post("/v1/me/favorite-projects", json={"name": "x" * 120}).status_code, 201)
        for method, path, limit in (
            ("POST", "favorite-projects", 120),
            ("PATCH", f"favorite-projects/{project['id']}", 120),
            ("POST", "tags", 64),
            ("PATCH", f"tags/{tag['id']}", 64),
        ):
            with self.subTest(method=method, path=path):
                res = client.open(f"/v1/me/{path}", method=method, json={"name": "x" * (limit + 1)})
                body = assert_error(self, res, 400, "validation_error")
                self.assertEqual(body["message"], f"Name must be at most {limit} characters.")
        # Other faults keep the general answer.
        res = client.post("/v1/me/favorite-projects", json={"name": ""})
        body = assert_error(self, res, 400, "validation_error")
        self.assertEqual(body["message"], "Invalid request body.")

    def test_project_crud_filter_and_bulk_move(self):
        client = self._client_with_bearer()

        res = client.get("/v1/me/favorite-projects")
        self.assertEqual(res.status_code, 200)
        scratchpad = res.get_json()["projects"][0]
        self.assertEqual(scratchpad["color"], "slate")

        res = client.post(
            "/v1/me/favorite-projects",
            json={"name": "Diligence", "color": "teal"},
        )
        self.assertEqual(res.status_code, 201)
        diligence = res.get_json()["project"]
        self.assertEqual(diligence["name"], "Diligence")
        self.assertEqual(diligence["color"], "teal")

        res = client.patch(
            f"/v1/me/favorite-projects/{diligence['id']}",
            json={"name": "Board review", "color": "violet", "sort_order": 7},
        )
        self.assertEqual(res.status_code, 200)
        updated_project = res.get_json()["project"]
        self.assertEqual(updated_project["name"], "Board review")
        self.assertEqual(updated_project["color"], "violet")
        self.assertEqual(updated_project["sort_order"], 7)

        fav_ids: list[str] = []
        for idx in range(2):
            res = client.post(
                "/v1/me/favorites",
                json={
                    "item_type": "agreement",
                    "item_uuid": f"cccccccc-cccc-cccc-cccc-ccccccccccc{idx}",
                },
            )
            self.assertEqual(res.status_code, 201)
            fav_ids.append(res.get_json()["favorite"]["id"])

        res = client.post(
            "/v1/me/favorites/bulk-move",
            json={"favorite_ids": fav_ids, "project_id": diligence["id"]},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["moved"], 2)

        favs = client.get(
            f"/v1/me/favorites?project_id={diligence['id']}"
        ).get_json()["favorites"]
        self.assertEqual({fav["id"] for fav in favs}, set(fav_ids))
        self.assertEqual(set(favs[0]["project_ids"]), {diligence["id"]})

        res = client.post(
            "/v1/me/favorites/bulk-copy",
            json={"favorite_ids": [fav_ids[0]], "project_ids": [scratchpad["id"]]},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["copied"], 1)

        favs = client.get(
            f"/v1/me/favorites?project_id={scratchpad['id']}"
        ).get_json()["favorites"]
        self.assertEqual([fav["id"] for fav in favs], [fav_ids[0]])

        res = client.put(
            f"/v1/me/favorites/{fav_ids[0]}/projects",
            json={"project_ids": [scratchpad["id"]]},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["project_ids"], [scratchpad["id"]])

        res = client.delete(
            f"/v1/me/favorite-projects/{diligence['id']}"
            f"?reassign_project_id={scratchpad['id']}"
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["moved"], 1)

        favs = client.get(
            f"/v1/me/favorites?project_id={scratchpad['id']}"
        ).get_json()["favorites"]
        self.assertEqual({fav["id"] for fav in favs}, set(fav_ids))

    def test_deleting_a_project_tells_a_missing_destination_from_a_wrong_one(self):
        client = self._client_with_bearer()
        created = client.post("/v1/me/favorite-projects", json={"name": "Diligence"})
        path = f"/v1/me/favorite-projects/{created.get_json()['project']['id']}"
        gone = "11111111-1111-1111-1111-111111111111"
        # The site reads its lists again after a 404, and then offers another destination.
        self.assertEqual(client.delete(f"{path}?reassign_project_id={gone}").status_code, 404)
        self.assertEqual(client.delete(f"{path}?reassign_project_id={path[-36:]}").status_code, 400)
        self.assertEqual(client.delete(path).status_code, 200)

    def test_project_user_isolation(self):
        client_a = self._client_with_bearer()
        token_b = self._create_user_and_bearer(email="b@example.com")
        client_b = self.app.test_client()
        client_b.environ_base["HTTP_AUTHORIZATION"] = f"Bearer {token_b}"

        res = client_a.post(
            "/v1/me/favorite-projects",
            json={"name": "Mine", "color": "green"},
        )
        project_id = res.get_json()["project"]["id"]

        res = client_b.patch(
            f"/v1/me/favorite-projects/{project_id}",
            json={"name": "Not mine"},
        )
        assert_error(self, res, 404, "not_found")
        res = client_b.delete(f"/v1/me/favorite-projects/{project_id}")
        assert_error(self, res, 404, "not_found")

    def test_invalid_item_type_rejected(self):
        client = self._client_with_bearer()
        res = client.post(
            "/v1/me/favorites",
            json={"item_type": "garbage", "item_uuid": "x"},
        )
        assert_error(self, res, 400, "validation_error")

    def test_times_name_their_zone(self):
        client = self._client_with_bearer()
        favorite = client.post(
            "/v1/me/favorites", json={"item_type": "agreement", "item_uuid": "a"}
        ).get_json()["favorite"]
        project = client.get("/v1/me/favorite-projects").get_json()["projects"][0]
        tag = client.post("/v1/me/tags", json={"name": "Review"}).get_json()["tag"]
        key = client.post("/v1/auth/api-keys", json={"name": "Laptop"}).get_json()["api_key"]
        listed_key = client.get("/v1/auth/api-keys").get_json()["keys"][0]
        for value in (
            favorite["created_at"], favorite["updated_at"], project["created_at"], tag["created_at"],
            key["created_at"], listed_key["created_at"],
        ):
            with self.subTest(value=value):
                parsed = datetime.fromisoformat(value)
                self.assertEqual(parsed.utcoffset(), timedelta(0))
                self.assertLess(abs(datetime.now(timezone.utc) - parsed), timedelta(minutes=5))

    def test_values_that_postgresql_cannot_store_are_rejected(self):
        client = self._client_with_bearer()
        project = client.post("/v1/me/favorite-projects", json={"name": "Deals"}).get_json()["project"]
        project_path = f"/v1/me/favorite-projects/{project['id']}"
        star = {"item_type": "agreement", "item_uuid": "a" * 36}
        favorite = client.post("/v1/me/favorites", json=star).get_json()["favorite"]
        favorite_path = f"/v1/me/favorites/{favorite['id']}"
        rejected: list[tuple[str, str, dict[str, object]]] = [
            ("PATCH", project_path, {"sort_order": 10**30}),
            ("PATCH", project_path, {"sort_order": 2**31}),
            ("PATCH", project_path, {"sort_order": -1}),
            ("PATCH", project_path, {"name": "a\x00b"}),
            ("POST", "/v1/me/favorite-projects", {"name": "a\x00b"}),
            ("POST", "/v1/me/favorites", {**star, "item_uuid": "a" * 37}),
            ("POST", "/v1/me/favorites", {**star, "item_uuid": "a\x00"}),
            ("POST", "/v1/me/favorites", {**star, "note": "a\x00"}),
            ("POST", "/v1/me/favorites", {**star, "project_id": "a\x00"}),
            ("POST", "/v1/me/favorites", {**star, "context": {"tags": ["a\x00"]}}),
            ("POST", "/v1/me/favorites", {**star, "context": {"size": float("nan")}}),
            ("PATCH", favorite_path, {"note": "a\x00"}),
            ("PATCH", favorite_path, {"note": "\ud800"}),
            ("PATCH", favorite_path, {"project_id": "a\x00"}),
            ("PUT", f"{favorite_path}/tags", {"tag_ids": ["a\x00"]}),
            ("PUT", f"{favorite_path}/projects", {"project_ids": ["a\x00"]}),
            ("POST", "/v1/me/favorites/bulk-move", {"favorite_ids": ["a\x00"], "project_id": project["id"]}),
            ("POST", "/v1/me/tags", {"name": "a\x00b"}),
        ]
        for method, path, body in rejected:
            with self.subTest(method=method, path=path, body=body):
                res = client.open(path, method=method, json=body)
                assert_error(self, res, 400, "validation_error")
        for method, path in (
            ("DELETE", "/v1/me/favorites/a%00"),
            ("GET", "/v1/me/favorites?project_id=a%00"),
            ("GET", "/v1/me/favorites/exists?item_type=agreement&item_uuids=a%00"),
            ("DELETE", f"{project_path}?reassign_project_id=a%00"),
        ):
            with self.subTest(method=method, path=path):
                assert_error(self, client.open(path, method=method), 400, "bad_request")
        self.assertEqual(client.patch(project_path, json={"sort_order": 1_000_000}).status_code, 200)
        self.assertEqual(client.post("/v1/me/favorite-projects", json={"name": "Next"}).status_code, 201)


class SectionFavoriteTests(_BearerClientMixin, MainRoutesTestCase):
    def test_saved_section_tracks_reader_visibility_without_losing_the_note(self):
        client = self._client_with_bearer()
        section_id = "00000000-0000-0000-0000-000000000001"
        saved = client.post("/v1/me/favorites", json={
            "item_type": "section", "item_uuid": section_id, "note": "Review later",
        })
        self.assertEqual(saved.status_code, 201)
        for verified in (0, 1):
            with self.subTest(verified=verified):
                with self.app.app_context(), db.engine.begin() as conn:
                    conn.execute(text(
                        "UPDATE agreements SET gated=1, verified=:verified WHERE agreement_uuid='a1'"
                    ), {"verified": verified})
                reader = client.get(f"/v1/sections/{section_id}")
                self.assertEqual(reader.status_code, 200 if verified else 404)
                details = client.post("/v1/me/favorites/section-details", json={"section_uuids": [section_id]})
                self.assertEqual(details.status_code, 200)
                sections = details.get_json()["sections"]
                if verified:
                    self.assertEqual(sections[section_id]["xml"], reader.get_json()["xml"])
                else:
                    self.assertEqual(sections, {})
                favorite, = client.get("/v1/me/favorites").get_json()["favorites"]
                self.assertEqual(favorite["agreement_uuid"], "a1" if verified else None)
                self.assertEqual(favorite["note"], "Review later")


class TaxClauseFavoriteTests(_BearerClientMixin, MainRoutesTestCase):
    def test_legacy_stars_resolve_to_their_section_without_mutating_saved_context(self):
        client = self._client_with_bearer()
        clause = "11111111-1111-1111-1111-111111111111"
        with self.app.app_context(), db.engine.begin() as conn:
            conn.execute(text("UPDATE clauses SET clause_uuid=:id WHERE clause_uuid='clause-a1-1'"), {"id": clause})
        response = client.post("/v1/me/favorites", json={
            "item_type": "tax_clause", "item_uuid": clause, "context": {"target": "Example"},
        })
        self.assertEqual(response.status_code, 201)
        saved = client.get("/v1/me/favorites").get_json()["favorites"][0]
        self.assertEqual(saved["agreement_uuid"], "a1")
        self.assertEqual(saved["context"]["target"], "Example")
        self.assertEqual(saved["context"]["section_uuid"], "00000000-0000-0000-0000-000000000001")
        self.assertEqual(saved["context"]["section_title"], "Section 1")
        self.assertEqual(saved["context"]["anchor_label"], "(a)")
        self.assertIn("transfer taxes", saved["context"]["clause_text"])
        with self.app.app_context(), db.engine.begin() as conn:
            conn.execute(text("UPDATE clauses SET xml_version=1 WHERE clause_uuid=:id"), {"id": clause})
        stale = client.get("/v1/me/favorites").get_json()["favorites"][0]
        self.assertEqual(stale["context"], {"target": "Example"})


class FavoritesAgreementMetadataTests(_BearerClientMixin, MainDbTestCase):
    """Batch metadata endpoint against a sqlite stand-in for the main DB."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        with cls.app.app_context():
            with db.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO agreements "
                        "(agreement_uuid, filing_date, target, acquirer, "
                        "transaction_price_total, verified, gated) VALUES "
                        "('fav-meta-1', '2020-06-15', 'Target One', 'Acquirer One', "
                        "'50000000', 1, 0), "
                        "('fav-meta-2', '2021-02-01', 'Gated Target', 'Gated Acquirer', "
                        "'150000000', 0, 1), "
                        "('fav-meta-3', NULL, 'No Date Target', NULL, NULL, 1, NULL), "
                        "('fav-meta-4', '2022-03-01', 'No XML Target', "
                        "'No XML Acquirer', '75000000', 1, 0), "
                        "('fav-meta-5', ' 2019-05-01', 'Padded Target', NULL, NULL, 1, 0)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, version, status, latest) VALUES "
                        "('fav-meta-1', 1, 'verified', 1), "
                        "('fav-meta-3', 1, 'verified', 1), "
                        "('fav-meta-4', 1, 'draft', 1), "
                        "('fav-meta-5', 1, 'verified', 1)"
                    )
                )

    def test_unauthenticated_is_rejected(self):
        client = self.app.test_client()
        res = client.post(
            "/v1/me/favorites/agreement-metadata",
            json={"agreement_uuids": ["fav-meta-1"]},
        )
        assert_error(self, res, 401, "unauthorized")

    def test_year_follows_the_shared_filing_date_rule(self):
        # The SQLite fixture stores dates as text. MariaDB uses DATE.
        res = self._client_with_bearer().post(
            "/v1/me/favorites/agreement-metadata",
            json={"agreement_uuids": ["fav-meta-5"]},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["agreements"]["fav-meta-5"]["year"], 2019)

    def test_batch_returns_only_eligible_agreements(self):
        client = self._client_with_bearer()
        res = client.post(
            "/v1/me/favorites/agreement-metadata",
            json={
                "agreement_uuids": [
                    "fav-meta-1",
                    "fav-meta-2",
                    "fav-meta-3",
                    "fav-meta-4",
                    "fav-meta-missing",
                    " fav-meta-1 ",
                ]
            },
        )
        self.assertEqual(res.status_code, 200)
        agreements = cast(dict[str, dict[str, object]], res.get_json()["agreements"])

        eligible = agreements["fav-meta-1"]
        self.assertEqual(eligible["year"], 2020)
        self.assertEqual(eligible["target"], "Target One")
        self.assertEqual(eligible["acquirer"], "Acquirer One")
        self.assertEqual(eligible["transaction_price_total"], 50000000.0)

        # Gated + unverified agreements, agreements without a latest-verified
        # XML, and unknown uuids are all omitted, matching /v1/agreements/<uuid>.
        self.assertNotIn("fav-meta-2", agreements)
        self.assertNotIn("fav-meta-4", agreements)
        self.assertNotIn("fav-meta-missing", agreements)

        sparse = agreements["fav-meta-3"]
        self.assertIsNone(sparse["year"])
        self.assertIsNone(sparse["acquirer"])
        self.assertIsNone(sparse["transaction_price_total"])

    def test_batch_validation_limits(self):
        client = self._client_with_bearer()
        res = client.post(
            "/v1/me/favorites/agreement-metadata",
            json={"agreement_uuids": []},
        )
        assert_error(self, res, 400, "bad_request")

        res = client.post(
            "/v1/me/favorites/agreement-metadata",
            json={"agreement_uuids": [f"uuid-{i}" for i in range(501)]},
        )
        assert_error(self, res, 400, "bad_request")

        res = client.post(
            "/v1/me/favorites/agreement-metadata",
            json={},
        )
        assert_error(self, res, 400, "validation_error")


class FavoritesSectionDetailsTests(_BearerClientMixin, MainDbTestCase):
    """Batch section-details endpoint against a sqlite stand-in for the main DB."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        with cls.app.app_context():
            with db.engine.begin() as conn:
                conn.execute(text(
                    "INSERT INTO agreements (agreement_uuid, verified, gated) VALUES "
                    "('fav-sec-ag-1', 1, 0), ('fav-sec-ag-2', 1, 0)"
                ))
                conn.execute(
                    text(
                        "INSERT INTO xml (agreement_uuid, version, status, latest) VALUES "
                        "('fav-sec-ag-1', 1, 'verified', 0), "
                        "('fav-sec-ag-1', 2, 'verified', 1), "
                        "('fav-sec-ag-2', 1, 'draft', 1)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO sections "
                        "(agreement_uuid, section_uuid, article_title, section_title, "
                        "xml_content, section_standard_id, "
                        "section_standard_id_gold_label, xml_version) VALUES "
                        "('fav-sec-ag-1', 'fav-sec-1', 'Article I', 'Definitions', "
                        "'<section>Defined terms live here.</section>', "
                        "'[\"802\"]', NULL, 2), "
                        "('fav-sec-ag-1', 'fav-sec-gold', NULL, 'Closing', "
                        "'<section>Closing mechanics.</section>', "
                        "'[\"999\"]', '[\"803\"]', 2), "
                        "('fav-sec-ag-1', 'fav-sec-stale', NULL, 'Old version', "
                        "'<section>Stale text.</section>', NULL, NULL, 1), "
                        "('fav-sec-ag-2', 'fav-sec-unverified', NULL, 'Hidden', "
                        "'<section>Unverified.</section>', NULL, NULL, 1)"
                    )
                )

    def test_unauthenticated_is_rejected(self):
        client = self.app.test_client()
        res = client.post(
            "/v1/me/favorites/section-details",
            json={"section_uuids": ["fav-sec-1"]},
        )
        assert_error(self, res, 401, "unauthorized")

    def test_batch_returns_only_latest_verified_sections(self):
        client = self._client_with_bearer()
        with patch(
            "backend.services.taxonomy_service.taxonomy_label_by_id",
            return_value={"802": "Definitions", "803": "Closing"},
        ):
            res = client.post(
                "/v1/me/favorites/section-details",
                json={
                    "section_uuids": [
                        "fav-sec-1",
                        "fav-sec-gold",
                        "fav-sec-stale",
                        "fav-sec-unverified",
                        "fav-sec-missing",
                        " fav-sec-1 ",
                    ]
                },
            )
        self.assertEqual(res.status_code, 200)
        sections = cast(dict[str, dict[str, object]], res.get_json()["sections"])

        row = sections["fav-sec-1"]
        self.assertEqual(row["agreement_uuid"], "fav-sec-ag-1")
        self.assertEqual(row["section_uuid"], "fav-sec-1")
        self.assertEqual(row["section_standard_id"], ["802"])
        self.assertEqual(row["standard_id_labels"], {"802": "Definitions"})
        self.assertEqual(row["article_title"], "Article I")
        self.assertEqual(row["section_title"], "Definitions")
        self.assertEqual(row["xml"], "<section>Defined terms live here.</section>")

        # Gold-label taxonomy ids take precedence, matching /v1/sections/<uuid>.
        self.assertEqual(sections["fav-sec-gold"]["section_standard_id"], ["803"])
        self.assertEqual(sections["fav-sec-gold"]["standard_id_labels"], {"803": "Closing"})

        # Stale xml versions, unverified agreements, and unknown uuids resolve
        # to misses so the UI can show "Details unavailable".
        self.assertNotIn("fav-sec-stale", sections)
        self.assertNotIn("fav-sec-unverified", sections)
        self.assertNotIn("fav-sec-missing", sections)

    def test_long_sections_come_as_a_short_preview(self):
        client = self._client_with_bearer()
        head = (
            "<section><pageUUID>11111111-1111-1111-1111-111111111111</pageUUID><page>68</page>"
            "Sellers &amp; Buyers &lt;agree&gt;"
        ).ljust(3_990)
        # The database cuts the text after 4,000 characters, inside each of these.
        starts = {
            "tag": head + "<definition id='d1'>",
            "entity": head + "       &quot;",
            "page": head + "<page>69</page>",
        }
        with self.app.app_context(), db.engine.begin() as conn:
            for name, start in starts.items():
                conn.execute(
                    text(
                        "INSERT INTO sections (agreement_uuid, section_uuid, xml_content, xml_version) "
                        "VALUES ('fav-sec-ag-1', :id, :xml, 2)"
                    ),
                    {"id": f"long-{name}", "xml": f"{start}{'filler ' * 15_000}</section>"},
                )
        res = client.post(
            "/v1/me/favorites/section-details",
            json={"section_uuids": [f"long-{name}" for name in starts]},
        )
        self.assertEqual(res.status_code, 200)
        sections = res.get_json()["sections"]
        for name in starts:
            with self.subTest(name=name):
                xml = sections[f"long-{name}"]["xml"]
                self.assertLess(len(xml), 1_000)
                self.assertEqual(ElementTree.fromstring(xml).text, "Sellers & Buyers <agree>")

    def test_batch_validation_limits(self):
        client = self._client_with_bearer()
        res = client.post(
            "/v1/me/favorites/section-details",
            json={"section_uuids": []},
        )
        assert_error(self, res, 400, "bad_request")

        res = client.post(
            "/v1/me/favorites/section-details",
            json={"section_uuids": [f"uuid-{i}" for i in range(501)]},
        )
        assert_error(self, res, 400, "bad_request")

        res = client.post(
            "/v1/me/favorites/section-details",
            json={},
        )
        assert_error(self, res, 400, "validation_error")



if __name__ == "__main__":
    unittest.main()
