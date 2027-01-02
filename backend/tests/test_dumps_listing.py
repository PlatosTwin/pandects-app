"""The /v1/dumps listing built from R2 keys, and the logged R2 read failures."""

import io
import json
import unittest
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

# app_case sets the test env before backend.app reads it, so it comes first.
from backend.tests.support.app_case import AuthDbTestCase
import backend.app as backend_app
from backend.core.caching import TESTING_OPT_IN_CONFIG_KEY, clear_all_ttl_caches
from backend.services import dumps, reference_data_service

_BASE = "https://bulk.example.org"


class _FakeR2:
    def __init__(self, keys: list[tuple[str, str | None]], manifests: dict[str, object]) -> None:
        self.keys = keys
        self.manifests = manifests
        self.reads: list[str] = []
        self.empty: set[str] = set()

    def get_paginator(self, _operation: str) -> "_FakeR2":
        return self

    def paginate(self, *, Bucket: str, Prefix: str) -> list[dict[str, object]]:
        del Bucket, Prefix
        contents: list[dict[str, object]] = []
        for key, etag in self.keys:
            obj: dict[str, object] = {"Key": key, "Size": 0 if key in self.empty else 10}
            if etag is not None:
                obj["ETag"] = etag
            contents.append(obj)
        return [{"Contents": contents[:3]}, {"Contents": contents[3:]}]

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        del Bucket
        self.reads.append(Key)
        manifest = self.manifests[Key]
        if isinstance(manifest, Exception):
            raise manifest
        return {"Body": io.BytesIO(json.dumps(manifest).encode("utf-8"))}


def _deps(client: object) -> Any:
    return cast(Any, SimpleNamespace(client=client, R2_BUCKET_NAME="bucket", PUBLIC_BULK_BASE_URL=_BASE))


def _listing(client: object, *, cached: bool = False) -> list[dict[str, object]]:
    build = dumps.dump_list_cached if cached else dumps.dump_list_cached.__wrapped__
    listing = build(_deps(client))
    assert listing is not None
    return listing


class DumpListingTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_all_ttl_caches()
        self.addCleanup(clear_all_ttl_caches)

    def test_listing_groups_files_by_suffix_newest_first(self) -> None:
        client = _FakeR2(
            [
                ("dumps/db_dump_2026-01-01.sql.gz", '"s1"'),
                ("dumps/db_dump_2026-01-01.sql.gz.sha256", '"h1"'),
                ("dumps/db_dump_2026-01-01.sql.gz.manifest.json", '"m1"'),
                ("dumps/db_dump_2025-12-01.sql.gz", None),
                ("dumps/db_dump_2025-12-01.json", '"legacy"'),
                ("dumps/changelog.json", '"c"'),
                ("dumps/changelog_2026-01-01.json", '"c2"'),
                ("dumps/db_dump_2025-11-01.sql.gz.manifest.json", '"m3"'),
                ("dumps/README.txt", None),
            ],
            {
                "dumps/db_dump_2026-01-01.sql.gz.manifest.json": {
                    "size_bytes": 10,
                    "sha256": "abc",
                    "changelog_url": "https://x/changelog",
                    "other": 1,
                },
                "dumps/db_dump_2025-12-01.json": {"size_bytes": 5},
                "dumps/db_dump_2025-11-01.sql.gz.manifest.json": OSError("r2 down"),
            },
        )
        with self.assertLogs("backend.services.dumps", level="ERROR"):
            listing = _listing(client)
        self.assertEqual(
            listing,
            [
                {
                    "timestamp": "2026-01-01",
                    "sql": f"{_BASE}/dumps/db_dump_2026-01-01.sql.gz",
                    "sha256_url": f"{_BASE}/dumps/db_dump_2026-01-01.sql.gz.sha256",
                    "manifest": f"{_BASE}/dumps/db_dump_2026-01-01.sql.gz.manifest.json",
                    "size_bytes": 10,
                    "sha256": "abc",
                    "changelog_url": "https://x/changelog",
                },
                {
                    "timestamp": "2025-12-01",
                    "sql": f"{_BASE}/dumps/db_dump_2025-12-01.sql.gz",
                    "manifest": f"{_BASE}/dumps/db_dump_2025-12-01.json",
                    "size_bytes": 5,
                },
                {
                    "timestamp": "2025-11-01",
                    "manifest": f"{_BASE}/dumps/db_dump_2025-11-01.sql.gz.manifest.json",
                    "warning": "couldn't read manifest",
                },
            ],
        )

    def test_interrupted_public_upload_stays_hidden_until_all_three_files_exist(self) -> None:
        timestamp = "public_2026-12-26_21-31-56"
        sql = f"dumps/{timestamp}.sql.gz"
        checksum = f"{sql}.sha256"
        manifest = f"{sql}.manifest.json"
        latest: list[tuple[str, str | None]] = [("dumps/latest.sql.gz", None), ("dumps/latest.json", None)]
        client = _FakeR2([], {"dumps/latest.json": {"sha256": "old"}, manifest: {"sha256": "new"}})
        for parts in (
            [sql], [checksum], [manifest], [sql, checksum], [sql, manifest], [checksum, manifest],
            [sql, checksum, f"dumps/{timestamp}.json"],
            [sql, checksum, f"dumps/staging/{timestamp}.sql.gz.manifest.json"],
        ):
            with self.subTest(parts=parts):
                client.keys = latest + [(key, None) for key in parts]
                listing = _listing(client)
                self.assertEqual([entry["timestamp"] for entry in listing], ["latest"])
                self.assertEqual(listing[0]["sha256"], "old")
        client.keys = latest + [(sql, None), (checksum, None), (manifest, None)]
        for empty in (sql, checksum, manifest):
            with self.subTest(empty=empty):
                client.empty = {empty}
                listing = _listing(client)
                self.assertEqual([entry["timestamp"] for entry in listing], ["latest"])
        self.assertNotIn(manifest, client.reads)
        client.empty.clear()
        listing = _listing(client)
        self.assertEqual([entry["timestamp"] for entry in listing], [timestamp, "latest"])
        self.assertEqual(listing[0]["sql"], f"{_BASE}/{sql}")
        self.assertEqual(listing[0]["sha256_url"], f"{_BASE}/{checksum}")
        self.assertEqual(listing[0]["manifest"], f"{_BASE}/{manifest}")
        self.assertEqual(listing[0]["sha256"], "new")

    def test_cached_latest_pins_all_links_to_the_release_in_the_manifest(self) -> None:
        keys: list[tuple[str, str | None]] = [
            ("dumps/latest.sql.gz", None), ("dumps/latest.sql.gz.sha256", None), ("dumps/latest.json", None),
        ]
        releases: list[dict[str, object]] = [
            {"filename": "public_2026-11-18_15-27-29.sql.gz", "sha256": "old", "size_bytes": 3},
            {"filename": "public_2026-12-26_21-31-56.sql.gz", "sha256": "new", "size_bytes": 8},
        ]
        client = _FakeR2(keys, {"dumps/latest.json": releases[0]})
        for release in releases:
            key = f"dumps/{release['filename']}"
            keys.extend((key + suffix, None) for suffix in ("", ".sha256", ".manifest.json"))
            client.manifests[key + ".manifest.json"] = release

        def latest() -> dict[str, object]:
            return next(entry for entry in _listing(client, cached=True) if entry["timestamp"] == "latest")

        def check_release(entry: dict[str, object], release: dict[str, object]) -> None:
            url = f"{_BASE}/dumps/{release['filename']}"
            self.assertEqual(entry["sql"], url)
            self.assertEqual(entry["sha256_url"], url + ".sha256")
            self.assertEqual(entry["manifest"], url + ".manifest.json")
            self.assertEqual(entry["sha256"], release["sha256"])
            self.assertEqual(entry["size_bytes"], release["size_bytes"])

        # Both sets of files exist before the publisher promotes latest.json.
        check_release(latest(), releases[0])
        client.manifests["dumps/latest.json"] = releases[1]
        check_release(latest(), releases[0])
        clear_all_ttl_caches()
        check_release(latest(), releases[1])
        clear_all_ttl_caches()
        client.empty.add(f"dumps/{releases[1]['filename']}.sha256")
        self.assertFalse(any(entry["timestamp"] == "latest" for entry in _listing(client, cached=True)))

    def test_unverified_latest_never_hides_dated_downloads(self) -> None:
        name = "public_2026-12-26_21-31-56"
        sql = f"dumps/{name}.sql.gz"
        keys: list[tuple[str, str | None]] = [
            (sql, None), (sql + ".sha256", None), (sql + ".manifest.json", None),
            ("dumps/latest.sql.gz", None), ("dumps/latest.sql.gz.sha256", None),
        ]
        for manifest in (None, OSError("offline"), {}, {"filename": name + ".sql.gz"}):
            with self.subTest(manifest=manifest):
                client = _FakeR2(
                    keys + ([] if manifest is None else [("dumps/latest.json", None)]),
                    {sql + ".manifest.json": {"sha256": "dated"}, "dumps/latest.json": manifest},
                )
                rows = _listing(client)
                self.assertEqual([row["timestamp"] for row in rows], [name])

    def test_manifest_with_an_etag_is_read_once_until_the_etag_changes(self) -> None:
        key = "dumps/db_dump_2026-01-01.sql.gz.manifest.json"
        client = _FakeR2([(key, '"m1"')], {key: {"size_bytes": 1}})
        _ = _listing(client)
        _ = _listing(client)
        self.assertEqual(client.reads, [key])
        changed_etag: list[tuple[str, str | None]] = [(key, '"m2"')]
        client.keys = changed_etag
        _ = _listing(client)
        self.assertEqual(client.reads, [key, key])

    def test_no_client_lists_nothing(self) -> None:
        self.assertEqual(_listing(None), [])


class ChangelogReadTests(unittest.TestCase):
    def test_failed_read_is_logged_and_gives_none(self) -> None:
        client = _FakeR2([], {"dumps/changelog.json": OSError("r2 down")})
        with self.assertLogs("backend.services.reference_data_service", level="WARNING") as logs:
            payload = reference_data_service.changelog_payload_cached.__wrapped__(_deps(client))
        self.assertIsNone(payload)
        self.assertIn("changelog_read_failed", logs.output[0])

    def test_changelog_json_is_read_from_r2(self) -> None:
        client = _FakeR2([], {"dumps/changelog.json": {"latest_version": "v1", "releases": []}})
        payload = reference_data_service.changelog_payload_cached.__wrapped__(_deps(client))
        self.assertEqual(payload, {"latest_version": "v1", "releases": []})


class _R2Down:
    """An R2 client whose every read fails, as in an outage."""

    def get_paginator(self, _operation: str) -> "_R2Down":
        return self

    def paginate(self, *, Bucket: str, Prefix: str) -> Iterator[dict[str, object]]:
        # A generator: the real paginator also fails only when it is read.
        yield from self._fail(f"{Bucket}/{Prefix}")

    def get_object(self, *, Bucket: str, Key: str) -> object:
        return self._fail(f"{Bucket}/{Key}")

    def _fail(self, key: str) -> list[dict[str, object]]:
        raise OSError(f"r2 down for {key}")


class StorageOutageTests(AuthDbTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.enterClassContext(patch.object(backend_app, "_r2_client", _R2Down()))
        super().setUpClass()

    def setUp(self) -> None:
        super().setUp()
        clear_all_ttl_caches()
        self.addCleanup(clear_all_ttl_caches)
        self.app.config[TESTING_OPT_IN_CONFIG_KEY] = True
        self.addCleanup(self.app.config.pop, TESTING_OPT_IN_CONFIG_KEY)

    def test_an_outage_with_an_empty_cache_is_a_503(self) -> None:
        for path in ("/v1/dumps", "/v1/changelog"):
            # The second request takes the cached failure.
            for attempt in (1, 2):
                with self.subTest(path=path, attempt=attempt):
                    res = self.client.get(path)
                    self.assertEqual(res.status_code, 503, res.get_json())
                    self.assertEqual(res.get_json()["error"], "service_unavailable")

    def test_an_outage_keeps_the_last_good_listing(self) -> None:
        listing: list[dict[str, object]] = [{"timestamp": "2026-12-26"}]
        with patch("backend.core.caching.time.time", return_value=1000.0):
            dumps.dump_list_cached.cache_set(listing, _deps(None))
        with patch("backend.core.caching.time.time", return_value=1001.0 + dumps.DUMPS_CACHE_TTL_SECONDS):
            res = self.client.get("/v1/dumps")
        self.assertEqual((res.status_code, res.get_json()), (200, listing))


if __name__ == "__main__":
    unittest.main()
