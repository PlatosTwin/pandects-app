"""The /v1/dumps listing built from R2 keys, and the logged R2 read failures."""

import io
import json
import unittest
from types import SimpleNamespace
from typing import Any, cast

from backend.core.caching import clear_all_ttl_caches
from backend.services import dumps, reference_data_service

_BASE = "https://bulk.example.org"


class _FakeR2:
    def __init__(self, keys: list[tuple[str, str | None]], manifests: dict[str, object]) -> None:
        self.keys = keys
        self.manifests = manifests
        self.reads: list[str] = []

    def get_paginator(self, _operation: str) -> "_FakeR2":
        return self

    def paginate(self, *, Bucket: str, Prefix: str) -> list[dict[str, object]]:
        del Bucket, Prefix
        contents: list[dict[str, object]] = []
        for key, etag in self.keys:
            obj: dict[str, object] = {"Key": key}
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
            listing = dumps.dump_list_cached.__wrapped__(_deps(client))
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

    def test_manifest_with_an_etag_is_read_once_until_the_etag_changes(self) -> None:
        key = "dumps/db_dump_2026-01-01.sql.gz.manifest.json"
        client = _FakeR2([(key, '"m1"')], {key: {"size_bytes": 1}})
        _ = dumps.dump_list_cached.__wrapped__(_deps(client))
        _ = dumps.dump_list_cached.__wrapped__(_deps(client))
        self.assertEqual(client.reads, [key])
        changed_etag: list[tuple[str, str | None]] = [(key, '"m2"')]
        client.keys = changed_etag
        _ = dumps.dump_list_cached.__wrapped__(_deps(client))
        self.assertEqual(client.reads, [key, key])

    def test_no_client_lists_nothing(self) -> None:
        self.assertEqual(dumps.dump_list_cached.__wrapped__(_deps(None)), [])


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


if __name__ == "__main__":
    unittest.main()
