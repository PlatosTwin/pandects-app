"""Tests for bulk/r2_publish.py and bulk/bulk_common.py.

r2_publish.py holds the Python steps of bulk/push_to_r2.sh. A real push needs
the local MariaDB and R2, so these tests drive it with a fake R2 client and a
fake database cursor. The golden manifests below pin the public download
format and the private restore format.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import subprocess
import sys
import time
import types
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BULK_DIR = _REPO_ROOT / "bulk"
# bulk/ is not a package; its scripts import their neighbors from their folder.
if str(_BULK_DIR) not in sys.path:
    sys.path.insert(0, str(_BULK_DIR))

import bulk_common  # noqa: E402  # pyright: ignore[reportMissingImports]
import serving_version  # noqa: E402  # pyright: ignore[reportMissingImports]
import r2_publish  # noqa: E402  # pyright: ignore[reportMissingImports]
import verify_public_dumps as checks  # noqa: E402  # pyright: ignore[reportMissingImports]

class ServingVersionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = Mock()
        self.public = json.loads(_GOLDEN_DUMP_MANIFEST)
        self.logical = json.loads(_GOLDEN_LOGICAL_MANIFEST)
        self.sha = self.public["sha256"]
        self.snapshot = {"timestamp": f"public_{_TS}", "sha256": self.sha}
        self.state: dict[str, str] = {"state": "active"}
        self.objects = {
            "dumps/latest.json": self.public,
            "logical_backups/latest.json": self.logical,
            serving_version.KEY: self.state,
        }
        self.client.get_object.side_effect = lambda **kw: {
            "Body": Mock(read=lambda: json.dumps(self.objects[kw["Key"]]).encode()), "ETag": '"v1"',
        }
        self.client.put_object.side_effect = self._put
        self.sleep = self.enterContext(patch.object(serving_version.time, "sleep"))

    def _put(self, **kwargs: Any) -> None:
        self.assertEqual(kwargs["Key"], "serving/active.json")
        self.assertEqual(kwargs["CacheControl"], "no-store")
        self.state.clear()
        self.state.update(json.loads(kwargs["Body"]))

    def test_activation_uses_the_verified_release_even_after_a_new_promotion(self) -> None:
        sha = serving_version.prepare(self.client, self.snapshot, "one")
        self.assertEqual(self.client.put_object.call_args.kwargs["IfMatch"], '"v1"')
        self.assertEqual(sha, self.sha)
        self.assertNotIn("sha256", self.state)
        self.assertEqual(self.state["state"], "restoring")
        self.sleep.assert_called_once_with(40)
        self.public.update(sha256="f" * 64, timestamp="later")
        serving_version.activate(self.client, sha, "one")
        self.assertEqual(self.client.put_object.call_args.kwargs["IfMatch"], '"v1"')
        self.assertEqual(self.state, {
            "state": "active", "sha256": sha, "timestamp": "2026-12-14T15:00:00Z", "attempt": "one",
        })
        serving_version.activate(self.client, sha, "one")
        self.assertEqual(self.client.put_object.call_count, 2)

    def test_first_restore_cannot_replace_a_concurrent_claim(self) -> None:
        class MissingKey(Exception):
            pass

        self.client.exceptions.NoSuchKey = MissingKey
        self.client.get_object.side_effect = [
            {"Body": Mock(read=Mock(return_value=json.dumps(self.public).encode()))},
            {"Body": Mock(read=Mock(return_value=json.dumps(self.logical).encode()))},
            MissingKey(),
        ]
        self.client.put_object.side_effect = RuntimeError("precondition failed")
        with self.assertRaisesRegex(RuntimeError, "precondition failed"):
            serving_version.prepare(self.client, self.snapshot, "two")
        self.assertEqual(self.client.put_object.call_args.kwargs["IfNoneMatch"], "*")
        self.sleep.assert_not_called()

    def test_pending_restore_excludes_competitors_and_stale_same_release_retries(self) -> None:
        sha = serving_version.prepare(self.client, self.snapshot, "one")
        with self.assertRaisesRegex(ValueError, "one is pending.* abandon one --confirmed-stopped"):
            serving_version.prepare(self.client, self.snapshot, "two")
        self.assertEqual(self.client.put_object.call_count, 1)
        serving_version.abandon(self.client, "one")
        self.assertEqual(self.client.put_object.call_args.kwargs["IfMatch"], '"v1"')
        self.assertNotIn("sha256", self.state)
        serving_version.prepare(self.client, self.snapshot, "two")
        with self.assertRaisesRegex(ValueError, "restore changed"):
            serving_version.activate(self.client, sha, "one")
        with self.assertRaisesRegex(ValueError, "restore changed"):
            serving_version.abandon(self.client, "one")
        self.assertEqual(self.state["state"], "restoring")
        self.assertEqual(self.state["attempt"], "two")
        serving_version.activate(self.client, sha, "two")
        self.assertEqual(self.state["state"], "active")

    def test_mismatched_release_cannot_replace_the_serving_version(self) -> None:
        self.logical["public_dump_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "disagree"):
            serving_version.prepare(self.client, self.snapshot, "one")
        self.client.put_object.assert_not_called()
        self.sleep.assert_not_called()

    def test_retry_cannot_activate_a_different_pending_release(self) -> None:
        self.state.update(state="restoring", attempt="one", target="f" * 64)
        with self.assertRaisesRegex(ValueError, "pending restore changed"):
            serving_version.activate(self.client, self.sha, "one")
        self.client.put_object.assert_not_called()


_TS = "2026-12-14_15-00-00"
_FIXED_GMTIME = time.struct_time((2026, 12, 14, 15, 0, 0, 0, 348, 0))

_GOLDEN_DUMP_MANIFEST = """{
  "filename": "public_2026-12-14_15-00-00.sql.gz",
  "timestamp": "2026-12-14T15:00:00Z",
  "size_bytes": 18,
  "sha256": "0e819a857c4a687d1b02909be3e9bd0c8ef34fbce438da222110f024ee3dc26e",
  "download_url": "https://bulk.pandects.org/dumps/public_2026-12-14_15-00-00.sql.gz",
  "checksum_url": "https://bulk.pandects.org/dumps/public_2026-12-14_15-00-00.sql.gz.sha256",
  "download_url_dev": "https://bulk.pandects.org/dumps/public_2026-12-14_15-00-00.sql.gz",
  "checksum_url_dev": "https://bulk.pandects.org/dumps/public_2026-12-14_15-00-00.sql.gz.sha256",
  "changelog_key": "dumps/changelog_2026-12-14_15-00-00.json",
  "changelog_url": "https://bulk.pandects.org/dumps/changelog.json"
}"""

_GOLDEN_LOGICAL_MANIFEST = """{
  "manifest_version": 2,
  "timestamp": "2026-12-14T15:00:00Z",
  "logical_key": "logical_backups/backup_2026-12-14_15-00-00.tar.gz",
  "logical_sha256": "3c1c7fb00d21bfe2703960f478f5ac27f81e7056db0c108e478104af9fc24692",
  "logical_size_bytes": 22,
  "logical_checksum_key": "logical_backups/backup_2026-12-14_15-00-00.tar.gz.sha256",
  "public_dump_key": "dumps/public_2026-12-14_15-00-00.sql.gz",
  "public_dump_sha256": "0e819a857c4a687d1b02909be3e9bd0c8ef34fbce438da222110f024ee3dc26e",
  "public_dump_size_bytes": 18,
  "tables": [
    "pdx.agreements",
    "pdx.xml",
    "pdx.section_text_search"
  ],
  "restore_tables": [
    "agreements",
    "xml",
    "section_text_search"
  ],
  "public_tables": [
    "agreements",
    "xml"
  ],
  "private_restore_tables": [
    "section_text_search"
  ],
  "private_table_row_counts": {
    "section_text_search": 7
  },
  "restore_table_row_counts": {
    "agreements": 3,
    "section_text_search": 7,
    "xml": 5
  }
}"""

_GOLDEN_LOGICAL_MANIFEST_NO_PRIVATE = """{
  "manifest_version": 2,
  "timestamp": "2026-12-14T15:00:00Z",
  "logical_key": "logical_backups/backup_2026-12-14_15-00-00.tar.gz",
  "logical_sha256": "3c1c7fb00d21bfe2703960f478f5ac27f81e7056db0c108e478104af9fc24692",
  "logical_size_bytes": 22,
  "logical_checksum_key": "logical_backups/backup_2026-12-14_15-00-00.tar.gz.sha256",
  "public_dump_key": "dumps/public_2026-12-14_15-00-00.sql.gz",
  "public_dump_sha256": "0e819a857c4a687d1b02909be3e9bd0c8ef34fbce438da222110f024ee3dc26e",
  "public_dump_size_bytes": 18,
  "tables": [
    "pdx.agreements",
    "pdx.xml"
  ],
  "restore_tables": [
    "agreements",
    "xml"
  ],
  "public_tables": [
    "agreements",
    "xml"
  ],
  "private_restore_tables": [],
  "private_table_row_counts": {},
  "restore_table_row_counts": {
    "agreements": 3,
    "xml": 5
  }
}"""


class _FakeR2Client:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.files: dict[str, bytes] = {}
        self.copy_configs: list[Any] = []

    def get_paginator(self, operation_name: str) -> Mock:
        assert operation_name == "list_objects_v2"
        paginator = Mock()
        # One object per page so checks must read the entire listing.
        paginator.paginate.return_value = [
            {"Contents": [{"Key": key, "Size": len(body)}]}
            for key, body in self.files.items() if key.startswith("dumps/")
        ]
        return paginator

    def upload_file(
        self,
        Filename: str,
        Bucket: str,
        Key: str,
        ExtraArgs: dict[str, str] | None = None,
        Callback: Any = None,
    ) -> None:
        data = Path(Filename).read_bytes()
        self.files[Key] = data
        self.calls.append(("upload", Bucket, Key, ExtraArgs, Callback is not None))
        if Callback is not None:
            Callback(len(data))

    def copy_object(self, **kwargs: Any) -> None:
        self.files[kwargs["Key"]] = self.files[kwargs["CopySource"]["Key"]]
        self.calls.append(
            (
                "copy",
                kwargs["Bucket"],
                kwargs["CopySource"],
                kwargs["Key"],
                kwargs["ACL"],
            )
        )

    def copy(
        self,
        CopySource: dict[str, str],
        Bucket: str,
        Key: str,
        ExtraArgs: dict[str, str],
        Config: Any,
    ) -> None:
        self.files[Key] = self.files[CopySource["Key"]]
        self.calls.append(("copy", Bucket, CopySource, Key, ExtraArgs["ACL"]))
        self.copy_configs.append(Config)

    def put_object(self, **kwargs: Any) -> None:
        self.files[kwargs["Key"]] = kwargs["Body"]
        self.calls.append(("put", kwargs["Bucket"], kwargs["Key"], kwargs["ACL"]))

    class exceptions:
        class NoSuchKey(Exception):
            pass

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if Key not in self.files:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.files[Key])}

    def read_public(self, name: str, *, expected_size: int | None = None) -> bytes:
        body = self.files[f"dumps/{name}"]
        if expected_size is not None:
            if len(body) != expected_size:
                raise ValueError(f"Wrong size for {name}")
            return b""
        return body


def _write_artifacts(folder: Path, *, private: bool) -> Namespace:
    logical = folder / f"logical_backup_{_TS}.tar.gz"
    logical.write_bytes(b"logical archive bytes\n")
    logical_checksum = folder / f"logical_backup_{_TS}.tar.gz.sha256"
    logical_checksum.write_text("checksum of logical\n")
    dump = folder / f"public_{_TS}.sql.gz"
    dump.write_bytes(b"public dump bytes\n")
    dump_checksum = folder / f"public_{_TS}.sql.gz.sha256"
    dump_checksum.write_text(f"{hashlib.sha256(dump.read_bytes()).hexdigest()}  {dump.name}\n")
    private_counts = folder / "private_counts.json"
    restore_counts = folder / "restore_counts.json"
    if private:
        private_counts.write_text('{"section_text_search": 7}\n')
        restore_counts.write_text(
            '{"agreements": 3, "section_text_search": 7, "xml": 5}\n'
        )
    else:
        private_counts.write_text("{}\n")
        restore_counts.write_text('{"agreements": 3, "xml": 5}\n')
    return Namespace(
        timestamp=_TS,
        logical_archive=logical,
        logical_checksum=logical_checksum,
        sql_dump=dump,
        sql_checksum=dump_checksum,
        public_tables="pdx.agreements,pdx.xml",
        private_restore_tables="pdx.section_text_search" if private else "",
        restore_tables=(
            "pdx.agreements,pdx.xml,pdx.section_text_search"
            if private
            else "pdx.agreements,pdx.xml"
        ),
        private_counts=private_counts,
        restore_counts=restore_counts,
    )


class PublishedSnapshotCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(TemporaryDirectory())
        self.published = Path(folder) / "published-dumps.json"
        self.published.write_text("[]")
        self.enterContext(patch.object(checks, "_PUBLISHED_DUMPS", self.published))

    def remember(self, name: str, size: int) -> None:
        self.published.write_text(json.dumps([{
            "timestamp": name.removesuffix(".sql.gz"), "size_bytes": size,
            "sha256": json.loads(_GOLDEN_DUMP_MANIFEST)["sha256"],
        }]))


class UploadTests(PublishedSnapshotCase):
    def _upload(self, *, private: bool) -> tuple[_FakeR2Client, Path]:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        folder = Path(tmpdir.name)
        args = _write_artifacts(folder, private=private)
        client = _FakeR2Client()
        with (
            patch.object(r2_publish.time, "gmtime", return_value=_FIXED_GMTIME),
            patch.object(checks, "_read", side_effect=client.read_public),
            patch("sys.stdout"),
        ):
            r2_publish.upload(args, client=client)
        return client, folder

    def test_manifests_match_the_golden_bytes(self) -> None:
        _, folder = self._upload(private=True)
        self.assertEqual(
            (folder / f"public_{_TS}.sql.gz.manifest.json").read_text(),
            _GOLDEN_DUMP_MANIFEST,
        )
        self.assertEqual(
            (folder / f"logical_backup_{_TS}.tar.gz.manifest.json").read_text(),
            _GOLDEN_LOGICAL_MANIFEST,
        )

    def test_manifest_without_private_tables_matches_the_golden_bytes(self) -> None:
        _, folder = self._upload(private=False)
        self.assertEqual(
            (folder / f"logical_backup_{_TS}.tar.gz.manifest.json").read_text(),
            _GOLDEN_LOGICAL_MANIFEST_NO_PRIVATE,
        )

    def test_uploads_then_moves_pointers_with_dumps_latest_json_last(self) -> None:
        client, _ = self._upload(private=True)
        bucket = bulk_common.R2_BUCKET_NAME
        logical_key = f"logical_backups/backup_{_TS}.tar.gz"
        logical_manifest_key = (
            f"logical_backups/logical_backup_{_TS}.tar.gz.manifest.json"
        )
        dump_key = f"dumps/public_{_TS}.sql.gz"

        def copy(src: str, dst: str, acl: str) -> tuple[Any, ...]:
            return ("copy", bucket, {"Bucket": bucket, "Key": src}, dst, acl)

        self.assertEqual(
            client.calls,
            [
                ("upload", bucket, logical_key, {"ACL": "private"}, True),
                ("upload", bucket, f"{logical_key}.sha256", {"ACL": "private"}, True),
                ("upload", bucket, dump_key, {"ACL": "public-read"}, True),
                ("upload", bucket, f"{dump_key}.sha256", {"ACL": "public-read"}, True),
                (
                    "upload",
                    bucket,
                    f"{dump_key}.manifest.json",
                    {"ACL": "public-read"},
                    True,
                ),
                ("upload", bucket, logical_manifest_key, {"ACL": "private"}, True),
                copy(logical_key, "logical_backups/latest.tar.gz", "private"),
                copy(
                    f"{logical_key}.sha256",
                    "logical_backups/latest.tar.gz.sha256",
                    "private",
                ),
                copy(logical_manifest_key, "logical_backups/latest.json", "private"),
                copy(dump_key, "dumps/latest.sql.gz", "public-read"),
                ("put", bucket, "dumps/latest.sql.gz.sha256", "public-read"),
                copy(f"{dump_key}.manifest.json", "dumps/latest.json", "public-read"),
            ],
        )

        digest = json.loads(_GOLDEN_DUMP_MANIFEST)["sha256"]
        self.assertEqual(client.files[f"{dump_key}.sha256"], f"{digest}  public_{_TS}.sql.gz\n".encode())
        self.assertEqual(client.files["dumps/latest.sql.gz.sha256"], f"{digest}  latest.sql.gz\n".encode())

    def test_pointer_copies_go_in_parts_before_one_request_is_too_small(self) -> None:
        client, _ = self._upload(private=True)
        self.assertEqual(len(client.copy_configs), 5)
        for config in client.copy_configs:
            # Below the limit of one request, and far above the 8 MiB default,
            # which would split today's files into hundreds of part copies.
            self.assertLess(config.multipart_threshold, 5 * 1024**3)
            self.assertGreaterEqual(config.multipart_threshold, 4 * 1024**3)
            self.assertGreaterEqual(config.multipart_chunksize, 1024**3)

    def test_failed_dated_check_stops_before_any_pointer_moves(self) -> None:
        with TemporaryDirectory() as tmpdir, patch("sys.stdout"):
            args = _write_artifacts(Path(tmpdir), private=True)
            client = _FakeR2Client()
            with patch.object(checks, "_read", side_effect=ValueError("HTTP 403")):
                with self.assertRaisesRegex(ValueError, "HTTP 403"):
                    r2_publish.upload(args, client=client)
            self.assertFalse(any("/latest." in key for key in client.files))

    def test_incomplete_prior_upload_blocks_new_publish_before_any_write(self) -> None:
        with TemporaryDirectory() as tmpdir, patch("sys.stdout"):
            args = _write_artifacts(Path(tmpdir), private=True)
            older = "dumps/public_2025-12-14_15-00-00.sql.gz"
            for parts in (("",), ("", ".sha256"), ("", ".manifest.json"), (".sha256", ".manifest.json")):
                with self.subTest(parts=parts):
                    client = _FakeR2Client()
                    client.files = {"dumps/latest.json": b"prior", "logical_backups/latest.json": b"prior"}
                    client.files.update({older + part: b"partial" for part in parts})
                    before = client.files.copy()
                    with patch.object(checks, "_read", side_effect=client.read_public):
                        with self.assertRaisesRegex(ValueError, "Incomplete prior upload.*public_2025"):
                            r2_publish.upload(args, client=client)
                    self.assertEqual(client.files, before)
                    self.assertEqual(client.calls, [])

    def test_missing_release_blocks_upload_even_when_only_the_latest_copy_remains(self) -> None:
        with TemporaryDirectory() as tmpdir, patch("sys.stdout"):
            args = _write_artifacts(Path(tmpdir), private=True)
            name = "public_2025-12-14_15-00-00.sql.gz"
            client = _FakeR2Client()
            client.files["dumps/latest.sql.gz"] = b"last copy"
            self.remember(name, len(b"last copy"))
            with patch.object(checks, "_read", side_effect=client.read_public):
                with self.assertRaisesRegex(ValueError, "public_2025"):
                    r2_publish.upload(args, client=client)
            self.assertEqual(client.calls, [])
            self.assertEqual(client.files, {"dumps/latest.sql.gz": b"last copy"})

    def test_empty_prior_file_blocks_new_publish(self) -> None:
        with TemporaryDirectory() as tmpdir, patch("sys.stdout"):
            args = _write_artifacts(Path(tmpdir), private=True)
            older = "dumps/public_2025-12-14_15-00-00.sql.gz"
            keys = [older + part for part in ("", ".sha256", ".manifest.json")]
            for empty in keys:
                with self.subTest(empty=empty):
                    client = _FakeR2Client()
                    client.files = {key: b"" if key == empty else b"prior" for key in keys}
                    with patch.object(checks, "_read", side_effect=client.read_public):
                        with self.assertRaisesRegex(ValueError, "Incomplete prior upload") as error:
                            r2_publish.upload(args, client=client)
                    self.assertIn(empty.removeprefix("dumps/"), str(error.exception))
                    self.assertEqual(client.calls, [])

    def test_retry_repairs_pending_timestamp_and_preserves_complete_prior_downloads(self) -> None:
        with TemporaryDirectory() as tmpdir, patch("sys.stdout"):
            args = _write_artifacts(Path(tmpdir), private=True)
            self.remember(args.sql_dump.name, args.sql_dump.stat().st_size)
            client = _FakeR2Client()
            older = "dumps/public_2025-12-14_15-00-00.sql.gz"
            prior = {older + part: b"prior" for part in ("", ".sha256", ".manifest.json")}
            client.files.update(prior)
            client.files["dumps/" + args.sql_dump.name] = args.sql_dump.read_bytes()
            client.files["dumps/latest.sql.gz.sha256"] = b"interrupted pointer update"
            with patch.object(checks, "_read", side_effect=client.read_public):
                r2_publish.upload(args, client=client)
            self.assertEqual({key: client.files[key] for key in prior}, prior)
            self.assertEqual(json.loads(client.files["dumps/latest.json"])["filename"], args.sql_dump.name)
            self.assertIn("dumps/" + args.sql_dump.name + ".sha256", client.files)

    def test_path_in_checksum_never_reaches_public_bucket(self) -> None:
        with TemporaryDirectory() as tmpdir, patch("sys.stdout"):
            args = _write_artifacts(Path(tmpdir), private=True)
            args.sql_checksum.write_text(args.sql_checksum.read_text().replace("  ", "  /tmp/"))
            client = _FakeR2Client()
            with self.assertRaisesRegex(ValueError, "filename"):
                r2_publish.upload(args, client=client)
            self.assertFalse(any(key.startswith("dumps/") for key in client.files))

    def test_upload_changelog_uploads_then_points_changelog_json(self) -> None:
        with TemporaryDirectory() as tmpdir:
            changelog = Path(tmpdir) / "changelog.json"
            changelog.write_text("{}\n")
            client = _FakeR2Client()
            with patch("sys.stdout"):
                r2_publish.upload_changelog(
                    Namespace(timestamp=_TS, changelog_json=changelog), client=client
                )
        bucket = bulk_common.R2_BUCKET_NAME
        key = f"dumps/changelog_{_TS}.json"
        self.assertEqual(
            client.calls,
            [
                ("upload", bucket, key, {"ACL": "public-read"}, False),
                (
                    "copy",
                    bucket,
                    {"Bucket": bucket, "Key": key},
                    "dumps/changelog.json",
                    "public-read",
                ),
            ],
        )

    def test_r2_client_uses_the_shared_endpoint_and_retry_config(self) -> None:
        captured: dict[str, Any] = {}

        class _Session:
            def client(self, **kwargs: Any) -> object:
                captured.update(kwargs)
                return object()

        class _Config:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

        fake_boto3 = types.SimpleNamespace(
            session=types.SimpleNamespace(Session=_Session)
        )
        fake_botocore = types.SimpleNamespace()
        fake_botocore_config = types.SimpleNamespace(Config=_Config)
        with (
            patch.dict(
                sys.modules,
                {
                    "boto3": fake_boto3,
                    "botocore": fake_botocore,
                    "botocore.config": fake_botocore_config,
                },
            ),
            patch.dict(
                "os.environ",
                {"R2_ACCESS_KEY_ID": "key-id", "R2_SECRET_ACCESS_KEY": "secret"},
            ),
        ):
            bulk_common.make_r2_client()
        self.assertEqual(captured["endpoint_url"], bulk_common.R2_ENDPOINT)
        self.assertEqual(captured["aws_access_key_id"], "key-id")
        self.assertEqual(captured["aws_secret_access_key"], "secret")
        self.assertEqual(
            captured["config"].kwargs,
            {
                "connect_timeout": 30,
                "read_timeout": 300,
                "retries": {"max_attempts": 10, "mode": "standard"},
            },
        )


class CheckChangelogTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        changelog = Path(tmp.name) / "changelog.yml"
        changelog.write_text(
            "unreleased: []\n"
            "releases:\n"
            f"- version: '2026-02-01'\n  dump_sha256: {'b' * 64}\n"
            f"- version: '2026-01-01'\n  dump_sha256: {'a' * 64}\n"
        )
        self.args = Namespace(changelog_yml=changelog)
        self.client = _FakeR2Client()

    def _live(self, *releases: tuple[str, str]) -> None:
        self.client.files["dumps/changelog.json"] = json.dumps(
            {"releases": [{"version": v, "dump_sha256": c * 64} for v, c in releases]}
        ).encode()

    def test_live_release_missing_from_the_checkout_stops_the_push(self) -> None:
        self._live(("2026-03-01", "c"), ("2026-02-01", "b"))
        with self.assertRaisesRegex(RuntimeError, "lacks: 2026-03-01"):
            r2_publish.check_changelog(self.args, client=self.client)
        self.assertEqual(self.client.calls, [])

    def test_equal_or_older_live_changelog_passes(self) -> None:
        for releases in ((("2026-02-01", "b"), ("2026-01-01", "a")), (("2026-01-01", "a"),)):
            with self.subTest(releases=releases):
                self._live(*releases)
                r2_publish.check_changelog(self.args, client=self.client)

    def test_no_live_changelog_passes(self) -> None:
        r2_publish.check_changelog(self.args, client=self.client)

    def test_other_read_errors_stop_the_push(self) -> None:
        with patch.object(self.client, "get_object", side_effect=OSError("no route")):
            with self.assertRaisesRegex(OSError, "no route"):
                r2_publish.check_changelog(self.args, client=self.client)


class _FakeCursor:
    """Answers the validate-private queries; records every statement."""

    def __init__(
        self, *, coverage: dict[str, int] | None = None, settings_ok: bool = True
    ) -> None:
        self.statements: list[str] = []
        self.coverage = coverage or {
            "source_count": 7,
            "target_count": 7,
            "missing_count": 0,
            "extra_count": 0,
            "version_mismatch_count": 0,
            "source_hash_mismatch_count": 0,
            "invalid_label_parent_count": 0,
            "section_summary_mismatch": 0,
            "stale_label_count": 0,
            "label_count_mismatch": 0,
            "agreement_index_mismatch": 0,
        }
        self.settings_ok = settings_ok
        self._row: dict[str, Any] | None = None

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str) -> None:
        self.statements.append(" ".join(sql.split()))
        if "AS row_count" in sql:
            self._row = {"row_count": 11}
        elif "min_token_size" in sql:
            self._row = {
                "min_token_size": 3 if self.settings_ok else 4,
                "enable_stopword": 1,
                "stopword_table": "",
            }
        elif "index_column_count" in sql:
            self._row = {"index_column_count": 1}
        elif "AS source_count" in sql:
            self._row = dict(self.coverage)
        else:
            raise AssertionError(f"unexpected SQL: {sql}")

    def fetchone(self) -> dict[str, Any] | None:
        return self._row


class ValidatePrivateTests(unittest.TestCase):
    def setUp(self) -> None:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.folder = Path(tmpdir.name)
        (self.folder / "private.txt").write_text("section_text_search  # private\n")
        (self.folder / "filters.txt").write_text(
            "xml latest = 1\nsection_text_search id > 0\n"
        )
        # What render_changelog.py precheck writes: public tables only.
        (self.folder / "row_counts.json").write_text(
            json.dumps({"agreements": 3, "xml": 5}, indent=2) + "\n"
        )

    def _run(self, cursor: _FakeCursor, *, restore_tables: str) -> Namespace:
        args = Namespace(
            private_tables_file=self.folder / "private.txt",
            row_filters_file=self.folder / "filters.txt",
            restore_tables=restore_tables,
            public_row_counts=self.folder / "row_counts.json",
            private_counts_out=self.folder / "private_counts.json",
            restore_counts_out=self.folder / "restore_counts.json",
        )
        connect_kwargs: dict[str, Any] = {}

        class _Connection:
            closed = False

            def cursor(self) -> _FakeCursor:
                return cursor

            def close(self) -> None:
                _Connection.closed = True

        def connect(**kwargs: Any) -> _Connection:
            connect_kwargs.update(kwargs)
            return _Connection()

        fake_pymysql = types.SimpleNamespace(
            connect=connect, cursors=types.SimpleNamespace(DictCursor="DictCursor")
        )
        env = {
            "MARIADB_HOST": "127.0.0.1",
            "MARIADB_PORT": "3307",
            "MARIADB_USER": "user",
            "MARIADB_PASSWORD": "pw",
            "MARIADB_DATABASE": "pdx",
        }
        with (
            patch.dict(sys.modules, {"pymysql": fake_pymysql}),
            patch.dict("os.environ", env),
        ):
            try:
                r2_publish.validate_private(args)
            finally:
                self.assertTrue(_Connection.closed)
        self.assertEqual(
            connect_kwargs,
            {
                "host": "127.0.0.1",
                "port": 3307,
                "user": "user",
                "password": "pw",
                "database": "pdx",
                "charset": "utf8mb4",
                "cursorclass": "DictCursor",
                "read_timeout": 300,
            },
        )
        return args

    def test_counts_only_private_tables_and_reuses_precheck_counts(self) -> None:
        cursor = _FakeCursor()
        args = self._run(
            cursor, restore_tables="pdx.agreements,pdx.xml,pdx.section_text_search"
        )
        self.assertEqual(
            cursor.statements[0],
            "SELECT COUNT(*) AS row_count FROM `section_text_search` WHERE id > 0",
        )
        self.assertFalse(
            any("`agreements`" in s or "`xml`" in s for s in cursor.statements)
        )
        self.assertEqual(
            args.private_counts_out.read_text(), '{"section_text_search": 7}\n'
        )
        self.assertEqual(
            args.restore_counts_out.read_text(),
            '{"agreements": 3, "section_text_search": 7, "xml": 5}\n',
        )

    def test_fails_when_the_precheck_counts_miss_a_public_table(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no count for sections"):
            self._run(_FakeCursor(), restore_tables="pdx.agreements,pdx.sections")

    def test_fails_on_wrong_fulltext_settings(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "default InnoDB FULLTEXT"):
            self._run(
                _FakeCursor(settings_ok=False), restore_tables="pdx.section_text_search"
            )

    def test_fails_when_section_text_search_does_not_cover_the_source(self) -> None:
        coverage = {
            "source_count": 7,
            "target_count": 6,
            "missing_count": 1,
            "extra_count": 0,
            "version_mismatch_count": 0,
            "source_hash_mismatch_count": 2,
            "invalid_label_parent_count": 0,
            "section_summary_mismatch": 0,
            "stale_label_count": 0,
            "label_count_mismatch": 0,
            "agreement_index_mismatch": 0,
        }
        with self.assertRaisesRegex(
            RuntimeError,
            r'failed integrity validation: \{"missing_count": 1, '
            r'"row_count_delta": -1, "source_hash_mismatch_count": 2\}',
        ):
            self._run(
                _FakeCursor(coverage=coverage), restore_tables="pdx.section_text_search"
            )

    def test_rejects_invalid_label_parents_even_when_text_counts_match(self) -> None:
        cursor = _FakeCursor()
        cursor.coverage["invalid_label_parent_count"] = 1
        with self.assertRaisesRegex(RuntimeError, '"invalid_label_parent_count": 1'):
            self._run(cursor, restore_tables="pdx.section_text_search")

    def test_rejects_unsafe_table_names(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Unsafe table identifier"):
            r2_publish.quote_identifier("x`; DROP")


class IntegritySqlTests(unittest.TestCase):
    """Run the shared integrity query on SQLite with MariaDB's functions added.

    SQLite spells MariaDB's null-safe <=> as IS. The query is otherwise the
    one the push and the restore send.
    """

    def setUp(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

        def sha2(value: str | None, bits: int) -> str | None:
            assert bits == 256
            return None if value is None else hashlib.sha256(value.encode()).hexdigest()

        def unhex(value: str | None) -> bytes | None:
            return None if value is None else bytes.fromhex(value)

        self.db.create_function("SHA2", 2, sha2)
        self.db.create_function("UNHEX", 1, unhex)
        self.db.create_function("JSON_LENGTH", 1, lambda raw: len(json.loads(raw)) if raw else None)
        self.db.create_function("JSON_QUOTE", 1, json.dumps)
        self.db.create_function(
            "JSON_CONTAINS", 2, lambda raw, value: json.loads(value) in json.loads(raw) if raw else None,
        )
        self.db.executescript(
            """
            CREATE TABLE latest_sections_search (section_uuid TEXT, agreement_uuid TEXT, section_standard_ids TEXT);
            CREATE TABLE latest_sections_search_standard_ids (
                standard_id TEXT, section_uuid TEXT, agreement_uuid TEXT
            );
            CREATE TABLE agreements (agreement_uuid TEXT, gated INT, verified INT, status TEXT);
            INSERT INTO agreements VALUES ('a', 0, 1, NULL);
            CREATE TABLE agreement_index_summary (agreement_uuid TEXT PRIMARY KEY);
            INSERT INTO agreement_index_summary VALUES ('a');
            CREATE TABLE summary_data (count_sections INT);
            INSERT INTO summary_data VALUES (1);
            CREATE TABLE sections (section_uuid TEXT, agreement_uuid TEXT, xml_version INT, xml_content TEXT,
                                   section_standard_id TEXT, section_standard_id_gold_label TEXT);
            CREATE TABLE xml (agreement_uuid TEXT, version INT, latest INT, status TEXT);
            INSERT INTO xml VALUES ('a', 1, 1, 'verified');
            CREATE TABLE section_text_search (
                section_uuid TEXT, agreement_uuid TEXT, xml_version INT, source_xml_sha256 BLOB
            );
            """
        )

    def _add(self, uuid: str, xml: str | None, stored_hash: bytes | None) -> None:
        self.db.execute("INSERT INTO latest_sections_search VALUES (?, 'a', NULL)", (uuid,))
        self.db.execute("INSERT INTO sections VALUES (?, 'a', 1, ?, NULL, NULL)", (uuid, xml))
        self.db.execute(
            "INSERT INTO section_text_search VALUES (?, 'a', 1, ?)", (uuid, stored_hash)
        )

    def _counts(self) -> dict[str, int]:
        sql = bulk_common.SECTION_TEXT_SEARCH_INTEGRITY_SQL.replace("<=>", "IS")
        cursor = self.db.execute(sql)
        columns = tuple(column[0] for column in cursor.description)
        self.assertEqual(columns, bulk_common.SECTION_TEXT_SEARCH_INTEGRITY_COLUMNS)
        return dict(zip(columns, cursor.fetchone()))

    def test_clean_rows_pass(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        self.assertEqual(
            self._counts(),
            {
                "source_count": 1,
                "target_count": 1,
                "missing_count": 0,
                "extra_count": 0,
                "version_mismatch_count": 0,
                "source_hash_mismatch_count": 0,
                "invalid_label_parent_count": 0,
                "section_summary_mismatch": 0,
                "stale_label_count": 0,
                "label_count_mismatch": 0,
                "agreement_index_mismatch": 0,
            },
        )

    def test_index_membership_must_match_even_when_totals_agree(self) -> None:
        self.db.execute("UPDATE agreement_index_summary SET agreement_uuid = 'b'")
        self.assertEqual(self._counts()["agreement_index_mismatch"], 2)
        self.db.execute("DELETE FROM agreement_index_summary")
        self.assertEqual(self._counts()["agreement_index_mismatch"], 1)
        self.db.execute("UPDATE agreements SET status = 'Invalid'")
        self.assertEqual(self._counts()["agreement_index_mismatch"], 0)

    def test_index_requires_current_verified_xml(self) -> None:
        self.db.execute("UPDATE xml SET latest = 0")
        self.db.execute("INSERT INTO xml VALUES ('a', 2, 1, 'pending')")
        self.assertEqual(self._counts()["agreement_index_mismatch"], 1)
        self.db.execute("UPDATE xml SET status = 'verified' WHERE latest = 1")
        self.assertEqual(self._counts()["agreement_index_mismatch"], 0)

    def test_summary_counts_eligible_indexed_rows_not_superseded_sections(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        self.db.execute("INSERT INTO sections VALUES ('old', 'a', 0, '<old/>', NULL, NULL)")
        self.assertEqual(bulk_common.section_search_integrity_failures(self._counts()), {})
        self.db.execute("UPDATE agreements SET gated = 1, verified = 0")
        self.assertEqual(
            bulk_common.section_search_integrity_failures(self._counts()),
            {"section_summary_mismatch": 1, "agreement_index_mismatch": 1},
        )
        self.db.execute("UPDATE summary_data SET count_sections = 0")
        self.assertEqual(self._counts()["section_summary_mismatch"], 0)
        self.db.execute("UPDATE agreements SET verified = 1")
        self.assertEqual(self._counts()["section_summary_mismatch"], 1)
        self.db.execute("UPDATE agreements SET status = 'Invalid'")
        self.assertEqual(self._counts()["section_summary_mismatch"], 0)

    def test_each_label_needs_its_section_in_the_same_agreement(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        ids = json.dumps(["ma.one", "ma.two"])
        self.db.execute("UPDATE sections SET section_standard_id = ?", (ids,))
        self.db.execute("UPDATE latest_sections_search SET section_standard_ids = ?", (ids,))
        self.db.execute(
            "INSERT INTO latest_sections_search_standard_ids VALUES "
            "('ma.one', 's1', 'a'), ('ma.two', 's1', 'a')"
        )
        self.assertEqual(bulk_common.section_search_integrity_failures(self._counts()), {})
        for section, agreement in (("missing", "a"), ("s1", "b")):
            with self.subTest(section=section, agreement=agreement):
                self.db.execute(
                    "UPDATE latest_sections_search_standard_ids "
                    "SET section_uuid = ?, agreement_uuid = ? WHERE standard_id = 'ma.one'",
                    (section, agreement),
                )
                self.assertEqual(
                    bulk_common.section_search_integrity_failures(self._counts()),
                    {"invalid_label_parent_count": 1},
                )

    def test_mapping_must_match_the_current_labels_even_on_the_same_xml(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        ids = json.dumps(["ma.one"])
        self.db.execute("UPDATE sections SET section_standard_id = ?", (ids,))
        self.assertEqual(self._counts()["stale_label_count"], 1)
        self.db.execute("UPDATE latest_sections_search SET section_standard_ids = ?", (ids,))
        self.assertEqual(self._counts()["label_count_mismatch"], 1)
        self.db.execute("INSERT INTO latest_sections_search_standard_ids VALUES ('ma.two', 's1', 'a')")
        self.assertEqual(bulk_common.section_search_integrity_failures(self._counts()), {"stale_label_count": 1})
        self.db.execute("UPDATE latest_sections_search_standard_ids SET standard_id = 'ma.one'")
        self.assertEqual(bulk_common.section_search_integrity_failures(self._counts()), {})

    def test_both_indexes_missing_a_readable_section(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        self.db.execute("INSERT INTO sections VALUES ('s2', 'a', 1, '<y/>', NULL, NULL)")
        self.assertEqual(self._counts()["missing_count"], 1)
        self.db.execute("UPDATE agreements SET gated = 1, verified = 0")
        self.assertEqual(self._counts()["missing_count"], 0)
        self.db.execute("UPDATE agreements SET verified = 1")
        self.assertEqual(self._counts()["missing_count"], 1)
        self.db.execute("UPDATE agreements SET status = 'invalid'")
        self.assertEqual(self._counts()["missing_count"], 0)
        self.db.execute("UPDATE agreements SET status = NULL")
        self.db.execute("UPDATE xml SET latest = 0")
        self.assertEqual(self._counts()["missing_count"], 0)

    def test_unverified_xml_fails_even_when_both_indexes_agree(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        for status in (None, "invalid"):
            with self.subTest(status=status):
                self.db.execute("UPDATE xml SET status = ?", (status,))
                self.assertEqual(self._counts()["version_mismatch_count"], 1)

    def test_superseded_xml_fails_before_and_after_dump_filtering(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        self.db.execute("UPDATE xml SET latest = 0")
        self.db.execute("INSERT INTO xml VALUES ('a', 2, 1, 'verified'), ('b', 1, 1, 'verified')")
        self.assertEqual(self._counts()["version_mismatch_count"], 1)
        # Restores only contain the latest version of each agreement.
        self.db.execute("DELETE FROM xml WHERE latest = 0")
        self.assertEqual(self._counts()["version_mismatch_count"], 1)

    def test_hash_mismatches_count_every_null_case(self) -> None:
        self._add("wrong", "<x/>", hashlib.sha256(b"other").digest())
        self._add("no_stored_hash", "<x/>", None)
        # The push's old check let this pass: a stored hash but no source XML.
        self._add("no_source_xml", None, hashlib.sha256(b"<x/>").digest())
        # The restore's old check let this pass: neither side has a value.
        self._add("both_null", None, None)
        self.assertEqual(self._counts()["source_hash_mismatch_count"], 4)

    def test_missing_extra_and_version_rows_are_counted(self) -> None:
        self._add("s1", "<x/>", hashlib.sha256(b"<x/>").digest())
        self.db.execute("INSERT INTO latest_sections_search VALUES ('missing', 'a', NULL)")
        self.db.execute(
            "INSERT INTO section_text_search VALUES ('extra', 'a', 1, NULL)"
        )
        self.db.execute(
            "UPDATE section_text_search SET xml_version = 2 WHERE section_uuid = 's1'"
        )
        counts = self._counts()
        self.assertEqual(counts["missing_count"], 1)
        self.assertEqual(counts["extra_count"], 1)
        self.assertEqual(counts["version_mismatch_count"], 1)


class FulltextSettingsTests(unittest.TestCase):
    def test_only_the_mariadb_defaults_pass(self) -> None:
        self.assertTrue(bulk_common.fulltext_settings_ok(3, 1, ""))
        self.assertTrue(bulk_common.fulltext_settings_ok("3", "1", ""))
        self.assertFalse(bulk_common.fulltext_settings_ok(4, 1, ""))
        self.assertFalse(bulk_common.fulltext_settings_ok(3, 0, ""))
        self.assertFalse(bulk_common.fulltext_settings_ok(3, 1, "db/stopwords"))


class OptionFileTests(unittest.TestCase):
    def test_mariadb_client_option_text_quotes_and_escapes(self) -> None:
        self.assertEqual(
            bulk_common.mariadb_client_option_text('p w#"q\\z'),
            '[client]\npassword="p w#\\"q\\\\z"\n',
        )

    def test_mydumper_option_text_escapes_for_glib(self) -> None:
        self.assertEqual(
            bulk_common.mydumper_option_text("myloader", " a\\b\tc"),
            '[myloader]\npassword="\\sa\\\\b\\tc"\n',
        )

    def test_mydumper_option_text_survives_quote_stripping(self) -> None:
        # mydumper 0.21.1 and myloader 0.10.0 remove one pair of quotes around
        # a value before GLib unescapes it. A real-binary check against a fake
        # server showed that an unquoted value loses a leading quote pair.
        def read_back(text: str) -> str:
            value = text.split("password=", 1)[1].rstrip("\n")
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            out, index = [], 0
            while index < len(value):
                if value[index] == "\\":
                    out.append({"\\": "\\", "s": " ", "t": "\t"}[value[index + 1]])
                    index += 2
                else:
                    out.append(value[index])
                    index += 1
            return "".join(out)

        for password in (
            '"', "'", '"quoted"', "'single'", '"#', "'\"'", '" spaced "',
            '"\\"', "plain", " lead", "tab\there", "back\\slash",
        ):
            with self.subTest(password=password):
                text = bulk_common.mydumper_option_text("myloader", password)
                self.assertTrue(text.startswith('[myloader]\npassword="'))
                self.assertEqual(read_back(text), password)

    def test_line_breaks_are_refused(self) -> None:
        for writer in (
            bulk_common.mariadb_client_option_text,
            lambda value: bulk_common.mydumper_option_text("mydumper", value),
        ):
            with self.assertRaisesRegex(ValueError, "line break"):
                writer("a\nb")

    def test_write_private_file_is_owner_only_and_never_overwrites(self) -> None:
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "client.cnf"
            bulk_common.write_private_file(path, "x")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                bulk_common.write_private_file(path, "y")


class VerifyPublicTests(PublishedSnapshotCase):
    def setUp(self) -> None:
        super().setUp()
        self.client = Mock()
        self.files = _FakeR2Client()
        self.manifest = json.loads(_GOLDEN_DUMP_MANIFEST)
        digest = self.manifest["sha256"]
        self.current = self.manifest["filename"]
        self.older = self.current.replace("2026", "2025")
        # The oldest dump predates the changelog.
        self.files.files["dumps/changelog.json"] = json.dumps({
            "releases": [{"dump_key": "dumps/" + self.current, "dump_sha256": digest}]
        }).encode()
        pages = []
        for name in [self.older, self.current, "latest.sql.gz"]:
            key = "dumps/" + name
            pages.append({"Contents": [{"Key": key, "Size": 18}]})
            self.files.files[key] = b"public dump bytes\n"
            self.files.files[key + ".sha256"] = f"{digest}  {name}\n".encode()
            if name != "latest.sql.gz":
                self.files.files[key + ".manifest.json"] = (
                    _GOLDEN_DUMP_MANIFEST.replace(self.current, name).encode()
                )
        self.files.files["dumps/latest.json"] = _GOLDEN_DUMP_MANIFEST.encode()
        self.client.get_paginator.return_value.paginate.return_value = pages

    def verify(self, snapshot: Path | None = None) -> None:
        with patch.object(checks, "_read", side_effect=self.files.read_public), patch("sys.stdout"):
            checks.verify_public_dumps(self.client, snapshot_out=snapshot)

    def test_snapshot_is_newest_first_and_only_written_after_all_checks(self) -> None:
        with TemporaryDirectory() as folder:
            snapshot = Path(folder) / "snapshot.json"
            self.verify(snapshot)
            expected = [
                {"timestamp": name.removesuffix(".sql.gz"), "sha256": self.manifest["sha256"], "size_bytes": 18}
                for name in (self.current, self.older)
            ]
            self.assertEqual(snapshot.read_text(), json.dumps(expected, indent=2) + "\n")
            snapshot.write_text("previous snapshot")
            self.files.files["dumps/latest.sql.gz.sha256"] = b"bad checksum\n"
            with self.assertRaisesRegex(ValueError, "latest.sql.gz"):
                self.verify(snapshot)
            self.assertEqual(snapshot.read_text(), "previous snapshot")

    def test_all_pages_and_dumps_older_than_the_changelog_are_checked(self) -> None:
        self.verify()
        self.files.files[f"dumps/{self.older}.sha256"] = b"wrong\n"
        with self.assertRaisesRegex(ValueError, "2025"):
            self.verify()

    def test_verification_cannot_drop_a_release_older_than_the_changelog(self) -> None:
        self.remember(self.older, 18)
        prior = self.published.read_bytes()
        pages = self.client.get_paginator.return_value.paginate.return_value
        pages.pop(0)
        with self.assertRaisesRegex(ValueError, "public_2025"):
            self.verify(self.published)
        self.assertEqual(self.published.read_bytes(), prior)

    def test_check_published_sizes_and_allow_a_newer_unlisted_release(self) -> None:
        self.remember(self.older, 18)
        self.verify()
        self.remember(self.older, 19)
        with self.assertRaisesRegex(ValueError, "resized published download"):
            self.verify()

    def test_recovered_metadata_cannot_rewrite_a_pre_changelog_hash(self) -> None:
        self.remember(self.older, 18)
        prior = self.published.read_bytes()
        for suffix in (".manifest.json", ".sha256"):
            key = f"dumps/{self.older}{suffix}"
            self.files.files[key] = self.files.files[key].replace(self.manifest["sha256"].encode(), b"0" * 64)
        with self.assertRaisesRegex(ValueError, "published checksum.*public_2025"):
            self.verify(self.published)
        self.assertEqual(self.published.read_bytes(), prior)

    def test_stale_alias_fails_even_with_a_matching_size(self) -> None:
        self.files.files["dumps/latest.json"] = self.files.files[f"dumps/{self.older}.manifest.json"]
        with self.assertRaisesRegex(ValueError, "Latest manifest"):
            self.verify()

    def test_metadata_without_a_sql_download_fails_even_before_changelog(self) -> None:
        pages = self.client.get_paginator.return_value.paginate.return_value
        pages[0]["Contents"][0]["Key"] += ".sha256"
        with self.assertRaisesRegex(ValueError, "Missing SQL download"):
            self.verify()

    def test_r2_listing_and_release_hash_must_match_what_users_receive(self) -> None:
        pages = self.client.get_paginator.return_value.paginate.return_value
        pages[0]["Contents"][0]["Size"] = 17
        with self.assertRaisesRegex(ValueError, "R2 size mismatch"):
            self.verify()
        pages[0]["Contents"][0]["Size"] = 18
        body = self.files.files["dumps/changelog.json"]
        self.files.files["dumps/changelog.json"] = body.replace(self.manifest["sha256"].encode(), b"0" * 64)
        with self.assertRaisesRegex(ValueError, "No matching public dump"):
            self.verify()

    def test_off_host_and_wrong_paths_are_rejected(self) -> None:
        for field in ["download_url", "checksum_url", "download_url_dev", "checksum_url_dev"]:
            with self.subTest(field=field):
                self.files.files[f"dumps/{self.current}.manifest.json"] = json.dumps(
                    {**self.manifest, field: "https://example.org/incorrect"}
                ).encode()
                with self.assertRaisesRegex(ValueError, field):
                    self.verify()

    def test_public_status_and_sql_size_checked_without_redirects_or_sql_body(self) -> None:
        with patch.object(checks, "HTTPSConnection") as conn:
            response = conn.return_value.getresponse.return_value.__enter__.return_value
            response.status = 302
            with self.assertRaisesRegex(ValueError, "HTTP 302"):
                checks._read("latest.json")
            response.status = 200
            response.getheader.return_value = "17"
            with self.assertRaisesRegex(ValueError, "size"):
                checks._read(self.current, expected_size=18)
            self.assertEqual(conn.return_value.request.call_args.args[0], "HEAD")
            response.read.assert_not_called()


class CommandLineTests(unittest.TestCase):
    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(_BULK_DIR / "r2_publish.py"), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_help_lists_the_subcommands(self) -> None:
        result = self._run("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("validate-private", "upload", "upload-changelog", "verify-public"):
            self.assertIn(command, result.stdout)

    def test_missing_arguments_exit_2(self) -> None:
        self.assertEqual(self._run().returncode, 2)
        self.assertEqual(self._run("upload", "--timestamp", _TS).returncode, 2)


if __name__ == "__main__":
    unittest.main()
