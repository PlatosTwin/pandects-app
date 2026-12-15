"""Tests for bulk/r2_publish.py and bulk/bulk_common.py.

r2_publish.py holds the Python steps of bulk/push_to_r2.sh. A real push needs
the local MariaDB and R2, so these tests drive it with a fake R2 client and a
fake database cursor. The golden manifests below are the exact bytes that the
shell heredocs wrote before the code moved into r2_publish.py, for the same
inputs; the restore and the public site read these files.
"""

from __future__ import annotations

import hashlib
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
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BULK_DIR = _REPO_ROOT / "bulk"
# bulk/ is not a package; its scripts import their neighbors from their folder.
if str(_BULK_DIR) not in sys.path:
    sys.path.insert(0, str(_BULK_DIR))

import bulk_common  # noqa: E402  # pyright: ignore[reportMissingImports]
import r2_publish  # noqa: E402  # pyright: ignore[reportMissingImports]

_TS = "2026-12-14_15-00-00"
_FIXED_GMTIME = time.struct_time((2026, 12, 14, 15, 0, 0, 0, 348, 0))

_GOLDEN_DUMP_MANIFEST = """{
  "filename": "public_2026-12-14_15-00-00.sql.gz",
  "timestamp": "2026-12-14T15:00:00Z",
  "size_bytes": 18,
  "sha256": "0e819a857c4a687d1b02909be3e9bd0c8ef34fbce438da222110f024ee3dc26e",
  "download_url": "https://7b5e7846d94ee35b35e21999fc4fad5b.r2.cloudflarestorage.com/pandects-bulk/dumps/public_2026-12-14_15-00-00.sql.gz",
  "checksum_url": "https://7b5e7846d94ee35b35e21999fc4fad5b.r2.cloudflarestorage.com/pandects-bulk/dumps/public_2026-12-14_15-00-00.sql.gz.sha256",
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

    def upload_file(
        self,
        Filename: str,
        Bucket: str,
        Key: str,
        ExtraArgs: dict[str, str] | None = None,
        Callback: Any = None,
    ) -> None:
        data = Path(Filename).read_bytes()
        self.calls.append(("upload", Bucket, Key, ExtraArgs, Callback is not None))
        if Callback is not None:
            Callback(len(data))

    def copy_object(self, **kwargs: Any) -> None:
        self.calls.append(
            (
                "copy",
                kwargs["Bucket"],
                kwargs["CopySource"],
                kwargs["Key"],
                kwargs["ACL"],
            )
        )


def _write_artifacts(folder: Path, *, private: bool) -> Namespace:
    logical = folder / f"logical_backup_{_TS}.tar.gz"
    logical.write_bytes(b"logical archive bytes\n")
    logical_checksum = folder / f"logical_backup_{_TS}.tar.gz.sha256"
    logical_checksum.write_text("checksum of logical\n")
    dump = folder / f"public_{_TS}.sql.gz"
    dump.write_bytes(b"public dump bytes\n")
    dump_checksum = folder / f"public_{_TS}.sql.gz.sha256"
    dump_checksum.write_text("checksum of dump\n")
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


class UploadTests(unittest.TestCase):
    def _upload(self, *, private: bool) -> tuple[_FakeR2Client, Path]:
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        folder = Path(tmpdir.name)
        args = _write_artifacts(folder, private=private)
        client = _FakeR2Client()
        with (
            patch.object(r2_publish.time, "gmtime", return_value=_FIXED_GMTIME),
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
                copy(f"{dump_key}.sha256", "dumps/latest.sql.gz.sha256", "public-read"),
                copy(f"{dump_key}.manifest.json", "dumps/latest.json", "public-read"),
            ],
        )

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
            r2_publish.make_r2_client()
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
        }
        with self.assertRaisesRegex(
            RuntimeError,
            r'does not exactly cover latest_sections_search: \{"missing_count": 1, '
            r'"row_count_delta": -1, "source_hash_mismatch_count": 2\}',
        ):
            self._run(
                _FakeCursor(coverage=coverage), restore_tables="pdx.section_text_search"
            )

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
        self.db.executescript(
            """
            CREATE TABLE latest_sections_search (section_uuid TEXT, agreement_uuid TEXT);
            CREATE TABLE sections (section_uuid TEXT, xml_version INT, xml_content TEXT);
            CREATE TABLE section_text_search (
                section_uuid TEXT, agreement_uuid TEXT, xml_version INT, source_xml_sha256 BLOB
            );
            """
        )

    def _add(self, uuid: str, xml: str | None, stored_hash: bytes | None) -> None:
        self.db.execute("INSERT INTO latest_sections_search VALUES (?, 'a')", (uuid,))
        self.db.execute("INSERT INTO sections VALUES (?, 1, ?)", (uuid, xml))
        self.db.execute(
            "INSERT INTO section_text_search VALUES (?, 'a', 1, ?)", (uuid, stored_hash)
        )

    def _counts(self) -> dict[str, int]:
        sql = bulk_common.SECTION_TEXT_SEARCH_INTEGRITY_SQL.replace("<=>", "IS")
        row = self.db.execute(sql).fetchone()
        return dict(zip(bulk_common.SECTION_TEXT_SEARCH_INTEGRITY_COLUMNS, row))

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
            },
        )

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
        self.db.execute("INSERT INTO latest_sections_search VALUES ('missing', 'a')")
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
        for command in ("validate-private", "upload", "upload-changelog"):
            self.assertIn(command, result.stdout)

    def test_missing_arguments_exit_2(self) -> None:
        self.assertEqual(self._run().returncode, 2)
        self.assertEqual(self._run("upload", "--timestamp", _TS).returncode, 2)


if __name__ == "__main__":
    unittest.main()
