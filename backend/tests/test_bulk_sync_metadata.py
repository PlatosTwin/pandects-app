"""Tests for the bulk dataset tools in bulk/.

They cover bulk/push_to_r2.sh, bulk/restore_from_r2.py, bulk/table_lists.py
and the table list readers in bulk/changelog and bulk/schema_docs. They live
in backend/tests because the backend unit test job is the only CI job that
runs Python tests, and that job runs only when backend/** changes.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PUSH_TO_R2_PATH = _REPO_ROOT / "bulk" / "push_to_r2.sh"
_RESTORE_FROM_R2_PATH = _REPO_ROOT / "bulk" / "restore_from_r2.py"
# restore_from_r2.py runs as a script next to table_lists.py (bulk/ here,
# /app in the bulk image), so its directory must be on the import path.
if str(_REPO_ROOT / "bulk") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "bulk"))


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RESTORE_MODULE = _load_module("bulk_restore_from_r2", _RESTORE_FROM_R2_PATH)
_CHANGELOG_MODULE = _load_module(
    "bulk_render_changelog", _REPO_ROOT / "bulk" / "changelog" / "render_changelog.py"
)
_SCHEMA_DOCS_MODULE = _load_module(
    "bulk_generate_schema_docs", _REPO_ROOT / "bulk" / "schema_docs" / "generate_schema_docs.py"
)


def _bash_function(name: str) -> str:
    """The source of one top-level function in push_to_r2.sh, to run alone."""
    script = _PUSH_TO_R2_PATH.read_text()
    match = re.search(
        rf"^{re.escape(name)}\(\) \{{\n.*?^\}}\n", script, re.DOTALL | re.MULTILINE
    )
    if match is None:
        raise AssertionError(f"push_to_r2.sh has no function {name}")
    return match.group(0)


def _run_bash_function(name: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + _bash_function(name) + f'{name} "$@"', "bash", *args],
        capture_output=True,
        text=True,
        check=False,
    )


class PushScriptFunctionTests(unittest.TestCase):
    """Run single bash functions from push_to_r2.sh against fixtures."""

    def test_load_r2_env_exports_only_the_r2_keys(self) -> None:
        with TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                "MARIADB_PASSWORD=db-secret\n"
                "R2_ACCESS_KEY_ID=key-id\n"
                "# R2_SECRET_ACCESS_KEY=commented\n"
                "R2_SECRET_ACCESS_KEY=se=cret\n"
                "MYDUMPER_THREADS=9\n"
            )
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    _bash_function("load_r2_env") + 'load_r2_env "$1"; env',
                    "bash",
                    str(env_file),
                ],
                capture_output=True,
                text=True,
                check=True,
                env={"PATH": "/usr/bin:/bin"},
            )
        exported = dict(
            line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
        )
        self.assertEqual(exported.get("R2_ACCESS_KEY_ID"), "key-id")
        self.assertEqual(exported.get("R2_SECRET_ACCESS_KEY"), "se=cret")
        self.assertNotIn("MARIADB_PASSWORD", exported)
        self.assertNotIn("MYDUMPER_THREADS", exported)

    def test_merge_mydumper_metadata_adds_part_tables_before_config(self) -> None:
        with TemporaryDirectory() as tmpdir:
            main = Path(tmpdir) / "metadata"
            part = Path(tmpdir) / "part_metadata"
            main.write_text(
                "# Started dump at: 2026-12-01 00:00:00\n"
                "[`pdx`.`agreements`]\n"
                "rows = 10\n"
                "[config]\n"
                "max-statement-size = 100\n"
                "# Finished dump at: 2026-12-01 00:10:00\n"
            )
            part.write_text(
                "# Started dump at: 2026-12-01 00:11:00\n"
                "[`pdx`.`xml`]\n"
                "rows = 3\n"
                "[config]\n"
                "max-statement-size = 500\n"
                "# Finished dump at: 2026-12-01 00:12:00\n"
            )
            result = _run_bash_function("merge_mydumper_metadata", str(main), str(part))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                main.read_text(),
                "# Started dump at: 2026-12-01 00:00:00\n"
                "[`pdx`.`agreements`]\n"
                "rows = 10\n"
                "[`pdx`.`xml`]\n"
                "rows = 3\n"
                "[config]\n"
                "max-statement-size = 500\n"
                "# Finished dump at: 2026-12-01 00:10:00\n",
            )

    def test_merge_mydumper_metadata_fails_without_a_table_section(self) -> None:
        with TemporaryDirectory() as tmpdir:
            main = Path(tmpdir) / "metadata"
            part = Path(tmpdir) / "part_metadata"
            original = "[`pdx`.`agreements`]\nrows = 10\n[config]\n"
            main.write_text(original)
            part.write_text("[config]\nmax-statement-size = 500\n")
            result = _run_bash_function("merge_mydumper_metadata", str(main), str(part))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("no table section", result.stderr)
            self.assertEqual(main.read_text(), original)


class PushScriptSourceTests(unittest.TestCase):
    """Text checks on push_to_r2.sh.

    The dump commands and the Python in the script's heredocs need a live
    database and R2, so no test can run them. These checks pin the lines that
    keep private data out of the public dump and keep the restore manifest
    complete. Replace them with behavior tests when that Python moves into a
    module.
    """

    def test_push_script_loads_db_env_from_backend_and_only_r2_env_from_bulk(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn('source "${REPO_ROOT}/backend/.env"', script)
        self.assertIn('load_r2_env "${SCRIPT_DIR}/.env"', script)
        self.assertNotIn('source "${SCRIPT_DIR}/.env"', script)

    def test_push_script_promotes_logical_latest_metadata(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn('logical_backups/latest.tar.gz', script)
        self.assertIn('logical_backups/latest.tar.gz.sha256', script)
        self.assertIn('logical_backups/latest.json', script)
        self.assertIn('"logical_sha256"', script)

    def test_push_script_separates_public_and_private_restore_tables(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn('PRIVATE_RESTORE_TABLES_FILE=', script)
        self.assertIn('table allowlist not found:', script)
        self.assertIn('run_logical_dump "$LOGICAL_DIR" "${RESTORE_TABLES[@]}"', script)
        self.assertIn('run_public_sql_dump "$SQL_DUMP_FILE" "${PUBLIC_TABLES[@]}"', script)
        self.assertIn('"private_restore_tables"', script)

    def test_push_script_applies_row_filters_to_both_dumps_and_counts(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn('DUMP_ROW_FILTERS_FILE="${SCRIPT_DIR}/dump_row_filters.txt"', script)
        self.assertIn('--where="$where"', script)
        self.assertIn('--where="$(row_filter_for "$table")"', script)
        self.assertIn('where = f" WHERE {row_filters[table]}"', script)

    def test_push_script_gates_private_table_integrity_and_records_counts(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn("source_section.xml_version", script)
        self.assertIn("target.source_xml_sha256", script)
        self.assertIn("source_hash_mismatch_count", script)
        self.assertIn('"private_table_row_counts": private_table_row_counts', script)
        self.assertIn('"restore_table_row_counts": restore_table_row_counts', script)


class R2ConstantsTests(unittest.TestCase):
    """The backend image does not ship bulk/, so each side keeps its own copy."""

    def test_bulk_and_backend_name_the_same_r2_bucket_and_hosts(self) -> None:
        from backend.services import dumps

        script = _PUSH_TO_R2_PATH.read_text()
        push_values = {
            name: value
            for name, value in re.findall(r'^([A-Z0-9_]+)="([^"]*)"$', script, re.MULTILINE)
        }
        self.assertEqual(push_values["R2_BUCKET_NAME"], dumps.R2_BUCKET_NAME)
        self.assertEqual(push_values["R2_ENDPOINT"], dumps.R2_ENDPOINT)
        self.assertEqual(push_values["PUBLIC_DEV_BASE"], dumps.PUBLIC_BULK_BASE_URL)
        self.assertEqual(_RESTORE_MODULE.R2_BUCKET_NAME, dumps.R2_BUCKET_NAME)
        self.assertEqual(_RESTORE_MODULE.R2_ENDPOINT, dumps.R2_ENDPOINT)


class BulkSyncMetadataTests(unittest.TestCase):
    def test_restore_reads_the_promoted_logical_manifest(self) -> None:
        self.assertEqual(
            _RESTORE_MODULE.LOGICAL_LATEST_MANIFEST_KEY, "logical_backups/latest.json"
        )

    def test_myloader_key_optimization_prefers_enum_flag(self) -> None:
        help_text = (
            "  --directory                Directory of the dump to import\n"
            "  --optimize-keys            Creates the table without the indexes unless "
            "SKIP is selected. Options: AFTER_IMPORT_PER_TABLE, AFTER_IMPORT_ALL_TABLES and SKIP\n"
            "  --optimize-keys-batchsize  Limits the amount of indexes per ALTER TABLE\n"
        )
        self.assertEqual(
            _RESTORE_MODULE.myloader_key_optimization_args(help_text),
            ["--optimize-keys", "AFTER_IMPORT_PER_TABLE"],
        )

    def test_myloader_key_optimization_falls_back_to_boolean_flag(self) -> None:
        help_text = (
            "  --directory                Directory of the dump to import\n"
            "  --innodb-optimize-keys     Creates the table without the indexes and "
            "it adds them at the end\n"
        )
        self.assertEqual(
            _RESTORE_MODULE.myloader_key_optimization_args(help_text),
            ["--innodb-optimize-keys"],
        )

    def test_myloader_key_optimization_omits_flag_when_unsupported(self) -> None:
        # Debian bookworm's mydumper 0.10.1 advertises neither spelling.
        help_text = (
            "  -d, --directory              Directory of the dump to import\n"
            "  -q, --queries-per-transaction  Number of queries per transaction\n"
            "  -o, --overwrite-tables       Drop tables if they already exist\n"
            "  -B, --database               An alternative database to restore into\n"
            "  -e, --enable-binlog          Enable binary logging of the restore data\n"
        )
        self.assertEqual(_RESTORE_MODULE.myloader_key_optimization_args(help_text), [])

    def test_myloader_key_optimization_ignores_batchsize_only_match(self) -> None:
        help_text = (
            "  --directory                Directory of the dump to import\n"
            "  --optimize-keys-batchsize  Limits the amount of indexes per ALTER TABLE\n"
        )
        self.assertEqual(_RESTORE_MODULE.myloader_key_optimization_args(help_text), [])

    def test_probe_myloader_help_fails_closed_when_not_executable(self) -> None:
        with patch.object(
            _RESTORE_MODULE.subprocess,
            "run",
            side_effect=FileNotFoundError("myloader"),
        ):
            with self.assertRaisesRegex(Exception, "myloader is not executable"):
                _RESTORE_MODULE.probe_myloader_help()

    def test_probe_myloader_help_fails_closed_on_nonzero_exit(self) -> None:
        class _Result:
            returncode = 127
            stdout = ""
            stderr = "boom"

        with patch.object(_RESTORE_MODULE.subprocess, "run", return_value=_Result()):
            with self.assertRaisesRegex(Exception, "exited with status 127"):
                _RESTORE_MODULE.probe_myloader_help()

    def test_probe_myloader_help_fails_closed_on_unrecognized_output(self) -> None:
        class _Result:
            returncode = 0
            stdout = "not myloader\n"
            stderr = ""

        with patch.object(_RESTORE_MODULE.subprocess, "run", return_value=_Result()):
            with self.assertRaisesRegex(Exception, "did not advertise --directory"):
                _RESTORE_MODULE.probe_myloader_help()

    def test_restore_backup_uses_manifest_and_verifies_checksum_before_db_reset(self) -> None:
        help_text = (
            "  --directory      Directory of the dump to import\n"
            "  --optimize-keys  Options: AFTER_IMPORT_PER_TABLE, AFTER_IMPORT_ALL_TABLES and SKIP\n"
        )
        fake_client, subprocess_calls, extract_root, manifest = self._run_restore_backup(
            myloader_help=help_text
        )

        self.assertEqual(
            fake_client.calls[0],
            ("get_object", _RESTORE_MODULE.R2_BUCKET_NAME, _RESTORE_MODULE.LOGICAL_LATEST_MANIFEST_KEY),
        )
        self.assertEqual(
            fake_client.calls[1],
            ("head_object", _RESTORE_MODULE.R2_BUCKET_NAME, manifest["logical_key"]),
        )
        self.assertEqual(fake_client.calls[2][0], "download_file")
        self.assertEqual(fake_client.calls[2][2], manifest["logical_key"])
        self.assertEqual(len(subprocess_calls), 6)
        self.assertEqual(subprocess_calls[0], ["myloader", "--help"])
        self.assertEqual(subprocess_calls[1][0], "mariadb")
        self.assertIn("DROP DATABASE IF EXISTS `pdx`", subprocess_calls[1][-1])
        self.assertEqual(subprocess_calls[2][0], "myloader")
        self.assertIn("--optimize-keys", subprocess_calls[2])
        optimize_index = subprocess_calls[2].index("--optimize-keys")
        self.assertEqual(subprocess_calls[2][optimize_index + 1], "AFTER_IMPORT_PER_TABLE")
        self.assertNotIn("--innodb-optimize-keys", subprocess_calls[2])
        self.assertEqual(subprocess_calls[3][0], "mariadb")
        self.assertIn("information_schema.STATISTICS", subprocess_calls[3][-1])
        self.assertEqual(subprocess_calls[4][0], "mariadb")
        self.assertIn("SELECT 'section_text_search', COUNT(*)", subprocess_calls[4][-1])
        self.assertEqual(subprocess_calls[5][0], "mariadb")
        self.assertIn("source_xml_sha256", subprocess_calls[5][-1])
        # extract_root existence is asserted inside _run_restore_backup while the
        # temporary directory is still alive.
        self.assertIsInstance(extract_root, Path)

    def test_restore_backup_uses_boolean_flag_when_only_that_is_advertised(self) -> None:
        help_text = (
            "  --directory             Directory of the dump to import\n"
            "  --innodb-optimize-keys  Creates the table without the indexes\n"
        )
        _, subprocess_calls, _, _ = self._run_restore_backup(myloader_help=help_text)

        myloader_call = subprocess_calls[2]
        self.assertEqual(myloader_call[0], "myloader")
        self.assertIn("--innodb-optimize-keys", myloader_call)
        self.assertNotIn("--optimize-keys", myloader_call)
        self.assertNotIn("AFTER_IMPORT_PER_TABLE", myloader_call)

    def test_restore_backup_omits_key_flag_for_mydumper_0_10(self) -> None:
        help_text = (
            "  -d, --directory          Directory of the dump to import\n"
            "  -o, --overwrite-tables   Drop tables if they already exist\n"
        )
        _, subprocess_calls, _, _ = self._run_restore_backup(myloader_help=help_text)

        myloader_call = subprocess_calls[2]
        self.assertEqual(myloader_call[0], "myloader")
        self.assertNotIn("--optimize-keys", myloader_call)
        self.assertNotIn("--innodb-optimize-keys", myloader_call)
        self.assertNotIn("AFTER_IMPORT_PER_TABLE", myloader_call)
        self.assertEqual(myloader_call[-2:], ["--verbose", "3"])

    def test_restore_backup_aborts_before_drop_when_myloader_missing(self) -> None:
        with self.assertRaisesRegex(Exception, "myloader is not executable"):
            self._run_restore_backup(myloader_help=None)

        subprocess_calls = self._last_subprocess_calls
        self.assertEqual(subprocess_calls, [["myloader", "--help"]])
        self.assertFalse(
            any("DROP DATABASE" in " ".join(call) for call in subprocess_calls)
        )

    def test_restore_backup_aborts_before_drop_on_checksum_mismatch(self) -> None:
        help_text = "  --directory  Directory of the dump to import\n"
        with self.assertRaisesRegex(Exception, "checksum mismatch"):
            self._run_restore_backup(myloader_help=help_text, logical_sha256="0" * 64)

        self.assertEqual(self._last_subprocess_calls, [["myloader", "--help"]])

    def _run_restore_backup(  # type: ignore[no-untyped-def]
        self, *, myloader_help: str | None, logical_sha256: str | None = None
    ):
        """Drive restore_backup() against fakes.

        ``myloader_help`` is what ``myloader --help`` prints; ``None`` makes the
        probe raise FileNotFoundError as if the binary were absent.
        ``logical_sha256`` overrides the manifest checksum of the archive. The
        fake client has only the calls the restore may make, so any other call
        (for example ``list_objects_v2``) fails the test. Returns
        (fake_client, subprocess_calls, extract_root, manifest). The extract
        directory is torn down when the call returns, so path assertions must
        happen inside the ``with`` block; that is why existence checks run here.
        """
        with TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            archive_source = tmp_path / "logical_backup.tar.gz"
            extract_root = tmp_path / "extract"
            backup_archive = tmp_path / "downloaded.tar.gz"

            inner_dir = tmp_path / "logical"
            inner_dir.mkdir()
            (inner_dir / "metadata").write_text("Started dump at: 2026-04-10 12:00:00\n")
            public_tables = _RESTORE_MODULE.read_table_allowlist(
                _RESTORE_MODULE.PUBLIC_TABLES_PATH
            )
            private_tables = _RESTORE_MODULE.read_table_allowlist(
                _RESTORE_MODULE.PRIVATE_RESTORE_TABLES_PATH
            )
            restore_tables = public_tables + private_tables
            for table in restore_tables:
                ddl = f"CREATE TABLE {table} (id INT);\n"
                if table == "section_text_search":
                    ddl = (
                        "CREATE TABLE section_text_search ("
                        "section_uuid CHAR(36) PRIMARY KEY, "
                        "source_xml_sha256 BINARY(32), "
                        "normalized_text LONGTEXT NOT NULL, "
                        "FULLTEXT KEY ft_section_text_search_normalized_text "
                        "(normalized_text));\n"
                    )
                (inner_dir / f"pdx.{table}-schema.sql").write_text(ddl)
                (inner_dir / f"pdx.{table}.00000.sql").write_text(
                    f"INSERT INTO {table} VALUES (1);\n"
                )
            with tarfile.open(archive_source, "w:gz") as tar:
                for path in inner_dir.iterdir():
                    tar.add(path, arcname=path.name)

            archive_sha256 = _RESTORE_MODULE.sha256_file(archive_source)
            manifest = {
                "manifest_version": _RESTORE_MODULE.MANIFEST_VERSION,
                "logical_key": "logical_backups/backup_2026-04-10_12-00-00.tar.gz",
                "logical_sha256": logical_sha256 or archive_sha256,
                "public_tables": public_tables,
                "private_restore_tables": private_tables,
                "restore_tables": public_tables + private_tables,
                "private_table_row_counts": {"section_text_search": 1},
                "restore_table_row_counts": {
                    table: 1 for table in restore_tables
                },
            }

            class _FakeBody:
                def read(self) -> bytes:
                    return json.dumps(manifest).encode("utf-8")

            class _FakeClient:
                def __init__(self) -> None:
                    self.calls: list[tuple[object, ...]] = []

                def get_object(self, Bucket: str, Key: str) -> dict[str, object]:
                    self.calls.append(("get_object", Bucket, Key))
                    return {"Body": _FakeBody()}

                def head_object(self, Bucket: str, Key: str) -> dict[str, object]:
                    self.calls.append(("head_object", Bucket, Key))
                    return {"ContentLength": archive_source.stat().st_size}

                def download_file(self, Bucket: str, Key: str, Filename: str, Callback=None) -> None:
                    self.calls.append(("download_file", Bucket, Key, Filename))
                    Path(Filename).write_bytes(archive_source.read_bytes())
                    if Callback is not None:
                        Callback(archive_source.stat().st_size)

            fake_client = _FakeClient()
            subprocess_calls: list[list[str]] = []

            class _FakeCompletedProcess:
                def __init__(self, stdout: str = "1\n", returncode: int = 0) -> None:
                    self.stdout = stdout
                    self.stderr = ""
                    self.returncode = returncode

            self._last_subprocess_calls = subprocess_calls

            def _fake_subprocess_run(args: list[str], check: bool, **kwargs):  # type: ignore[no-untyped-def]
                subprocess_calls.append(args)
                if args == ["myloader", "--help"]:
                    self.assertFalse(check)
                    if myloader_help is None:
                        raise FileNotFoundError("myloader")
                    return _FakeCompletedProcess(myloader_help)
                self.assertTrue(check)
                command = args[-1] if args and args[0] == "mariadb" else ""
                if " UNION ALL " in command:
                    return _FakeCompletedProcess(
                        "".join(f"{table}\t1\n" for table in restore_tables)
                    )
                if "(SELECT COUNT(*) FROM latest_sections_search)" in command:
                    return _FakeCompletedProcess("1\t1\t0\t0\t0\t0\n")
                return _FakeCompletedProcess()

            class _FakeSession:
                def client(self, **kwargs):  # type: ignore[no-untyped-def]
                    return fake_client

            with (
                patch.object(_RESTORE_MODULE, "BACKUP_ARCHIVE", backup_archive),
                patch.object(_RESTORE_MODULE, "BACKUP_DIR", extract_root),
                patch.object(_RESTORE_MODULE, "R2_ACCESS_KEY_ID", "key"),
                patch.object(_RESTORE_MODULE, "R2_SECRET_ACCESS_KEY", "secret"),
                patch.object(_RESTORE_MODULE, "Boto3Session", return_value=_FakeSession()),
                patch.object(_RESTORE_MODULE.subprocess, "run", side_effect=_fake_subprocess_run),
                patch.dict(
                    _RESTORE_MODULE.os.environ,
                    {
                        "MARIADB_HOST": "pandects-db.internal",
                        "MARIADB_PORT": "3306",
                        "MARIADB_USER": "panda",
                        "MARIADB_PASSWORD": "pw",
                        "MARIADB_DATABASE": "pdx",
                        "MYLOADER_THREADS": "6",
                    },
                    clear=False,
                ),
            ):
                _RESTORE_MODULE.restore_backup()

            self.assertTrue((extract_root / "metadata").exists())
            self.assertTrue((extract_root / "pdx.agreements-schema.sql").exists())
            return fake_client, subprocess_calls, extract_root, manifest

    def test_restore_manifest_rejects_missing_private_table(self) -> None:
        public_tables = _RESTORE_MODULE.read_table_allowlist(
            _RESTORE_MODULE.PUBLIC_TABLES_PATH
        )
        with self.assertRaisesRegex(Exception, "private table set"):
            _RESTORE_MODULE.validate_restore_manifest(
                {
                    "manifest_version": _RESTORE_MODULE.MANIFEST_VERSION,
                    "logical_key": "logical_backups/backup.tar.gz",
                    "logical_sha256": "abc",
                    "public_tables": public_tables,
                    "private_restore_tables": [],
                    "restore_tables": public_tables,
                    "private_table_row_counts": {},
                    "restore_table_row_counts": {
                        table: 1 for table in public_tables
                    },
                }
            )

    def test_restore_rejects_private_table_ddl_without_fulltext(self) -> None:
        with TemporaryDirectory() as tmpdir:
            ddl_path = Path(tmpdir) / "pdx.section_text_search-schema.sql"
            ddl_path.write_text(
                "CREATE TABLE section_text_search (normalized_text LONGTEXT NOT NULL);"
            )

            with self.assertRaisesRegex(Exception, "missing source_xml_sha256 or a FULLTEXT"):
                _RESTORE_MODULE.validate_private_table_ddl(
                    [ddl_path],
                    db_name="pdx",
                    private_tables=["section_text_search"],
                )

    def test_restore_rejects_fulltext_on_the_wrong_column(self) -> None:
        with TemporaryDirectory() as tmpdir:
            ddl_path = Path(tmpdir) / "pdx.section_text_search-schema.sql"
            ddl_path.write_text(
                "CREATE TABLE section_text_search ("
                "source_xml_sha256 BINARY(32), normalized_text LONGTEXT NOT NULL, "
                "other_text LONGTEXT, FULLTEXT KEY ft_wrong (other_text));"
            )

            with self.assertRaisesRegex(Exception, "FULLTEXT index containing normalized_text"):
                _RESTORE_MODULE.validate_private_table_ddl(
                    [ddl_path],
                    db_name="pdx",
                    private_tables=["section_text_search"],
                )

    def test_restore_archive_requires_every_table_schema_before_reset(self) -> None:
        with TemporaryDirectory() as tmpdir:
            sql_file = Path(tmpdir) / "pdx.agreements-schema.sql"
            sql_file.write_text("CREATE TABLE agreements (id INT);")

            with self.assertRaisesRegex(Exception, "schema DDL.*sections"):
                _RESTORE_MODULE.validate_restore_archive(
                    [sql_file],
                    db_name="pdx",
                    restore_table_row_counts={"agreements": 0, "sections": 0},
                )

    def test_restore_archive_requires_data_for_nonempty_table(self) -> None:
        with TemporaryDirectory() as tmpdir:
            schema_file = Path(tmpdir) / "pdx.agreements-schema.sql"
            schema_file.write_text("CREATE TABLE agreements (id INT);")

            with self.assertRaisesRegex(Exception, "row data.*agreements"):
                _RESTORE_MODULE.validate_restore_archive(
                    [schema_file],
                    db_name="pdx",
                    restore_table_row_counts={"agreements": 1},
                )

    def test_restore_manifest_rejects_duplicate_table_entries(self) -> None:
        public_tables = _RESTORE_MODULE.read_table_allowlist(
            _RESTORE_MODULE.PUBLIC_TABLES_PATH
        )
        private_tables = _RESTORE_MODULE.read_table_allowlist(
            _RESTORE_MODULE.PRIVATE_RESTORE_TABLES_PATH
        )
        with self.assertRaisesRegex(Exception, "duplicate-free"):
            _RESTORE_MODULE.validate_restore_manifest(
                {
                    "manifest_version": _RESTORE_MODULE.MANIFEST_VERSION,
                    "logical_key": "logical_backups/backup.tar.gz",
                    "logical_sha256": "abc",
                    "public_tables": public_tables + [public_tables[0]],
                    "private_restore_tables": private_tables,
                    "restore_tables": public_tables + private_tables,
                    "private_table_row_counts": {"section_text_search": 1},
                    "restore_table_row_counts": {
                        table: 1 for table in public_tables + private_tables
                    },
                }
            )


_TABLE_LIST_FIXTURE = (
    "# header comment\n"
    "agreements\n"
    "sections  # inline comment\n"
    "\n"
    "   xml\t\n"
    "  # indented comment\n"
)
_ROW_FILTERS_FIXTURE = (
    "# header comment\n"
    "xml latest = 1  # inline comment\n"
    "sections\n"
    "\n"
    "  agreements   year >= 2001\n"
)


class TableListReaderTests(unittest.TestCase):
    """Every reader of the bulk table lists and row filters gives one result."""

    def setUp(self) -> None:
        self._tmpdir = TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.tables_path = Path(self._tmpdir.name) / "tables.txt"
        self.tables_path.write_text(_TABLE_LIST_FIXTURE)
        self.filters_path = Path(self._tmpdir.name) / "filters.txt"
        self.filters_path.write_text(_ROW_FILTERS_FIXTURE)

    def test_schema_docs_reader_strips_inline_comments(self) -> None:
        with patch.object(_SCHEMA_DOCS_MODULE, "ALLOWLIST_PATH", self.tables_path):
            self.assertEqual(
                _SCHEMA_DOCS_MODULE.load_allowlist(), ["agreements", "sections", "xml"]
            )

    def test_python_table_readers_agree(self) -> None:
        expected = ["agreements", "sections", "xml"]
        self.assertEqual(_RESTORE_MODULE.read_table_allowlist(self.tables_path), expected)
        with patch.object(_CHANGELOG_MODULE, "ALLOWLIST_PATH", self.tables_path):
            self.assertEqual(_CHANGELOG_MODULE.load_allowlist(), expected)

    def test_push_script_table_reader_agrees(self) -> None:
        result = subprocess.run(
            ["bash", "-c", _bash_function("read_table_file") + 'read_table_file "$1"', "bash", str(self.tables_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        # The script reads the function through process substitution, which
        # ignores its exit status, so only the output matters here.
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout.splitlines(), ["agreements", "sections", "xml"])

    def test_row_filter_reader(self) -> None:
        with patch.object(_CHANGELOG_MODULE, "ROW_FILTERS_PATH", self.filters_path):
            self.assertEqual(
                _CHANGELOG_MODULE.load_row_filters(),
                {"xml": "latest = 1", "agreements": "year >= 2001"},
            )

    def test_committed_row_filters(self) -> None:
        self.assertEqual(_CHANGELOG_MODULE.load_row_filters(), {"xml": "latest = 1"})


if __name__ == "__main__":
    unittest.main()
