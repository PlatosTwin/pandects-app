"""Tests for the bulk dataset tools in bulk/.

They cover bulk/push_to_r2.sh, bulk/restore_from_r2.py, bulk/table_lists.py
and the table list readers in bulk/changelog and bulk/schema_docs.
backend/tests/test_bulk_publish.py covers bulk/r2_publish.py and
bulk/bulk_common.py. They live
in backend/tests because the backend unit test job is the only CI job that
runs Python tests, and that job runs only when backend/** changes.
"""

from __future__ import annotations

import gzip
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
# restore_from_r2.py runs as a script next to table_lists.py and
# bulk_common.py (bulk/ here, /app in the bulk image), so its directory must
# be on the import path.
if str(_REPO_ROOT / "bulk") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "bulk"))

import bulk_common  # noqa: E402  # pyright: ignore[reportMissingImports]


_DB_PASSWORD = 'pw "with" #odd\\chars'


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
    """Run dump and import commands against fixtures."""

    def test_public_dump_omits_programs_in_both_passes(self) -> None:
        script = (
            "set -euo pipefail\n"
            + _bash_function("row_filter_for")
            + _bash_function("split_by_row_filter")
            + _bash_function("run_public_sql_dump")
            + """
            DB_OPTION_DIR=unused MARIADB_HOST=unused MARIADB_USER=unused TARGET_DB=pdx
            FILTERED_TABLES=(xml)
            FILTERED_WHERES=('latest = 1')
            mysqldump() { echo "$*"; }
            run_public_sql_dump "$1" agreements xml
            """
        )
        with TemporaryDirectory() as tmpdir:
            archive = Path(tmpdir) / "public.sql.gz"
            subprocess.run(["bash", "-c", script, "bash", str(archive)], check=True)
            calls = gzip.decompress(archive.read_bytes()).decode().splitlines()
        self.assertEqual(len(calls), 2)
        self.assertIn("pdx agreements", calls[0])
        self.assertIn("--where=latest = 1 pdx xml", calls[1])
        for program in ("triggers", "routines", "events"):
            for call in calls:
                self.assertIn(f"--skip-{program}", call.split())
                self.assertNotIn(f"--{program}", call.split())
            self.assertIn(f"--{program}", _bash_function("run_logical_dump").split())

    def test_guide_skips_legacy_triggers_and_preserves_public_rows(self) -> None:
        guide = _REPO_ROOT / "docs" / "docs" / "guides" / "bulk-data-schema.md"
        script = _SCHEMA_DOCS_MODULE.IMPORT_SCRIPT
        self.assertIn(script, guide.read_text())
        pipeline = script[script.index("gzip -dc") :].removesuffix("\nBASH")
        command = 'set -euo pipefail\nfile="$1"\nmariadb() { cat; }\n' + pipeline
        trigger = (
            b"DELIMITER ;;\n"
            b"/*!50003 CREATE*/ /*!50017 DEFINER=`writer`@`localhost`*/ "
            b"/*!50003 TRIGGER pdx.updated_date\n"
            b"BEFORE UPDATE ON pdx.agreements FOR EACH ROW SET NEW.updated_at = NOW() */;;\n"
            b"DELIMITER ;\n"
        )
        first = b"INSERT INTO agreements VALUES ('DELIMITER ;;');\n"
        last = b"INSERT INTO xml VALUES ('a\\0b');\n"
        with TemporaryDirectory() as tmpdir:
            for block in (trigger, b""):
                archive = Path(tmpdir) / "public.sql.gz"
                archive.write_bytes(gzip.compress(first + block + last))
                result = subprocess.run(
                    ["bash", "-c", command, "bash", str(archive)],
                    env={"PATH": "/usr/bin:/bin"},
                    capture_output=True,
                    check=True,
                )
                self.assertEqual(result.stdout, first + last)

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

    def test_db_option_files_match_the_python_writers(self) -> None:
        for password in (
            ' p w#"q\\z;$x`\t', '"', "'", '"quoted"', "'single'", '"#', "'\"'",
        ):
            with self.subTest(password=password):
                self._check_db_option_files_match(password)

    def _check_db_option_files_match(self, password: str) -> None:
        with TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    "set -euo pipefail\n"
                    + _bash_function("write_db_option_files")
                    + 'write_db_option_files; printf "%s" "$DB_OPTION_DIR"',
                ],
                capture_output=True,
                text=True,
                check=True,
                env={"PATH": "/usr/bin:/bin", "TMPDIR": tmpdir, "MARIADB_PASSWORD": password},
            )
            option_dir = Path(result.stdout)
            self.assertEqual(option_dir.parent, Path(tmpdir))
            self.assertEqual(option_dir.stat().st_mode & 0o777, 0o700)
            client = option_dir / "client.cnf"
            mydumper = option_dir / "mydumper.cnf"
            self.assertEqual(client.read_text(), bulk_common.mariadb_client_option_text(password))
            self.assertEqual(
                mydumper.read_text(), bulk_common.mydumper_option_text("mydumper", password)
            )
            self.assertEqual(client.stat().st_mode & 0o777, 0o600)
            self.assertEqual(mydumper.stat().st_mode & 0o777, 0o600)

    def test_db_option_files_refuse_a_line_break(self) -> None:
        with TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    "set -euo pipefail\n"
                    + _bash_function("write_db_option_files")
                    + "write_db_option_files",
                ],
                capture_output=True,
                text=True,
                check=False,
                env={"PATH": "/usr/bin:/bin", "TMPDIR": tmpdir, "MARIADB_PASSWORD": "a\nb"},
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("line break", result.stdout)
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_exit_trap_removes_option_files_and_keeps_the_status(self) -> None:
        with TemporaryDirectory() as tmpdir:
            session_dir = Path(tmpdir) / "session"
            session_dir.mkdir()
            script = (
                "set -euo pipefail\n"
                + _bash_function("write_db_option_files")
                + _bash_function("on_exit")
                + _bash_function("report_kept_artifacts")
                + f'SESSION_DIR="{session_dir}"\n'
                + 'DB_OPTION_DIR=""; REPORT_KEPT_ARTIFACTS=0\n'
                + "trap on_exit EXIT\n"
                + 'write_db_option_files; printf "%s" "$DB_OPTION_DIR"\n'
                + 'REPORT_KEPT_ARTIFACTS="$1"\n'
                + "false\n"
            )
            for report in ("0", "1"):
                result = subprocess.run(
                    ["bash", "-c", script, "bash", report],
                    capture_output=True,
                    text=True,
                    check=False,
                    env={"PATH": "/usr/bin:/bin", "TMPDIR": tmpdir, "MARIADB_PASSWORD": "pw"},
                )
                self.assertEqual(result.returncode, 1)
                self.assertFalse(Path(result.stdout).exists())
                self.assertEqual("Push failed (exit 1)" in result.stderr, report == "1")

    def test_mydumper_args_read_the_password_from_the_option_file(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "-c",
                _bash_function("mydumper_conn_args")
                + 'mydumper_conn_args; printf "%s\\n" "${MYDUMPER_ARGS[@]}"',
            ],
            capture_output=True,
            text=True,
            check=True,
            env={
                "PATH": "/usr/bin:/bin",
                "DB_OPTION_DIR": "/opt/opts",
                "MARIADB_HOST": "db",
                "MARIADB_USER": "u",
                "MARIADB_PASSWORD": "secret",
                "TARGET_DB": "pdx",
            },
        )
        args = result.stdout.splitlines()
        self.assertEqual(args[0], "--defaults-extra-file=/opt/opts/mydumper.cnf")
        self.assertFalse(any("secret" in arg or "--password" in arg for arg in args))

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
    """Text checks on the orchestration in push_to_r2.sh.

    The dump commands need a live database, so no test can run them. These
    checks pin the lines that keep private data out of the public dump and
    keep the password out of argv. The Python steps live in
    bulk/r2_publish.py and have behavior tests in test_bulk_publish.py.
    """

    def test_push_script_loads_db_env_from_backend_and_only_r2_env_from_bulk(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn('source "${REPO_ROOT}/backend/.env"', script)
        self.assertIn('load_r2_env "${SCRIPT_DIR}/.env"', script)
        self.assertNotIn('source "${SCRIPT_DIR}/.env"', script)

    def test_push_script_runs_its_python_steps_from_r2_publish(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        validate = script.index('r2_publish.py" validate-private')
        first_dump = script.index('run_logical_dump "$LOGICAL_DIR"')
        upload = script.index('r2_publish.py" upload \\')
        release = script.index('render_changelog.py" release')
        upload_changelog = script.index('r2_publish.py" upload-changelog')
        self.assertLess(validate, first_dump)
        self.assertLess(first_dump, upload)
        self.assertLess(upload, release)
        self.assertLess(release, upload_changelog)
        self.assertIn('--public-row-counts "$ROW_COUNTS_FILE"', script)
        # No Python is fed to the interpreter on stdin any more.
        self.assertFalse(re.search(r'"\$PYTHON_BIN" - ', script))
        self.assertFalse("<<EOF" in script or "<<'PY'" in script)

    def test_push_script_never_puts_the_password_in_argv(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertNotIn("--password", script)
        self.assertEqual(script.count("write_db_option_files\n"), 2)

    def test_push_script_separates_public_and_private_restore_tables(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn('PRIVATE_RESTORE_TABLES_FILE=', script)
        self.assertIn('table allowlist not found:', script)
        self.assertIn('run_logical_dump "$LOGICAL_DIR" "${RESTORE_TABLES[@]}"', script)
        self.assertIn('run_public_sql_dump "$SQL_DUMP_FILE" "${PUBLIC_TABLES[@]}"', script)

    def test_push_script_applies_row_filters_to_both_dumps(self) -> None:
        script = _PUSH_TO_R2_PATH.read_text()
        self.assertIn('DUMP_ROW_FILTERS_FILE="${SCRIPT_DIR}/dump_row_filters.txt"', script)
        self.assertIn('--where="$where"', script)
        self.assertIn('--where="$(row_filter_for "$table")"', script)


class R2ConstantsTests(unittest.TestCase):
    """The backend image does not ship bulk/, so each side keeps its own copy."""

    def test_bulk_and_backend_name_the_same_r2_bucket_and_hosts(self) -> None:
        from backend.services import dumps

        self.assertEqual(bulk_common.R2_BUCKET_NAME, dumps.R2_BUCKET_NAME)
        self.assertEqual(bulk_common.R2_ENDPOINT, dumps.R2_ENDPOINT)
        self.assertEqual(bulk_common.PUBLIC_DEV_BASE, dumps.PUBLIC_BULK_BASE_URL)
        self.assertIs(_RESTORE_MODULE.R2_BUCKET_NAME, bulk_common.R2_BUCKET_NAME)
        self.assertIs(_RESTORE_MODULE.R2_ENDPOINT, bulk_common.R2_ENDPOINT)
        script = _PUSH_TO_R2_PATH.read_text()
        push_values = {
            name: value
            for name, value in re.findall(r'^([A-Z0-9_]+)="([^"]*)"$', script, re.MULTILINE)
        }
        self.assertEqual(push_values["R2_BUCKET_NAME"], bulk_common.R2_BUCKET_NAME)
        self.assertNotIn("R2_ENDPOINT", push_values)


class BulkSyncMetadataTests(unittest.TestCase):
    def test_restore_reads_the_promoted_logical_manifest(self) -> None:
        self.assertEqual(
            _RESTORE_MODULE.LOGICAL_LATEST_MANIFEST_KEY, "logical_backups/latest.json"
        )

    def test_myloader_key_optimization_prefers_enum_flag(self) -> None:
        help_text = (
            "  --directory                Directory of the dump to import\n"
            "  --defaults-file            Use a specific defaults file\n"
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
            "  --defaults-file            Use a specific defaults file\n"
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
            "  --defaults-file            Use a specific defaults file\n"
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

    def test_probe_myloader_help_fails_closed_without_defaults_file(self) -> None:
        class _Result:
            returncode = 0
            stdout = "  --directory  Directory of the dump to import\n"
            stderr = ""

        with patch.object(_RESTORE_MODULE.subprocess, "run", return_value=_Result()):
            with self.assertRaisesRegex(Exception, "did not advertise --defaults-file"):
                _RESTORE_MODULE.probe_myloader_help()

    def test_restore_backup_uses_manifest_and_verifies_checksum_before_db_reset(self) -> None:
        help_text = (
            "  --directory      Directory of the dump to import\n"
            "  --defaults-file  Use a specific defaults file\n"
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
        self.assertEqual(len(subprocess_calls), 8)
        self.assertEqual(subprocess_calls[0], ["myloader", "--help"])
        # Both logins are checked before the DROP.
        self.assertEqual(subprocess_calls[1][0], "mariadb")
        self.assertEqual(subprocess_calls[1][-2:], ["-e", "SELECT 1"])
        probe = subprocess_calls[2]
        self.assertEqual(probe[0], "myloader")
        probe_dir = probe[probe.index("--directory") + 1]
        self.assertEqual(Path(probe_dir).name, "myloader_probe")
        self.assertEqual(self._probe_dir_files[probe_dir], {"metadata": "[config]\n"})
        self.assertEqual(probe[probe.index("--threads") + 1], "1")
        self.assertEqual(subprocess_calls[3][0], "mariadb")
        self.assertIn("DROP DATABASE IF EXISTS `pdx`", subprocess_calls[3][-1])
        self.assertEqual(subprocess_calls[4][0], "myloader")
        self.assertEqual(
            subprocess_calls[4][subprocess_calls[4].index("--directory") + 1],
            str(extract_root),
        )
        self.assertIn("--optimize-keys", subprocess_calls[4])
        optimize_index = subprocess_calls[4].index("--optimize-keys")
        self.assertEqual(subprocess_calls[4][optimize_index + 1], "AFTER_IMPORT_PER_TABLE")
        self.assertNotIn("--innodb-optimize-keys", subprocess_calls[4])
        self.assertEqual(subprocess_calls[5][0], "mariadb")
        self.assertIn("information_schema.STATISTICS", subprocess_calls[5][-1])
        self.assertEqual(subprocess_calls[6][0], "mariadb")
        self.assertIn("SELECT 'section_text_search', COUNT(*)", subprocess_calls[6][-1])
        self.assertEqual(subprocess_calls[7][0], "mariadb")
        self.assertIn("source_xml_sha256", subprocess_calls[7][-1])
        # The password reaches mariadb and myloader only through 0600 option
        # files, which are gone once the restore returns.
        for call in subprocess_calls:
            self.assertFalse(any(_DB_PASSWORD in arg or "--password" in arg for arg in call))
        for call in (subprocess_calls[1], subprocess_calls[3], *subprocess_calls[5:]):
            self.assertTrue(call[1].startswith("--defaults-extra-file="), call)
            self.assertEqual(
                self._option_files[call[1].split("=", 1)[1]],
                (bulk_common.mariadb_client_option_text(_DB_PASSWORD), 0o600),
            )
        self.assertEqual(
            probe[probe.index("--defaults-file") + 1],
            subprocess_calls[4][subprocess_calls[4].index("--defaults-file") + 1],
        )
        myloader_file = subprocess_calls[4][subprocess_calls[4].index("--defaults-file") + 1]
        self.assertEqual(
            self._option_files[myloader_file],
            (bulk_common.mydumper_option_text("myloader", _DB_PASSWORD), 0o600),
        )
        for path in self._option_files:
            self.assertFalse(Path(path).exists())
        # extract_root existence is asserted inside _run_restore_backup while the
        # temporary directory is still alive.
        self.assertIsInstance(extract_root, Path)

    def test_restore_backup_uses_boolean_flag_when_only_that_is_advertised(self) -> None:
        help_text = (
            "  --directory             Directory of the dump to import\n"
            "  --defaults-file         Use a specific defaults file\n"
            "  --innodb-optimize-keys  Creates the table without the indexes\n"
        )
        _, subprocess_calls, _, _ = self._run_restore_backup(myloader_help=help_text)

        myloader_call = subprocess_calls[4]
        self.assertEqual(myloader_call[0], "myloader")
        self.assertIn("--innodb-optimize-keys", myloader_call)
        self.assertNotIn("--optimize-keys", myloader_call)
        self.assertNotIn("AFTER_IMPORT_PER_TABLE", myloader_call)

    def test_restore_backup_omits_key_flag_for_mydumper_0_10(self) -> None:
        help_text = (
            "  -d, --directory          Directory of the dump to import\n"
            "  --defaults-file          Use a specific defaults file\n"
            "  -o, --overwrite-tables   Drop tables if they already exist\n"
        )
        _, subprocess_calls, _, _ = self._run_restore_backup(myloader_help=help_text)

        myloader_call = subprocess_calls[4]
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

    def test_production_restore_requires_a_valid_pin_before_any_commands(self) -> None:
        for host, pin in (
            ("pandects-db.internal", None),
            ("pandects-db", ""),
            ("Pandects-DB.INTERNAL.", ""),
            ("iad.pandects-db.internal", "a" * 63),
            ("pandects-db.internal", "x" * 64),
        ):
            with self.subTest(host=host, pin=pin):
                with self.assertRaisesRegex(ValueError, "EXPECTED_PUBLIC_SHA256"):
                    self._run_restore_backup(myloader_help=None, db_host=host, expected_sha=pin)
                self.assertEqual(self._last_subprocess_calls, [])

    def test_nonproduction_worker_can_restore_without_a_pin(self) -> None:
        self._run_restore_backup(
            myloader_help="--directory dir\n--defaults-file path\n",
            db_host="test-pandects-db.internal",
            expected_sha="",
        )

    def test_promotion_race_is_rejected_before_downloading_or_resetting(self) -> None:
        with self.assertRaisesRegex(ValueError, "changed after restore preflight"):
            self._run_restore_backup(
                myloader_help="--directory dir\n--defaults-file path\n",
                expected_sha="b" * 64,
            )
        self.assertEqual(self._last_subprocess_calls, [["myloader", "--help"]])

    def test_restore_backup_aborts_before_drop_on_checksum_mismatch(self) -> None:
        help_text = "  --directory  Directory of the dump to import\n  --defaults-file  x\n"
        with self.assertRaisesRegex(Exception, "checksum mismatch"):
            self._run_restore_backup(myloader_help=help_text, logical_sha256="0" * 64)

        self.assertEqual(self._last_subprocess_calls, [["myloader", "--help"]])

    def test_restore_backup_aborts_before_drop_when_a_login_check_fails(self) -> None:
        help_text = "  --directory  Directory of the dump to import\n  --defaults-file  x\n"
        # Call 1 is the mariadb login check; call 2 is the myloader probe.
        for fail_call in (1, 2):
            with self.subTest(fail_call=fail_call):
                with self.assertRaises(Exception) as raised:
                    self._run_restore_backup(myloader_help=help_text, fail_call=fail_call)
                message = str(raised.exception)
                if fail_call == 1:
                    self.assertIn("login check failed (exit 1)", message)
                    self.assertIn("Access denied for user 'panda'", message)
                else:
                    self.assertIsInstance(raised.exception, subprocess.CalledProcessError)
                self.assertNotIn(_DB_PASSWORD, message)
                calls = self._last_subprocess_calls
                self.assertEqual(len(calls), fail_call + 1)
                self.assertFalse(any("DROP DATABASE" in " ".join(call) for call in calls))

    def test_restore_backup_aborts_before_drop_on_unexpected_login_output(self) -> None:
        help_text = "  --directory  Directory of the dump to import\n  --defaults-file  x\n"
        with self.assertRaisesRegex(Exception, "login check returned"):
            self._run_restore_backup(myloader_help=help_text, login_output="")
        calls = self._last_subprocess_calls
        self.assertEqual(len(calls), 2)
        self.assertFalse(any("DROP DATABASE" in " ".join(call) for call in calls))

    def test_restore_rejects_labels_with_invalid_parent_sections(self) -> None:
        help_text = "  --directory  Directory of the dump to import\n  --defaults-file  x\n"
        with self.assertRaisesRegex(Exception, '"invalid_label_parent_count": 1'):
            self._run_restore_backup(myloader_help=help_text, invalid_label_parents=1)

    def _run_restore_backup(  # type: ignore[no-untyped-def]
        self,
        *,
        myloader_help: str | None,
        db_host: str = "pandects-db.internal",
        expected_sha: str | None = "a" * 64,
        logical_sha256: str | None = None,
        fail_call: int | None = None,
        login_output: str = "1\n",
        invalid_label_parents: int = 0,
    ):
        """Drive restore_backup() against fakes.

        ``myloader_help`` is what ``myloader --help`` prints; ``None`` makes the
        probe raise FileNotFoundError as if the binary were absent.
        ``logical_sha256`` overrides the manifest checksum of the archive.
        ``fail_call`` makes the subprocess call with that index fail as
        ``check=True`` would. ``login_output`` is what the login check prints. The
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
                "public_dump_sha256": "a" * 64,
                "public_tables": public_tables,
                "private_restore_tables": private_tables,
                "restore_tables": public_tables + private_tables,
                "private_table_row_counts": dict.fromkeys(private_tables, 1),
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
                def __init__(
                    self, stdout: str = "1\n", returncode: int = 0, stderr: str = ""
                ) -> None:
                    self.stdout = stdout
                    self.stderr = stderr
                    self.returncode = returncode

            self._last_subprocess_calls = subprocess_calls

            option_files: dict[str, tuple[str, int]] = {}
            self._option_files = option_files
            probe_dir_files: dict[str, dict[str, str]] = {}
            self._probe_dir_files = probe_dir_files

            def _fake_subprocess_run(args: list[str], check: bool, **kwargs):  # type: ignore[no-untyped-def]
                subprocess_calls.append(args)
                for index, arg in enumerate(args):
                    path = None
                    if arg.startswith("--defaults-extra-file="):
                        path = arg.split("=", 1)[1]
                    elif arg == "--defaults-file":
                        path = args[index + 1]
                    if path is not None:
                        option_path = Path(path)
                        option_files[path] = (
                            option_path.read_text(),
                            option_path.stat().st_mode & 0o777,
                        )
                if args and args[0] == "myloader" and "--directory" in args:
                    directory = Path(args[args.index("--directory") + 1])
                    if directory != extract_root:
                        probe_dir_files[str(directory)] = {
                            path.name: path.read_text() for path in directory.iterdir()
                        }
                if len(subprocess_calls) - 1 == fail_call:
                    if not check:
                        return _FakeCompletedProcess(
                            "",
                            returncode=1,
                            stderr=(
                                "ERROR 1045 (28000): Access denied for user "
                                "'panda'@'10.0.0.1' (using password: YES)\n"
                            ),
                        )
                    raise subprocess.CalledProcessError(1, args)
                if args == ["myloader", "--help"]:
                    self.assertFalse(check)
                    if myloader_help is None:
                        raise FileNotFoundError("myloader")
                    return _FakeCompletedProcess(myloader_help)
                command = args[-1] if args and args[0] == "mariadb" else ""
                if command == "SELECT 1":
                    # The login check reads the exit status itself.
                    self.assertFalse(check)
                    return _FakeCompletedProcess(login_output)
                self.assertTrue(check)
                if "(SELECT COUNT(*) FROM latest_sections_search)" in command:
                    self.assertIn("latest_sections_search_standard_ids", command)
                    self.assertIn("section_summary_mismatch", command)
                    self.assertIn("stale_label_count", command)
                    self.assertIn("agreement_index_mismatch", command)
                    return _FakeCompletedProcess(f"1\t1\t0\t0\t0\t0\t{invalid_label_parents}\t0\t0\t0\t0\n")
                if " UNION ALL " in command:
                    return _FakeCompletedProcess(
                        "".join(f"{table}\t1\n" for table in restore_tables)
                    )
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
                        "MARIADB_HOST": db_host,
                        **({"EXPECTED_PUBLIC_SHA256": expected_sha} if expected_sha is not None else {}),
                        "MARIADB_PORT": "3306",
                        "MARIADB_USER": "panda",
                        "MARIADB_PASSWORD": _DB_PASSWORD,
                        "MARIADB_DATABASE": "pdx",
                        "MYLOADER_THREADS": "6",
                    },
                    clear=True,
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
                    "private_table_row_counts": dict.fromkeys(private_tables, 1),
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
