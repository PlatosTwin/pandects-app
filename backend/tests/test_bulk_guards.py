"""Tests for the publish guard in bulk/push_to_r2.sh and the image and secret
guards in bulk/restore_prod.sh.

Each test copies the script into a scratch git repository with a local
"origin", and puts stub programs (fly, mydumper, the bulk venv python) on
PATH, so nothing reaches R2, Fly or a database.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BULK = _REPO_ROOT / "bulk"

_LOGGING_STUB = """#!/bin/bash
printf '%s\\n' "$*" >> "$STUB_LOG"
"""

_PYTHON_STUB = """#!/bin/bash
printf 'python %s\\n' "$*" >> "$STUB_LOG"
[ "$1" = "-c" ] && exit "${FAKE_IMPORT:-0}"
[ "$1 $2" = "-m pip" ] && exit 0
[ "$2" = "check-changelog" ] && exit "${FAKE_CHECK_CHANGELOG:-0}"
exit 7
"""

_PUBLIC_SHA = "0123456789abcdef" * 4
_SERVING_STUB = """#!/bin/bash
[ "$1" = "$STUB_SERVING_SCRIPT" ] || exit 2
shift
printf 'serving %s\\n' "$*" >> "$STUB_LOG"
case "$1" in
  prepare) echo "$FAKE_SHA"; exit "${FAKE_PREPARE:-0}" ;;
  activate) exit "${FAKE_ACTIVATE:-0}" ;;
  *) exit 2 ;;
esac
"""

_FLY_STUB = """#!/bin/bash
printf 'fly %s\\n' "$*" >> "$STUB_LOG"
case "$1 $2" in
  "auth whoami") exit 0 ;;
  "secrets list") printf '%s\\n' "$FAKE_SECRETS_JSON" ;;
  "releases --app") printf '[{"ImageRef": "%s"}]\\n' "$FAKE_IMAGE_REF" ;;
  "machine list")
    if [ "$3 $4" = "--app ${DB_APP:-pandects-db}" ]; then
      echo '[{"id": "db1", "region": "iad", "config": {"guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 1024}}}]'
    elif [ -s "$STUB_LOG.machine" ]; then
      if [ -n "$FAKE_MACHINE_STATES" ]; then
        poll=$(grep -c "^fly machine list --app $4 " "$STUB_LOG")
        state=$(printf '%s\\n' "$FAKE_MACHINE_STATES" | sed -n "${poll}p")
        case "$state" in
          missing) echo '[]'; exit 0 ;;
          error) exit 1 ;;
          started|stopped)
            printf '[{"id":"restore1","name":"%s","state":"%s"}]\\n' "$(cat "$STUB_LOG.machine")" "$state"
            exit 0
            ;;
        esac
      fi
      printf '[{"id":"restore1","name":"%s","state":"stopped","events":[{"type":"exit","request":{"exit_event":{"exit_code":%s}}}]}]\\n' "$(cat "$STUB_LOG.machine")" "${FAKE_EXIT:-0}"
    else
      echo '[]'
    fi
    ;;
  "machine exec")
    case "$*" in
      *"mariadb-admin ping"*) echo DB_READY ;;
      *"ticking"*) echo "${FAKE_SMOKE:-5}" ;;
      *) echo 1 ;;
    esac
    ;;
  "machine run")
    [ "$FAKE_RESTORE" = yes ] || exit 9
    while [ $# -gt 1 ]; do
      if [ "$1" = --name ]; then echo "$2" > "$STUB_LOG.machine"; break; fi
      shift
    done
    ;;
esac
exit 0
"""

_NPM_STUB = """#!/bin/bash
printf 'npm %s\\n' "$*" >> "$STUB_LOG"
if [ "$FAKE_CAPTURE" = retry ]; then
  [ "$(grep -c '^npm ' "$STUB_LOG")" -gt 1 ]
elif [ "$FAKE_CAPTURE" = stale ]; then
  [ "$(grep -c '^npm ' "$STUB_LOG")" -gt 3 ] || exit 75
else
  exit "${FAKE_CAPTURE:-0}"
fi
"""


def _write_exe(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


class _GitScratch:
    """A scratch repository with a bare "origin" and isolated git config."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "repo"
        self.bin = root / "bin"
        self.log = root / "stub.log"
        self.commits: dict[str, str] = {}
        gitconfig = root / "gitconfig"
        gitconfig.write_text(
            "[user]\n\tname = Test\n\temail = test@example.com\n"
            "[init]\n\tdefaultBranch = main\n"
            "[commit]\n\tgpgsign = false\n"
        )
        self.env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(root),
            "TMPDIR": str(root),
            "GIT_CONFIG_GLOBAL": str(gitconfig),
            "GIT_CONFIG_NOSYSTEM": "1",
            "STUB_LOG": str(self.log),
        }
        self.bin.mkdir()
        self.git("init", "--bare", "-q", str(root / "origin.git"), cwd=root)
        self.git("init", "-q", str(self.repo), cwd=root)
        self.git("remote", "add", "origin", str(root / "origin.git"))

    def git(self, *args: str, cwd: Path | None = None) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd or self.repo,
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def write(self, rel: str, text: str) -> None:
        path = self.repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self, message: str, push: bool = True) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        if push:
            self.git("push", "-q", "origin", "HEAD:main")
        return self.git("rev-parse", "HEAD")

    def stub_log(self) -> str:
        return self.log.read_text() if self.log.exists() else ""


class PushPublishGuardTests(unittest.TestCase):
    def _scratch(self) -> _GitScratch:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        s = _GitScratch(Path(tmp.name))
        s.write(".gitignore", ".venv/\n")
        (s.repo / "bulk").mkdir()
        for name in (
            "push_to_r2.sh",
            "public_tables.txt",
            "private_restore_tables.txt",
            "dump_row_filters.txt",
        ):
            shutil.copy(_BULK / name, s.repo / "bulk" / name)
        s.write("docs/docs/guides/changelog.md", "changelog\n")
        s.commit("initial")
        _write_exe(s.repo / "bulk" / ".venv" / "bin" / "python3", _PYTHON_STUB)
        _write_exe(s.bin / "mydumper", _LOGGING_STUB)
        s.env.update(
            {
                "R2_ACCESS_KEY_ID": "test-key-id",
                "R2_SECRET_ACCESS_KEY": "test-secret",
                "MARIADB_HOST": "127.0.0.1",
                "MARIADB_USER": "test",
                "MARIADB_PASSWORD": "test-password",
                "MARIADB_DATABASE": "pdx",
                "BULK_ARTIFACT_ROOT": str(s.root / "artifacts"),
            }
        )
        return s

    def _push(self, s: _GitScratch, typed: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(s.repo / "bulk" / "push_to_r2.sh")],
            env=s.env,
            input=typed,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def _assert_stopped_before_any_work(
        self, s: _GitScratch, result: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Nothing was published", result.stdout)
        self.assertNotIn("generate_schema_docs.py", s.stub_log())
        self.assertNotIn("Starting Full Sync", result.stdout)

    def test_head_ahead_of_origin_main_refuses(self) -> None:
        s = self._scratch()
        s.write("README.md", "local only\n")
        s.commit("not pushed", push=False)
        result = self._push(s, "publish\n")
        self._assert_stopped_before_any_work(s, result)
        self.assertIn("is not origin/main", result.stdout)
        self.assertNotIn("Type publish", result.stdout)

    def test_head_behind_origin_main_refuses(self) -> None:
        s = self._scratch()
        s.write("README.md", "newer on main\n")
        s.commit("on main")
        s.git("reset", "-q", "--hard", "HEAD~1")
        result = self._push(s, "publish\n")
        self._assert_stopped_before_any_work(s, result)
        self.assertIn("is not origin/main", result.stdout)

    def test_local_change_to_a_bulk_input_refuses(self) -> None:
        s = self._scratch()
        with (s.repo / "bulk" / "public_tables.txt").open("a") as handle:
            handle.write("extra_table\n")
        result = self._push(s, "publish\n")
        self._assert_stopped_before_any_work(s, result)
        self.assertIn("bulk/public_tables.txt", result.stdout)

    def test_untracked_file_in_bulk_refuses(self) -> None:
        s = self._scratch()
        s.write("bulk/scratch.txt", "x\n")
        result = self._push(s, "publish\n")
        self._assert_stopped_before_any_work(s, result)
        self.assertIn("bulk/scratch.txt", result.stdout)

    def test_uncommitted_figures_block_the_next_publish(self) -> None:
        s = self._scratch()
        s.write("frontend/client/data/ownership.json", "{}")
        result = self._push(s, "publish\n")
        self._assert_stopped_before_any_work(s, result)
        self.assertIn("frontend/client/data/ownership.json", result.stdout)

    def test_wrong_typed_word_refuses(self) -> None:
        for typed in (
            "yes\n",
            "Publish\n",
            "publish now\n",
            " publish\n",
            "publish",
            "",
        ):
            with self.subTest(typed=typed):
                s = self._scratch()
                result = self._push(s, typed)
                self._assert_stopped_before_any_work(s, result)
                self.assertIn("Type publish to continue", result.stdout)
                self.assertIn("Not confirmed", result.stdout)

    def test_no_list_is_piped_into_a_grep_that_stops_early(self) -> None:
        # With pipefail, a name that is in the list counted as missing when grep
        # stopped before the writer did. It happened about once in 1,000 checks.
        script = (_BULK / "push_to_r2.sh").read_text(encoding="utf-8")
        code = [line for line in script.splitlines() if not line.lstrip().startswith("#")]
        self.assertEqual([line for line in code if re.search(r"\|\s*grep\s+-\w*q", line)], [])

    def test_dump_only_takes_the_named_tables_and_refuses_an_unknown_one(self) -> None:
        s = self._scratch()
        script = str(s.repo / "bulk" / "push_to_r2.sh")
        for tables, known in (("naics_sectors,xml", True), ("xml,no_such_table", False), ("xm", False)):
            with self.subTest(tables=tables):
                result = subprocess.run(
                    ["bash", script, "--dump-only", str(s.root / "out"), "--tables", tables],
                    env=s.env, capture_output=True, text=True, timeout=60,
                )
                refused = "is in no table allowlist" in result.stdout
                self.assertEqual(refused, not known, result.stdout + result.stderr)
                # Only the first run names known tables, so only it dumps, and only those.
                dumped = set(re.findall(r"\bpdx\.(\w+)", s.stub_log()))
                self.assertEqual(dumped, {"naics_sectors", "xml"}, s.stub_log())

    def test_missing_dependencies_are_installed_before_the_first_python_step(self) -> None:
        s = self._scratch()
        s.env["FAKE_IMPORT"] = "1"
        result = self._push(s, "publish\n")
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        calls = s.stub_log().splitlines()
        installs = [i for i, call in enumerate(calls) if "-m pip install -r" in call]
        first_step = next(i for i, call in enumerate(calls) if "check-changelog" in call)
        self.assertEqual(len(installs), 1, calls)
        self.assertLess(installs[0], first_step, calls)

    def test_unmerged_live_release_stops_before_the_publish_prompt(self) -> None:
        s = self._scratch()
        s.env["FAKE_CHECK_CHANGELOG"] = "1"
        result = self._push(s, "publish\n")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("r2_publish.py check-changelog --changelog-yml", s.stub_log())
        self.assertNotIn("Type publish", result.stdout)
        self.assertNotIn("generate_schema_docs.py", s.stub_log())

    def test_typed_publish_on_origin_main_proceeds(self) -> None:
        s = self._scratch()
        result = self._push(s, "publish\n")
        # The python stub stops the run at the first real step.
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        self.assertIn("Starting Full Sync", result.stdout)
        self.assertIn(s.git("rev-parse", "HEAD"), result.stdout)
        self.assertIn("schema_docs/generate_schema_docs.py", s.stub_log())


class RestoreProdGuardTests(unittest.TestCase):
    def _scratch(self) -> _GitScratch:
        """Commits base, changed (a restore code change) and main (unrelated)."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        s = _GitScratch(Path(tmp.name))
        shutil.copytree(
            _BULK,
            s.repo / "bulk",
            ignore=shutil.ignore_patterns(
                ".venv", ".env", "__pycache__", "changelog", "schema_docs"
            ),
        )
        s.commits["base"] = s.commit("initial")
        s.write("bulk/restore_from_r2.py", "# changed restore code\n")
        s.commits["changed"] = s.commit("change the restore script")
        s.write("README.md", "unrelated change\n")
        s.commits["main"] = s.commit("unrelated change")
        _write_exe(s.repo / "bulk" / ".venv" / "bin" / "python3", _SERVING_STUB)
        _write_exe(s.bin / "fly", _FLY_STUB)
        _write_exe(s.bin / "npm", _NPM_STUB)
        _write_exe(s.bin / "node", _LOGGING_STUB)
        _write_exe(s.bin / "sleep", _LOGGING_STUB)
        s.env.update(
            {
                "FAKE_SECRETS_JSON": json.dumps(
                    [{"Name": "R2_ACCESS_KEY_ID"}, {"Name": "MARIADB_PASSWORD"}]
                ),
                "DB_READY_TIMEOUT_SECS": "30",
                "FAKE_SHA": _PUBLIC_SHA,
                "STUB_SERVING_SCRIPT": str(s.repo / "bulk" / "serving_version.py"),
            }
        )
        return s

    def _restore(
        self, s: _GitScratch, image_ref: str, *args: str
    ) -> subprocess.CompletedProcess[str]:
        env = dict(s.env, FAKE_IMAGE_REF=image_ref)
        return subprocess.run(
            ["bash", "-x", str(s.repo / "bulk" / "restore_prod.sh"), *args],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def _assert_refused_before_scaling(
        self, s: _GitScratch, result: subprocess.CompletedProcess[str]
    ) -> None:
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("fly scale", s.stub_log())
        self.assertNotIn("fly machine run", s.stub_log())
        self.assertNotIn("serving activate", s.stub_log())
        self.assertNotIn("npm ", s.stub_log())

    def _run_lines(self, s: _GitScratch) -> list[str]:
        return [
            line
            for line in s.stub_log().splitlines()
            if line.startswith("fly machine run")
        ]

    def test_outdated_image_refuses(self) -> None:
        s = self._scratch()
        result = self._restore(
            s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['base']}"
        )
        self._assert_refused_before_scaling(s, result)
        self.assertIn("is outdated", result.stderr)
        self.assertNotIn("serving prepare", s.stub_log())
        self.assertIn("bulk/restore_from_r2.py", result.stderr)
        self.assertIn(f"--image-label bulk-{s.commits['main']}", result.stderr)

    def test_unlabeled_image_refuses(self) -> None:
        s = self._scratch()
        result = self._restore(s, "registry.fly.io/pandects-bulk:deployment-01JABCDEF")
        self._assert_refused_before_scaling(s, result)
        self.assertIn("no bulk-<commit> label", result.stderr)

    def test_image_from_unknown_commit_refuses(self) -> None:
        s = self._scratch()
        result = self._restore(s, "registry.fly.io/pandects-bulk:bulk-" + "a" * 40)
        self._assert_refused_before_scaling(s, result)
        self.assertIn("does not have", result.stderr)

    def test_missing_password_secret_refuses(self) -> None:
        s = self._scratch()
        s.env["FAKE_SECRETS_JSON"] = json.dumps([{"Name": "R2_ACCESS_KEY_ID"}])
        result = self._restore(
            s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}"
        )
        self._assert_refused_before_scaling(s, result)
        self.assertIn("no MARIADB_PASSWORD secret", result.stderr)
        self.assertNotIn("serving prepare", s.stub_log())
        self.assertIn("bulk/README.md", result.stderr)

    def test_prepare_must_succeed_and_return_only_a_valid_release_hash(self) -> None:
        for overrides in (
            {"FAKE_PREPARE": "1"},
            {"FAKE_SHA": ""},
            {"FAKE_SHA": "a" * 63},
            {"FAKE_SHA": "B" * 64},
            {"FAKE_SHA": "unexpected\n" + _PUBLIC_SHA},
        ):
            with self.subTest(overrides=overrides):
                s = self._scratch()
                s.env.update(overrides)
                result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
                self._assert_refused_before_scaling(s, result)
                self.assertIn("serving prepare", s.stub_log())

    def test_current_image_proceeds_without_the_password_in_the_machine_config(
        self,
    ) -> None:
        s = self._scratch()
        # The image commit predates an unrelated change on main: still current.
        image = f"registry.fly.io/pandects-bulk:bulk-{s.commits['changed']}@sha256:{'b' * 64}"
        s.env["FAKE_SECRETS_JSON"] = json.dumps([{"name": "MARIADB_PASSWORD"}])
        s.env["MARIADB_PASSWORD"] = "local-shell-password"
        result = self._restore(s, image)
        # The fly stub fails `machine run`, which stops the script after launch.
        self.assertEqual(result.returncode, 9, result.stdout + result.stderr)
        runs = self._run_lines(s)
        self.assertEqual(len(runs), 1)
        self.assertIn(image, runs[0])
        self.assertNotIn("MARIADB_PASSWORD", runs[0])
        self.assertNotIn("local-shell-password", s.stub_log())
        # The script runs under bash -x: the trace must not show the password.
        self.assertNotIn("local-shell-password", result.stdout + result.stderr)
        self.assertIn("is not used", result.stdout)
        self.assertIn("fly scale vm performance-2x", s.stub_log())
        self.assertNotIn("fly scale vm shared-cpu-2x", s.stub_log())
        self.assertRegex(result.stderr, r"Look for restore-[a-f0-9]{32} by name")
        self.assertNotIn("serving activate", s.stub_log())

    def test_unconfirmed_restore_preserves_the_machine_and_db_size(self) -> None:
        for overrides in (
            {"FAKE_MACHINE_STATES": "missing"},
            {"FAKE_MACHINE_STATES": "error"},
            {"RESTORE_TIMEOUT_SECS": "0"},
        ):
            with self.subTest(overrides=overrides):
                s = self._scratch()
                s.env.update(FAKE_RESTORE="yes", **overrides)
                result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
                self.assertNotEqual(result.returncode, 0)
                log = s.stub_log()
                self.assertEqual(log.count("fly machine run"), 1)
                self.assertNotIn("fly machine destroy", log)
                self.assertNotIn("fly scale vm shared-cpu-2x", log)
                self.assertNotIn("serving activate", log)
                self.assertNotIn("npm ", log)
                self.assertIn("Do not repeat the restore or upload", result.stderr)
                self.assertNotIn("abandon", result.stdout + result.stderr)
                if "FAKE_MACHINE_STATES" in overrides:
                    self.assertRegex(result.stderr, r"Look for restore-[a-f0-9]{32} by name")
                    self.assertIn("fly machine list --app pandects-bulk", result.stderr)
                else:
                    self.assertIn("fly logs --app pandects-bulk --machine restore1", result.stderr)

    def test_polling_resumes_if_the_machine_reappears_or_is_still_running(self) -> None:
        # The first lookup gets the ID. After the sequence the stub reports exit 0.
        for state in ("missing", "stopped"):
            with self.subTest(state=state):
                s = self._scratch()
                states = ["started", state] + ["started"] * 7
                s.env.update(FAKE_RESTORE="yes", FAKE_MACHINE_STATES="\n".join(states))
                result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                log = s.stub_log()
                self.assertEqual(log.count("fly machine list --app pandects-bulk"), len(states) + 1)
                self.assertLess(log.rindex("fly machine list"), log.index("fly machine destroy"))
                self.assertLess(log.index("fly machine destroy"), log.index("fly scale vm shared-cpu-2x"))
                self.assertEqual(log.count("serving activate"), 1)

    def test_db_sql_keeps_the_password_off_the_mariadb_command_line(self) -> None:
        script = (_BULK / "restore_prod.sh").read_text()
        match = re.search(r"^db_sql\(\) \{\n(.*?)\n\}", script, re.S | re.M)
        assert match is not None
        self.assertIn("MYSQL_PWD=", match.group(1))
        self.assertNotIn("-p", match.group(1).replace("-upanda", ""))

    def test_capture_follows_verification_and_scale_down(self) -> None:
        s = self._scratch()
        # These are the files already changed by the publish in this checkout.
        s.write("frontend/scripts/published-dumps.json", "[]")
        s.write("bulk/changelog/changelog.yml", "releases: []")
        s.env.update(FAKE_RESTORE="yes", FAKE_CAPTURE="retry")
        result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        log = s.stub_log()
        capture = f"npm --prefix {s.repo}/frontend run capture:insights"
        self.assertEqual(log.count(capture), 2)
        self.assertEqual(log.count("serving prepare"), 1)
        self.assertLess(log.index("serving prepare"), log.index("fly scale vm performance-2x"))
        self.assertIn(f"--env EXPECTED_PUBLIC_SHA256={_PUBLIC_SHA} ", self._run_lines(s)[0])
        attempt = log.split("serving prepare ")[1].splitlines()[0]
        self.assertRegex(attempt, r"^restore-[a-f0-9]{32}$")
        self.assertIn(f"--name {attempt} ", self._run_lines(s)[0])
        activation = f"serving activate {_PUBLIC_SHA} {attempt}"
        self.assertEqual(log.count(activation), 1)
        scale_down = log.index("fly scale vm shared-cpu-2x")
        self.assertLess(log.index("ticking"), scale_down)
        self.assertLess(scale_down, log.index(activation))
        self.assertLess(log.index(activation), log.index(capture))
        self.assertEqual(log.count("fly machine run"), 1)

    def test_failed_activation_reports_only_activation_and_capture_recovery(self) -> None:
        s = self._scratch()
        s.env.update(FAKE_RESTORE="yes", FAKE_ACTIVATE="1")
        result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
        self.assertEqual(result.returncode, 4, result.stdout + result.stderr)
        self.assertIn("Database restore succeeded", result.stderr)
        self.assertIn("Do not repeat the restore or upload", result.stderr)
        attempt = s.stub_log().split("serving prepare ")[1].splitlines()[0]
        self.assertIn(
            f"bulk/.venv/bin/python3 bulk/serving_version.py activate {_PUBLIC_SHA} {attempt} "
            "&& npm --prefix frontend run capture:insights",
            result.stderr,
        )
        self.assertEqual(s.stub_log().count("fly machine run"), 1)
        self.assertEqual(s.stub_log().count("serving activate"), 1)
        self.assertNotIn("npm ", s.stub_log())

    def test_stale_release_header_gets_a_longer_retry(self) -> None:
        s = self._scratch()
        s.env.update(FAKE_RESTORE="yes", FAKE_CAPTURE="stale")
        result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(s.stub_log().count("run capture:insights"), 4)
        self.assertIn("300", s.stub_log().splitlines())
        self.assertEqual(s.stub_log().count("fly machine run"), 1)

    def test_failed_capture_reports_a_successful_restore_and_a_safe_retry(self) -> None:
        s = self._scratch()
        s.env.update(FAKE_RESTORE="yes", FAKE_CAPTURE="1")
        result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}", "--keep-scaled")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertIn("Database restore succeeded", result.stderr)
        self.assertIn("npm --prefix frontend run capture:insights", result.stderr)
        self.assertNotIn("Restore did not complete", result.stdout)
        self.assertEqual(s.stub_log().count("run capture:insights"), 3)
        self.assertEqual(s.stub_log().count("fly machine run"), 1)
        self.assertNotIn("fly scale vm shared-cpu-2x", s.stub_log())

    def test_failed_restore_or_smoke_never_activates_or_captures(self) -> None:
        for overrides in ({"FAKE_SMOKE": "0"}, {"FAKE_EXIT": "7"}, {"FAKE_EXIT": "null"}):
            with self.subTest(overrides=overrides):
                s = self._scratch()
                s.env["FAKE_RESTORE"] = "yes"
                s.env.update(overrides)
                result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("serving prepare", s.stub_log())
                self.assertNotIn("serving activate", s.stub_log())
                self.assertNotIn("npm ", s.stub_log())
                self.assertIn("fly scale vm shared-cpu-2x", s.stub_log())
                claimed = re.search(r"serving prepare (restore-[a-f0-9]{32})", s.stub_log())
                assert claimed is not None
                release = f"serving_version.py abandon {claimed.group(1)} --confirmed-stopped"
                self.assertEqual(release in result.stderr, overrides.get("FAKE_EXIT") != "null")
                if overrides.get("FAKE_EXIT") == "null":
                    self.assertNotIn("fly machine destroy", s.stub_log())
                    self.assertIn("Do not repeat the restore or upload", result.stderr)
                    self.assertNotIn("fix and rerun", result.stdout)
                    self.assertEqual(s.stub_log().splitlines().count("5"), 6)

    def test_alternate_worker_cannot_target_production(self) -> None:
        for overrides in ({"BULK_APP": "test-bulk"}, {"DB_APP": "Pandects-DB", "BULK_APP": "test-bulk"}):
            with self.subTest(overrides=overrides):
                s = self._scratch()
                s.env.update(overrides)
                result = self._restore(s, f"registry.fly.io/test-bulk:bulk-{s.commits['main']}")
                self._assert_refused_before_scaling(s, result)
                self.assertIn("Production restores require BULK_APP=pandects-bulk", result.stderr)
                self.assertEqual(s.stub_log(), "")

    def test_nonproduction_restore_skips_release_marker_and_capture(self) -> None:
        for overrides in ({"DB_APP": "test-db"}, {"DB_APP": "test-db", "BULK_APP": "test-bulk"}):
            with self.subTest(overrides=overrides):
                s = self._scratch()
                s.env.update(FAKE_RESTORE="yes", EXPECTED_PUBLIC_SHA256=_PUBLIC_SHA)
                s.env.update(overrides)
                result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{s.commits['main']}")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("--env MARIADB_HOST=test-db.internal ", self._run_lines(s)[0])
                self.assertIn("--env EXPECTED_PUBLIC_SHA256= ", self._run_lines(s)[0])
                self.assertNotIn("serving ", s.stub_log())
                self.assertNotIn("npm ", s.stub_log())

    def test_capture_preserves_uncommitted_figures(self) -> None:
        s = self._scratch()
        s.write("frontend/client/data/ownership.json", "{}")
        commit = s.commit("add snapshot")
        s.write("frontend/client/data/ownership.json", "local work")
        s.env["FAKE_RESTORE"] = "yes"
        result = self._restore(s, f"registry.fly.io/pandects-bulk:bulk-{commit}")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertIn("Review local changes", result.stderr)
        self.assertNotIn("npm ", s.stub_log())

    def test_image_inputs_match_the_dockerfile(self) -> None:
        dockerfile = (_BULK / "Dockerfile").read_text()
        sources = {"bulk/Dockerfile"}
        for line in dockerfile.splitlines():
            if line.startswith("COPY "):
                sources.update(f"bulk/{name}" for name in line.split()[1:-1])
        script = (_BULK / "restore_prod.sh").read_text()
        match = re.search(r"^BULK_IMAGE_INPUTS=\(\n(.*?)\n\)", script, re.S | re.M)
        assert match is not None
        self.assertEqual(set(match.group(1).split()), sources)


if __name__ == "__main__":
    unittest.main()
