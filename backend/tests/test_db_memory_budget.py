"""The production database's memory budget has to add up.

On 2026-12-21 one signed-in user's keyword search stalled production for 14
minutes: the database machine ran out of memory. The settings in db/fly.toml
looked safe on paper, but the paper budget counted a FULLTEXT query's result
cache as 64M when the server really grew by 105M to 152M, and assumed the
memory came back when the query ended. With glibc's per-thread arenas it did
not: each arena that served such a query kept its own copy (up to 8 arenas per
CPU).

These checks parse db/fly.toml the way flyctl does and redo the sum with the
numbers measured on MariaDB 11.8.2 with the production flags and a
production-sized corpus (see the comments in db/fly.toml). They fail when a
setting is changed, moved or added in a way the measurements do not cover.
"""

import os
import re
import sys
import unittest
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # The local virtualenv runs Python 3.10; CI runs 3.11.
    import tomli as tomllib

os.environ.setdefault("SKIP_MAIN_DB_REFLECTION", "1")

from backend.core.fulltext_slots import DEFAULT_FULLTEXT_SEARCH_SLOTS  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DB_FLY_TOML = _REPO_ROOT / "db" / "fly.toml"
_API_FLY_TOML = _REPO_ROOT / "backend" / "fly.toml"
_MIB = 1024 * 1024

# Measured 2026-12-21. A Fly machine sold as 1024M reports 988M (MemTotal); the
# kernel holds vm.min_free_kbytes (44M) back, and init plus Fly's ssh agent use
# about 45M.
_USABLE_FRACTION = 988 / 1024
_KERNEL_RESERVE_MB = 44
_SYSTEM_PROCESSES_MB = 45
# mariadbd resident memory with the buffer pool warm was 680M at a 448M pool.
_SERVER_BEYOND_POOL_MB = 232
# How much the server grows for each keyword search that runs at the same time,
# per byte of innodb-ft-result-cache-limit. Measured worst cases: searches run
# one at a time 152M at 64M (2.4) and 74M at 32M (2.3); two at once 251M at 64M
# and 120M at 32M (about 1.9 each). The outage phrase alone grows it by 1.65.
# The budget uses the one-at-a-time worst case for every slot. The two-at-once
# runs are weaker evidence: the 32M pairs mostly failed fast and barely
# overlapped, and the 64M pair ran into the test's 900M limit. Before raising
# FULLTEXT_SEARCH_SLOTS above 1, measure pairs again.
_GROWTH_PER_RESULT_CACHE_BYTE = 2.4
# Spare memory the budget must leave for what it does not count: connection
# buffers, temp tables, kernel slab and page tables. The swap in db/fly.toml
# stands behind it.
_REQUIRED_HEADROOM_MB = 50
# The 680M baseline was measured with exactly these server flags, at these
# values or lower. Another flag, or a higher value, needs a new measurement
# (ma_validation_review/outage_20261221 holds the scripts) before it lands here.
_MEASURED_FLAG_CEILINGS_MB: dict[str, float] = {
    "key-buffer-size": 8,
    "innodb-ft-total-cache-size": 64,
}
_MEASURED_FLAG_CEILINGS: dict[str, int] = {
    "max-connections": 60,
    "table-open-cache": 400,
}
_BUDGETED_FLAGS = frozenset({"innodb-buffer-pool-size", "innodb-ft-result-cache-limit"})
_MEMORY_NEUTRAL_FLAGS = frozenset({"datadir"})


def _size_mb(value: object) -> float:
    """A MariaDB size (448M, 1G, bytes) or a Fly memory value (1024, '1gb') in MiB."""
    text = str(value).strip().lower()
    match = re.fullmatch(r"(\d+)\s*(k|kb|m|mb|g|gb)?", text)
    if match is None:
        raise AssertionError(f"unreadable size: {value!r}")
    number = int(match.group(1))
    unit = (match.group(2) or "")[:1]
    if unit == "g":
        return number * 1024.0
    if unit == "m":
        return float(number)
    if unit == "k":
        return number / 1024
    return number / _MIB


def _server_flags(command_line: str) -> dict[str, str]:
    """mariadbd options by name, the last one winning, as the server reads them.

    Accepts `--name=value` and `--name value`, and treats `_` as `-` in names.
    """
    flags: dict[str, str] = {}
    words = command_line.split()
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if not word.startswith("--"):
            raise AssertionError(f"unexpected word in the mariadbd command line: {word!r}")
        name, separator, value = word[2:].partition("=")
        if not separator and index < len(words) and not words[index].startswith("--"):
            value = words[index]
            index += 1
        flags[name.replace("_", "-")] = value
    return flags


class DbMemoryBudgetTests(unittest.TestCase):
    config: dict[str, Any]
    flags: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        with _DB_FLY_TOML.open("rb") as handle:
            cls.config = tomllib.load(handle)
        processes = cls.config["processes"]
        if set(processes) != {"app"}:
            raise AssertionError("the budget covers one process group, [processes] app")
        cls.flags = _server_flags(processes["app"])

    def _machine_mb(self) -> float:
        machines = self.config["vm"]
        self.assertEqual(len(machines), 1, "the budget assumes one [[vm]] section")
        memory = machines[0]["memory"]
        # Fly reads a bare number as megabytes; MariaDB reads one as bytes.
        return float(memory) if str(memory).strip().isdigit() else _size_mb(memory)

    def _fulltext_slots(self) -> int:
        """The most keyword searches the API runs at once, from what the repo sets.

        A Fly secret named FULLTEXT_SEARCH_SLOTS would override this unseen: do
        not set one without redoing the sum below.
        """
        with _API_FLY_TOML.open("rb") as handle:
            api_env = tomllib.load(handle).get("env", {})
        return int(api_env.get("FULLTEXT_SEARCH_SLOTS", DEFAULT_FULLTEXT_SEARCH_SLOTS))

    def test_the_server_uses_one_malloc_arena(self) -> None:
        # Without it the growth below is kept once per arena (up to 8 per CPU),
        # and no budget holds. It must be in [env]: anywhere else in the file it
        # is not an environment variable of the server.
        self.assertEqual(self.config["env"].get("MALLOC_ARENA_MAX"), "1")

    def test_the_machine_has_swap(self) -> None:
        # With no swap, running out of memory stalls the machine instead of
        # slowing it down. flyctl reads swap_size_mb only at the top level of
        # the file; under a [table] it is dropped without a warning.
        self.assertGreaterEqual(int(self.config.get("swap_size_mb", 0)), 256)

    def test_a_stop_asks_the_server_to_shut_down(self) -> None:
        # mariadbd ignores SIGINT, Fly's default stop signal. Top level only,
        # like swap_size_mb.
        self.assertEqual(self.config.get("kill_signal"), "SIGTERM")
        # Long enough for a normal shutdown (about 1 s measured) with room to
        # spare; Fly reads a bare number as seconds.
        timeout = str(self.config.get("kill_timeout", "5")).strip().lower()
        match = re.fullmatch(r"(\d+)\s*(s|m)?", timeout)
        self.assertIsNotNone(match, f"unreadable kill_timeout: {timeout!r}")
        assert match is not None
        seconds = int(match.group(1)) * (60 if match.group(2) == "m" else 1)
        self.assertGreaterEqual(seconds, 15)

    def test_concurrent_fulltext_searches_fit_in_the_machine(self) -> None:
        usable = self._machine_mb() * _USABLE_FRACTION
        pool = _size_mb(self.flags["innodb-buffer-pool-size"])
        result_cache = _size_mb(self.flags["innodb-ft-result-cache-limit"])
        slots = self._fulltext_slots()
        fulltext_peak = slots * result_cache * _GROWTH_PER_RESULT_CACHE_BYTE
        committed = (
            pool
            + _SERVER_BEYOND_POOL_MB
            + fulltext_peak
            + _KERNEL_RESERVE_MB
            + _SYSTEM_PROCESSES_MB
        )
        self.assertLessEqual(
            committed + _REQUIRED_HEADROOM_MB,
            usable,
            f"{pool:.0f}M pool + {_SERVER_BEYOND_POOL_MB}M server + "
            f"{fulltext_peak:.0f}M for {slots} FULLTEXT searches + "
            f"{_KERNEL_RESERVE_MB + _SYSTEM_PROCESSES_MB}M system leaves less than "
            f"{_REQUIRED_HEADROOM_MB}M of {usable:.0f}M. Lower "
            "innodb-ft-result-cache-limit or FULLTEXT_SEARCH_SLOTS, or raise the "
            "machine's memory.",
        )

    def test_the_server_flags_are_the_measured_ones(self) -> None:
        for name, ceiling_mb in _MEASURED_FLAG_CEILINGS_MB.items():
            self.assertLessEqual(_size_mb(self.flags[name]), ceiling_mb, name)
        for name, ceiling in _MEASURED_FLAG_CEILINGS.items():
            self.assertLessEqual(int(self.flags[name]), ceiling, name)
        known = (
            _BUDGETED_FLAGS
            | _MEMORY_NEUTRAL_FLAGS
            | set(_MEASURED_FLAG_CEILINGS_MB)
            | set(_MEASURED_FLAG_CEILINGS)
        )
        self.assertEqual(
            set(self.flags) - known,
            set(),
            "a server flag the memory budget was not measured with; measure the "
            "server's resident memory with it, then add it to this test",
        )


class ServerFlagParsingTests(unittest.TestCase):
    def test_reads_both_spellings_and_keeps_the_last_value(self) -> None:
        flags = _server_flags(
            "--datadir /data/mysql --innodb_ft_result_cache_limit=32M "
            "--innodb-buffer-pool-size 448M --innodb-ft-result-cache-limit=128M"
        )
        self.assertEqual(
            flags,
            {
                "datadir": "/data/mysql",
                "innodb-ft-result-cache-limit": "128M",
                "innodb-buffer-pool-size": "448M",
            },
        )

    def test_reads_mariadb_and_fly_sizes(self) -> None:
        self.assertEqual(_size_mb("448M"), 448)
        self.assertEqual(_size_mb("1G"), 1024)
        self.assertEqual(_size_mb("1gb"), 1024)
        self.assertEqual(_size_mb("512mb"), 512)
        self.assertEqual(_size_mb(str(32 * _MIB)), 32)


if __name__ == "__main__":
    unittest.main()
