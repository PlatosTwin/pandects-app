"""The production database's memory budget has to add up.

On 2026-12-21 one signed-in user's keyword search stalled production for 14
minutes: the database machine ran out of memory. The settings in db/fly.toml
looked safe on paper, but the paper budget counted a FULLTEXT query's result
cache as 64M when the server really grew by 105M, and assumed the memory came
back when the query ended. With glibc's per-thread arenas it never did, and
every connection that ran such a query kept its own copy.

These checks read db/fly.toml and redo the sum with the numbers measured on
MariaDB 11.8.2 with the production flags and a production-sized corpus (see
the comments in db/fly.toml). They fail when a setting is changed in a way that
lets FULLTEXT searches exhaust the machine again.
"""

import os
import re
import unittest
from pathlib import Path

os.environ.setdefault("SKIP_MAIN_DB_REFLECTION", "1")

from backend.core.fulltext_slots import DEFAULT_FULLTEXT_SEARCH_SLOTS  # noqa: E402

_DB_FLY_TOML = Path(__file__).resolve().parents[2] / "db" / "fly.toml"
_MIB = 1024 * 1024

# Measured 2026-12-21. A Fly machine sold as 1024M reports 988M (MemTotal); the
# kernel holds vm.min_free_kbytes (44M) back, and init plus Fly's ssh agent use
# about 45M.
_USABLE_FRACTION = 988 / 1024
_KERNEL_RESERVE_MB = 44
_SYSTEM_PROCESSES_MB = 45
# mariadbd resident memory with the buffer pool warm was 680M at a 448M pool.
_SERVER_BEYOND_POOL_MB = 232
# One FULLTEXT query on common words grew the server by 105M at a 64M result
# cache, 55M at 32M and 30M at 16M.
_GROWTH_PER_RESULT_CACHE_BYTE = 1.7
# Spare memory the budget must leave for connection buffers and temp tables.
_REQUIRED_HEADROOM_MB = 100


def _size_mb(value: str) -> float:
    match = re.fullmatch(r"(\d+)([KMG]?)", value.strip(), flags=re.IGNORECASE)
    if match is None:
        raise AssertionError(f"unreadable size: {value!r}")
    number = int(match.group(1))
    unit = match.group(2).upper()
    if unit == "G":
        return number * 1024
    if unit == "M":
        return float(number)
    if unit == "K":
        return number / 1024
    return number / _MIB


def _setting(text: str, name: str) -> str | None:
    """The value of a top-level or table key in fly.toml, without its quotes.

    A line-based read, not a TOML parser: the local virtualenv runs Python 3.10,
    which has no tomllib. Comment lines never match (the key must start the line).
    """
    match = re.search(rf"^\s*{re.escape(name)}\s*=\s*(.+?)\s*$", text, flags=re.MULTILINE)
    return match.group(1).strip("'\"") if match else None


class DbMemoryBudgetTests(unittest.TestCase):
    text: str
    flags: dict[str, str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = _DB_FLY_TOML.read_text(encoding="utf-8")
        # `app` is both the Fly app name (top level) and, under [processes], the
        # mariadbd command line; the command line is the one that starts with a flag.
        command_lines = re.findall(r"^\s*app\s*=\s*'(--[^']*)'\s*$", cls.text, flags=re.MULTILINE)
        if len(command_lines) != 1:
            raise AssertionError("db/fly.toml must hold exactly one mariadbd command line")
        server_flags = command_lines[0]
        cls.flags = {}
        for flag in server_flags.split():
            if flag.startswith("--") and "=" in flag:
                name, value = flag[2:].split("=", 1)
                cls.flags[name] = value

    def _machine_mb(self) -> int:
        memory = _setting(self.text, "memory")
        if memory is None:
            raise AssertionError("db/fly.toml has no [[vm]] memory setting")
        return int(_size_mb(memory)) if not memory.isdigit() else int(memory)

    def test_the_server_uses_one_malloc_arena(self) -> None:
        # Without it the growth below is kept once per connection that ever ran
        # a FULLTEXT query, and no budget holds.
        self.assertEqual(_setting(self.text, "MALLOC_ARENA_MAX"), "1")

    def test_concurrent_fulltext_searches_fit_in_the_machine(self) -> None:
        usable = self._machine_mb() * _USABLE_FRACTION
        pool = _size_mb(self.flags["innodb-buffer-pool-size"])
        result_cache = _size_mb(self.flags["innodb-ft-result-cache-limit"])
        fulltext_peak = (
            DEFAULT_FULLTEXT_SEARCH_SLOTS * result_cache * _GROWTH_PER_RESULT_CACHE_BYTE
        )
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
            f"{fulltext_peak:.0f}M for {DEFAULT_FULLTEXT_SEARCH_SLOTS} FULLTEXT searches + "
            f"{_KERNEL_RESERVE_MB + _SYSTEM_PROCESSES_MB}M system leaves less than "
            f"{_REQUIRED_HEADROOM_MB}M of {usable:.0f}M. Lower "
            "innodb-ft-result-cache-limit or FULLTEXT_SEARCH_SLOTS, or raise the "
            "machine's memory.",
        )

    def test_the_machine_has_swap(self) -> None:
        # With no swap, running out of memory stalls the machine instead of
        # slowing it down.
        self.assertGreaterEqual(int(_setting(self.text, "swap_size_mb") or 0), 256)


if __name__ == "__main__":
    unittest.main()
