import unittest
from unittest.mock import patch

from flask import Flask, g

from backend.core.caching import TtlStore, clear_all_ttl_caches, current_dump_version_token, ttl_cached


class TtlCachedTests(unittest.TestCase):
    def test_unverified_requests_reuse_only_their_own_results_and_preserve_a_warm_release(self):
        app = Flask(__name__)
        calls: list[str] = []

        @ttl_cached(60, max_keys=1, require_dump=True)
        def payload(version: str) -> int:
            calls.append(version)
            return len(calls)

        for marker, expected in (("a", 1), (None, 2), (None, 3), ("a", 1), ("b", 4)):
            with app.test_request_context():
                g.dump_version = {"hash": marker} if marker else None
                self.assertEqual(payload(current_dump_version_token()), expected)
                self.assertEqual(payload(current_dump_version_token()), expected)
        self.assertEqual(calls, ["a", "none", "none", "b"])

    def test_caches_until_ttl_expires(self) -> None:
        calls: list[int] = []

        @ttl_cached(10)
        def payload() -> dict[str, int]:
            calls.append(1)
            return {"n": len(calls)}

        with patch("backend.core.caching.time.time", return_value=100.0):
            self.assertEqual(payload(), {"n": 1})
            self.assertEqual(payload(), {"n": 1})
        with patch("backend.core.caching.time.time", return_value=109.9):
            self.assertEqual(payload(), {"n": 1})
        with patch("backend.core.caching.time.time", return_value=110.0):
            self.assertEqual(payload(), {"n": 2})
        self.assertEqual(len(calls), 2)

    def test_keyed_variants_are_independent_and_bounded(self) -> None:
        calls: list[str] = []

        @ttl_cached(60, key=lambda field, *, limit: (field, limit), max_keys=2)
        def values(field: str, *, limit: int) -> list[str]:
            calls.append(field)
            return [field] * limit

        with patch("backend.core.caching.time.time", return_value=1.0):
            self.assertEqual(values("a", limit=1), ["a"])
            self.assertEqual(values("a", limit=1), ["a"])
        with patch("backend.core.caching.time.time", return_value=2.0):
            self.assertEqual(values("b", limit=2), ["b", "b"])
        with patch("backend.core.caching.time.time", return_value=3.0):
            _ = values("c", limit=1)
        self.assertEqual(calls, ["a", "b", "c"])
        # Oldest entry ("a") was evicted to stay within max_keys.
        self.assertEqual(values.cache_len(), 2)
        with patch("backend.core.caching.time.time", return_value=4.0):
            _ = values("a", limit=1)
        self.assertEqual(calls, ["a", "b", "c", "a"])

    def test_cache_clear_and_cache_set(self) -> None:
        calls: list[int] = []

        @ttl_cached(60)
        def payload() -> int:
            calls.append(1)
            return len(calls)

        self.assertEqual(payload(), 1)
        payload.cache_clear()
        self.assertEqual(payload(), 2)
        payload.cache_set(99)
        self.assertEqual(payload(), 99)
        clear_all_ttl_caches()
        self.assertEqual(payload(), 3)

    def test_bypassed_under_testing_unless_opted_in(self) -> None:
        calls: list[int] = []

        @ttl_cached(60)
        def payload() -> int:
            calls.append(1)
            return len(calls)

        app = Flask(__name__)
        app.testing = True
        with app.app_context():
            self.assertEqual(payload(), 1)
            self.assertEqual(payload(), 2)
            self.assertEqual(payload.cache_len(), 0)
            app.config["TTL_CACHE_IN_TESTS"] = True
            self.assertEqual(payload(), 3)
            self.assertEqual(payload(), 3)

    def test_retry_none_after_serves_stale_value_and_backs_off(self) -> None:
        results: list[str | None] = ["v1", None, None, "v2"]
        calls: list[int] = []

        @ttl_cached(10, retry_none_after=5)
        def fetch() -> str | None:
            calls.append(1)
            return results[len(calls) - 1]

        with patch("backend.core.caching.time.time", return_value=0.0):
            self.assertEqual(fetch(), "v1")
        # Expired; the upstream fails, so the stale value is served.
        with patch("backend.core.caching.time.time", return_value=20.0):
            self.assertEqual(fetch(), "v1")
        # Within the failure back-off: no new upstream call.
        with patch("backend.core.caching.time.time", return_value=24.0):
            self.assertEqual(fetch(), "v1")
        self.assertEqual(len(calls), 2)
        with patch("backend.core.caching.time.time", return_value=25.0):
            self.assertEqual(fetch(), "v1")
        with patch("backend.core.caching.time.time", return_value=31.0):
            self.assertEqual(fetch(), "v2")
        self.assertEqual(len(calls), 4)

    def test_retry_none_after_without_prior_value_returns_none(self) -> None:
        calls: list[int] = []

        @ttl_cached(10, retry_none_after=5)
        def fetch() -> str | None:
            calls.append(1)
            return None

        with patch("backend.core.caching.time.time", return_value=0.0):
            self.assertIsNone(fetch())
            self.assertIsNone(fetch())
        self.assertEqual(len(calls), 1)


class TtlStoreTests(unittest.TestCase):
    def test_value_is_fresh_until_ttl_expires(self) -> None:
        store: TtlStore[str, int] = TtlStore(ttl_seconds=10, max_keys=4)
        with patch("backend.core.caching.time.time", return_value=100.0):
            self.assertIsNone(store.get("k"))
            store.set("k", 1)
        with patch("backend.core.caching.time.time", return_value=109.9):
            self.assertEqual(store.get("k"), 1)
        with patch("backend.core.caching.time.time", return_value=110.0):
            self.assertIsNone(store.get("k"))

    def test_set_drops_expired_then_oldest_entries(self) -> None:
        store: TtlStore[str, int] = TtlStore(ttl_seconds=10, max_keys=3)
        for stamp, key in ((0.0, "a"), (5.0, "b"), (6.0, "c")):
            with patch("backend.core.caching.time.time", return_value=stamp):
                store.set(key, int(stamp))
        # "a" has expired at 12.0, so adding "d" keeps "b" and "c".
        with patch("backend.core.caching.time.time", return_value=12.0):
            store.set("d", 12)
            self.assertEqual(len(store), 3)
            self.assertIsNone(store.get("a"))
            # Full with nothing expired: the oldest ("b") goes.
            store.set("e", 12)
            self.assertEqual(len(store), 3)
            self.assertIsNone(store.get("b"))
            self.assertEqual([store.get(k) for k in ("c", "d", "e")], [6, 12, 12])
            # Setting a key already present replaces it without evicting another.
            store.set("c", 7)
            self.assertEqual([store.get(k) for k in ("c", "d", "e")], [7, 12, 12])

    def test_stays_active_under_testing_and_is_cleared_with_the_ttl_caches(self) -> None:
        store: TtlStore[str, int] = TtlStore(ttl_seconds=60, max_keys=4)
        app = Flask(__name__)
        app.testing = True
        with app.app_context():
            store.set("k", 1)
            self.assertEqual(store.get("k"), 1)
        clear_all_ttl_caches()
        self.assertEqual(len(store), 0)


if __name__ == "__main__":
    unittest.main()
