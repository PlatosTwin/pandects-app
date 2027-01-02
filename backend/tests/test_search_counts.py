import unittest
from unittest.mock import MagicMock, patch

from sqlalchemy.orm import Query

from backend.services.search_counts import (
    build_search_count_cache_key,
    cached_exact_query_count,
    exact_query_count,
    search_count_store,
)


def _to_int(value: object, *, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _fake_query(count_value: int) -> MagicMock:
    query = MagicMock(spec=Query)
    ordered = MagicMock(spec=Query)
    query.order_by.return_value = ordered
    ordered.count.return_value = count_value
    return query


class BuildSearchCountCacheKeyTests(unittest.TestCase):
    def test_pagination_and_sort_and_count_mode_do_not_change_key(self):
        # The total depends only on the filter signature, so page/sort/count_mode
        # must map to the same cache entry (that is what lets pages share a count).
        page_one = {
            "page": 1,
            "page_size": 10,
            "sort_by": "year",
            "sort_direction": "asc",
            "count_mode": "auto",
            "include_dump": True,
            "target": ["Acme"],
        }
        deep_page = {
            "page": 9,
            "page_size": 50,
            "sort_by": "target",
            "sort_direction": "desc",
            "count_mode": "exact",
            "include_dump": False,
            "target": ["Acme"],
        }
        self.assertEqual(
            build_search_count_cache_key("sections", page_one),
            build_search_count_cache_key("sections", deep_page),
        )

    def test_changing_a_filter_changes_the_key(self):
        self.assertNotEqual(
            build_search_count_cache_key("sections", {"target": ["Acme"]}),
            build_search_count_cache_key("sections", {"target": ["Other"]}),
        )

    def test_result_presentation_options_do_not_change_key(self):
        base = {"text_query": "material adverse effect", "target": ["Acme"]}
        presented = {
            **base,
            "include_xml": True,
            "include_snippet": True,
            "snippet_focus_terms": ["adverse effect"],
            "snippet_max_chars": 800,
            "metadata": ["deal_type"],
        }
        self.assertEqual(
            build_search_count_cache_key("sections", base),
            build_search_count_cache_key("sections", presented),
        )

    def test_list_filter_order_does_not_change_key(self):
        self.assertEqual(
            build_search_count_cache_key("sections", {"target": ["A", "B"]}),
            build_search_count_cache_key("sections", {"target": ["B", "A"]}),
        )

    def test_scope_separates_otherwise_identical_filters(self):
        args = {"target": ["Acme"]}
        self.assertNotEqual(
            build_search_count_cache_key("agreements_search:direct", args),
            build_search_count_cache_key("agreements_search:clause", args),
        )


class CachedExactQueryCountTests(unittest.TestCase):
    def setUp(self) -> None:
        search_count_store.clear()
        self.addCleanup(search_count_store.clear)

    def _call(self, query: object, cache_key: str | None, now: float) -> int:
        with patch("backend.core.caching.time.time", return_value=now):
            return cached_exact_query_count(query, cache_key=cache_key)

    def test_hit_within_ttl_reuses_value_without_recounting(self):
        query = _fake_query(42)

        self.assertEqual(self._call(query, "k", 1000.0), 42)
        # A recount would now observe a different value; the cache must not.
        query.order_by.return_value.count.return_value = 999
        self.assertEqual(self._call(query, "k", 1050.0), 42)
        self.assertEqual(query.order_by.return_value.count.call_count, 1)

    def test_value_is_recomputed_after_ttl_expiry(self):
        query = _fake_query(42)
        ttl = search_count_store.ttl_seconds

        self.assertEqual(self._call(query, "k", 1000.0), 42)
        query.order_by.return_value.count.return_value = 99
        self.assertEqual(self._call(query, "k", 1000.0 + ttl), 99)

    def test_none_cache_key_always_counts_fresh(self):
        query = _fake_query(7)

        self.assertEqual(self._call(query, None, 0.0), 7)
        self.assertEqual(len(search_count_store), 0)
        query.order_by.return_value.count.return_value = 8
        self.assertEqual(self._call(query, None, 0.0), 8)

    def test_key_is_scoped_to_the_active_dump(self):
        query = _fake_query(5)
        with patch("backend.services.search_counts.current_dump_version_token", return_value="dump-a"):
            self.assertEqual(self._call(query, "k", 0.0), 5)
        query.order_by.return_value.count.return_value = 6
        with patch("backend.services.search_counts.current_dump_version_token", return_value="dump-b"):
            self.assertEqual(self._call(query, "k", 1.0), 6)
        with patch("backend.core.caching.time.time", return_value=2.0):
            self.assertEqual(search_count_store.get("dump-a|k"), 5)
            self.assertEqual(search_count_store.get("dump-b|k"), 6)

    def test_exact_query_count_drops_order_by(self):
        query = _fake_query(5)
        self.assertEqual(exact_query_count(query, _to_int), 5)
        query.order_by.assert_called_once_with(None)


if __name__ == "__main__":
    unittest.main()
