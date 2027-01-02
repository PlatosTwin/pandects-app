"""Counts over the whole corpus: one build per release, and nobody waits long for it."""

import unittest
from threading import Event, Thread
from typing import Any
from unittest.mock import MagicMock, patch

from flask import g
from sqlalchemy.exc import OperationalError

from backend.core import fulltext_slots
from backend.core.fulltext_slots import FulltextSearchBusy, count_slot
from backend.services import release_counts as counts_module
from backend.services.release_counts import known_release_counts, release_counts
from backend.tests.support.main_dataset import MainRoutesTestCase
from backend.tests.test_fulltext_slots import _FakeEngine


class ReleaseCountTests(MainRoutesTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._serve("a")
        counts_module.clear_release_counts()
        self.addCleanup(counts_module.clear_release_counts)
        self.enterContext(patch.object(counts_module, "_REQUEST_WAIT_SECONDS", 0.05))

    def _serve(self, release: str | None) -> None:
        version = {"hash": release * 64, "dump_ts": f"release-{release}"} if release else None
        self.enterContext(patch("backend.services.dumps.fetch_latest_dump_version", return_value=version))

    def _request(self) -> Any:
        context = self.app.test_request_context("/v1/sections")
        self.enterContext(context)
        self.app.preprocess_request()
        return context

    def test_a_value_stays_until_the_next_release(self) -> None:
        built: list[int] = []

        def build() -> list[int]:
            built.append(len(built))
            return [len(built)]

        with patch("backend.core.caching.time.time", return_value=0.0) as clock:
            self._request()
            self.assertIsNone(known_release_counts("n"))
            self.assertEqual(release_counts("n", build), [1])
            clock.return_value = 10.0**7
            self.assertEqual(release_counts("n", build), [1])
            self.assertEqual(known_release_counts("n"), [1])
        self._serve("b")
        self._request()
        self.assertIsNone(known_release_counts("n"))
        self.assertEqual(release_counts("n", build), [2])

    def test_a_request_does_not_wait_for_a_build_of_another_thread(self) -> None:
        building, finish = Event(), Event()
        route = "backend.services.taxonomy_service._ineligible_agreements_with_sections"

        def slow() -> list[str]:
            building.set()
            _ = finish.wait(10)
            return []

        with patch(route, side_effect=slow) as build:
            first = Thread(target=lambda: self.app.test_client().get("/v1/taxonomy/counts"))
            first.start()
            self.addCleanup(first.join)
            self.addCleanup(finish.set)
            self.assertTrue(building.wait(10))
            busy = self.client.get("/v1/taxonomy/counts")
            self.assertEqual(busy.status_code, 503)
            self.assertEqual(busy.headers["Retry-After"], "5")
            self.assertNotIn("public", busy.headers.get("Cache-Control", ""))
            # Only the counts are slow. The tree does not wait for them.
            self.assertEqual(self.client.get("/v1/taxonomy").status_code, 200)
            finish.set()
            first.join(10)
            self.assertEqual(self.client.get("/v1/taxonomy/counts").status_code, 200)
            build.assert_called_once()

    def test_one_request_builds_at_a_time_while_the_release_is_unknown(self) -> None:
        self._serve(None)
        building, finish = Event(), Event()

        def slow() -> list[str]:
            building.set()
            _ = finish.wait(10)
            return []

        route = "backend.services.taxonomy_service._ineligible_agreements_with_sections"
        with patch(route, side_effect=slow) as build:
            first = Thread(target=lambda: self.app.test_client().get("/v1/taxonomy/counts"))
            first.start()
            self.addCleanup(first.join)
            self.addCleanup(finish.set)
            self.assertTrue(building.wait(10))
            busy = self.client.get("/v1/taxonomy/counts")
            self.assertEqual(busy.status_code, 503)
            self.assertEqual(busy.headers["Retry-After"], "5")
            build.assert_called_once()
            finish.set()
            first.join(10)
            # The data can change before the next request, so nobody shares the counts.
            later = self.client.get("/v1/taxonomy/counts")
            self.assertEqual(later.status_code, 200)
            self.assertEqual(later.headers["Cache-Control"], "no-store")
            self.assertEqual(build.call_count, 2)

    def test_a_request_builds_once_while_the_release_is_unknown(self) -> None:
        self._serve(None)
        self._request()
        build = MagicMock(return_value={"a": 1})
        for _ in range(2):
            self.assertEqual(release_counts("n", build), {"a": 1})
        build.assert_called_once()
        self.assertIsNone(known_release_counts("n"))

    def test_the_warming_thread_waits_for_a_request_that_builds(self) -> None:
        building, finish = Event(), Event()
        found: list[object] = []

        def slow() -> dict[str, int]:
            building.set()
            _ = finish.wait(10)
            return {"a": 1}

        def request_build() -> None:
            with self.app.test_request_context("/v1/sections"):
                self.app.preprocess_request()
                _ = release_counts("n", slow)

        def warm() -> None:
            found.append(release_counts("n", lambda: self.fail("built twice")))

        with self.app.test_request_context("/v1/sections"):
            self.app.preprocess_request()
            dump_version = g.dump_version
        first = Thread(target=request_build)
        second = Thread(target=counts_module._Warmer()._run, args=(self.app, (warm,), dump_version))
        first.start()
        self.assertTrue(building.wait(10))
        second.start()
        second.join(0.3)  # Longer than a request waits.
        self.assertTrue(second.is_alive())
        finish.set()
        first.join(10)
        second.join(10)
        self.assertEqual(found, [{"a": 1}])

    def test_a_failed_build_is_not_repeated_at_once(self) -> None:
        self._request()
        failures: list[str] = []

        def build() -> dict[str, int]:
            failures.append("x")
            raise OperationalError("SELECT 1", {}, Exception(1969, "max_statement_time exceeded"))

        with patch("backend.core.caching.time.time", return_value=0.0) as clock:
            with self.assertRaises(OperationalError):
                _ = release_counts("n", build)
            with self.assertRaises(FulltextSearchBusy):
                _ = release_counts("n", build)
            self.assertEqual(len(failures), 1)
            clock.return_value = 61.0
            self.assertEqual(release_counts("n", lambda: {"a": 1}), {"a": 1})

    def test_one_worker_builds_at_a_time(self) -> None:
        held: set[str] = set()
        engine = _FakeEngine(held)
        with count_slot(engine, 0):
            self.assertEqual(held, {"pandects:default:counts:0"})
            # The server frees the lock of a machine that Fly suspends in the middle of a build.
            self.assertEqual(engine.conns[0].statements[-1], "SET SESSION wait_timeout = 180")
            with self.assertRaises(FulltextSearchBusy) as busy, count_slot(_FakeEngine(held), 0):
                pass
        self.assertEqual(busy.exception.description, fulltext_slots.COUNTS_BUSY_MESSAGE)
        self.assertEqual(held, set())
        # The pool keeps the connection.
        self.assertEqual(engine.conns[0].statements[-1], "SET SESSION wait_timeout = @@GLOBAL.wait_timeout")

    def test_the_first_request_of_a_worker_builds_every_count_in_one_thread(self) -> None:
        threads: list[Thread] = []

        class Recorded(Thread):
            def start(self) -> None:
                threads.append(self)
                super().start()

        self.enterContext(patch.object(counts_module, "_warmer", counts_module._Warmer()))
        self.enterContext(patch.object(counts_module.threading, "Thread", Recorded))
        # A script or a test has no visitors, so it builds only what it asks for.
        self.assertEqual(self.client.get("/v1/taxonomy").status_code, 200)
        self.assertEqual(threads, [])
        worker = {"gunicorn.socket": MagicMock()}
        for _ in range(2):
            # Like a server, a buffered request closes its answer, which ends the send.
            answer = self.client.get("/v1/taxonomy", environ_overrides=worker, buffered=True)
            self.assertEqual(answer.status_code, 200)
        thread, = threads
        thread.join(20)
        self.assertTrue(thread.daemon)
        self._request()
        for name in (
            "sections_per_agreement", "taxonomy_section_counts",
            "tax_clauses_per_agreement", "tax_clause_taxonomy_clause_counts",
        ):
            with self.subTest(name=name):
                self.assertIsNotNone(known_release_counts(name))

    def test_a_later_request_warms_again_after_a_failure(self) -> None:
        warmer = counts_module._Warmer()
        runs: list[str] = []

        def fail() -> None:
            runs.append("x")
            raise ValueError

        self.enterContext(patch.object(counts_module, "_FAILURE_SECONDS", 0))
        with self.app.test_request_context("/v1/sections", environ_overrides={"gunicorn.socket": MagicMock()}):
            self.app.preprocess_request()
            for expected in (1, 2):
                with self.assertLogs(counts_module.logger, "WARNING"):
                    before = set(counts_module.threading.enumerate())
                    warmer.start(self.app, (fail,))
                    for thread in set(counts_module.threading.enumerate()) - before:
                        thread.join(10)
                self.assertEqual(len(runs), expected)


if __name__ == "__main__":
    unittest.main()
