"""A client that sends slowly cannot hold every thread."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from flask import Flask, request

from backend.core import request_body

_REPO_ROOT = Path(__file__).resolve().parents[2]


def small_app() -> Flask:
    """The server process of the test below runs this app."""
    request_body.BODY_SECONDS = float(os.environ.get("TEST_BODY_SECONDS", "10"))
    app = Flask(__name__)
    _ = app.before_request(request_body.read_request_body)
    _ = app.add_url_rule("/", "size", lambda: str(len(request.get_data())), methods=["GET", "POST"])
    return app


class BodyReadLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = small_app().test_client()
        self.addCleanup(request_body._reads.clear)

    def _post(self, address: str) -> int:
        return self.client.post("/", data=b"x", environ_base={"REMOTE_ADDR": address}).status_code

    def test_reads_are_limited_for_each_caller_and_in_total(self) -> None:
        # These reads started long ago, so nobody waits for them.
        request_body._reads[:] = [("198.51.100.1", 0.0)] * 2
        self.assertEqual(self._post("198.51.100.1"), 503)
        self.assertEqual(self._post("198.51.100.2"), 200)
        request_body._reads.append(("198.51.100.3", 0.0))
        self.assertEqual(self._post("198.51.100.2"), 503)
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_each_read_gives_its_place_back(self) -> None:
        for _ in range(5):
            self.assertEqual(self._post("198.51.100.1"), 200)
        with patch.object(request_body, "READS_PER_CALLER", 1):
            self.client.application.config["MAX_CONTENT_LENGTH"] = 0
            for _ in range(3):
                self.assertEqual(self._post("198.51.100.1"), 413)
        self.assertEqual(request_body._reads, [])

    def test_a_request_waits_for_the_quick_reads_before_it(self) -> None:
        reads = [request_body._start_read("198.51.100.1") for _ in range(2)]
        assert reads[0] is not None
        timer = threading.Timer(0.1, request_body._end_read, (reads[0],))
        timer.start()
        self.addCleanup(timer.join)
        self.assertEqual(self._post("198.51.100.1"), 200)

    def test_nobody_waits_long_for_a_read_that_turns_out_slow(self) -> None:
        for _ in range(2):
            self.assertIsNotNone(request_body._start_read("198.51.100.1"))
        started = time.monotonic()
        self.assertEqual([self._post("198.51.100.1") for _ in range(5)], [503] * 5)
        self.assertLess(time.monotonic() - started, 0.9)


class RealServerTests(unittest.TestCase):
    def setUp(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.server = subprocess.Popen(
            [
                sys.executable, "-m", "gunicorn", "--bind", f"127.0.0.1:{self.port}",
                "--workers", "1", "--threads", "4", "backend.tests.test_slow_clients:small_app()",
            ],
            cwd=_REPO_ROOT,
            env={**os.environ, "TEST_BODY_SECONDS": "2"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.server.wait, 15)
        self.addCleanup(self.server.terminate)
        deadline = time.monotonic() + 20
        while True:
            try:
                self._connect().close()
                return
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)

    def _connect(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=10)

    def test_the_server_answers_while_clients_send_slowly(self) -> None:
        with self._connect() as first:
            # The port opens before the server can answer. That start must not count below.
            first.sendall(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            self.assertIn(b" 200 ", first.recv(1000))
        with ExitStack() as stack:
            slow = [stack.enter_context(self._connect()) for _ in range(12)]
            for sock in slow:
                sock.sendall(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\nx")
            done = threading.Event()
            stack.callback(done.set)

            def drip() -> None:
                while not done.wait(0.2):
                    for sock in slow:
                        try:
                            sock.sendall(b"x")
                        except OSError:
                            pass

            threading.Thread(target=drip, daemon=True).start()
            started = time.monotonic()
            with self._connect() as quick:
                quick.sendall(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                self.assertIn(b" 200 ", quick.recv(1000))
            self.assertLess(time.monotonic() - started, 1.5)

    def test_a_body_that_takes_too_long_is_refused(self) -> None:
        with self._connect() as sock:
            sock.sendall(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\nx")
            self.assertIn(b" 408 ", sock.recv(1000))
