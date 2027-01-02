"""A client that sends or receives slowly cannot hold every thread."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

from flask import Flask, Response, request

from backend.core import request_body
from backend.tests.support.main_dataset import MainRoutesTestCase

_REPO_ROOT = Path(__file__).resolve().parents[2]
# More than the buffers of a local connection hold, so the server waits for the client.
_LARGE_ANSWER = b"x" * 16_000_000


def small_app() -> Flask:
    """The server process of the tests below runs this app."""
    request_body.BODY_SECONDS = float(os.environ.get("TEST_BODY_SECONDS", "10"))
    app = Flask(__name__)
    _ = app.before_request(request_body.read_request_body)
    _ = app.add_url_rule("/", "size", lambda: str(len(request.get_data())), methods=["GET", "POST"])
    _ = app.add_url_rule("/large", "large", lambda: _LARGE_ANSWER)
    # gunicorn writes an answer without a body after it has asked for the last chunk.
    _ = app.add_url_rule("/empty", "empty", lambda: Response(status=204, headers={"X-Large": _LARGE_ANSWER.decode()}))
    request_body.limit_slow_sends(app)
    return app


class TransferLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = small_app().test_client()
        self.addCleanup(request_body._places.clear)

    def _post(self, address: str) -> int:
        return self.client.post("/", data=b"x", environ_base={"REMOTE_ADDR": address}).status_code

    def _hold(self, address: str, *, how: int = socket.SHUT_RD, started: float = 0.0) -> request_body._Transfer:
        """A transfer that started long ago, unless the test says otherwise."""
        transfer = request_body._Transfer(address, MagicMock(), how, started)
        request_body._places.append(transfer)
        return transfer

    def test_a_caller_at_its_limit_is_refused_and_ends_no_other_read(self) -> None:
        reads = [self._hold(address) for address in ("198.51.100.1", "198.51.100.1", "198.51.100.3")]
        self.assertEqual(self._post("198.51.100.1"), 503)
        self.assertEqual(request_body._places, reads)
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_a_new_caller_gets_the_place_of_the_caller_that_holds_most(self) -> None:
        single = self._hold("198.51.100.3", started=-9.0)
        older, newer = (self._hold("198.51.100.1", started=started) for started in (1.0, 2.0))
        self.assertEqual(self._post("198.51.100.2"), 200)
        self.assertEqual(request_body._places, [single, newer])
        cast(MagicMock, older.sock).shutdown.assert_called_once_with(socket.SHUT_RD)
        self.assertEqual(getattr(older.error, "code", None), 503)

    def test_a_read_that_lost_its_place_does_not_reach_the_route(self) -> None:
        def lose_place(_request: object) -> bytes:
            request_body._end(request_body._places[0], request_body.TooManySlowClients(retry_after=1))
            return b"half"

        with patch("flask.Request.get_data", lose_place):
            answer = self.client.post("/", data=b"whole")
        self.assertEqual(answer.status_code, 503)
        self.assertEqual(answer.headers["Retry-After"], "1")

    def test_each_read_gives_its_place_back(self) -> None:
        for _ in range(5):
            self.assertEqual(self._post("198.51.100.1"), 200)
        with patch.object(request_body, "READS_PER_CALLER", 1):
            self.client.application.config["MAX_CONTENT_LENGTH"] = 0
            for _ in range(3):
                self.assertEqual(self._post("198.51.100.1"), 413)
        self.assertEqual(request_body._places, [])

    def test_a_request_waits_for_the_quick_reads_before_it(self) -> None:
        reads = [request_body._start_read("198.51.100.1", None) for _ in range(2)]
        assert reads[0] is not None
        timer = threading.Timer(0.1, request_body._finish, (reads[0],))
        timer.start()
        self.addCleanup(timer.join)
        self.assertEqual(self._post("198.51.100.1"), 200)

    def test_nobody_waits_long_for_a_read_that_turns_out_slow(self) -> None:
        for _ in range(2):
            self.assertIsNotNone(request_body._start_read("198.51.100.1", None))
        started = time.monotonic()
        self.assertEqual([self._post("198.51.100.1") for _ in range(5)], [503] * 5)
        self.assertLess(time.monotonic() - started, 0.9)

    def test_a_new_read_can_take_the_place_of_a_slow_send(self) -> None:
        older, newer = (self._hold("198.51.100.1", how=socket.SHUT_RDWR, started=started) for started in (1.0, 2.0))
        honest = self._hold("198.51.100.3", started=0.5)
        self.assertEqual(self._post("198.51.100.2"), 200)
        self.assertEqual(request_body._places, [newer, honest])
        cast(MagicMock, older.sock).shutdown.assert_called_once_with(socket.SHUT_RDWR)

    def _wait_for_places(self, count: int) -> None:
        deadline = time.monotonic() + 10
        while len(request_body._places) != count and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(request_body._places), count)

    def test_only_a_slow_send_takes_a_place(self) -> None:
        sock = MagicMock()
        with patch.object(request_body, "QUICK_SEND_SECONDS", 0.05):
            answer = request_body._LimitedAnswer([b"a", b"b"], "198.51.100.1", sock)
            _ = next(answer)
            self.assertEqual(request_body._places, [])
            self._wait_for_places(1)
            _ = next(answer)
            self.assertEqual(request_body._places, [])
            # The server writes the end of the answer after the last chunk.
            self.assertEqual(list(answer), [])
            self._wait_for_places(1)
            answer.close()
            self.assertEqual(request_body._places, [])
        sock.shutdown.assert_not_called()

    def test_all_parts_of_an_answer_share_one_time_limit(self) -> None:
        sock = MagicMock()
        with (
            patch.object(request_body, "QUICK_SEND_SECONDS", 0.05),
            patch.object(request_body, "RESPONSE_SECONDS", 0.5),
        ):
            answer = request_body._LimitedAnswer([b"x"] * 4, "198.51.100.1", sock)
            for _part in answer:
                time.sleep(0.2)
            answer.close()
        sock.shutdown.assert_called_with(socket.SHUT_RDWR)

    def test_too_many_slow_sends_have_some_time_to_finish(self) -> None:
        sends = [
            request_body._Transfer(f"198.51.100.{i}", MagicMock(), socket.SHUT_RDWR, time.monotonic() + i / 1000)
            for i in range(3)
        ]
        with patch.object(request_body, "SAFE_SEND_SECONDS", 0.5):
            threads = [threading.Thread(target=request_body._give_place_to_send, args=(send, 10)) for send in sends]
            for send, thread in zip(sends, threads, strict=True):
                self.addCleanup(request_body._finish, send)
                thread.start()
            self._wait_for_places(3)
            self._wait_for_places(2)
            self.assertGreaterEqual(time.monotonic() - sends[0].started, 0.5)
            for thread in threads:
                thread.join(10)
        self.assertCountEqual(request_body._places, sends[1:])

    def test_slow_sends_end_the_oldest_of_the_caller_that_holds_most(self) -> None:
        for held, ended in (
            # Two slow sends are allowed.
            ([("198.51.100.1", socket.SHUT_RDWR)], None),
            ([("198.51.100.3", socket.SHUT_RDWR), ("198.51.100.1", socket.SHUT_RDWR)], 1),
            # With reads in all other places, no thread would be free.
            ([("198.51.100.3", socket.SHUT_RD), ("198.51.100.2", socket.SHUT_RD), ("198.51.100.2", socket.SHUT_RD)], 1),
        ):
            with self.subTest(held=held):
                request_body._places.clear()
                places = [self._hold(address, how=how, started=i) for i, (address, how) in enumerate(held)]
                send = request_body._Transfer("198.51.100.1", MagicMock(), socket.SHUT_RDWR)
                self.addCleanup(request_body._finish, send)
                request_body._give_place_to_send(send, 10)
                expected = [place for i, place in enumerate(places) if i != ended]
                self.assertEqual(request_body._places, [*expected, send])
                if ended is not None:
                    cast(MagicMock, places[ended].sock).shutdown.assert_called_once_with(held[ended][1])

    def test_a_send_that_has_just_finished_takes_no_place(self) -> None:
        send = request_body._Transfer("198.51.100.1", MagicMock(), socket.SHUT_RDWR)
        request_body._finish(send)
        request_body._give_place_to_send(send, 10)
        request_body._end(send)
        self.assertEqual(request_body._places, [])
        cast(MagicMock, send.sock).shutdown.assert_not_called()


    def test_no_write_of_the_server_can_wait_forever(self) -> None:
        server, client = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        with patch.object(request_body, "RESPONSE_SECONDS", 1.0):
            self.client.get("/", environ_overrides={"gunicorn.socket": server}).close()
        # gunicorn does this before it reads the next request of the connection.
        server.setblocking(True)
        timer = threading.Timer(10, server.shutdown, (socket.SHUT_RDWR,))
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(BlockingIOError):
            server.sendall(_LARGE_ANSWER)


class AppTests(MainRoutesTestCase):
    def test_the_app_limits_the_sends_of_each_caller(self) -> None:
        sock = MagicMock()
        with patch.object(request_body, "_LimitedAnswer", return_value=iter([b"ok"])) as limited:
            answer = self.client.get("/healthz", environ_overrides={"gunicorn.socket": sock})
        self.assertEqual(answer.data, b"ok")
        limited.assert_called_once()
        self.assertEqual(limited.call_args.args[1:], ("127.0.0.1", sock))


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
                # The port opens before the server can answer. That start must not count in a test.
                self.assertEqual(self._request("GET"), 200)
                return
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)

    def _connect(self, source: str = "127.0.0.1", *, receive_buffer: int | None = None) -> socket.socket:
        sock = socket.socket()
        sock.settimeout(10)
        if receive_buffer is not None:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, receive_buffer)
        sock.bind((source, 0))
        try:
            sock.connect(("127.0.0.1", self.port))
        except OSError:
            sock.close()
            raise
        return sock

    def _request(self, method: str) -> int:
        body = "x" if method == "POST" else ""
        with self._connect() as sock:
            sock.sendall(
                f"{method} / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                f"Content-Length: {len(body)}\r\n\r\n{body}".encode()
            )
            return int(sock.recv(1000).split(b" ")[1])

    def _send_slowly(self, stack: ExitStack[bool | None], sources: list[str]) -> None:
        """Open a request from each source and send one byte of its body at a time."""
        slow = [stack.enter_context(self._connect(source)) for source in sources]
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

    def test_the_server_answers_while_clients_send_slowly(self) -> None:
        with ExitStack() as stack:
            self._send_slowly(stack, ["127.0.0.1"] * 12)
            started = time.monotonic()
            self.assertEqual(self._request("GET"), 200)
            self.assertLess(time.monotonic() - started, 1.5)

    def test_a_new_caller_can_post_while_two_others_send_slowly(self) -> None:
        with ExitStack() as stack:
            self._send_slowly(stack, ["127.0.0.2", "127.0.0.3"] * 6)
            started = time.monotonic()
            self.assertEqual(self._request("POST"), 200)
            self.assertLess(time.monotonic() - started, 5)

    def test_the_server_answers_while_clients_do_not_read(self) -> None:
        for path in ("/large", "/empty"):
            with self.subTest(path=path), ExitStack() as stack:
                for _ in range(8):
                    sock = stack.enter_context(self._connect(receive_buffer=4096))
                    sock.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
                started = time.monotonic()
                self.assertEqual(self._request("GET"), 200)
                # Each client that does not read would hold its thread for RESPONSE_SECONDS.
                self.assertLess(time.monotonic() - started, 8)

    def test_clients_that_read_steadily_all_get_the_whole_answer(self) -> None:
        def load() -> int:
            received = 0
            with self._connect() as sock:
                sock.sendall(b"GET /large HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                while part := sock.recv(1_000_000):
                    received += len(part)
                    # 16 MB take 0.8 seconds, which is more than QUICK_SEND_SECONDS.
                    time.sleep(len(part) / 20_000_000)
            return received

        with ThreadPoolExecutor(4) as pool:
            for received in [pool.submit(load) for _ in range(4)]:
                self.assertGreater(received.result(), len(_LARGE_ANSWER))

    def test_a_slow_client_gets_a_large_answer_when_places_are_free(self) -> None:
        with self._connect(receive_buffer=65536) as sock:
            sock.sendall(b"GET /large HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            time.sleep(1)  # Longer than QUICK_SEND_SECONDS.
            received = 0
            while part := sock.recv(1_000_000):
                received += len(part)
        self.assertGreater(received, len(_LARGE_ANSWER))

    def test_a_body_that_takes_too_long_is_refused(self) -> None:
        with self._connect() as sock:
            sock.sendall(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\nx")
            self.assertIn(b" 408 ", sock.recv(1000))
