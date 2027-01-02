"""Keeps clients that send slowly from holding every thread.

Each process has 4 threads (backend/Dockerfile), and a thread that reads a
request body waits for the client. Without a limit, a few clients that send one
byte a second stop the whole API, /healthz included, and the rate limits never
see them because they run after the read. So the first request hook reads the
body, within a time limit, and only some of the threads can do that at once.

Fly's proxy hands a request over when its headers are complete, so this covers
the body only.
"""

from __future__ import annotations

import socket
import time
from threading import Condition, Event, Timer
from typing import cast

from flask import request
from werkzeug.exceptions import RequestTimeout, ServiceUnavailable

from backend.core.rate_limit import caller_address

BODY_SECONDS = 10.0
# A client that does not take its answer holds a thread too.
RESPONSE_SECONDS = 120.0
# Of 4 threads, so one caller leaves 2 free and all callers together leave 1.
READS_PER_CALLER = 2
READS_PER_PROCESS = 3
# Most bodies arrive within milliseconds of the headers. So while a read is younger than
# this, another request waits for its place. An older one is slow, and waiting for it
# would hold a thread for each request of a slow client.
QUICK_READ_SECONDS = 0.5

_changed = Condition()
# The caller and the start of each read that is under way.
_reads: list[tuple[str, float]] = []


class TooManyBodyReads(ServiceUnavailable):
    description = "The server is busy. Please try again in a few seconds."


def _start_read(caller: str) -> tuple[str, float] | None:
    with _changed:
        while True:
            now = time.monotonic()
            starts = [started for other, started in _reads if other == caller]
            if len(starts) < READS_PER_CALLER:
                starts = [started for _other, started in _reads]
                if len(starts) < READS_PER_PROCESS:
                    read = (caller, now)
                    _reads.append(read)
                    return read
            seconds = max(starts) + QUICK_READ_SECONDS - now
            if seconds <= 0:
                return None
            _ = _changed.wait(seconds)


def _end_read(read: tuple[str, float]) -> None:
    with _changed:
        _reads.remove(read)
        _changed.notify_all()


def _stop_receiving(sock: socket.socket | None) -> None:
    """End a read that waits, and the server's own read of what is left of the body."""
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RD)
        except OSError:
            pass  # The client is gone.


def read_request_body() -> None:
    """before_request hook. Flask keeps the body, so later reads do not wait."""
    # Only gunicorn sets this.
    sock = cast("socket.socket | None", request.environ.get("gunicorn.socket"))
    if sock is not None:
        sock.settimeout(RESPONSE_SECONDS)
    if not request.content_length and "Transfer-Encoding" not in request.headers:
        return
    read = _start_read(caller_address())
    if read is None:
        _stop_receiving(sock)
        raise TooManyBodyReads(retry_after=1)
    late = Event()

    def give_up() -> None:
        late.set()
        _stop_receiving(sock)

    timer = Timer(BODY_SECONDS, give_up)
    timer.daemon = True
    timer.start()
    try:
        _ = request.get_data()
    except Exception:
        _stop_receiving(sock)
        if not late.is_set():
            raise
    finally:
        timer.cancel()
        _end_read(read)
    if late.is_set():
        raise RequestTimeout("The request body took too long to arrive.")
