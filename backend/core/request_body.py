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
from threading import Event, Lock, Timer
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

_lock = Lock()
_reads: dict[str, int] = {}


class TooManyBodyReads(ServiceUnavailable):
    description = "The server is busy. Please try again in a few seconds."


def _start_read(caller: str) -> bool:
    with _lock:
        if sum(_reads.values()) >= READS_PER_PROCESS or _reads.get(caller, 0) >= READS_PER_CALLER:
            return False
        _reads[caller] = _reads.get(caller, 0) + 1
        return True


def _end_read(caller: str) -> None:
    with _lock:
        left = _reads[caller] - 1
        if left:
            _reads[caller] = left
        else:
            del _reads[caller]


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
    caller = caller_address()
    if not _start_read(caller):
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
        _end_read(caller)
    if late.is_set():
        raise RequestTimeout("The request body took too long to arrive.")
