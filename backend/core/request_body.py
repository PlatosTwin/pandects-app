"""Keeps clients that send or receive slowly from holding every thread.

Each process has 4 threads (backend/Dockerfile), and a thread that reads a
request body or writes an answer waits for the client. Without a limit, a few
clients that send one byte a second, or that never read their answers, stop the
whole API, /healthz included. The rate limits do not help: they run after the
read, and a few answers a minute are enough. So slow clients together get at most
3 of the threads. When a place is needed, the oldest slow transfer of the caller
with the most is ended.

gunicorn sets no time limit for the headers of a request. Fly's proxy hands a
request over when its headers are complete, so they need none here.
"""

from __future__ import annotations

import socket
import struct
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from threading import Condition, Timer
from typing import TYPE_CHECKING, cast

from flask import Flask, request
from werkzeug.exceptions import HTTPException, RequestTimeout, ServiceUnavailable

from backend.core.rate_limit import caller_address

if TYPE_CHECKING:
    from _typeshed.wsgi import StartResponse, WSGIApplication, WSGIEnvironment

BODY_SECONDS = 10.0
# A phone on a slow line (400 kbit/s) gets 3 MB in this time.
RESPONSE_SECONDS = 60.0
# Of 4 threads, so one caller's reads leave 2 free and all slow clients together leave 1.
READS_PER_CALLER = 2
SLOW_SENDS_PER_PROCESS = 2
PLACES_PER_PROCESS = 3
# Most bodies arrive within milliseconds of the headers. So while a read is younger than
# this, another request waits for its place. An older one is slow, and waiting for it
# would hold a thread for each request of a slow client.
QUICK_READ_SECONDS = 0.5
# Most answers fit in the buffers of the connection, so writing them takes no time. Only a
# slower one takes a place.
QUICK_SEND_SECONDS = 0.25
# A cut-off answer looks like a broken one, so clients that read steadily get this long even
# when too many load a large answer at once. A longer time lets clients that do not read
# hold all threads for longer.
SAFE_SEND_SECONDS = 1.5

_CALLER_KEY = "pandects.caller_address"


@dataclass(eq=False)
class _Transfer:
    """A request body that is being read (SHUT_RD) or an answer that is being sent (SHUT_RDWR)."""

    caller: str
    # Only gunicorn gives the socket.
    sock: socket.socket | None
    how: int
    started: float = field(default_factory=time.monotonic)
    done: bool = False
    # Why a read was ended early.
    error: HTTPException | None = None
    timer: Timer | None = None


_changed = Condition()
# The reads that are under way and the slow sends.
_places: list[_Transfer] = []


class TooManySlowClients(ServiceUnavailable):
    description = "The server is busy. Please try again in a few seconds."


def _shut(sock: socket.socket | None, how: int) -> None:
    """Wake the thread that waits for the client, and stop the server from waiting again."""
    if sock is not None:
        try:
            sock.shutdown(how)
        except OSError:
            pass  # The client is gone.


def _start_timer(transfer: _Transfer, seconds: float, call: Callable[..., None], *args: object) -> None:
    transfer.timer = Timer(seconds, call, (transfer, *args))
    transfer.timer.daemon = True
    transfer.timer.start()


def _end(transfer: _Transfer, error: HTTPException | None = None) -> None:
    """End a transfer and give its place away. A read answers with ``error``."""
    with _changed:
        # Once a transfer is finished, its socket can already serve another request.
        if transfer in _places:
            _places.remove(transfer)
            transfer.error = error
            _shut(transfer.sock, transfer.how)
            _changed.notify_all()


def _finish(transfer: _Transfer) -> None:
    with _changed:
        transfer.done = True
        if transfer.timer is not None:
            transfer.timer.cancel()
        if transfer in _places:
            _places.remove(transfer)
            _changed.notify_all()


def _first_to_end(transfers: list[_Transfer]) -> _Transfer:
    """The oldest one of the caller that has the most."""
    held = Counter(transfer.caller for transfer in transfers)
    return max(transfers, key=lambda transfer: (held[transfer.caller], -transfer.started))


def _make_room(transfers: list[_Transfer]) -> None:
    """End one of ``transfers``, or wait while it can still turn out to be quick."""
    first = _first_to_end(transfers)
    safe_seconds = QUICK_READ_SECONDS if first.how == socket.SHUT_RD else SAFE_SEND_SECONDS
    seconds = first.started + safe_seconds - time.monotonic()
    if seconds > 0:
        _ = _changed.wait(seconds)
    else:
        _end(first, TooManySlowClients(retry_after=1))


def _start_read(caller: str, sock: socket.socket | None) -> _Transfer | None:
    with _changed:
        while True:
            own = [place for place in _places if place.how == socket.SHUT_RD and place.caller == caller]
            if len(own) >= READS_PER_CALLER:
                seconds = max(read.started for read in own) + QUICK_READ_SECONDS - time.monotonic()
                if seconds <= 0:
                    return None
                _ = _changed.wait(seconds)
            elif len(_places) >= PLACES_PER_PROCESS:
                _make_room(_places)
            else:
                read = _Transfer(caller, sock, socket.SHUT_RD)
                _places.append(read)
                late = RequestTimeout("The request body took too long to arrive.")
                _start_timer(read, BODY_SECONDS, _end, late)
                return read


def read_request_body() -> None:
    """before_request hook. Flask keeps the body, so later reads do not wait."""
    caller = caller_address()
    request.environ[_CALLER_KEY] = caller
    if not request.content_length and "Transfer-Encoding" not in request.headers:
        return
    sock = cast("socket.socket | None", request.environ.get("gunicorn.socket"))
    read = _start_read(caller, sock)
    if read is None:
        # The server itself would read what is left of the body.
        _shut(sock, socket.SHUT_RD)
        raise TooManySlowClients(retry_after=1)
    try:
        _ = request.get_data()
    except Exception:
        _shut(sock, socket.SHUT_RD)
        if read.error is None:
            raise
    finally:
        _finish(read)
    if read.error is not None:
        raise read.error


def _give_place_to_send(send: _Transfer, seconds_left: float) -> None:
    """Runs in a timer thread, because the request threads can all be in a send."""
    with _changed:
        if send.done:
            return
        _places.append(send)
        _start_timer(send, seconds_left, _end)
        while send in _places:
            sends = [place for place in _places if place.how == socket.SHUT_RDWR]
            if len(sends) > SLOW_SENDS_PER_PROCESS:
                _make_room(sends)
            elif len(_places) > PLACES_PER_PROCESS:
                _make_room(_places)
            else:
                return


class _LimitedAnswer:
    """Gives the server the chunks of an answer, and limits the time of its writes."""

    def __init__(self, chunks: Iterable[bytes], caller: str, sock: socket.socket) -> None:
        self._chunks = iter(chunks)
        self._close = cast("Callable[[], None] | None", getattr(chunks, "close", None))
        self._caller = caller
        self._sock = sock
        self._seconds_left = RESPONSE_SECONDS
        self._send: _Transfer | None = None

    def __iter__(self) -> _LimitedAnswer:
        return self

    def __next__(self) -> bytes:
        self._finish_send()
        try:
            return next(self._chunks)
        finally:
            # The server writes this chunk before it asks for the next one. After the last
            # chunk it still writes the end of the answer, or the headers of an empty one.
            self._send = _Transfer(self._caller, self._sock, socket.SHUT_RDWR)
            _start_timer(self._send, QUICK_SEND_SECONDS, _give_place_to_send, self._seconds_left)

    def close(self) -> None:
        self._finish_send()
        if self._close is not None:
            self._close()

    def _finish_send(self) -> None:
        if self._send is not None:
            _finish(self._send)
            self._seconds_left -= time.monotonic() - self._send.started
            self._send = None


def limit_slow_sends(target_app: Flask) -> None:
    """Wrap the app. ``read_request_body`` must run in it, because it stores the caller."""
    wsgi_app: WSGIApplication = target_app.wsgi_app

    def limited(environ: WSGIEnvironment, start_response: StartResponse) -> Iterable[bytes]:
        sock = cast("socket.socket | None", environ.get("gunicorn.socket"))
        if sock is None:
            return wsgi_app(environ, start_response)
        # A last limit for writes that no timer sees, such as gunicorn's "100 Continue".
        # settimeout would not last: gunicorn resets it for each request on the connection.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", int(RESPONSE_SECONDS), 0))
        chunks = wsgi_app(environ, start_response)
        return _LimitedAnswer(chunks, cast(str, environ.get(_CALLER_KEY, "unknown")), sock)

    target_app.wsgi_app = limited
