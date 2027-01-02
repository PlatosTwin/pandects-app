"""A limit on the threads that wait for the sign-in provider or the captcha check.

A process has four threads (backend/Dockerfile). Without the limit, a few sign-ins
take all of them while the provider does not answer, and the public pages and the
health check wait too.
"""

from __future__ import annotations

import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore

from werkzeug.exceptions import ServiceUnavailable

PROVIDER_CALLS_PER_PROCESS = 2
# How long a call waits for its turn.
PROVIDER_TURN_SECONDS = 2.0
# How long one answer may take. A password check is the slowest, at about a second.
PROVIDER_TIMEOUT_SECONDS = 8
# The shortest time of an answer that hides whether an email has an account: a
# little longer than a password check. A random value in this range.
HELD_ANSWER_SECONDS = (1.65, 1.85)

_turns = BoundedSemaphore(PROVIDER_CALLS_PER_PROCESS)


class ProviderBusy(ServiceUnavailable):
    """503: the calls that are under way take too long."""

    description = "Sign-in is busy right now. Please try again in a few seconds."


@contextmanager
def provider_call() -> Iterator[None]:
    """Hold one of the turns for one call."""
    if not _turns.acquire(timeout=PROVIDER_TURN_SECONDS):
        raise ProviderBusy()
    try:
        yield
    finally:
        _turns.release()


def hold_answer(*, started: float) -> None:
    """Wait until ``HELD_ANSWER_SECONDS`` after ``started`` (``time.monotonic``).

    The wait holds a turn, as the provider call it stands for would. Otherwise
    requests for made-up emails could wait in every thread. When no turn comes
    within ``PROVIDER_TURN_SECONDS``, the answer has waited long enough already.
    """
    until = started + random.uniform(*HELD_ANSWER_SECONDS)
    if until <= time.monotonic():
        return
    try:
        with provider_call():
            time.sleep(max(0.0, until - time.monotonic()))
    except ProviderBusy:
        pass


__all__ = [
    "HELD_ANSWER_SECONDS",
    "PROVIDER_CALLS_PER_PROCESS",
    "PROVIDER_TIMEOUT_SECONDS",
    "ProviderBusy",
    "hold_answer",
    "provider_call",
]
