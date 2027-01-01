from __future__ import annotations

import atexit
import queue
from threading import Event, Thread
from typing import Callable

from flask import Flask


_FINISH_SECONDS = 10.0


class AsyncTaskRunner:
    def __init__(self, *, app: Flask, max_queue_size: int = 100) -> None:
        self._app = app
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue(max_queue_size)
        self._stop_event = Event()
        self._thread = Thread(target=self._run, name="async-tasks", daemon=True)
        self._thread.start()
        # A deploy stops the process, and an email in the queue exists nowhere else.
        _ = atexit.register(self.finish)

    def enqueue(self, task: Callable[[], None]) -> bool:
        if self._stop_event.is_set():
            return False
        try:
            self._queue.put_nowait(task)
        except queue.Full:
            return False
        return True

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(lambda: None)
        except queue.Full:
            pass

    def finish(self, timeout: float = _FINISH_SECONDS) -> None:
        """Run what is in the queue, then stop."""
        if self._stop_event.is_set():
            return
        try:
            self._queue.put(self._stop_event.set, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            with self._app.app_context():
                try:
                    task()
                except Exception:
                    self._app.logger.exception("Async task failed.")
