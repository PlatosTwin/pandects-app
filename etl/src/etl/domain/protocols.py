"""Shared structural types for domain functions that log through a Dagster context."""

from typing import Protocol


class LoggerProtocol(Protocol):
    def info(self, msg: str) -> None: ...


class ContextProtocol(Protocol):
    log: LoggerProtocol
