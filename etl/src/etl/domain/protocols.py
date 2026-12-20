"""Shared structural types for domain functions that log through a Dagster context."""

from typing import Protocol


class LoggerProtocol(Protocol):
    def info(self, msg: str) -> None: ...


class ContextProtocol(Protocol):
    log: LoggerProtocol


class PrintLogger:
    """Prints log lines, for a domain function called without a Dagster context."""

    def info(self, msg: str) -> None:
        print(msg)

    def warning(self, msg: str) -> None:
        print(f"WARNING: {msg}")
