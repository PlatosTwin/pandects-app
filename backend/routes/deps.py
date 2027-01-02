from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.core.deps import AccessContextProtocol, SectionsServiceDeps


@dataclass(frozen=True)
class SectionsDeps:
    _current_access_context: Callable[[], AccessContextProtocol]
    sections_service_deps: SectionsServiceDeps


__all__ = ["SectionsDeps"]
