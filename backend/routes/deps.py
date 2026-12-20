from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.core.deps import AccessContextProtocol, SectionsServiceDeps

# Temporary re-export: backend/mcp/** still imports these names from here. Remove it
# once the MCP modules can be edited to import from backend.core.deps.
from backend.core.deps import AgreementsDeps, ReferenceDataDeps


@dataclass(frozen=True)
class SectionsDeps:
    _current_access_context: Callable[[], AccessContextProtocol]
    sections_service_deps: SectionsServiceDeps


__all__ = ["AgreementsDeps", "ReferenceDataDeps", "SectionsDeps", "SectionsServiceDeps"]
