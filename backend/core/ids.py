"""Identifier patterns shared by routes, services and scripts.

``UUID_RE`` accepts either case, for ids that callers type or paste.
``LOWER_UUID_RE`` accepts lowercase only, for ids the code has already
normalized or stores in lowercase (transaction charts).
"""

from __future__ import annotations

import re

UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
LOWER_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
# A section id is either a 16-hex-digit id or a UUID, in either case.
SECTION_ID_RE = re.compile(
    r"^(?:[0-9a-fA-F]{16}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})$"
)

__all__ = ["LOWER_UUID_RE", "SECTION_ID_RE", "UUID_RE"]
