"""The keyset cursor of list_agreements."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from typing import Any, cast

from sqlalchemy import and_, or_

from backend.mcp.tools.shared import _abort_invalid_argument, _json_compatible_value
from backend.core.runtime_utils import STORABLE_TEXT_RE


_LIST_AGREEMENTS_CURSOR_VERSION = 3
# Arguments that change what a page shows, but not which agreements the pages hold.
_CURSOR_FREE_ARGUMENTS = frozenset({"cursor", "page_size", "fields", "include_xml", "include_dump", "sort_by", "sort_dir"})


def cursor_filters_digest(parsed_args: dict[str, object]) -> str:
    """A short digest of the filters, the same for any order of the values in a list."""
    filters = {
        name: sorted({str(item) for item in cast(list[object], value)}) if isinstance(value, list) else str(value)
        for name, value in parsed_args.items()
        if name not in _CURSOR_FREE_ARGUMENTS and value not in (None, "", [])
    }
    return hashlib.sha256(json.dumps(filters, sort_keys=True).encode()).hexdigest()[:16]


def _encode_list_agreements_cursor(
    *, sort_by: str, sort_dir: str, filters: str, last_sort_value: object, last_agreement_uuid: str
) -> str:
    """Encode a composite keyset cursor: (sort settings, filters, last sort value, last uuid).

    Versioned (``v``) and self-describing (embeds sort_by/sort_dir and the digest of the
    filters) so a cursor from a different request, or in an older format, is rejected
    explicitly by the decoder rather than silently misapplied or crashing with a 500.
    """
    payload = json.dumps(
        {
            "v": _LIST_AGREEMENTS_CURSOR_VERSION,
            "sort_by": sort_by,
            "sort_dir": sort_dir,
            "filters": filters,
            "last_sort_value": _json_compatible_value(last_sort_value),
            "last_agreement_uuid": last_agreement_uuid,
        },
        separators=(",", ":"),
    )
    token = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")
    return token.rstrip("=")


def _decode_list_agreements_cursor(
    cursor_raw: str | None, *, sort_by: str, sort_dir: str, filters: str
) -> tuple[object, str] | None:
    """Decode a list_agreements cursor, returning (last_sort_value, last_agreement_uuid).

    Returns None when no cursor was supplied (start from the beginning). Any malformed
    cursor, a cursor in an older format, or one whose embedded sort_by/sort_dir or filters
    disagree with the current request raises an agent-visible 400 rather than a 500 or a
    silently corrupted, non-monotonic page sequence.
    """
    if cursor_raw is None:
        return None
    cursor = cursor_raw.strip()
    if not cursor:
        return None
    padded = cursor + ("=" * (-len(cursor) % 4))
    try:
        decoded_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        decoded_obj = cast(object, json.loads(decoded_bytes.decode("utf-8")))
    except (binascii.Error, ValueError, UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        _abort_invalid_argument(
            "Invalid cursor: could not decode. Restart pagination by omitting cursor."
        )
    if not isinstance(decoded_obj, dict) or decoded_obj.get("v") != _LIST_AGREEMENTS_CURSOR_VERSION:
        _abort_invalid_argument(
            "Invalid or outdated cursor format. Restart pagination by omitting cursor."
        )
    decoded_dict = cast(dict[str, object], decoded_obj)
    cursor_sort_by = decoded_dict.get("sort_by")
    cursor_sort_dir = decoded_dict.get("sort_dir")
    last_agreement_uuid = decoded_dict.get("last_agreement_uuid")
    if (
        not isinstance(cursor_sort_by, str)
        or not isinstance(cursor_sort_dir, str)
        or not isinstance(last_agreement_uuid, str)
        or not last_agreement_uuid
        or STORABLE_TEXT_RE.match(last_agreement_uuid) is None
        or "last_sort_value" not in decoded_dict
    ):
        _abort_invalid_argument("Invalid cursor. Restart pagination by omitting cursor.")
    if cursor_sort_by != sort_by or cursor_sort_dir != sort_dir:
        _abort_invalid_argument(
            f"Cursor was issued for sort_by={cursor_sort_by!r}/sort_dir={cursor_sort_dir!r}, "
            f"but this request specified sort_by={sort_by!r}/sort_dir={sort_dir!r}. "
            "Restart pagination without a cursor when changing sort settings."
        )
    if decoded_dict.get("filters") != filters:
        _abort_invalid_argument(
            "Cursor was issued for other filters, so this page would skip agreements. "
            "Repeat the filters of the first page, or omit cursor to start again."
        )
    last_sort_value = decoded_dict.get("last_sort_value")
    if isinstance(last_sort_value, str) and STORABLE_TEXT_RE.match(last_sort_value) is None:
        _abort_invalid_argument("Invalid cursor. Restart pagination by omitting cursor.")
    return last_sort_value, last_agreement_uuid


def _keyset_pagination_filter(
    *,
    sort_column: Any,
    uuid_column: Any,
    sort_dir: str,
    last_sort_value: object,
    last_agreement_uuid: str,
) -> Any:
    """Build a NULLS-LAST keyset WHERE clause: rows strictly after the cursor position.

    NULLS LAST applies regardless of sort_dir (MariaDB has no NULLS LAST keyword), and
    ties -- including the all-null block -- break by agreement_uuid ascending, which
    keeps a full paginated scan gap- and duplicate-free.
    """
    if last_sort_value is None:
        # The cursor was left inside the null block: every remaining row is either a
        # later null (by uuid tiebreak) since non-null rows all sort before nulls.
        return and_(sort_column.is_(None), uuid_column > last_agreement_uuid)
    primary = sort_column < last_sort_value if sort_dir == "desc" else sort_column > last_sort_value
    return or_(
        and_(sort_column.isnot(None), primary),
        and_(sort_column.isnot(None), sort_column == last_sort_value, uuid_column > last_agreement_uuid),
        sort_column.is_(None),
    )


def _keyset_order_by(*, sort_column: Any, uuid_column: Any, sort_dir: str) -> list[Any]:
    """Order matching `_keyset_pagination_filter`: NULLS LAST, then uuid tiebreak."""
    nulls_last = sort_column.is_(None).asc()
    primary = sort_column.desc() if sort_dir == "desc" else sort_column.asc()
    return [nulls_last, primary, uuid_column.asc()]
