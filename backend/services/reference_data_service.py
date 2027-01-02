"""Reference-data payloads: NAICS, counsel and the published changelog.

Each read-mostly payload is memoized with ``ttl_cached`` per release for database
rows or globally for R2. Each TTL also sets the route's ``Cache-Control: max-age``. The dump
list is in ``services/dumps.py``; taxonomy trees and counts are cached per
database by ``taxonomy_service``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import cast

from backend.core.caching import ttl_cached
from backend.core.deps import ReferenceDataDeps
from backend.models.main_db import database_cache_scope
from backend.services.agreements.listing import served_counsel_ids
from backend.services.dumps import STORAGE_WAIT_SECONDS, _single_slot

COUNSEL_TTL_SECONDS = int(os.environ.get("COUNSEL_TTL_SECONDS", "21600"))
NAICS_TTL_SECONDS = int(os.environ.get("NAICS_TTL_SECONDS", "21600"))
CHANGELOG_CACHE_TTL_SECONDS = int(os.environ.get("CHANGELOG_CACHE_TTL_SECONDS", "300"))
# Negative-cache window after a failed R2 read, so an absent/unreachable
# changelog.json doesn't turn every request into a live R2 GetObject.
CHANGELOG_FAIL_TTL_SECONDS = 60

logger = logging.getLogger(__name__)


def _release_key(_deps: ReferenceDataDeps, /) -> tuple[str, str, str]:
    return database_cache_scope()


@ttl_cached(NAICS_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def naics_payload_cached(deps: ReferenceDataDeps) -> dict[str, object]:
    db = deps.db
    naics_sector = deps.NaicsSector
    naics_sub_sector = deps.NaicsSubSector
    sector_rows = cast(
        list[tuple[object, object, object, object]],
        db.session.query(
            naics_sector.sector_code,
            naics_sector.sector_desc,
            naics_sector.sector_group,
            naics_sector.super_sector,
        ).all(),
    )
    sub_sector_rows = cast(
        list[tuple[object, object, object]],
        db.session.query(
            naics_sub_sector.sub_sector_code,
            naics_sub_sector.sub_sector_desc,
            naics_sub_sector.sector_code,
        ).all(),
    )

    sector_by_code: dict[int, dict[str, object]] = {}
    for sector_code, sector_desc, sector_group, super_sector in sector_rows:
        if not isinstance(sector_code, int):
            raise ValueError("naics_sectors.sector_code must be an integer.")
        if not isinstance(sector_desc, str):
            raise ValueError("naics_sectors.sector_desc must be a string.")
        if not isinstance(sector_group, str):
            raise ValueError("naics_sectors.sector_group must be a string.")
        if not isinstance(super_sector, str):
            raise ValueError("naics_sectors.super_sector must be a string.")
        sector_by_code[sector_code] = {
            "sector_code": str(sector_code),
            "sector_desc": sector_desc,
            "sector_group": sector_group,
            "super_sector": super_sector,
            "sub_sectors": [],
        }

    for sub_sector_code, sub_sector_desc, sector_code in sub_sector_rows:
        if not isinstance(sector_code, int):
            raise ValueError("naics_sub_sectors.sector_code must be an integer.")
        if not isinstance(sub_sector_code, int):
            raise ValueError("naics_sub_sectors.sub_sector_code must be an integer.")
        if not isinstance(sub_sector_desc, str):
            raise ValueError("naics_sub_sectors.sub_sector_desc must be a string.")
        parent = sector_by_code.get(sector_code)
        if parent is None:
            raise ValueError("naics_sub_sectors has sector_code with no matching sector.")
        parent_sub_sectors = cast(list[dict[str, str]], parent["sub_sectors"])
        parent_sub_sectors.append(
            {
                "sub_sector_code": str(sub_sector_code),
                "sub_sector_desc": sub_sector_desc,
            }
        )

    sorted_sector_codes = sorted(sector_by_code.keys())
    sectors: list[dict[str, object]] = []
    for code in sorted_sector_codes:
        sector = sector_by_code[code]
        sub_sectors = cast(list[dict[str, str]], sector["sub_sectors"])
        sector["sub_sectors"] = sorted(
            sub_sectors,
            key=lambda sub_sector: int(sub_sector["sub_sector_code"]),
        )
        sectors.append(sector)

    return {"sectors": sectors}


@ttl_cached(COUNSEL_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def served_counsel_id_list(deps: ReferenceDataDeps) -> tuple[int, ...]:
    """The firms on a served agreement. The scan behind it reads every agreement."""
    return tuple(sorted({counsel_id for (counsel_id,) in served_counsel_ids(deps).distinct().all()}))


@ttl_cached(COUNSEL_TTL_SECONDS, key=_release_key, max_keys=2, require_dump=True)
def counsel_payload_cached(deps: ReferenceDataDeps) -> dict[str, object]:
    db = deps.db
    counsel = deps.Counsel
    rows = cast(
        list[tuple[object, object]],
        db.session.query(
            counsel.counsel_id,
            counsel.canonical_name,
        )
        .filter(counsel.counsel_id.in_(served_counsel_id_list(deps)))
        .order_by(counsel.canonical_name.asc(), counsel.counsel_id.asc())
        .all(),
    )

    payload_rows: list[dict[str, object]] = []
    for counsel_id, canonical_name in rows:
        if not isinstance(counsel_id, int):
            raise ValueError("counsel.counsel_id must be an integer.")
        if not isinstance(canonical_name, str):
            raise ValueError("counsel.canonical_name must be a string.")
        payload_rows.append(
            {
                "counsel_id": counsel_id,
                "canonical_name": canonical_name,
            }
        )
    return {"counsel": payload_rows}


@ttl_cached(
    CHANGELOG_CACHE_TTL_SECONDS,
    key=_single_slot,
    retry_none_after=CHANGELOG_FAIL_TTL_SECONDS,
    wait_for_refresh=STORAGE_WAIT_SECONDS,
)
def changelog_payload_cached(deps: ReferenceDataDeps) -> dict[str, object] | None:
    """The published changelog JSON, or None when R2 is unavailable.

    The changelog is served from the published R2 artifact (not the repo
    file): code deploys continuously while data refreshes ~monthly, so only
    the R2 copy is guaranteed to describe published dumps. A failed read
    keeps serving the last good copy for ``CHANGELOG_FAIL_TTL_SECONDS``
    (``retry_none_after``): a transient R2 blip must never blank the
    changelog, because {"releases": []} reads as "no new releases".
    """
    client = deps.client
    if client is None:
        return None
    try:
        body = client.get_object(Bucket=deps.R2_BUCKET_NAME, Key="dumps/changelog.json")[
            "Body"
        ].read()
        parsed = cast(object, json.loads(body))
    except Exception:
        # The exception text can carry R2 endpoint and key details; keep it in the logs.
        logger.warning("changelog_read_failed", exc_info=True)
        return None
    return cast(dict[str, object], parsed) if isinstance(parsed, dict) else None


def sanitized_changelog_release(release: dict[str, object]) -> dict[str, object]:
    # The payload is external input (an R2 object); anything the response
    # schema would choke on at dump time must be dropped here, never 500.
    # The 500 class is list-typed fields fed a non-iterable (marshmallow's
    # List._serialize iterates) and Int fields fed non-numerics.
    release = dict(release)

    stats = release.get("stats")
    if not isinstance(stats, dict):
        release["stats"] = None
    else:
        row_counts = cast(dict[str, object], stats).get("row_counts")
        clean_counts: dict[str, int] = {}
        if isinstance(row_counts, dict):
            for table, count in cast(dict[object, object], row_counts).items():
                if (
                    isinstance(table, str)
                    and isinstance(count, int)
                    and not isinstance(count, bool)
                ):
                    clean_counts[table] = count
        release["stats"] = {"row_counts": clean_counts}

    raw_changes = release.get("changes")
    clean_changes: list[dict[str, object]] = []
    if isinstance(raw_changes, list):
        for change in cast(list[object], raw_changes):
            if not isinstance(change, dict):
                continue
            change = dict(cast(dict[str, object], change))
            for list_key in ("tables", "refs"):
                if list_key in change and not isinstance(change[list_key], list):
                    del change[list_key]
            clean_changes.append(change)
    release["changes"] = clean_changes
    return release


def changelog_response(
    deps: ReferenceDataDeps, *, dump_sha256: object, since: object
) -> dict[str, object] | None:
    """The /v1/changelog body: sanitized releases, filtered by the query args.

    None when R2 is unavailable and no earlier copy is cached. A server without R2 keys
    has no releases, so its list is empty.
    """
    payload = changelog_payload_cached(deps)
    if payload is None:
        if deps.client is not None:
            return None
        return {"latest_version": None, "latest_released": None, "releases": []}
    raw_releases = payload.get("releases")
    releases = [
        sanitized_changelog_release(cast(dict[str, object], release))
        for release in (raw_releases if isinstance(raw_releases, list) else [])
        if isinstance(release, dict)
    ]
    if isinstance(dump_sha256, str) and dump_sha256:
        releases = [r for r in releases if r.get("dump_sha256") == dump_sha256]
    if isinstance(since, str) and since:
        releases = [
            r
            for r in releases
            if isinstance(r.get("version"), str) and cast(str, r["version"]) > since
        ]
    return {
        "latest_version": payload.get("latest_version"),
        "latest_released": payload.get("latest_released"),
        "releases": releases,
    }


__all__ = [
    "CHANGELOG_CACHE_TTL_SECONDS",
    "CHANGELOG_FAIL_TTL_SECONDS",
    "COUNSEL_TTL_SECONDS",
    "NAICS_TTL_SECONDS",
    "changelog_payload_cached",
    "changelog_response",
    "counsel_payload_cached",
    "naics_payload_cached",
    "sanitized_changelog_release",
]
