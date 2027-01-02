"""Bulk-dump storage: the R2 client, the dump list and the active dump version.

The R2 client backs ``/v1/dumps`` (``dump_list_cached``) and ``/v1/changelog``
(wired through ``ReferenceDataDeps``). The dump version is read from the public
bulk host's verified serving marker and surfaced as
``X-Pandects-Dump-Hash`` and in payloads that carry ``dump_version``.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Hashable, Iterable, Mapping
from typing import Any, Protocol, TypedDict, cast

from boto3.session import Session
from botocore.config import Config as BotoConfig
from botocore.exceptions import ConnectionError as R2ConnectionError
from botocore.exceptions import HTTPClientError
from flask import Response, g, request

from backend.core.caching import current_dump_version_token, ttl_cached
from backend.core.deps import ReferenceDataDeps

R2_BUCKET_NAME = "pandects-bulk"
R2_ENDPOINT = "https://7b5e7846d94ee35b35e21999fc4fad5b.r2.cloudflarestorage.com"
PUBLIC_BULK_BASE_URL = "https://bulk.pandects.org"

SERVING_VERSION_URL = f"{PUBLIC_BULK_BASE_URL}/serving/active.json"
# The last verified production release before the first marker. On a missing
# marker, accept only this hash, never an unverified newly promoted download.
_BOOTSTRAP_SHA256 = "c6bb780060dce0ce4c6564ced53f1672fcd27480626c6b7276db1d1051f5088e"

DUMPS_CACHE_TTL_SECONDS = int(os.environ.get("DUMPS_CACHE_TTL_SECONDS", "300"))
DUMPS_MANIFEST_CACHE_TTL_SECONDS = int(os.environ.get("DUMPS_MANIFEST_CACHE_TTL_SECONDS", "1800"))
_DUMPS_MANIFEST_CACHE_MAX_KEYS = 256
# How long a failed listing answers for later requests, so an outage does not make
# each of them wait for the R2 timeouts.
DUMPS_FAIL_TTL_SECONDS = 60
# How long a request waits while another one reads R2 or the bulk host.
STORAGE_WAIT_SECONDS = 2
# The restore script drains this cache before changing the database.
DUMP_VERSION_CACHE_TTL_SECONDS = min(30, int(os.environ.get("DUMP_VERSION_CACHE_TTL_SECONDS", "30")))
# How long to back off after a failed fetch. Without this, an outage of the
# bulk host would make every request re-attempt the fetch and block on its
# timeout — this hook runs before every request.
DUMP_VERSION_FAILURE_TTL_SECONDS = int(
    os.environ.get("DUMP_VERSION_FAILURE_TTL_SECONDS", "30")
)

# The role of each file under dumps/, by suffix. Longest suffix first, so a
# ".sql.gz.manifest.json" file is not read as a ".json" manifest.
_DUMP_FILE_ROLES: tuple[tuple[str, str], ...] = (
    (".sql.gz.manifest.json", "manifest"),
    (".sql.gz.sha256", "sha256"),
    (".sql.gz", "sql"),
    (".json", "manifest"),
)

logger = logging.getLogger(__name__)


class DumpVersionInfo(TypedDict):
    hash: str
    dump_ts: str


class S3ListObject(TypedDict, total=False):
    Key: str
    ETag: str
    Size: int


class S3ListPage(TypedDict, total=False):
    Contents: list[S3ListObject]


class S3Paginator(Protocol):
    def paginate(self, *, Bucket: str, Prefix: str) -> Iterable[S3ListPage]:
        ...


class S3BodyReader(Protocol):
    def read(self) -> bytes:
        ...


class S3GetObjectResult(TypedDict):
    Body: S3BodyReader


class S3Client(Protocol):
    def get_paginator(self, operation_name: str) -> S3Paginator:
        ...

    def get_object(self, *, Bucket: str, Key: str) -> S3GetObjectResult:
        ...


class _Boto3SessionLike(Protocol):
    def client(
        self,
        service_name: str,
        *,
        aws_access_key_id: str,
        aws_secret_access_key: str,
        endpoint_url: str,
        config: object,
    ) -> object:
        ...


def build_r2_client() -> S3Client | None:
    """R2 client from ``R2_ACCESS_KEY_ID`` / ``R2_SECRET_ACCESS_KEY``, else None."""
    access_key = os.environ.get("R2_ACCESS_KEY_ID")
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY")
    if not access_key or not secret_key:
        return None
    session = cast(_Boto3SessionLike, Session())
    raw_client = session.client(
        service_name="s3",
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        endpoint_url=R2_ENDPOINT,
        # Botocore defaults are 60s connect/read; a slow R2 would pin request
        # workers on the routes that read it (/v1/dumps, /v1/changelog).
        config=BotoConfig(
            connect_timeout=3,
            read_timeout=8,
            retries={"total_max_attempts": 2, "mode": "standard"},
        ),
    )
    return cast(S3Client, raw_client)


def _single_slot(_deps: ReferenceDataDeps, /) -> Hashable:
    """Cache key for a payload that does not vary by argument (the deps handle)."""
    return ()


def _dump_manifest_key(_client: object, _bucket: str, key: str, etag: str, /) -> Hashable:
    return (key, etag)


@ttl_cached(
    DUMPS_MANIFEST_CACHE_TTL_SECONDS,
    key=_dump_manifest_key,
    max_keys=_DUMPS_MANIFEST_CACHE_MAX_KEYS,
)
def _dump_manifest_cached(client: object, bucket: str, key: str, etag: str) -> dict[str, object]:
    """A dump manifest's JSON, reused while its ETag is unchanged. Raises on read failure."""
    del etag  # part of the cache key only
    return _read_dump_manifest(client, bucket, key)


def _read_dump_manifest(client: object, bucket: str, key: str) -> dict[str, object]:
    body = cast(Any, client).get_object(Bucket=bucket, Key=key)["Body"].read()
    parsed_data = cast(object, json.loads(body))
    return cast(dict[str, object], parsed_data) if isinstance(parsed_data, dict) else {}


@ttl_cached(
    DUMPS_CACHE_TTL_SECONDS,
    key=_single_slot,
    retry_none_after=DUMPS_FAIL_TTL_SECONDS,
    wait_for_refresh=STORAGE_WAIT_SECONDS,
)
def dump_list_cached(deps: ReferenceDataDeps) -> list[dict[str, object]] | None:
    """Newest-first dump entries built from the R2 `dumps/` listing.

    None when R2 is unavailable and no earlier listing is cached. A server without R2
    keys has no dumps, so its list is empty.
    """
    client = deps.client
    if client is None:
        return []
    s3_client = client
    paginator = s3_client.get_paginator("list_objects_v2")
    try:
        # The paginator reads R2 as it goes. Read every page here, where a failure is caught.
        pages: list[dict[str, object]] = list(
            paginator.paginate(Bucket=deps.R2_BUCKET_NAME, Prefix="dumps/")
        )
    except Exception:
        # The exception text can carry R2 endpoint and key details; keep it in the logs.
        logger.warning("dump_listing_failed", exc_info=True)
        return None

    dumps_map: dict[str, dict[str, str]] = {}
    for page in pages:
        for obj in cast(list[dict[str, object]], page.get("Contents", [])):
            key = obj.get("Key")
            if not isinstance(key, str):
                continue
            etag = obj.get("ETag")
            filename = key.rsplit("/", 1)[-1]
            # changelog.json / changelog_<ts>.json live under dumps/
            # but are not dump artifacts; without this skip they'd be
            # misread as manifests of nonexistent dumps.
            if filename == "changelog.json" or filename.startswith("changelog_"):
                continue
            for suffix, role in _DUMP_FILE_ROLES:
                if not filename.endswith(suffix):
                    continue
                # Only the rolling alias and legacy dumps use plain JSON.
                if filename.startswith("public_") and (
                    suffix == ".json" or key != f"dumps/{filename}" or obj.get("Size") == 0
                ):
                    break
                files = dumps_map.setdefault(filename[: -len(suffix)], {})
                files[role] = key
                # Only the listing's ETag of a .sql.gz.manifest.json keys the manifest cache.
                if suffix == ".sql.gz.manifest.json" and isinstance(etag, str):
                    files["manifest_etag"] = etag.strip('"')
                break

    dump_list: list[dict[str, object]] = []
    rolling: tuple[str, dict[str, object]] | None = None
    for prefix, files in sorted(dumps_map.items(), reverse=True):
        # The publisher uploads these files separately. Check after all pages
        # so a page boundary cannot hide a complete dated download.
        if prefix.startswith("public_") and not {"sql", "sha256", "manifest"}.issubset(files):
            continue
        label = prefix.replace("db_dump_", "")
        entry: dict[str, object] = {"timestamp": label}

        if "sql" in files:
            entry["sql"] = f"{deps.PUBLIC_BULK_BASE_URL}/{files['sql']}"

        if "sha256" in files:
            entry["sha256_url"] = f"{deps.PUBLIC_BULK_BASE_URL}/{files['sha256']}"

        data: dict[str, object] = {}
        if "manifest" in files:
            entry["manifest"] = f"{deps.PUBLIC_BULK_BASE_URL}/{files['manifest']}"
            manifest_key = files["manifest"]
            manifest_etag = files.get("manifest_etag")
            try:
                if manifest_key and isinstance(manifest_etag, str):
                    data = _dump_manifest_cached(
                        s3_client, deps.R2_BUCKET_NAME, manifest_key, manifest_etag
                    )
                else:
                    data = _read_dump_manifest(s3_client, deps.R2_BUCKET_NAME, manifest_key)
            except (R2ConnectionError, HTTPClientError):
                # R2 stopped answering. Do not wait for it once for every dump.
                logger.warning("dump_manifest_read_failed key=%s", manifest_key, exc_info=True)
                return None
            except Exception:
                # The exception text can carry R2 endpoint and key details; keep it in the logs.
                logger.exception("dump_manifest_read_failed key=%s", manifest_key)
                entry["warning"] = "couldn't read manifest"
            if "size_bytes" in data:
                entry["size_bytes"] = data["size_bytes"]
            if "sha256" in data:
                entry["sha256"] = data["sha256"]
            if "changelog_url" in data:
                entry["changelog_url"] = data["changelog_url"]

        if prefix == "latest":
            if not entry.get("sha256"):
                continue
            filename = data.get("filename")
            if isinstance(filename, str) and filename.startswith("public_"):
                rolling = (filename, entry)
        dump_list.append(entry)

    # The three rolling files change separately and this listing is cached.
    # Use the dated release named by latest.json, even if a newer one exists.
    if rolling:
        latest_filename, latest = rolling
        target = f"{deps.PUBLIC_BULK_BASE_URL}/dumps/{latest_filename}"
        dated = next((row for row in dump_list if row.get("sql") == target), None)
        if not dated or not dated.get("sha256") or dated["sha256"] != latest.get("sha256"):
            dump_list.remove(latest)
        else:
            latest.update(dated, timestamp="latest")

    return dump_list


def _read_version(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "pandects-api/1.0"})
    with urllib.request.urlopen(req, timeout=3) as resp:
        return cast(bytes, resp.read())


def _read_serving_version() -> bytes:
    try:
        # Bypass cached 404s as well as old versions during the restore window.
        return _read_version(f"{SERVING_VERSION_URL}?read={time.time_ns()}")
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code != 404:
            raise
    # A first deployment should keep reporting the verified version. If a
    # download has since been promoted, omit the hash until restore verifies it.
    data = cast(object, json.loads(_read_version(f"{PUBLIC_BULK_BASE_URL}/dumps/latest.json")))
    if isinstance(data, dict) and cast(dict[str, object], data).get("sha256") == _BOOTSTRAP_SHA256:
        return json.dumps({**cast(dict[str, object], data), "state": "active"}).encode()
    return b"null"


# Do not retain stale results on fetch failure. A restore may have started
# during the outage, so even the last known good hash is unsafe.
@ttl_cached(
    min(DUMP_VERSION_CACHE_TTL_SECONDS, DUMP_VERSION_FAILURE_TTL_SECONDS),
    wait_for_refresh=STORAGE_WAIT_SECONDS,
)
def fetch_latest_dump_version() -> DumpVersionInfo | None:
    """Return the verified serving version, or omit it during restore or outage."""
    try:
        manifest = cast(object, json.loads(_read_serving_version()))
    except (OSError, ValueError, http.client.HTTPException):
        # urllib errors and timeouts are OSError, a bad body is ValueError, and a
        # broken HTTP exchange can raise http.client errors that are neither.
        logger.warning("dump_version_fetch_failed url=%s", SERVING_VERSION_URL, exc_info=True)
        return None
    except Exception:
        # This runs before every request: no bad body (a RecursionError from
        # deeply nested JSON, say) may turn it into a 500 on every route.
        logger.exception("dump_version_fetch_unexpected url=%s", SERVING_VERSION_URL)
        return None
    if not isinstance(manifest, dict):
        return None
    manifest_map = cast(dict[str, object], manifest)
    if manifest_map.get("state") != "active":
        return None
    sha256_val = manifest_map.get("sha256")
    dump_ts_val = manifest_map.get("timestamp")
    if not isinstance(sha256_val, str) or not re.fullmatch(r"[a-f0-9]{64}", sha256_val):
        return None
    if not isinstance(dump_ts_val, str) or not dump_ts_val:
        return None
    return {"hash": sha256_val, "dump_ts": dump_ts_val}


def populate_dump_version() -> None:
    """before_request hook: stash the dump version on ``g`` for the requests that use it.

    /healthz must not wait for the bulk host: Fly stops sending requests to a machine
    whose health check is late.
    """
    if request.path.startswith("/v1/") or request.path == "/mcp":
        g.dump_version = fetch_latest_dump_version()


def with_dump_version(payload: dict[str, object], args: Mapping[str, object]) -> dict[str, object]:
    """Add the active dump version to a search payload unless ``include_dump`` is false."""
    dump_version = getattr(g, "dump_version", None)
    if dump_version is not None and bool(args.get("include_dump", True)):
        payload["dump_version"] = dump_version
    return payload


def attach_dump_version_header(response: Response) -> Response:
    info = cast(object, getattr(g, "dump_version", None))
    if isinstance(info, dict):
        hash_value = cast(dict[str, object], info).get("hash")
        if isinstance(hash_value, str):
            response.headers["X-Pandects-Dump-Hash"] = hash_value
    return response


__all__ = [
    "DUMPS_CACHE_TTL_SECONDS",
    "DUMPS_FAIL_TTL_SECONDS",
    "DUMPS_MANIFEST_CACHE_TTL_SECONDS",
    "DUMP_VERSION_CACHE_TTL_SECONDS",
    "DUMP_VERSION_FAILURE_TTL_SECONDS",
    "DumpVersionInfo",
    "SERVING_VERSION_URL",
    "PUBLIC_BULK_BASE_URL",
    "R2_BUCKET_NAME",
    "R2_ENDPOINT",
    "S3Client",
    "STORAGE_WAIT_SECONDS",
    "attach_dump_version_header",
    "build_r2_client",
    "current_dump_version_token",
    "dump_list_cached",
    "fetch_latest_dump_version",
    "populate_dump_version",
    "with_dump_version",
]
