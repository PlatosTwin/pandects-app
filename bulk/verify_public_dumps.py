"""Read-only checks for the public SQL downloads. Runs on Python 3.9+."""

from __future__ import annotations

import json
import re
from http.client import HTTPSConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from bulk_common import PUBLIC_DEV_BASE, R2_BUCKET_NAME

_DATED_SQL = re.compile(r"public_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.sql\.gz")
_BASE = f"{PUBLIC_DEV_BASE}/dumps/"
_PUBLISHED_DUMPS = Path(__file__).resolve().parents[1] / "frontend/scripts/published-dumps.json"


def checksum_line(digest: str, filename: str) -> bytes:
    return f"{digest}  {filename}\n".encode("ascii")


def _read(filename: str, *, expected_size: int | None = None) -> bytes:
    """Only contact the configured host. Never follow redirects or read SQL bodies."""
    method = "HEAD" if expected_size is not None else "GET"
    conn = HTTPSConnection(urlsplit(PUBLIC_DEV_BASE).netloc, timeout=20)
    try:
        conn.request(method, f"/dumps/{filename}", headers={"User-Agent": "pandects-release-check/1.0"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"{method} {_BASE}{filename} returned HTTP {response.status}")
            if expected_size is not None:
                if response.getheader("Content-Length") != str(expected_size):
                    raise ValueError(f"Unexpected download size for {filename}")
                return b""
            limit = 4_000_000 if filename == "changelog.json" else 16_384
            data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError(f"Unexpectedly large metadata file {filename}")
            return data
    finally:
        conn.close()


def _verify_pair(filename: str, manifest: dict[str, Any]) -> None:
    _read(filename, expected_size=manifest["size_bytes"])
    if _read(f"{filename}.sha256") != checksum_line(manifest["sha256"], filename):
        raise ValueError(f"Wrong SHA-256 or filename in {filename}.sha256")


def verify_dated_dump(filename: str, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    if not _DATED_SQL.fullmatch(filename):
        raise ValueError(f"Invalid dated dump name {filename!r}")
    manifest = json.loads(_read(f"{filename}.manifest.json"))
    if not isinstance(manifest, dict) or manifest.get("filename") != filename:
        raise ValueError(f"Wrong manifest filename for {filename}")
    if expected is not None and expected != manifest:
        raise ValueError(f"Public manifest differs from the local release for {filename}")
    size = manifest.get("size_bytes")
    digest = manifest.get("sha256")
    if type(size) is not int or size < 1 or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid size or digest for {filename}")
    for suffix in ("", "_dev"):
        if manifest.get(f"download_url{suffix}") != _BASE + filename:
            raise ValueError(f"Wrong download_url{suffix} for {filename}")
        if manifest.get(f"checksum_url{suffix}") != _BASE + filename + ".sha256":
            raise ValueError(f"Wrong checksum_url{suffix} for {filename}")
    _verify_pair(filename, manifest)
    return manifest


def _dump_inventory(client: Any, *, incoming: str | None = None) -> tuple[dict[str, int], dict[str, str]]:
    # The public API listing can be cached, and several dumps predate the changelog.
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=R2_BUCKET_NAME, Prefix="dumps/")
    sizes = {
        obj["Key"].removeprefix("dumps/"): obj["Size"]
        for page in pages for obj in page.get("Contents", [])
        if obj["Key"].startswith("dumps/")
    }
    # A complete dated release can disappear without leaving a manifest or
    # checksum in the listing. Protect both the last alias and the inventory
    # used by the next release, including downloads older than the changelog.
    published_hashes: dict[str, str] = {}
    for release in json.loads(_PUBLISHED_DUMPS.read_bytes()):
        name = release["timestamp"] + ".sql.gz"
        if not _DATED_SQL.fullmatch(name):
            raise ValueError(f"Invalid dated dump name in {_PUBLISHED_DUMPS}: {name!r}")
        if name != incoming and sizes.get(name) != release["size_bytes"]:
            raise ValueError(
                f"Missing or resized published download: dumps/{name}. "
                "Restore it from the original release. See bulk/README.md (Failure recovery)."
            )
        published_hashes[name] = release["sha256"]
    return sizes, published_hashes


def preflight_public_dumps(client: Any, incoming: str) -> None:
    """Stop a new publish if a prior upload left an incomplete dated download."""
    if not _DATED_SQL.fullmatch(incoming):
        raise ValueError(f"Invalid dated dump name {incoming!r}")
    sizes, _ = _dump_inventory(client, incoming=incoming)
    suffixes = ("", ".sha256", ".manifest.json")
    dated = {
        name.removesuffix(".sha256").removesuffix(".manifest.json")
        for name in sizes if name.endswith((".sql.gz", ".sql.gz.sha256", ".sql.gz.manifest.json"))
    }
    # This upload supplies its own three files and replaces the rolling aliases.
    for name in sorted(dated - {incoming, "latest.sql.gz"}):
        incomplete = [name + suffix for suffix in suffixes if sizes.get(name + suffix, 0) <= 0]
        if incomplete:
            raise ValueError(
                f"Incomplete prior upload. Missing or empty files in dumps/ include {', '.join(incomplete)}. "
                "Restore them from the original release before publishing. See bulk/README.md (Failure recovery)."
            )


def verify_public_dumps(
    client: Any, changelog_json: Path | None = None, snapshot_out: Path | None = None
) -> None:
    sizes, published_hashes = _dump_inventory(client)
    changelog = json.loads(_read("changelog.json"))
    if changelog_json is not None and changelog != json.loads(changelog_json.read_bytes()):
        raise ValueError("The public changelog differs from this release")
    for name in sizes:
        if name.endswith((".sql.gz.sha256", ".sql.gz.manifest.json")):
            sql = name.removesuffix(".sha256").removesuffix(".manifest.json")
            if sql not in sizes:
                raise ValueError(f"Missing SQL download for {name}")
    manifests = {}
    for name in sorted(sizes):
        if name == "latest.sql.gz" or not name.endswith(".sql.gz"):
            continue
        print(f"Checking {name}")
        manifest = verify_dated_dump(name)
        if manifest["size_bytes"] != sizes[name]:
            raise ValueError(f"R2 size mismatch for {name}")
        if name in published_hashes and manifest["sha256"] != published_hashes[name]:
            raise ValueError(f"Manifest differs from the published checksum for {name}")
        manifests[name] = manifest

    releases = changelog["releases"]
    if not releases or not manifests:
        raise ValueError("Expected at least one public release")
    for release in releases:
        filename = release["dump_key"].removeprefix("dumps/")
        if (release["dump_key"] != "dumps/" + filename or filename not in manifests
                or manifests[filename]["sha256"] != release["dump_sha256"]):
            raise ValueError(f"No matching public dump for {filename} in the changelog")

    newest = max(manifests)
    latest = json.loads(_read("latest.json"))
    if releases[0]["dump_key"] != f"dumps/{newest}" or latest != manifests[newest]:
        raise ValueError(f"Latest manifest and changelog must identify {newest}")
    if latest["size_bytes"] != sizes.get("latest.sql.gz"):
        raise ValueError("R2 size mismatch for latest.sql.gz")
    _verify_pair("latest.sql.gz", latest)
    print(f"Verified {len(manifests)} dated downloads and latest.sql.gz")
    if snapshot_out is not None:
        snapshot = [
            {
                "timestamp": name.removesuffix(".sql.gz"),
                "sha256": manifests[name]["sha256"],
                "size_bytes": manifests[name]["size_bytes"],
            }
            for name in sorted(manifests, reverse=True)
        ]
        snapshot_out.write_text(json.dumps(snapshot, indent=2) + "\n")
        print(f"Wrote {snapshot_out}")
