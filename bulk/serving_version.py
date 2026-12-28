"""Record what the production API serves, independently of the newest download.

Run locally from restore_prod.sh with the publisher's R2 credentials. The restore
machine needs only read access. Nothing from the private manifest is published.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from bulk_common import R2_BUCKET_NAME
from r2_publish import make_r2_client

KEY = "serving/active.json"
HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE.parent / "frontend/scripts/published-dumps.json"
# The API caps cached versions at 30s. Give in-flight reads time to drain too.
DRAIN_SECONDS = 40


def _write(client: Any, payload: dict[str, str], **conditions: str) -> None:
    client.put_object(
        Bucket=R2_BUCKET_NAME, Key=KEY, ContentType="application/json",
        CacheControl="no-store", Body=json.dumps(payload).encode(), **conditions,
    )


def _read(client: Any, key: str) -> dict[str, Any]:
    return json.loads(client.get_object(Bucket=R2_BUCKET_NAME, Key=key)["Body"].read())


def prepare(client: Any, snapshot: dict[str, Any]) -> str:
    """Check both release pointers before invalidating the previous API version."""
    public = _read(client, "dumps/latest.json")
    logical = _read(client, "logical_backups/latest.json")
    filename = snapshot["timestamp"] + ".sql.gz"
    sha = snapshot["sha256"]
    if not (
        re.fullmatch(r"[a-f0-9]{64}", sha)
        and public["filename"] == filename
        and public["sha256"] == logical["public_dump_sha256"] == sha
        and logical["public_dump_key"] == "dumps/" + filename
        and isinstance(public["timestamp"], str) and public["timestamp"]
    ):
        raise ValueError("The download, logical backup and release checkout disagree.")
    # Pin the public timestamp too. The logical archive has a different timestamp.
    _write(client, {"state": "restoring", "target": sha, "timestamp": public["timestamp"]})
    time.sleep(DRAIN_SECONDS)
    return sha


def activate(client: Any, sha: str) -> None:
    """Publish only the verified target, even if latest changed during the load."""
    response = client.get_object(Bucket=R2_BUCKET_NAME, Key=KEY)
    pending = json.loads(response["Body"].read())
    if not re.fullmatch(r"[a-f0-9]{64}", sha):
        raise ValueError("Expected the verified public SHA-256.")
    if pending.get("state") == "active" and pending.get("sha256") == sha:
        return  # A retry after an ambiguous upload response.
    if pending.get("state") != "restoring" or pending.get("target") != sha:
        raise ValueError("The pending restore changed. Check the verified hash.")
    _write(client, {"state": "active", "sha256": sha, "timestamp": pending["timestamp"]},
           IfMatch=response["ETag"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    commands.add_parser("prepare")
    commands.add_parser("activate").add_argument("sha")
    args = parser.parse_args()

    env = HERE / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key in {"R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"}:
                os.environ[key] = value
    client = make_r2_client()
    if args.action == "prepare":
        print(prepare(client, json.loads(SNAPSHOT.read_text())[0]))
    else:
        activate(client, args.sha)


if __name__ == "__main__":
    main()
