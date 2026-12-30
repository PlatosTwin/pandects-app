"""The Python steps of bulk/push_to_r2.sh.

Subcommands, in the order the push runs them:

- validate-private: check the private restore tables before the dumps and
  write the row count files that go into the restore manifest.
- upload: check for incomplete prior uploads, upload the dumps, their
  checksums and both manifests, then move the latest.* pointers.
- upload-changelog: upload the rolled changelog and point
  dumps/changelog.json at it.
- verify-public: check every public download against the bucket listing.

push_to_r2.sh passes every value as an argument. The MariaDB settings come
from MARIADB_* and the R2 keys from R2_ACCESS_KEY_ID and
R2_SECRET_ACCESS_KEY in the environment.

This script runs on the Python of bulk/.venv (3.9 on the maintainer's
machine).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from bulk_common import (
    FULLTEXT_SETTINGS_SQL,
    PUBLIC_DEV_BASE,
    R2_BUCKET_NAME,
    R2_ENDPOINT,
    SECTION_TEXT_SEARCH_INTEGRITY_SQL,
    ProgressPrinter,
    fulltext_settings_ok,
    section_search_integrity_failures,
    sha256_file,
)
from table_lists import read_row_filters, read_table_list
from verify_public_dumps import checksum_line, preflight_public_dumps, verify_dated_dump, verify_public_dumps


def table_names(qualified_csv: str) -> list[str]:
    """["t1", "t2"] from "db.t1,db.t2"; "" gives []."""
    return [entry.rsplit(".", 1)[-1] for entry in qualified_csv.split(",") if entry]


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise RuntimeError(f"Unsafe table identifier: {identifier!r}")
    return f"`{identifier}`"


# ── validate-private ────────────────────────────────────────────


def restore_row_counts_from(
    cursor: Any,
    *,
    restore_tables: list[str],
    private_tables: list[str],
    row_filters: dict[str, str],
    public_row_counts: dict[str, int],
) -> dict[str, int]:
    """Row counts of every restore table, as the dumps will hold them.

    Public tables take the counts that render_changelog.py precheck already
    wrote. Only the private tables are counted here. A filtered table counts
    only its dumped rows.
    """
    counts: dict[str, int] = {}
    for table in restore_tables:
        if table not in private_tables:
            if table not in public_row_counts:
                raise RuntimeError(
                    f"The precheck row counts have no count for {table}."
                )
            counts[table] = int(public_row_counts[table])
            continue
        where = f" WHERE {row_filters[table]}" if table in row_filters else ""
        cursor.execute(
            f"SELECT COUNT(*) AS row_count FROM {quote_identifier(table)}{where}"
        )
        row = cursor.fetchone()
        if row is None:
            raise RuntimeError(f"Could not count restore table: {table}")
        counts[table] = int(row["row_count"])
    return counts


def check_section_text_search(cursor: Any) -> int:
    """Fail unless section_text_search is ready to publish; return its row count."""
    cursor.execute(FULLTEXT_SETTINGS_SQL)
    fulltext_settings = cursor.fetchone()
    if fulltext_settings is None or not fulltext_settings_ok(
        fulltext_settings["min_token_size"],
        fulltext_settings["enable_stopword"],
        fulltext_settings["stopword_table"],
    ):
        raise RuntimeError(
            "section_text_search requires MariaDB's default InnoDB FULLTEXT "
            "minimum token size and stopword configuration."
        )
    cursor.execute(
        """
        SELECT COUNT(*) AS index_column_count
        FROM information_schema.STATISTICS
        WHERE TABLE_SCHEMA = DATABASE()
          AND TABLE_NAME = 'section_text_search'
          AND INDEX_TYPE = 'FULLTEXT'
          AND COLUMN_NAME = 'normalized_text'
        """
    )
    index_row = cursor.fetchone()
    if index_row is None or int(index_row["index_column_count"]) < 1:
        raise RuntimeError(
            "section_text_search must have a FULLTEXT index containing normalized_text."
        )

    cursor.execute(SECTION_TEXT_SEARCH_INTEGRITY_SQL)
    coverage = cursor.fetchone()
    if coverage is None:
        raise RuntimeError("Could not validate section_text_search coverage.")
    failures = section_search_integrity_failures(coverage)
    if failures:
        raise RuntimeError(
            "Section search indexes failed integrity validation: "
            + json.dumps(failures, sort_keys=True)
        )
    return int(coverage["target_count"])


# Every count must be zero. The load writes the two tables from `agreements`, so a
# count above zero means it has not run since the agreements last changed.
COMPANY_INTEGRITY_SQL = """
SELECT
    (SELECT COUNT(*) FROM agreement_company l
     LEFT JOIN company c ON c.company_id = l.company_id
     WHERE c.company_id IS NULL) AS links_without_company,
    (SELECT COUNT(*) FROM agreement_company l
     LEFT JOIN agreements a ON a.agreement_uuid = l.agreement_uuid
     WHERE a.agreement_uuid IS NULL) AS links_without_agreement,
    (SELECT COUNT(*) FROM agreement_company l
     JOIN agreements a ON a.agreement_uuid = l.agreement_uuid
     WHERE LOCATE(l.raw_name, IF(l.side = 'target', a.target, a.acquirer)) = 0
    ) AS links_with_an_old_name,
    (SELECT COUNT(*) FROM agreements a
     WHERE (a.status IS NULL OR a.status <> 'invalid')
       AND CONCAT_WS(' ', a.target, a.acquirer) REGEXP '[[:alnum:]]'
       AND NOT EXISTS (SELECT 1 FROM agreement_company l WHERE l.agreement_uuid = a.agreement_uuid)
    ) AS agreements_without_links
"""


def check_company_tables(cursor: Any) -> None:
    """Fail unless the company tables match the agreements being published."""
    cursor.execute(COMPANY_INTEGRITY_SQL)
    row = cursor.fetchone()
    if row is None:
        raise RuntimeError("Could not validate the company tables.")
    failures = {name: int(count) for name, count in row.items() if int(count)}
    if failures:
        raise RuntimeError(
            "Company tables are stale; run `python -m etl.agent companies load --apply`: "
            + json.dumps(failures, sort_keys=True)
        )


def validate_private(args: argparse.Namespace) -> None:
    import pymysql

    private_tables = read_table_list(args.private_tables_file)
    row_filters = read_row_filters(args.row_filters_file)
    restore_tables = table_names(args.restore_tables)
    public_row_counts = json.loads(args.public_row_counts.read_text())
    connection = pymysql.connect(
        host=os.environ["MARIADB_HOST"],
        port=int(os.environ.get("MARIADB_PORT", "3306")),
        user=os.environ["MARIADB_USER"],
        password=os.environ["MARIADB_PASSWORD"],
        database=os.environ["MARIADB_DATABASE"],
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        read_timeout=300,
    )
    try:
        with connection.cursor() as cursor:
            restore_row_counts = restore_row_counts_from(
                cursor,
                restore_tables=restore_tables,
                private_tables=private_tables,
                row_filters=row_filters,
                public_row_counts=public_row_counts,
            )
            row_counts = {table: restore_row_counts[table] for table in private_tables}
            if "section_text_search" in private_tables:
                target_count = check_section_text_search(cursor)
                row_counts["section_text_search"] = target_count
                restore_row_counts["section_text_search"] = target_count
            if "agreement_company" in private_tables:
                check_company_tables(cursor)

        args.private_counts_out.write_text(
            json.dumps(row_counts, sort_keys=True) + "\n"
        )
        args.restore_counts_out.write_text(
            json.dumps(restore_row_counts, sort_keys=True) + "\n"
        )
    finally:
        connection.close()


# ── upload ──────────────────────────────────────────────────────


def make_r2_client() -> Any:
    import boto3
    from botocore.config import Config

    session = boto3.session.Session()
    return session.client(
        service_name="s3",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        endpoint_url=R2_ENDPOINT,
        config=Config(
            connect_timeout=30,
            read_timeout=300,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def build_dump_manifest(
    *,
    dump_name: str,
    timestamp: str,
    size_bytes: int,
    sha256: str,
    dump_key: str,
    checksum_key: str,
    changelog_key: str,
) -> dict[str, Any]:
    """The public dumps/*.manifest.json, which dumps/latest.json points at."""
    return {
        "filename": dump_name,
        "timestamp": timestamp,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "download_url": f"{PUBLIC_DEV_BASE}/{dump_key}",
        "checksum_url": f"{PUBLIC_DEV_BASE}/{checksum_key}",
        "download_url_dev": f"{PUBLIC_DEV_BASE}/{dump_key}",
        "checksum_url_dev": f"{PUBLIC_DEV_BASE}/{checksum_key}",
        "changelog_key": changelog_key,
        "changelog_url": f"{PUBLIC_DEV_BASE}/dumps/changelog.json",
    }


def build_logical_manifest(
    *,
    timestamp: str,
    logical_key: str,
    logical_sha256: str,
    logical_size_bytes: int,
    logical_checksum_key: str,
    public_dump_key: str,
    public_dump_sha256: str,
    public_dump_size_bytes: int,
    restore_tables_csv: str,
    public_tables_csv: str,
    private_restore_tables_csv: str,
    private_table_row_counts: dict[str, int],
    restore_table_row_counts: dict[str, int],
) -> dict[str, Any]:
    """The private manifest v2 that restore_from_r2.py validates."""
    return {
        "manifest_version": 2,
        "timestamp": timestamp,
        "logical_key": logical_key,
        "logical_sha256": logical_sha256,
        "logical_size_bytes": logical_size_bytes,
        "logical_checksum_key": logical_checksum_key,
        "public_dump_key": public_dump_key,
        "public_dump_sha256": public_dump_sha256,
        "public_dump_size_bytes": public_dump_size_bytes,
        "tables": restore_tables_csv.split(","),
        "restore_tables": table_names(restore_tables_csv),
        "public_tables": table_names(public_tables_csv),
        "private_restore_tables": table_names(private_restore_tables_csv),
        "private_table_row_counts": private_table_row_counts,
        "restore_table_row_counts": restore_table_row_counts,
    }


def upload_with_progress(
    client: Any, path: Path, key: str, acl: str, label: str
) -> None:
    print(f"📤 Uploading {label}: {key}")
    progress = ProgressPrinter(label, path.stat().st_size)
    client.upload_file(
        str(path),
        R2_BUCKET_NAME,
        key,
        ExtraArgs={"ACL": acl},
        Callback=progress,
    )
    progress.finish()


def update_latest_pointer(client: Any, src_key: str, dst_key: str, acl: str) -> None:
    print(f"   ↪ {dst_key} <= {src_key}")
    client.copy_object(
        Bucket=R2_BUCKET_NAME,
        CopySource={"Bucket": R2_BUCKET_NAME, "Key": src_key},
        Key=dst_key,
        ACL=acl,
    )


def upload(args: argparse.Namespace, client: Any = None) -> None:
    if client is None:
        client = make_r2_client()
    private_table_row_counts = json.loads(args.private_counts.read_text())
    restore_table_row_counts = json.loads(args.restore_counts.read_text())
    dump_path: Path = args.sql_dump
    preflight_public_dumps(client, dump_path.name)

    logical_path: Path = args.logical_archive
    logical_checksum_path: Path = args.logical_checksum
    logical_key = f"logical_backups/backup_{args.timestamp}.tar.gz"
    logical_checksum_key = f"{logical_key}.sha256"

    upload_with_progress(client, logical_path, logical_key, "private", "logical backup")
    upload_with_progress(
        client,
        logical_checksum_path,
        logical_checksum_key,
        "private",
        "logical checksum",
    )
    print(f"   ✅ Logical backup uploaded: {logical_key}")

    checksum_path: Path = args.sql_checksum
    dump_key = f"dumps/{dump_path.name}"
    checksum_key = f"dumps/{checksum_path.name}"
    dump_sha256 = sha256_file(dump_path)
    if checksum_path.read_bytes() != checksum_line(dump_sha256, dump_path.name):
        raise ValueError(f"Incorrect checksum or filename in {checksum_path.name}")

    upload_with_progress(client, dump_path, dump_key, "public-read", "dump")
    upload_with_progress(client, checksum_path, checksum_key, "public-read", "checksum")

    # Deterministic key; the changelog itself is rolled up and uploaded by
    # upload-changelog, after this upload has succeeded.
    changelog_key = f"dumps/changelog_{args.timestamp}.json"

    logical_sha256 = sha256_file(logical_path)

    manifest = build_dump_manifest(
        dump_name=dump_path.name,
        timestamp=utc_now(),
        size_bytes=dump_path.stat().st_size,
        sha256=dump_sha256,
        dump_key=dump_key,
        checksum_key=checksum_key,
        changelog_key=changelog_key,
    )
    manifest_path = dump_path.with_name(dump_path.name + ".manifest.json")
    print(f"📝 Writing manifest to {manifest_path}")
    manifest_path.write_text(json.dumps(manifest, indent=2))

    manifest_key = f"dumps/{manifest_path.name}"
    upload_with_progress(client, manifest_path, manifest_key, "public-read", "manifest")

    logical_manifest = build_logical_manifest(
        timestamp=utc_now(),
        logical_key=logical_key,
        logical_sha256=logical_sha256,
        logical_size_bytes=logical_path.stat().st_size,
        logical_checksum_key=logical_checksum_key,
        public_dump_key=dump_key,
        public_dump_sha256=dump_sha256,
        public_dump_size_bytes=dump_path.stat().st_size,
        restore_tables_csv=args.restore_tables,
        public_tables_csv=args.public_tables,
        private_restore_tables_csv=args.private_restore_tables,
        private_table_row_counts=private_table_row_counts,
        restore_table_row_counts=restore_table_row_counts,
    )
    logical_manifest_path = logical_path.with_suffix(
        logical_path.suffix + ".manifest.json"
    )
    print(f"📝 Writing logical manifest to {logical_manifest_path}")
    logical_manifest_path.write_text(json.dumps(logical_manifest, indent=2))

    logical_manifest_key = f"logical_backups/{logical_manifest_path.name}"
    upload_with_progress(
        client,
        logical_manifest_path,
        logical_manifest_key,
        "private",
        "logical manifest",
    )

    verify_dated_dump(dump_path.name, manifest)

    # The backend reads latest.json, so promote it only after the other pointers.
    print("🔁 Updating latest.* pointers...")
    update_latest_pointer(client, logical_key, "logical_backups/latest.tar.gz", "private")
    update_latest_pointer(client, logical_checksum_key, "logical_backups/latest.tar.gz.sha256", "private")
    update_latest_pointer(client, logical_manifest_key, "logical_backups/latest.json", "private")
    update_latest_pointer(client, dump_key, "dumps/latest.sql.gz", "public-read")
    print("   ↪ dumps/latest.sql.gz.sha256 for latest.sql.gz")
    client.put_object(
        Bucket=R2_BUCKET_NAME,
        Key="dumps/latest.sql.gz.sha256",
        Body=checksum_line(dump_sha256, "latest.sql.gz"),
        ACL="public-read",
        ContentType="text/plain",
    )
    update_latest_pointer(client, manifest_key, "dumps/latest.json", "public-read")

    print("✅ All uploads successful.")


def upload_changelog(args: argparse.Namespace, client: Any = None) -> None:
    if client is None:
        client = make_r2_client()
    changelog_key = f"dumps/changelog_{args.timestamp}.json"
    print(f"📤 Uploading changelog: {changelog_key}")
    client.upload_file(
        str(args.changelog_json),
        R2_BUCKET_NAME,
        changelog_key,
        ExtraArgs={"ACL": "public-read"},
    )
    print(f"   ↪ dumps/changelog.json <= {changelog_key}")
    client.copy_object(
        Bucket=R2_BUCKET_NAME,
        CopySource={"Bucket": R2_BUCKET_NAME, "Key": changelog_key},
        Key="dumps/changelog.json",
        ACL="public-read",
    )
    print("✅ Changelog uploaded.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-private")
    validate.add_argument("--private-tables-file", type=Path, required=True)
    validate.add_argument("--row-filters-file", type=Path, required=True)
    validate.add_argument(
        "--restore-tables", required=True, help="db.table names, comma separated"
    )
    validate.add_argument(
        "--public-row-counts",
        type=Path,
        required=True,
        help="the row counts JSON that render_changelog.py precheck wrote",
    )
    validate.add_argument("--private-counts-out", type=Path, required=True)
    validate.add_argument("--restore-counts-out", type=Path, required=True)

    up = sub.add_parser("upload")
    up.add_argument("--timestamp", required=True)
    up.add_argument("--logical-archive", type=Path, required=True)
    up.add_argument("--logical-checksum", type=Path, required=True)
    up.add_argument("--sql-dump", type=Path, required=True)
    up.add_argument("--sql-checksum", type=Path, required=True)
    up.add_argument(
        "--public-tables", required=True, help="db.table names, comma separated"
    )
    up.add_argument(
        "--private-restore-tables",
        required=True,
        help="db.table names, comma separated",
    )
    up.add_argument(
        "--restore-tables", required=True, help="db.table names, comma separated"
    )
    up.add_argument("--private-counts", type=Path, required=True)
    up.add_argument("--restore-counts", type=Path, required=True)

    changelog = sub.add_parser("upload-changelog")
    changelog.add_argument("--timestamp", required=True)
    changelog.add_argument("--changelog-json", type=Path, required=True)
    verify = sub.add_parser("verify-public")
    verify.add_argument("--changelog-json", type=Path, help="Expected changelog from this release")
    verify.add_argument("--snapshot-out", type=Path, help="Write verified dated downloads as JSON")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "validate-private":
        validate_private(args)
    elif args.command == "upload":
        upload(args)
    elif args.command == "upload-changelog":
        upload_changelog(args)
    else:
        verify_public_dumps(make_r2_client(), args.changelog_json, args.snapshot_out)


if __name__ == "__main__":
    main()
