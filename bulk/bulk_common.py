"""Code shared by the push (bulk/r2_publish.py) and bulk/restore_from_r2.py.

backend/services/dumps.py keeps its own copy of the R2 constants, because the
backend image does not ship bulk/. backend/tests/test_bulk_sync_metadata.py
checks that the two copies agree.

This module must run on the Python of bulk/.venv (3.9 on the maintainer's
machine) and on the bulk image's Python 3.12.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

R2_BUCKET_NAME = "pandects-bulk"
R2_ENDPOINT = "https://7b5e7846d94ee35b35e21999fc4fad5b.r2.cloudflarestorage.com"
PUBLIC_DEV_BASE = "https://bulk.pandects.org"

# The InnoDB FULLTEXT settings that section_text_search was built for:
# MariaDB's defaults.
FT_MIN_TOKEN_SIZE = 3
FT_ENABLE_STOPWORD = 1
FT_SERVER_STOPWORD_TABLE = ""

FULLTEXT_SETTINGS_SQL = """
    SELECT
        @@innodb_ft_min_token_size AS min_token_size,
        @@innodb_ft_enable_stopword AS enable_stopword,
        COALESCE(@@innodb_ft_server_stopword_table, '') AS stopword_table
"""


def fulltext_settings_ok(
    min_token_size: int | str, enable_stopword: int | str, stopword_table: str
) -> bool:
    return (
        int(min_token_size) == FT_MIN_TOKEN_SIZE
        and int(enable_stopword) == FT_ENABLE_STOPWORD
        and str(stopword_table) == FT_SERVER_STOPWORD_TABLE
    )


# Both indexes can agree on a superseded section. Check the source version
# against the reader's latest verified XML as well, before publication and
# after restore. Label-only counts read the mapping directly, so every
# mapping must point to an indexed section of the same agreement.
SECTION_TEXT_SEARCH_INTEGRITY_COLUMNS = (
    "source_count",
    "target_count",
    "missing_count",
    "extra_count",
    "version_mismatch_count",
    "source_hash_mismatch_count",
    "invalid_label_parent_count",
    "section_summary_mismatch",
    "stale_label_count",
    "label_count_mismatch",
    "agreement_index_mismatch",
)
SECTION_TEXT_SEARCH_INTEGRITY_SQL = """
    SELECT
        (SELECT COUNT(*) FROM latest_sections_search) AS source_count,
        (SELECT COUNT(*) FROM section_text_search) AS target_count,
        (
            SELECT COUNT(*)
            FROM sections s
            JOIN agreements a ON a.agreement_uuid = s.agreement_uuid
            JOIN xml x ON x.agreement_uuid = s.agreement_uuid
                      AND x.version = s.xml_version
                      AND x.latest = 1 AND x.status = 'verified'
            LEFT JOIN latest_sections_search indexed_section
              ON indexed_section.section_uuid = s.section_uuid
            WHERE indexed_section.section_uuid IS NULL
              AND COALESCE(LOWER(a.status), '') <> 'invalid'
              AND (COALESCE(a.gated, 0) <> 1 OR a.verified = 1)
        ) + (
            SELECT COUNT(*)
            FROM latest_sections_search source
            LEFT JOIN section_text_search target
              ON target.section_uuid = source.section_uuid
            WHERE target.section_uuid IS NULL
        ) AS missing_count,
        (
            SELECT COUNT(*)
            FROM section_text_search target
            LEFT JOIN latest_sections_search source
              ON source.section_uuid = target.section_uuid
            WHERE source.section_uuid IS NULL
        ) AS extra_count,
        (
            SELECT COUNT(*)
            FROM latest_sections_search source
            JOIN section_text_search target
              ON target.section_uuid = source.section_uuid
            LEFT JOIN sections source_section
              ON source_section.section_uuid = source.section_uuid
             AND source_section.agreement_uuid = source.agreement_uuid
            LEFT JOIN xml served_xml
              ON served_xml.agreement_uuid = source_section.agreement_uuid
             AND served_xml.version = source_section.xml_version
             AND served_xml.latest = 1
             AND served_xml.status = 'verified'
            WHERE served_xml.agreement_uuid IS NULL
               OR NOT (target.agreement_uuid <=> source.agreement_uuid)
               OR NOT (target.xml_version <=> source_section.xml_version)
        ) AS version_mismatch_count,
        (
            SELECT COUNT(*)
            FROM latest_sections_search source
            JOIN sections source_section
              ON source_section.section_uuid = source.section_uuid
            JOIN section_text_search target
              ON target.section_uuid = source.section_uuid
            WHERE target.source_xml_sha256 IS NULL
               OR NOT (
                   target.source_xml_sha256
                   <=> UNHEX(SHA2(source_section.xml_content, 256))
               )
        ) AS source_hash_mismatch_count,
        (
            SELECT COUNT(*)
            FROM latest_sections_search_standard_ids labels
            LEFT JOIN latest_sections_search indexed_section
              ON indexed_section.section_uuid = labels.section_uuid
             AND indexed_section.agreement_uuid = labels.agreement_uuid
            WHERE indexed_section.section_uuid IS NULL
        ) AS invalid_label_parent_count,
        (
            SELECT COUNT(*)
            FROM latest_sections_search indexed_section
            JOIN agreements a ON a.agreement_uuid = indexed_section.agreement_uuid
            WHERE COALESCE(LOWER(a.status), '') <> 'invalid'
              AND NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)
        ) <> (SELECT COALESCE(SUM(count_sections), 0) FROM summary_data) AS section_summary_mismatch,
        (
            SELECT COUNT(*) FROM latest_sections_search indexed_section
            JOIN sections s ON s.section_uuid = indexed_section.section_uuid
            WHERE NOT (indexed_section.section_standard_ids <=>
                       COALESCE(s.section_standard_id_gold_label, s.section_standard_id))
        ) + (
            SELECT COUNT(*) FROM latest_sections_search_standard_ids labels
            JOIN latest_sections_search indexed_section ON indexed_section.section_uuid = labels.section_uuid
            WHERE COALESCE(JSON_CONTAINS(indexed_section.section_standard_ids, JSON_QUOTE(labels.standard_id)), 0) <> 1
        ) AS stale_label_count,
        (SELECT COUNT(*) FROM latest_sections_search_standard_ids) <>
        (SELECT COALESCE(SUM(JSON_LENGTH(section_standard_ids)), 0) FROM latest_sections_search)
        AS label_count_mismatch,
        (
            SELECT COUNT(*) FROM (
                SELECT agreement_uuid FROM (
                    SELECT agreement_uuid, 1 AS in_index, 0 AS in_corpus FROM agreement_index_summary
                    UNION ALL
                    SELECT a.agreement_uuid, 0, 1 FROM agreements a
                    JOIN xml x ON x.agreement_uuid = a.agreement_uuid
                              AND x.latest = 1 AND x.status = 'verified'
                    WHERE COALESCE(LOWER(a.status), '') <> 'invalid'
                      AND NOT (COALESCE(a.gated, 0) = 1 AND COALESCE(a.verified, 0) = 0)
                ) AS memberships
                GROUP BY agreement_uuid
                HAVING SUM(in_index) <> 1 OR SUM(in_corpus) <> 1
            ) AS mismatched_agreements
        ) AS agreement_index_mismatch
"""


def section_search_integrity_failures(counts: Mapping[str, int]) -> dict[str, int]:
    """The first two counts must agree. Every other count must be zero."""
    failures = {
        key: int(counts[key])
        for key in SECTION_TEXT_SEARCH_INTEGRITY_COLUMNS[2:]
        if int(counts[key]) != 0
    }
    delta = int(counts["target_count"]) - int(counts["source_count"])
    if delta:
        failures["row_count_delta"] = delta
    return failures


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ProgressPrinter:
    """A boto3 transfer callback that prints one updating progress line."""

    def __init__(self, label: str, total_bytes: int) -> None:
        self.label = label
        self.total_bytes = total_bytes
        self.seen_bytes = 0
        self.last_percent = -1
        self.last_line_length = 0
        self.lock = threading.Lock()

    @staticmethod
    def _format_bytes(num_bytes: int) -> str:
        units = ["B", "KB", "MB", "GB", "TB"]
        value = float(num_bytes)
        unit = units[0]
        for unit in units:
            if value < 1024 or unit == units[-1]:
                break
            value /= 1024
        if unit == "B":
            return f"{int(value)} {unit}"
        return f"{value:.1f} {unit}"

    def __call__(self, chunk_size: int) -> None:
        with self.lock:
            self.seen_bytes += chunk_size
            if self.total_bytes == 0:
                percent = 100
            else:
                percent = min(int(self.seen_bytes * 100 / self.total_bytes), 100)

            if percent != self.last_percent or self.seen_bytes >= self.total_bytes:
                progress = (
                    f"\r   {self.label}: {percent:3d}% "
                    f"({self._format_bytes(self.seen_bytes)}/"
                    f"{self._format_bytes(self.total_bytes)})"
                )
                padded_progress = progress.ljust(self.last_line_length)
                sys.stdout.write(padded_progress)
                sys.stdout.flush()
                self.last_percent = percent
                self.last_line_length = len(padded_progress)

    def finish(self) -> None:
        with self.lock:
            if self.last_percent < 100:
                progress = (
                    f"\r   {self.label}: 100% "
                    f"({self._format_bytes(self.total_bytes)}/"
                    f"{self._format_bytes(self.total_bytes)})"
                )
                padded_progress = progress.ljust(self.last_line_length)
                sys.stdout.write(padded_progress)
            else:
                sys.stdout.write("\r".ljust(self.last_line_length))
            sys.stdout.write("\n")
            sys.stdout.flush()


# The MariaDB tools read the password from a 0600 option file, so it never
# shows in a process listing. The MariaDB client programs (mariadb,
# mysqldump) and the mydumper programs (mydumper, myloader) use two option
# file formats. bulk/push_to_r2.sh writes the same two formats in bash
# (write_db_option_files); a test checks that both writers agree.


def _check_password(password: str) -> None:
    if "\n" in password or "\r" in password:
        raise ValueError("MARIADB_PASSWORD must not contain a line break.")


def mariadb_client_option_text(password: str) -> str:
    """A [client] group for --defaults-extra-file of mariadb and mysqldump."""
    _check_password(password)
    escaped = password.replace("\\", "\\\\").replace('"', '\\"')
    return f'[client]\npassword="{escaped}"\n'


def mydumper_option_text(group: str, password: str) -> str:
    """A GLib key file group for --defaults-file of mydumper or myloader.

    The value is always in double quotes. mydumper 0.21.1 and myloader 0.10.0
    remove one pair of quotes around a value, so an unquoted password that
    starts and ends with a quote would lose them. A quote inside the value
    is kept as it is.
    """
    _check_password(password)
    escaped = password.replace("\\", "\\\\").replace(" ", "\\s").replace("\t", "\\t")
    return f'[{group}]\npassword="{escaped}"\n'


def write_private_file(path: Path, text: str) -> None:
    """Create a file readable only by its owner, failing if it exists."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(text)
