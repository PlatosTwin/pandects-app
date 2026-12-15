#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
PYTHON_BIN="${VENV_DIR}/bin/python3"

usage() {
  cat <<'USAGE'
Usage: bulk/push_to_r2.sh
       bulk/push_to_r2.sh --dump-only OUTPUT_DIR [--tables t1,t2,...]

With no arguments: regenerate schema docs, run the changelog prechecks, take
the private logical backup and the public SQL dump, upload both to R2, and
roll the changelog release.

--dump-only OUTPUT_DIR   Only take the two dumps (OUTPUT_DIR/logical and
                         OUTPUT_DIR/public.sql.gz) against the local MariaDB
                         and stop. Nothing is uploaded, no docs or changelog
                         files are touched, and no R2 credentials are needed.
--tables t1,t2,...       With --dump-only, restrict both dumps to these
                         tables (each must be in a table allowlist).
USAGE
}

DUMP_ONLY_DIR=""
DUMP_ONLY_TABLES=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dump-only)
      [ "$#" -ge 2 ] || { usage >&2; exit 2; }
      DUMP_ONLY_DIR="$2"
      shift 2
      ;;
    --tables)
      [ "$#" -ge 2 ] || { usage >&2; exit 2; }
      DUMP_ONLY_TABLES="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "❌ Error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done
if [ -n "$DUMP_ONLY_TABLES" ] && [ -z "$DUMP_ONLY_DIR" ]; then
  echo "❌ Error: --tables is only allowed with --dump-only." >&2
  exit 2
fi

# ── Config ──────────────────────────────────────────────────────
# Load DB env from backend/.env and only R2 env from bulk/.env.
if [ -f "${REPO_ROOT}/backend/.env" ]; then
    set -a
    source "${REPO_ROOT}/backend/.env"
    set +a
fi

# Exports only the two R2 keys from an env file and ignores every other line.
load_r2_env() {
    local key value
    while IFS='=' read -r key value; do
        case "$key" in
            R2_ACCESS_KEY_ID|R2_SECRET_ACCESS_KEY)
                export "$key=$value"
                ;;
        esac
    done < <(grep -E '^(R2_ACCESS_KEY_ID|R2_SECRET_ACCESS_KEY)=' "$1" || true)
}

if [ -f "${SCRIPT_DIR}/.env" ]; then
    load_r2_env "${SCRIPT_DIR}/.env"
fi

# R2 Credentials should be exported in the environment:
# export R2_ACCESS_KEY_ID="..."
# export R2_SECRET_ACCESS_KEY="..."

R2_BUCKET_NAME="pandects-bulk"
R2_ENDPOINT="https://7b5e7846d94ee35b35e21999fc4fad5b.r2.cloudflarestorage.com"
PUBLIC_DEV_BASE="https://bulk.pandects.org"

# Local paths. A full push writes several GB here; set BULK_ARTIFACT_ROOT to
# use another disk.
BACKUP_ROOT="${BULK_ARTIFACT_ROOT:-/tmp/db_sync_artifacts}"
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
SESSION_DIR="${BACKUP_ROOT}/${TIMESTAMP}"

SQL_DUMP_FILE="${SESSION_DIR}/public_${TIMESTAMP}.sql.gz"
TARGET_DB="${MARIADB_DATABASE:-pdx}"

# Public product tables. Shared with bulk/schema_docs/generate_schema_docs.py so
# the public schema docs always cover exactly the downloadable SQL dump.
PUBLIC_TABLES_FILE="${SCRIPT_DIR}/public_tables.txt"
PRIVATE_RESTORE_TABLES_FILE="${SCRIPT_DIR}/private_restore_tables.txt"
# Tables dumped with a row filter (both dumps), e.g. xml keeps only latest = 1.
# Shared with the row counts below and bulk/changelog/render_changelog.py so
# every recorded count matches what the dumps hold.
DUMP_ROW_FILTERS_FILE="${SCRIPT_DIR}/dump_row_filters.txt"

for table_file in "$PUBLIC_TABLES_FILE" "$PRIVATE_RESTORE_TABLES_FILE" "$DUMP_ROW_FILTERS_FILE"; do
  if [ ! -f "$table_file" ]; then
    echo "❌ Error: table allowlist not found: ${table_file}."
    exit 1
  fi
done

read_table_file() {
  local table_file="$1"
  while IFS= read -r table; do
    table="${table%%#*}"
    table="$(printf '%s' "$table" | tr -d '[:space:]')"
    [ -n "$table" ] && printf '%s\n' "$table"
  done < "$table_file"
}

PUBLIC_TABLES=()
PRIVATE_RESTORE_TABLES=()
while IFS= read -r table; do
  PUBLIC_TABLES+=("$table")
done < <(read_table_file "$PUBLIC_TABLES_FILE")
while IFS= read -r table; do
  PRIVATE_RESTORE_TABLES+=("$table")
done < <(read_table_file "$PRIVATE_RESTORE_TABLES_FILE")

if [ "${#PUBLIC_TABLES[@]}" -eq 0 ]; then
    echo "❌ Error: no tables found in ${PUBLIC_TABLES_FILE}."
    exit 1
fi

RESTORE_TABLES=("${PUBLIC_TABLES[@]}")
if [ "${#PRIVATE_RESTORE_TABLES[@]}" -gt 0 ]; then
  RESTORE_TABLES+=("${PRIVATE_RESTORE_TABLES[@]}")
fi
if [ "$(printf '%s\n' "${RESTORE_TABLES[@]}" | sort -u | wc -l | tr -d ' ')" -ne "${#RESTORE_TABLES[@]}" ]; then
    echo "❌ Error: duplicate table across public and private restore allowlists."
    exit 1
fi

# --dump-only --tables: keep only the named tables, in allowlist order.
if [ -n "$DUMP_ONLY_TABLES" ]; then
  REQUESTED_TABLES=()
  while IFS= read -r table; do
    [ -n "$table" ] && REQUESTED_TABLES+=("$table")
  done < <(printf '%s\n' "$DUMP_ONLY_TABLES" | tr ',' '\n' | tr -d ' \t')
  if [ "${#REQUESTED_TABLES[@]}" -eq 0 ]; then
    echo "❌ Error: --tables names no tables."
    exit 1
  fi
  for table in "${REQUESTED_TABLES[@]}"; do
    if ! printf '%s\n' "${RESTORE_TABLES[@]}" | grep -qxF "$table"; then
      echo "❌ Error: --tables names ${table}, which is in no table allowlist."
      exit 1
    fi
  done
  keep_requested() {
    local table
    for table in "$@"; do
      if printf '%s\n' "${REQUESTED_TABLES[@]}" | grep -qxF "$table"; then
        printf '%s\n' "$table"
      fi
    done
  }
  PUBLIC_TABLES_ALL=("${PUBLIC_TABLES[@]}")
  PUBLIC_TABLES=()
  while IFS= read -r table; do
    PUBLIC_TABLES+=("$table")
  done < <(keep_requested "${PUBLIC_TABLES_ALL[@]}")
  PRIVATE_RESTORE_TABLES_ALL=(${PRIVATE_RESTORE_TABLES[@]+"${PRIVATE_RESTORE_TABLES[@]}"})
  PRIVATE_RESTORE_TABLES=()
  while IFS= read -r table; do
    PRIVATE_RESTORE_TABLES+=("$table")
  done < <(keep_requested ${PRIVATE_RESTORE_TABLES_ALL[@]+"${PRIVATE_RESTORE_TABLES_ALL[@]}"})
  RESTORE_TABLES=(${PUBLIC_TABLES[@]+"${PUBLIC_TABLES[@]}"} ${PRIVATE_RESTORE_TABLES[@]+"${PRIVATE_RESTORE_TABLES[@]}"})
  if [ "${#PUBLIC_TABLES[@]}" -eq 0 ]; then
    echo "❌ Error: --tables must name at least one table from ${PUBLIC_TABLES_FILE}."
    exit 1
  fi
fi

# Row filters: "<table> <WHERE condition>" per line; # starts a comment.
FILTERED_TABLES=()
FILTERED_WHERES=()
while IFS= read -r line; do
  line="${line%%#*}"
  read -r table where <<< "$line" || true
  [ -n "${table:-}" ] || continue
  if [ -z "${where:-}" ]; then
    echo "❌ Error: row filter for ${table} has no WHERE condition in ${DUMP_ROW_FILTERS_FILE}."
    exit 1
  fi
  if [ "${#FILTERED_TABLES[@]}" -gt 0 ] && printf '%s\n' "${FILTERED_TABLES[@]}" | grep -qxF "$table"; then
    echo "❌ Error: duplicate row filter for ${table} in ${DUMP_ROW_FILTERS_FILE}."
    exit 1
  fi
  if [ -z "$DUMP_ONLY_TABLES" ] && ! printf '%s\n' "${RESTORE_TABLES[@]}" | grep -qxF "$table"; then
    echo "❌ Error: row filter names ${table}, which is in no table allowlist."
    exit 1
  fi
  FILTERED_TABLES+=("$table")
  FILTERED_WHERES+=("$where")
done < "$DUMP_ROW_FILTERS_FILE"

# Prints the row filter for a table and succeeds, or fails if it has none.
row_filter_for() {
  local i
  for ((i = 0; i < ${#FILTERED_TABLES[@]}; i++)); do
    if [ "${FILTERED_TABLES[$i]}" = "$1" ]; then
      printf '%s' "${FILTERED_WHERES[$i]}"
      return 0
    fi
  done
  return 1
}

qualified_tables_csv() {
  local csv=""
  for table in "$@"; do
    if [ -n "$csv" ]; then
      csv+=","
    fi
    csv+="${TARGET_DB}.${table}"
  done
  printf '%s' "$csv"
}

RESTORE_TABLES_LIST="$(qualified_tables_csv "${RESTORE_TABLES[@]}")"
PUBLIC_TABLES_LIST="$(qualified_tables_csv "${PUBLIC_TABLES[@]}")"
PRIVATE_RESTORE_TABLES_LIST=""
if [ "${#PRIVATE_RESTORE_TABLES[@]}" -gt 0 ]; then
  PRIVATE_RESTORE_TABLES_LIST="$(qualified_tables_csv "${PRIVATE_RESTORE_TABLES[@]}")"
fi

# ── Dump helpers ────────────────────────────────────────────────
# Both dumps take every table whole except those in dump_row_filters.txt,
# which are dumped in a second pass with their WHERE condition.

# Splits "$@" into the globals DUMP_UNFILTERED and DUMP_FILTERED.
split_by_row_filter() {
  local table
  DUMP_UNFILTERED=()
  DUMP_FILTERED=()
  for table in "$@"; do
    if row_filter_for "$table" > /dev/null; then
      DUMP_FILTERED+=("$table")
    else
      DUMP_UNFILTERED+=("$table")
    fi
  done
}

mydumper_conn_args() {
  MYDUMPER_ARGS=(
    --host="${MARIADB_HOST}"
    --port="${MARIADB_PORT:-3306}"
    --user="${MARIADB_USER}"
    --password="${MARIADB_PASSWORD}"
    --database="${TARGET_DB}"
    --threads="${MYDUMPER_THREADS:-6}"
    --rows="${MYDUMPER_ROWS:-100000}"
  )
}

# Copies the table sections of a part dump's metadata into the main metadata,
# ahead of the main file's closing [config] block, and keeps the larger
# max-statement-size so a newer myloader sizes its buffer for every table.
merge_mydumper_metadata() {
  local main_metadata="$1"
  local part_metadata="$2"
  local merged="${main_metadata}.merged"
  awk -v part="$part_metadata" '
    BEGIN {
      in_table = 0; sections = ""; part_max = 0
      while ((getline line < part) > 0) {
        if (line ~ /^\[`/) in_table = 1
        else if (line ~ /^\[/ || line ~ /^# Finished/) in_table = 0
        if (in_table) sections = sections line "\n"
        if (line ~ /^max-statement-size *=/) {
          value = line; sub(/^max-statement-size *= */, "", value); part_max = value + 0
        }
      }
      close(part)
      if (sections == "") { failed = 1; exit 2 }
    }
    { lines[NR] = $0; if ($0 == "[config]") last_config = NR }
    END {
      if (failed) { print "no table section in " part > "/dev/stderr"; exit 2 }
      if (last_config <= 1) last_config = NR + 1
      for (i = 1; i < last_config; i++) print lines[i]
      printf "%s", sections
      for (i = last_config; i <= NR; i++) {
        line = lines[i]
        if (line ~ /^max-statement-size *=/) {
          value = line; sub(/^max-statement-size *= */, "", value)
          if (part_max > value + 0) line = "max-statement-size = " part_max
        }
        print line
      }
    }
  ' "$main_metadata" > "$merged"
  mv "$merged" "$main_metadata"
}

# Private logical backup for the production restore (myloader reads the dir).
run_logical_dump() {
  local outdir="$1"
  shift
  local table where part_dir file name
  split_by_row_filter "$@"
  mydumper_conn_args
  if [ "${#DUMP_UNFILTERED[@]}" -eq 0 ]; then
    echo "❌ Error: the logical dump needs at least one table without a row filter."
    exit 1
  fi
  mkdir -p "$outdir"
  mydumper "${MYDUMPER_ARGS[@]}" \
    --tables-list="$(qualified_tables_csv "${DUMP_UNFILTERED[@]}")" \
    --outputdir="$outdir" \
    --triggers \
    --routines \
    --events

  if [ "${#DUMP_FILTERED[@]}" -gt 0 ]; then
    for table in "${DUMP_FILTERED[@]}"; do
      where="$(row_filter_for "$table")"
      echo "   ↪ ${table} WHERE ${where}"
      part_dir="$(mktemp -d "${outdir}.part-${table}.XXXXXX")"
      mydumper "${MYDUMPER_ARGS[@]}" \
        --tables-list="${TARGET_DB}.${table}" \
        --where="$where" \
        --outputdir="$part_dir" \
        --triggers
      if [ ! -f "${part_dir}/${TARGET_DB}.${table}-schema.sql" ] || [ ! -f "${part_dir}/metadata" ]; then
        echo "❌ Error: filtered dump of ${table} is missing its schema or metadata file."
        ls -la "$part_dir" || true
        exit 1
      fi
      # Move the table's own files (schema, triggers, data chunks) into the
      # main dir; the part's database DDL and metadata are not needed.
      for file in "${part_dir}/${TARGET_DB}.${table}-schema"* "${part_dir}/${TARGET_DB}.${table}."*; do
        [ -e "$file" ] || continue
        name="$(basename "$file")"
        if [ -e "${outdir}/${name}" ]; then
          echo "❌ Error: ${name} is in both the main and the filtered dump."
          exit 1
        fi
        mv "$file" "${outdir}/${name}"
      done
      merge_mydumper_metadata "${outdir}/metadata" "${part_dir}/metadata"
      rm -f "${part_dir}/metadata" "${part_dir}/${TARGET_DB}-schema-create.sql"
      find "$part_dir" -name '._*' -delete
      find "$part_dir" -name '.DS_Store' -delete
      if ! rmdir "$part_dir"; then
        echo "❌ Error: filtered dump of ${table} left unexpected files:"
        ls -la "$part_dir" || true
        exit 1
      fi
    done
  fi
}

# Public SQL dump: one gzip stream, unfiltered tables first, then each
# filtered table with its WHERE condition (one CREATE TABLE per table).
run_public_sql_dump() {
  local outfile="$1"
  shift
  local table
  split_by_row_filter "$@"
  local mysqldump_args=(
    --host="${MARIADB_HOST}"
    --port="${MARIADB_PORT:-3306}"
    --user="${MARIADB_USER}"
    --password="${MARIADB_PASSWORD}"
    --single-transaction
    --quick
    --lock-tables=false
  )
  {
    if [ "${#DUMP_UNFILTERED[@]}" -gt 0 ]; then
      mysqldump "${mysqldump_args[@]}" --routines "${TARGET_DB}" "${DUMP_UNFILTERED[@]}"
    fi
    if [ "${#DUMP_FILTERED[@]}" -gt 0 ]; then
      for table in "${DUMP_FILTERED[@]}"; do
        mysqldump "${mysqldump_args[@]}" --where="$(row_filter_for "$table")" "${TARGET_DB}" "$table"
      done
    fi
  } | gzip > "$outfile"
}

# Fails unless a mydumper output dir has a metadata file and SQL files.
check_logical_dump() {
  local outdir="$1"
  if [ ! -f "$outdir/metadata" ]; then
      echo "❌ Error: mydumper output missing metadata file."
      echo "   Contents of $outdir:"
      ls -la "$outdir" || true
      exit 1
  fi
  if ! find "$outdir" -maxdepth 1 -type f -name "*.sql" | grep -q .; then
      echo "❌ Error: mydumper output contains no .sql files."
      echo "   Contents of $outdir:"
      ls -la "$outdir" || true
      exit 1
  fi
}

if [ -n "$DUMP_ONLY_DIR" ]; then
  if [ -z "${MARIADB_HOST:-}" ] || [ -z "${MARIADB_USER:-}" ] || [ -z "${MARIADB_PASSWORD:-}" ] || [ -z "${MARIADB_DATABASE:-}" ]; then
      echo "❌ Error: MariaDB credentials are missing (expected from backend/.env)."
      exit 1
  fi
  if [ -e "${DUMP_ONLY_DIR}/logical" ] || [ -e "${DUMP_ONLY_DIR}/public.sql.gz" ]; then
      echo "❌ Error: ${DUMP_ONLY_DIR} already holds dump output; pick an empty directory."
      exit 1
  fi
  echo "🧪 Dump-only run into ${DUMP_ONLY_DIR} (nothing is uploaded)"
  echo "📚 Public dump tables (${#PUBLIC_TABLES[@]}): ${PUBLIC_TABLES[*]}"
  echo "📦 Restore dump tables (${#RESTORE_TABLES[@]}): ${RESTORE_TABLES[*]}"
  mkdir -p "$DUMP_ONLY_DIR"
  echo "📦 Taking logical backup (mydumper)..."
  run_logical_dump "${DUMP_ONLY_DIR}/logical" "${RESTORE_TABLES[@]}"
  check_logical_dump "${DUMP_ONLY_DIR}/logical"
  echo "📄 Taking public SQL dump (mysqldump)..."
  run_public_sql_dump "${DUMP_ONLY_DIR}/public.sql.gz" "${PUBLIC_TABLES[@]}"
  echo "✅ Dump-only run complete: ${DUMP_ONLY_DIR}"
  exit 0
fi

# ── Checks ──────────────────────────────────────────────────────
if ! command -v mydumper &> /dev/null; then
    echo "❌ Error: 'mydumper' is not installed."
    echo "   Install it (macOS): brew install mydumper"
    exit 1
fi

if [ -z "${R2_ACCESS_KEY_ID:-}" ] || [ -z "${R2_SECRET_ACCESS_KEY:-}" ]; then
    echo "❌ Error: R2 credentials are missing."
    echo "   Please create a .env file in bulk/ with R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY."
    exit 1
fi

if [ -z "${MARIADB_HOST:-}" ] || [ -z "${MARIADB_USER:-}" ] || [ -z "${MARIADB_PASSWORD:-}" ] || [ -z "${MARIADB_DATABASE:-}" ]; then
    echo "❌ Error: MariaDB credentials are missing."
    echo "   Expected MARIADB_HOST, MARIADB_USER, MARIADB_PASSWORD, and MARIADB_DATABASE from backend/.env."
    exit 1
fi

if [ ! -x "$PYTHON_BIN" ]; then
    echo "❌ Error: bulk virtualenv is missing: $PYTHON_BIN"
    echo "   Create it with:"
    echo "   python3 -m venv bulk/.venv"
    echo "   bulk/.venv/bin/python3 -m pip install -r bulk/requirements.txt"
    exit 1
fi

echo "🚀 Starting Full Sync: Local -> R2 (Logical + SQL)"
echo "📚 Public dump tables (${#PUBLIC_TABLES[@]}): ${PUBLIC_TABLES[*]}"
if [ "${#PRIVATE_RESTORE_TABLES[@]}" -gt 0 ]; then
  echo "🔒 Private restore-only tables (${#PRIVATE_RESTORE_TABLES[@]}): ${PRIVATE_RESTORE_TABLES[*]}"
else
  echo "🔒 Private restore-only tables (0): none"
fi

# ── 0. Regenerate Public Schema Docs ────────────────────────────
# Keeps bulk/schema_docs/pandects.dbml and the docs-site schema page in sync
# with what this dump actually contains. Fails (and aborts the push) if a
# dumped table/column is missing a description in table_docs.yml.
echo "📖 [0/4] Regenerating public schema docs..."
if ! "$PYTHON_BIN" -c "import pymysql, yaml" 2>/dev/null; then
    echo "⚠️  Schema-docs dependencies not found. Installing..."
    "$PYTHON_BIN" -m pip install -r "${SCRIPT_DIR}/requirements.txt"
fi
"$PYTHON_BIN" "${SCRIPT_DIR}/schema_docs/generate_schema_docs.py"

SCHEMA_DOC_PATHS=(
  "bulk/schema_docs/pandects.dbml"
  "docs/docs/guides/bulk-data-schema.md"
)
if ! git -C "$REPO_ROOT" diff --quiet -- "${SCHEMA_DOC_PATHS[@]}" \
   || [ -n "$(git -C "$REPO_ROOT" ls-files --others --exclude-standard -- "${SCHEMA_DOC_PATHS[@]}")" ]; then
    SCHEMA_DOCS_DIRTY=1
else
    SCHEMA_DOCS_DIRTY=0
fi

# ── 0b. Changelog Prechecks (see bulk/changelog/DESIGN.md) ──────
# Hard gate: schema fingerprint changed since the last release without a
# `schema` entry under `unreleased` in bulk/changelog/changelog.yml -> abort.
# Soft gate: anomalous row-count deltas without a `data` entry -> confirm.
# Row counts are written to the session dir and reused for the release stats.
echo "📜 [0b/4] Running changelog prechecks..."
mkdir -p "$SESSION_DIR"

# A failed push keeps its artifacts for inspection; say where they are.
report_kept_artifacts() {
  local status=$?
  if [ "$status" -ne 0 ] && [ -d "$SESSION_DIR" ]; then
    echo "⚠️  Push failed (exit ${status}). Local artifacts are kept in ${SESSION_DIR}" \
      "($(du -sh "$SESSION_DIR" 2>/dev/null | cut -f1)). Delete them when done." >&2
  fi
}
trap report_kept_artifacts EXIT
ROW_COUNTS_FILE="${SESSION_DIR}/row_counts.json"
CHANGELOG_JSON_FILE="${SESSION_DIR}/changelog.json"
"$PYTHON_BIN" "${SCRIPT_DIR}/changelog/render_changelog.py" precheck \
  --dbml "${SCRIPT_DIR}/schema_docs/pandects.dbml" \
  --counts-out "$ROW_COUNTS_FILE"

LOGICAL_DIR="${SESSION_DIR}/logical"
LOGICAL_ARCHIVE="${SESSION_DIR}/logical_backup_${TIMESTAMP}.tar.gz"
LOGICAL_CHECKSUM_FILE="${LOGICAL_ARCHIVE}.sha256"
PRIVATE_TABLE_ROW_COUNTS_FILE="${SESSION_DIR}/private_table_row_counts.json"
RESTORE_TABLE_ROW_COUNTS_FILE="${SESSION_DIR}/restore_table_row_counts.json"

mkdir -p "$LOGICAL_DIR"

# A private serving table is useful in production only when it is complete and
# indexed. Gate publication here so a stale or partially built shadow table can
# never become the promoted restore snapshot.
echo "🔎 [0b/4] Validating private restore tables..."
export PRIVATE_RESTORE_TABLES_FILE PRIVATE_TABLE_ROW_COUNTS_FILE
export RESTORE_TABLES_LIST RESTORE_TABLE_ROW_COUNTS_FILE DUMP_ROW_FILTERS_FILE
PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

import pymysql
from table_lists import read_row_filters, read_table_list


def quote_identifier(identifier: str) -> str:
    if not identifier.replace("_", "").isalnum():
        raise RuntimeError(f"Unsafe table identifier: {identifier!r}")
    return f"`{identifier}`"


private_tables = read_table_list(Path(os.environ["PRIVATE_RESTORE_TABLES_FILE"]))
# Count what the dumps hold: filtered tables only count their dumped rows.
row_filters = read_row_filters(Path(os.environ["DUMP_ROW_FILTERS_FILE"]))
restore_tables = [
    entry.rsplit(".", 1)[-1]
    for entry in os.environ["RESTORE_TABLES_LIST"].split(",")
    if entry
]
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
        restore_row_counts: dict[str, int] = {}
        for table in restore_tables:
            where = f" WHERE {row_filters[table]}" if table in row_filters else ""
            cursor.execute(
                f"SELECT COUNT(*) AS row_count FROM {quote_identifier(table)}{where}"
            )
            row = cursor.fetchone()
            if row is None:
                raise RuntimeError(f"Could not count restore table: {table}")
            restore_row_counts[table] = int(row["row_count"])

        row_counts = {
            table: restore_row_counts[table]
            for table in private_tables
        }

        if "section_text_search" in private_tables:
            cursor.execute(
                """
                SELECT
                    @@innodb_ft_min_token_size AS min_token_size,
                    @@innodb_ft_enable_stopword AS enable_stopword,
                    COALESCE(@@innodb_ft_server_stopword_table, '') AS stopword_table
                """
            )
            fulltext_settings = cursor.fetchone()
            if (
                fulltext_settings is None
                or int(fulltext_settings["min_token_size"]) != 3
                or int(fulltext_settings["enable_stopword"]) != 1
                or str(fulltext_settings["stopword_table"]) != ""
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

            cursor.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM latest_sections_search) AS source_count,
                    (SELECT COUNT(*) FROM section_text_search) AS target_count,
                    (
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
                        JOIN sections source_section
                          ON source_section.section_uuid = source.section_uuid
                        JOIN section_text_search target
                          ON target.section_uuid = source.section_uuid
                        WHERE NOT (target.agreement_uuid <=> source.agreement_uuid)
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
                           OR target.source_xml_sha256 <>
                              UNHEX(SHA2(source_section.xml_content, 256))
                    ) AS source_hash_mismatch_count
                """
            )
            coverage = cursor.fetchone()
            if coverage is None:
                raise RuntimeError("Could not validate section_text_search coverage.")
            failures = {
                key: int(coverage[key])
                for key in (
                    "missing_count",
                    "extra_count",
                    "version_mismatch_count",
                    "source_hash_mismatch_count",
                )
                if int(coverage[key]) != 0
            }
            if int(coverage["source_count"]) != int(coverage["target_count"]):
                failures["row_count_delta"] = (
                    int(coverage["target_count"]) - int(coverage["source_count"])
                )
            if failures:
                raise RuntimeError(
                    "section_text_search does not exactly cover latest_sections_search: "
                    + json.dumps(failures, sort_keys=True)
                )
            row_counts["section_text_search"] = int(coverage["target_count"])
            restore_row_counts["section_text_search"] = int(coverage["target_count"])

    Path(os.environ["PRIVATE_TABLE_ROW_COUNTS_FILE"]).write_text(
        json.dumps(row_counts, sort_keys=True) + "\n"
    )
    Path(os.environ["RESTORE_TABLE_ROW_COUNTS_FILE"]).write_text(
        json.dumps(restore_row_counts, sort_keys=True) + "\n"
    )
finally:
    connection.close()
PY
echo "✅ Private restore table integrity checks passed"

# ── 1. Create Logical Backup (For Fly Restore) ──────────────────
echo "📦 [1/4] Taking Logical Backup (mydumper)..."
run_logical_dump "$LOGICAL_DIR" "${RESTORE_TABLES[@]}"

find "$LOGICAL_DIR" -name '._*' -delete
find "$LOGICAL_DIR" -name '.DS_Store' -delete

check_logical_dump "$LOGICAL_DIR"

echo "✅ Logical dump sanity checks passed"

echo "🗜️  Compressing Logical Backup..."
COPYFILE_DISABLE=1 tar -czf "$LOGICAL_ARCHIVE" -C "$LOGICAL_DIR" .
echo "✅ Logical Archive Ready: $(du -h "$LOGICAL_ARCHIVE" | cut -f1)"

echo "🔐 [1b/4] Generating logical backup checksum..."
sha256sum "$LOGICAL_ARCHIVE" > "$LOGICAL_CHECKSUM_FILE"
echo "✅ Logical checksum file created: $LOGICAL_CHECKSUM_FILE"

# ── 2. Create SQL Dump (For Public Access) ──────────────────────
echo "📄 [2/4] Taking SQL Dump (for Public Access)..."
run_public_sql_dump "$SQL_DUMP_FILE" "${PUBLIC_TABLES[@]}"

echo "✅ SQL Dump Ready: $(du -h "$SQL_DUMP_FILE" | cut -f1)"

# ── 2b. Create Checksum ─────────────────────────────────────────
echo "🔐 [2b/4] Generating checksum..."
CHECKSUM_FILE="${SQL_DUMP_FILE}.sha256"
sha256sum "$SQL_DUMP_FILE" > "$CHECKSUM_FILE"
echo "✅ Checksum file created: $CHECKSUM_FILE"

# ── 3. Upload to R2 ─────────────────────────────────────────────
echo "☁️  [3/4] Uploading artifacts to R2..."

# Ensure boto3 is installed
if ! "$PYTHON_BIN" -c "import boto3" 2>/dev/null; then
    echo "⚠️  boto3 not found. Installing..."
    "$PYTHON_BIN" -m pip install -r "${SCRIPT_DIR}/requirements.txt"
fi

"$PYTHON_BIN" - <<EOF
import boto3
import hashlib
import json
import os
import sys
import threading
import time
from botocore.config import Config
from pathlib import Path

endpoint        = "${R2_ENDPOINT}"
public_dev_base = "${PUBLIC_DEV_BASE}"
bucket          = "${R2_BUCKET_NAME}"
public_tables_csv = "${PUBLIC_TABLES_LIST}"
private_restore_tables_csv = "${PRIVATE_RESTORE_TABLES_LIST}"
restore_tables_csv = "${RESTORE_TABLES_LIST}"
private_table_row_counts = json.loads(
    Path("${PRIVATE_TABLE_ROW_COUNTS_FILE}").read_text()
)
restore_table_row_counts = json.loads(
    Path("${RESTORE_TABLE_ROW_COUNTS_FILE}").read_text()
)

session = boto3.session.Session()
client  = session.client(
    service_name='s3',
    aws_access_key_id=os.environ['R2_ACCESS_KEY_ID'],
    aws_secret_access_key=os.environ['R2_SECRET_ACCESS_KEY'],
    endpoint_url=endpoint,
    config=Config(
        connect_timeout=30,
        read_timeout=300,
        retries={"max_attempts": 10, "mode": "standard"},
    ),
)


class ProgressPrinter:
    def __init__(self, label: str, path: Path) -> None:
        self.label = label
        self.path = path
        self.total_bytes = path.stat().st_size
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
                self.seen_bytes = self.total_bytes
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_with_progress(path: Path, key: str, acl: str, label: str) -> None:
    print(f"📤 Uploading {label}: {key}")
    progress = ProgressPrinter(label, path)
    client.upload_file(
        str(path),
        bucket,
        key,
        ExtraArgs={"ACL": acl},
        Callback=progress,
    )
    progress.finish()


def update_latest_pointer(src_key: str, dst_key: str, acl: str = "public-read") -> None:
    print(f"   ↪ {dst_key} <= {src_key}")
    client.copy_object(
        Bucket=bucket,
        CopySource={"Bucket": bucket, "Key": src_key},
        Key=dst_key,
        ACL=acl,
    )

# ── Upload Logical Backup ────────────────────────────────────────
logical_path = Path("${LOGICAL_ARCHIVE}")
logical_checksum_path = Path("${LOGICAL_CHECKSUM_FILE}")
logical_key = f"logical_backups/backup_${TIMESTAMP}.tar.gz"
logical_checksum_key = f"{logical_key}.sha256"

upload_with_progress(logical_path, logical_key, "private", "logical backup")
upload_with_progress(logical_checksum_path, logical_checksum_key, "private", "logical checksum")
print(f"   ✅ Logical backup uploaded: {logical_key}")

# ── Upload SQL Dump and Related Files ─────────────────────────────
dump_path     = Path("${SQL_DUMP_FILE}")
checksum_path = Path("${CHECKSUM_FILE}")

dump_key     = f"dumps/{dump_path.name}"
checksum_key = f"dumps/{checksum_path.name}"

upload_with_progress(dump_path, dump_key, "public-read", "dump")

upload_with_progress(checksum_path, checksum_key, "public-read", "checksum")

# Deterministic key; the changelog itself is rolled up and uploaded in steps
# 3b/3c, after this upload has succeeded.
changelog_key = f"dumps/changelog_${TIMESTAMP}.json"

logical_sha256 = sha256_file(logical_path)
dump_sha256 = sha256_file(dump_path)

# ── Generate Manifest ─────────────────────────────────────────────
dump_url       = f"{endpoint}/{bucket}/{dump_key}"
checksum_url   = f"{endpoint}/{bucket}/{checksum_key}"
dump_url_dev   = f"{public_dev_base}/{dump_key}"
checksum_url_dev = f"{public_dev_base}/{checksum_key}"

manifest = {
    "filename":          dump_path.name,
    "timestamp":         time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "size_bytes":        dump_path.stat().st_size,
    "sha256":            dump_sha256,
    "download_url":      dump_url,
    "checksum_url":      checksum_url,
    "download_url_dev":  dump_url_dev,
    "checksum_url_dev":  checksum_url_dev,
    "changelog_key":     changelog_key,
    "changelog_url":     f"{public_dev_base}/dumps/changelog.json",
}

manifest_path = dump_path.with_name(dump_path.name + ".manifest.json")
print(f"📝 Writing manifest to {manifest_path}")
manifest_path.write_text(json.dumps(manifest, indent=2))

manifest_key = f"dumps/{manifest_path.name}"
upload_with_progress(manifest_path, manifest_key, "public-read", "manifest")

logical_manifest = {
    "manifest_version": 2,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "logical_key": logical_key,
    "logical_sha256": logical_sha256,
    "logical_size_bytes": logical_path.stat().st_size,
    "logical_checksum_key": logical_checksum_key,
    "public_dump_key": dump_key,
    "public_dump_sha256": dump_sha256,
    "public_dump_size_bytes": dump_path.stat().st_size,
    "tables": restore_tables_csv.split(","),
    "restore_tables": [entry.rsplit(".", 1)[-1] for entry in restore_tables_csv.split(",")],
    "public_tables": [entry.rsplit(".", 1)[-1] for entry in public_tables_csv.split(",")],
    "private_restore_tables": (
        [entry.rsplit(".", 1)[-1] for entry in private_restore_tables_csv.split(",")]
        if private_restore_tables_csv
        else []
    ),
    "private_table_row_counts": private_table_row_counts,
    "restore_table_row_counts": restore_table_row_counts,
}

logical_manifest_path = logical_path.with_suffix(logical_path.suffix + ".manifest.json")
print(f"📝 Writing logical manifest to {logical_manifest_path}")
logical_manifest_path.write_text(json.dumps(logical_manifest, indent=2))

logical_manifest_key = f"logical_backups/{logical_manifest_path.name}"
upload_with_progress(logical_manifest_path, logical_manifest_key, "private", "logical manifest")

# ── Update latest.* Pointers ─────────────────────────────────────
# Private pointers move first and dumps/latest.json last: the backend reads
# it, so the public version changes only after every other pointer moved.
# bulk/README.md ("Failure recovery") says how to finish by hand.
print("🔁 Updating latest.* symlinks...")
for src_key, dst_key in [
    (logical_key,          "logical_backups/latest.tar.gz"),
    (logical_checksum_key, "logical_backups/latest.tar.gz.sha256"),
    (logical_manifest_key, "logical_backups/latest.json"),
    (dump_key,             "dumps/latest.sql.gz"),
    (checksum_key,         "dumps/latest.sql.gz.sha256"),
    (manifest_key,         "dumps/latest.json"),
]:
    acl = "public-read" if dst_key.startswith("dumps/") else "private"
    update_latest_pointer(src_key, dst_key, acl=acl)

print("✅ All uploads successful.")
EOF

# ── 3b. Roll Up Changelog Release ───────────────────────────────
# Runs only after the dump artifacts are safely on R2, so a failed upload
# never leaves the repo recording a phantom release. Moves `unreleased`
# entries into a release stamped with this dump's identity, rewrites
# bulk/changelog/changelog.yml, and renders CHANGELOG.md, the docs guide,
# and the machine-readable changelog.json.
echo "📜 [3b/4] Rolling changelog release..."
DUMP_SHA256="$(cut -d' ' -f1 "$CHECKSUM_FILE")"
"$PYTHON_BIN" "${SCRIPT_DIR}/changelog/render_changelog.py" release \
  --version "${TIMESTAMP%%_*}" \
  --released "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
  --dump-sha256 "$DUMP_SHA256" \
  --dump-key "dumps/$(basename "$SQL_DUMP_FILE")" \
  --dbml "${SCRIPT_DIR}/schema_docs/pandects.dbml" \
  --counts-in "$ROW_COUNTS_FILE" \
  --json-out "$CHANGELOG_JSON_FILE"

# ── 3c. Upload Changelog ────────────────────────────────────────
# If this step fails after the roll-up, do NOT revert the repo: re-render and
# upload by hand (see bulk/README.md, "Changelog").
echo "☁️  [3c/4] Uploading changelog to R2..."
"$PYTHON_BIN" - <<EOF
import os
from botocore.config import Config
import boto3

session = boto3.session.Session()
client = session.client(
    service_name='s3',
    aws_access_key_id=os.environ['R2_ACCESS_KEY_ID'],
    aws_secret_access_key=os.environ['R2_SECRET_ACCESS_KEY'],
    endpoint_url="${R2_ENDPOINT}",
    config=Config(
        connect_timeout=30,
        read_timeout=300,
        retries={"max_attempts": 10, "mode": "standard"},
    ),
)
bucket = "${R2_BUCKET_NAME}"
changelog_key = f"dumps/changelog_${TIMESTAMP}.json"
print(f"📤 Uploading changelog: {changelog_key}")
client.upload_file("${CHANGELOG_JSON_FILE}", bucket, changelog_key, ExtraArgs={"ACL": "public-read"})
print(f"   ↪ dumps/changelog.json <= {changelog_key}")
client.copy_object(
    Bucket=bucket,
    CopySource={"Bucket": bucket, "Key": changelog_key},
    Key="dumps/changelog.json",
    ACL="public-read",
)
print("✅ Changelog uploaded.")
EOF

# ── Cleanup ─────────────────────────────────────────────────────
echo "🧹 [4/4] Cleaning up local artifacts..."
rm -rf "$SESSION_DIR"

echo "🎉 Sync Complete! Artifacts are on R2."
echo "   - Internal Restore: s3://${R2_BUCKET_NAME}/logical_backups/backup_${TIMESTAMP}.tar.gz"
echo "   - Public Dump:    s3://${R2_BUCKET_NAME}/dumps/latest.sql.gz"

# The changelog roll-up always dirties changelog.yml (and its rendered
# artifacts); the next push diffs against the committed state, so these must
# land on main along with any schema-doc changes.
COMMIT_PATHS=(
  "${SCHEMA_DOC_PATHS[@]}"
  "bulk/changelog/changelog.yml"
  "bulk/changelog/CHANGELOG.md"
  "docs/docs/guides/changelog.md"
)
if [ "$SCHEMA_DOCS_DIRTY" -eq 1 ] \
   || ! git -C "$REPO_ROOT" diff --quiet -- "${COMMIT_PATHS[@]}" \
   || [ -n "$(git -C "$REPO_ROOT" ls-files --others --exclude-standard -- "${COMMIT_PATHS[@]}")" ]; then
    echo ""
    echo "⚠️  Generated docs/changelog files changed with this dump. Commit and"
    echo "   push to main so the docs site, dbdocs.io, and the next push's"
    echo "   changelog baseline get updated:"
    printf '     %s\n' "${COMMIT_PATHS[@]}"
fi
