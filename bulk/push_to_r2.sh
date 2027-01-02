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
roll the changelog release. This full push runs only when HEAD is origin/main
and the bulk/ files, generated guides and frontend release snapshot are clean,
and only after you type "publish" at the prompt.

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

# For the summary lines only; bulk/r2_publish.py takes the R2 settings from
# bulk/bulk_common.py, and a test checks that the two agree.
R2_BUCKET_NAME="pandects-bulk"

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

# Succeeds if the first argument is one of the others. Do not pipe a list into
# "grep -q" here: grep stops reading at the first match, the writer can then die
# of SIGPIPE, and with pipefail a name that is in the list counts as missing.
is_one_of() {
  local wanted="$1" item
  shift
  for item in "$@"; do
    [ "$item" = "$wanted" ] && return 0
  done
  return 1
}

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
    if ! is_one_of "$table" "${RESTORE_TABLES[@]}"; then
      echo "❌ Error: --tables names ${table}, which is in no table allowlist."
      exit 1
    fi
  done
  keep_requested() {
    local table
    for table in "$@"; do
      if is_one_of "$table" "${REQUESTED_TABLES[@]}"; then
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
  if [ "${#FILTERED_TABLES[@]}" -gt 0 ] && is_one_of "$table" "${FILTERED_TABLES[@]}"; then
    echo "❌ Error: duplicate row filter for ${table} in ${DUMP_ROW_FILTERS_FILE}."
    exit 1
  fi
  if [ -z "$DUMP_ONLY_TABLES" ] && ! is_one_of "$table" "${RESTORE_TABLES[@]}"; then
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

# ── Database password ───────────────────────────────────────────
# mydumper and mysqldump read the password from 0600 option files, so it never
# shows in a process listing. The folder is removed on exit. The MariaDB
# client programs and mydumper use two formats; bulk/bulk_common.py writes the
# same two for the restore, and a test checks that both writers agree.
DB_OPTION_DIR=""
write_db_option_files() {
  local escaped
  case "$MARIADB_PASSWORD" in
    *$'\n'*|*$'\r'*)
      echo "❌ Error: MARIADB_PASSWORD must not contain a line break."
      exit 1
      ;;
  esac
  DB_OPTION_DIR="$(mktemp -d "${TMPDIR:-/tmp}/push_to_r2_db.XXXXXX")"
  escaped="$(printf '%s' "$MARIADB_PASSWORD" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g')"
  (umask 077 && printf '[client]\npassword="%s"\n' "$escaped" > "${DB_OPTION_DIR}/client.cnf")
  escaped="$(printf '%s' "$MARIADB_PASSWORD" | sed -e 's/\\/\\\\/g' -e 's/ /\\s/g' -e $'s/\t/\\\\t/g')"
  # Always quoted: mydumper removes one pair of quotes around a value.
  (umask 077 && printf '[mydumper]\npassword="%s"\n' "$escaped" > "${DB_OPTION_DIR}/mydumper.cnf")
}

REPORT_KEPT_ARTIFACTS=0
on_exit() {
  local status=$?
  if [ -n "$DB_OPTION_DIR" ]; then
    rm -rf "$DB_OPTION_DIR"
  fi
  if [ "$REPORT_KEPT_ARTIFACTS" -eq 1 ]; then
    report_kept_artifacts "$status"
  fi
}
trap on_exit EXIT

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
    --defaults-extra-file="${DB_OPTION_DIR}/mydumper.cnf"
    --host="${MARIADB_HOST}"
    --port="${MARIADB_PORT:-3306}"
    --user="${MARIADB_USER}"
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
  # Source-qualified triggers can target pdx even when a reader imports
  # into a different database. Keep server-side programs in the private backup.
  # --defaults-extra-file must come first for the MariaDB client programs.
  local mysqldump_args=(
    --defaults-extra-file="${DB_OPTION_DIR}/client.cnf"
    --host="${MARIADB_HOST}"
    --port="${MARIADB_PORT:-3306}"
    --user="${MARIADB_USER}"
    --single-transaction
    --quick
    --lock-tables=false
    --skip-triggers
    --skip-routines
    --skip-events
  )
  {
    if [ "${#DUMP_UNFILTERED[@]}" -gt 0 ]; then
      mysqldump "${mysqldump_args[@]}" "${TARGET_DB}" "${DUMP_UNFILTERED[@]}"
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
  if [ -z "$(find "$outdir" -maxdepth 1 -type f -name "*.sql")" ]; then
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
  write_db_option_files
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

# ── Publish guard ───────────────────────────────────────────────
# A full push publishes a public dump and stamps a changelog release from this
# checkout. It runs only from the commit on origin/main, with no local changes
# to the files that shape the dump, and only after the user types "publish".
PUBLISH_INPUT_PATHS=(
  "bulk"
  "frontend/client/data"
  "frontend/scripts/published-dumps.json"
  "docs/docs/guides/bulk-data-schema.md"
  "docs/docs/guides/changelog.md"
)
check_publish_preflight() {
  local head main dirty
  if ! git -C "$REPO_ROOT" fetch --quiet origin main; then
    echo "❌ Error: could not fetch origin main. Nothing was published."
    exit 1
  fi
  head="$(git -C "$REPO_ROOT" rev-parse HEAD)"
  main="$(git -C "$REPO_ROOT" rev-parse origin/main)"
  if [ "$head" != "$main" ]; then
    echo "❌ Error: HEAD (${head}) is not origin/main (${main}). Nothing was published."
    echo "   Check out origin/main (git switch main && git pull --ff-only), then rerun."
    exit 1
  fi
  dirty="$(git -C "$REPO_ROOT" status --porcelain --untracked-files=all -- "${PUBLISH_INPUT_PATHS[@]}")"
  if [ -n "$dirty" ]; then
    echo "❌ Error: these files have local changes. Commit or remove them first. Nothing was published."
    printf '%s\n' "$dirty"
    exit 1
  fi
  PUBLISH_COMMIT="$head"
}

confirm_publish() {
  local answer=""
  echo "This push publishes a new public dump to the R2 bucket ${R2_BUCKET_NAME},"
  echo "moves the latest pointers to it, and stamps a changelog release from"
  echo "commit ${PUBLISH_COMMIT}."
  printf 'Type publish to continue: '
  # Exact match, no trimming. A last line without a newline does not count.
  if ! IFS= read -r answer || [ "$answer" != "publish" ]; then
    echo ""
    echo "❌ Not confirmed. Nothing was published."
    exit 1
  fi
}

check_publish_preflight
# The push rebuilds the live changelog from this checkout's changelog.yml.
"$PYTHON_BIN" "${SCRIPT_DIR}/r2_publish.py" check-changelog \
  --changelog-yml "${SCRIPT_DIR}/changelog/changelog.yml"
if ! command -v npm >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
    echo "Install Node.js 24 with npm before the restore to refresh public figures automatically." >&2
fi
confirm_publish

write_db_option_files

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
# dumped table/column is missing a description in table_docs.yml, or if a
# column has no value in any dumped row and table_docs.yml does not say so.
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
  local status="$1"
  if [ "$status" -ne 0 ] && [ -d "$SESSION_DIR" ]; then
    echo "⚠️  Push failed (exit ${status}). Local artifacts are kept in ${SESSION_DIR}" \
      "($(du -sh "$SESSION_DIR" 2>/dev/null | cut -f1)). Delete them when done." >&2
  fi
}
REPORT_KEPT_ARTIFACTS=1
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
"$PYTHON_BIN" "${SCRIPT_DIR}/r2_publish.py" validate-private \
  --private-tables-file "$PRIVATE_RESTORE_TABLES_FILE" \
  --row-filters-file "$DUMP_ROW_FILTERS_FILE" \
  --restore-tables "$RESTORE_TABLES_LIST" \
  --public-row-counts "$ROW_COUNTS_FILE" \
  --private-counts-out "$PRIVATE_TABLE_ROW_COUNTS_FILE" \
  --restore-counts-out "$RESTORE_TABLE_ROW_COUNTS_FILE"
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
(cd "$SESSION_DIR" && sha256sum "${SQL_DUMP_FILE##*/}") > "$CHECKSUM_FILE"
echo "✅ Checksum file created: $CHECKSUM_FILE"

# ── 3. Upload to R2 ─────────────────────────────────────────────
echo "☁️  [3/4] Uploading artifacts to R2..."

# Ensure boto3 is installed
if ! "$PYTHON_BIN" -c "import boto3" 2>/dev/null; then
    echo "⚠️  boto3 not found. Installing..."
    "$PYTHON_BIN" -m pip install -r "${SCRIPT_DIR}/requirements.txt"
fi

"$PYTHON_BIN" "${SCRIPT_DIR}/r2_publish.py" upload \
  --timestamp "$TIMESTAMP" \
  --logical-archive "$LOGICAL_ARCHIVE" \
  --logical-checksum "$LOGICAL_CHECKSUM_FILE" \
  --sql-dump "$SQL_DUMP_FILE" \
  --sql-checksum "$CHECKSUM_FILE" \
  --public-tables "$PUBLIC_TABLES_LIST" \
  --private-restore-tables "$PRIVATE_RESTORE_TABLES_LIST" \
  --restore-tables "$RESTORE_TABLES_LIST" \
  --private-counts "$PRIVATE_TABLE_ROW_COUNTS_FILE" \
  --restore-counts "$RESTORE_TABLE_ROW_COUNTS_FILE"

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
"$PYTHON_BIN" "${SCRIPT_DIR}/r2_publish.py" upload-changelog \
  --timestamp "$TIMESTAMP" \
  --changelog-json "$CHANGELOG_JSON_FILE"

echo "Checking public downloads against the published release..."
VERIFY_PUBLIC=(
  "$PYTHON_BIN" "${SCRIPT_DIR}/r2_publish.py" verify-public
  --changelog-json "$CHANGELOG_JSON_FILE"
  --snapshot-out "${REPO_ROOT}/frontend/scripts/published-dumps.json"
)
if ! "${VERIFY_PUBLIC[@]}"; then
    echo "The release is live. Resolve the reported error, then retry only this check with R2 credentials exported." >&2
    printf '%q ' "${VERIFY_PUBLIC[@]}" >&2
    printf '\n' >&2
    exit 1
fi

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
  "frontend/scripts/published-dumps.json"
  "bulk/changelog/changelog.yml"
  "bulk/changelog/CHANGELOG.md"
  "docs/docs/guides/changelog.md"
)
if [ "$SCHEMA_DOCS_DIRTY" -eq 1 ] \
   || ! git -C "$REPO_ROOT" diff --quiet -- "${COMMIT_PATHS[@]}" \
   || [ -n "$(git -C "$REPO_ROOT" ls-files --others --exclude-standard -- "${COMMIT_PATHS[@]}")" ]; then
    echo ""
    echo "Run bulk/restore_prod.sh from this same checkout before opening the release PR."
    echo "After verification it refreshes frontend/client/data/ automatically."
    echo "Include those figures and the following files in one release PR:"
    printf '     %s\n' "${COMMIT_PATHS[@]}"
fi
