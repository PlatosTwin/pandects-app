#!/usr/bin/env bash
# Restore production MariaDB (pandects-db) from the promoted R2 logical backup.
#
# Scales the DB machine up for the load, runs restore_from_r2.py on a temporary
# pandects-bulk machine, verifies the result, and scales the DB machine back to
# its original size on exit. Once launch starts, cleanup leaves both machines
# alone until Fly confirms that the restore has stopped. A database restart
# during the load can leave production partially restored.
#
# Usage:
#   bash bulk/restore_prod.sh [--keep-scaled]
# After production verification and cleanup, refresh the three local frontend
# snapshots. Exit 3 means the DB is restored but the figures need a retry.
# Exit 4 means the DB is restored but the API release marker needs a retry.
#
# The restore machine reads the production `panda` password from the
# MARIADB_PASSWORD secret of the bulk app; this script never handles it.
# The script refuses to start unless the newest bulk image carries the label
# bulk-<commit> and that commit builds the same image as origin/main (see
# BULK_IMAGE_INPUTS). Overridable env: DB_APP, BULK_APP, RESTORE_VM_SIZE,
# RESTORE_VM_MEMORY, BULK_VM_SIZE, MYLOADER_THREADS, RESTORE_TIMEOUT_SECS.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The database hostname is case-insensitive. Use the same name for the
# production checks and the restore destination, including on Bash 3.
DB_TARGET=$(printf '%s' "${DB_APP:-pandects-db}" | LC_ALL=C tr '[:upper:]' '[:lower:]')
BULK_APP=${BULK_APP:-pandects-bulk}
RESTORE_VM_SIZE=${RESTORE_VM_SIZE:-performance-2x}
RESTORE_VM_MEMORY=${RESTORE_VM_MEMORY:-4096}
BULK_VM_SIZE=${BULK_VM_SIZE:-performance-2x}
MYLOADER_THREADS=${MYLOADER_THREADS:-4}
# The 2026-09 restore took 4h13m: mydumper 0.10.0 has no deferred key
# creation, so the section_text_search FULLTEXT index builds during load.
RESTORE_TIMEOUT_SECS=${RESTORE_TIMEOUT_SECS:-28800}
DB_READY_TIMEOUT_SECS=${DB_READY_TIMEOUT_SECS:-600}
POLL_SECS=15

KEEP_SCALED=0
for arg in "$@"; do
  case "$arg" in
    --keep-scaled) KEEP_SCALED=1 ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

if [[ "$DB_TARGET" == pandects-db && "$BULK_APP" != pandects-bulk ]]; then
  die "Production restores require BULK_APP=pandects-bulk. Set DB_APP to a separate database app for a test restore."
fi

command -v fly >/dev/null 2>&1 || die "fly is required"
command -v python3 >/dev/null 2>&1 || die "python3 is required"
command -v git >/dev/null 2>&1 || die "git is required"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
db_exec() {
  fly machine exec "$DB_MACHINE" --app "$DB_TARGET" "$1" 2>&1 || true
}

wait_for_db() {
  local waited=0
  while (( waited < DB_READY_TIMEOUT_SECS )); do
    if db_exec 'sh -c "mariadb-admin ping >/dev/null 2>&1 && echo DB_READY"' | grep -q DB_READY; then
      return 0
    fi
    sleep "$POLL_SECS"
    waited=$((waited + POLL_SECS))
  done
  return 1
}

# Runs one SQL statement as `panda` against pdx on the DB machine. The SQL may
# contain single quotes but not double quotes. The password goes through
# MYSQL_PWD, so it is not on the mariadb command line.
db_sql() {
  db_exec "sh -c \"MYSQL_PWD=\\\"\\\$MARIADB_PASSWORD\\\" mariadb -upanda -N -e \\\"$1\\\" pdx\""
}

# Prints "<id> <size-name> <memory_mb> <region>" for the single DB machine.
db_machine_info() {
  fly machine list --app "$DB_TARGET" --json | python3 -c '
import json, sys
machines = json.load(sys.stdin)
if len(machines) != 1:
    sys.exit(f"expected exactly one machine in the DB app, found {len(machines)}")
m = machines[0]
guest = m["config"]["guest"]
kind = "shared-cpu" if guest["cpu_kind"] == "shared" else guest["cpu_kind"]
print(m["id"], "{}-{}x".format(kind, guest["cpus"]), guest["memory_mb"], m["region"])
'
}

# Prints "<state> <exit_code|->" for the restore machine.
restore_machine_status() {
  fly machine list --app "$BULK_APP" --json 2>/dev/null | python3 -c '
import json, sys
target = sys.argv[1]
try:
    machines = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
for m in machines:
    if m["id"] != target:
        continue
    code = "-"
    for ev in m.get("events") or []:
        if ev.get("type") == "exit":
            value = ((ev.get("request") or {}).get("exit_event") or {}).get("exit_code")
            if value is not None:
                code = str(value)
            break
    print(m["state"], code)
    break
else:
    print("missing -")
' "$RESTORE_MACHINE"
}

# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
fly auth whoami >/dev/null 2>&1 || die "not logged in to fly (run: fly auth login)"

# The restore machine gets the password as an app secret, so it never shows in
# the machine config or on a command line.
BULK_SECRETS=$(fly secrets list --app "$BULK_APP" --json | python3 -c '
import json, sys
for secret in json.load(sys.stdin):
    print(secret.get("Name") or secret.get("name") or "")
') || die "could not list the $BULK_APP secrets"
if ! grep -qxF MARIADB_PASSWORD <<< "$BULK_SECRETS"; then
  die "the $BULK_APP app has no MARIADB_PASSWORD secret; set it as bulk/README.md describes (Production restore setup)"
fi
if [[ -n "${MARIADB_PASSWORD:+x}" ]]; then
  echo "Note: MARIADB_PASSWORD in this shell is not used; the restore uses the $BULK_APP secret."
fi

DB_INFO=$(db_machine_info)
read -r DB_MACHINE ORIG_VM_SIZE ORIG_VM_MEMORY DB_REGION <<< "$DB_INFO"
[[ -n "${DB_REGION:-}" ]] || die "could not read the DB machine size and region"
log "DB machine $DB_MACHINE ($DB_REGION) is currently $ORIG_VM_SIZE / ${ORIG_VM_MEMORY}MB"

BULK_IMAGE=$(fly releases --app "$BULK_APP" --json | python3 -c 'import json, sys; print(json.load(sys.stdin)[0]["ImageRef"])')
[[ -n "$BULK_IMAGE" ]] || die "could not resolve the latest $BULK_APP image"
log "Restore image: $BULK_IMAGE"

# The files the bulk image is built from: bulk/Dockerfile and its COPY sources.
# A test checks this list against the Dockerfile.
BULK_IMAGE_INPUTS=(
  bulk/Dockerfile
  bulk/requirements.txt
  bulk/restore_from_r2.py
  bulk/bulk_common.py
  bulk/table_lists.py
  bulk/public_tables.txt
  bulk/private_restore_tables.txt
)
git -C "$REPO_ROOT" fetch --quiet origin main || die "could not fetch origin main"
EXPECTED_COMMIT=$(git -C "$REPO_ROOT" rev-parse origin/main)
DEPLOY_HINT="Deploy the image from a clean checkout of origin/main: cd bulk && fly deploy --app $BULK_APP --image-label bulk-$EXPECTED_COMMIT"
IMAGE_REF=${BULK_IMAGE%%@*}
IMAGE_TAG=${IMAGE_REF##*:}
if [[ ! "$IMAGE_TAG" =~ ^bulk-([0-9a-f]{40})$ ]]; then
  echo "$DEPLOY_HINT" >&2
  die "the $BULK_APP image has no bulk-<commit> label, so its age is unknown"
fi
IMAGE_COMMIT=${BASH_REMATCH[1]}
if ! git -C "$REPO_ROOT" cat-file -e "${IMAGE_COMMIT}^{commit}" 2>/dev/null; then
  echo "$DEPLOY_HINT" >&2
  die "the image label names commit $IMAGE_COMMIT, which this repository does not have"
fi
if ! git -C "$REPO_ROOT" diff --quiet "$IMAGE_COMMIT" "$EXPECTED_COMMIT" -- "${BULK_IMAGE_INPUTS[@]}"; then
  echo "These image files changed between the image commit and origin/main:" >&2
  git -C "$REPO_ROOT" diff --name-only "$IMAGE_COMMIT" "$EXPECTED_COMMIT" -- "${BULK_IMAGE_INPUTS[@]}" >&2
  echo "$DEPLOY_HINT" >&2
  die "the $BULK_APP image ($IMAGE_COMMIT) is outdated"
fi
log "Restore image matches origin/main ($EXPECTED_COMMIT) for every image file"

serving_version() {
  "$REPO_ROOT/bulk/.venv/bin/python3" "$REPO_ROOT/bulk/serving_version.py" "$@"
}

# Pin both the restore and activation to the release checked before downtime.
EXPECTED_PUBLIC_SHA256=""
RESTORE_NAME="restore-$(python3 -c 'from uuid import uuid4; print(uuid4().hex)')"
if [[ "$DB_TARGET" == pandects-db ]]; then
  log "Claiming production restore $RESTORE_NAME"
  EXPECTED_PUBLIC_SHA256=$(serving_version prepare "$RESTORE_NAME") || die "could not prepare the API release marker"
  [[ "$EXPECTED_PUBLIC_SHA256" =~ ^[0-9a-f]{64}$ ]] || die "prepare returned an invalid public release hash"
fi

# ---------------------------------------------------------------------------
# Cleanup: runs on every exit path
# ---------------------------------------------------------------------------
RESTORE_MACHINE=""
RESTORE_RUNNING=0
RESTORE_EXIT_UNKNOWN=0
LOGS_PID=""
SCALED=0
RESTORE_OK=0

# Run only after the restore is verified and its machine cleanup is finished.
# Aggregates expire after 60 seconds and the API release marker after at
# most 30 seconds. Only a stale release header (exit 75) gets longer retries.
refresh_insights() {
  local attempt status dirty
  if ! command -v npm >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
    echo "Install Node.js 24 and npm to refresh the public figures." >&2
    return 1
  fi
  for ((attempt = 1; attempt <= 15; attempt++)); do
    dirty=$(git -C "$REPO_ROOT" status --porcelain --untracked-files=all -- frontend/client/data/) || return 1
    if [[ -n "$dirty" ]]; then
      echo "Review local changes in frontend/client/data/ before refreshing." >&2
      return 1
    fi
    log "Refreshing public figures (attempt $attempt)"
    if npm --prefix "$REPO_ROOT/frontend" run capture:insights; then
      echo "Include frontend/client/data/ with the download snapshot, changelog and docs in the release PR."
      return 0
    else
      status=$?
    fi
    if (( attempt < 3 )); then
      log "Waiting 35 seconds for the public API before retrying the figures."
      sleep 35 || return 1
    elif (( status == 75 && attempt < 15 )); then
      log "API release hash is stale. Retrying in five minutes. To resume later, run only: npm --prefix frontend run capture:insights"
      sleep 300 || return 1
    else
      return 1
    fi
  done
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  set +e
  if [[ -n "$LOGS_PID" ]]; then kill "$LOGS_PID" 2>/dev/null; fi

  if [[ "$RESTORE_RUNNING" == 1 ]]; then
    echo "The restore may still be running. Leaving $DB_TARGET scaled up. Do not repeat the restore or upload." >&2
    if [[ -n "$RESTORE_MACHINE" ]]; then
      echo "Check restore machine $RESTORE_MACHINE and its logs: fly logs --app $BULK_APP --machine $RESTORE_MACHINE" >&2
      echo "After it stops, verify the outcome before removing it: fly machine destroy $RESTORE_MACHINE --app $BULK_APP" >&2
    else
      echo "Look for $RESTORE_NAME by name and check its status: fly machine list --app $BULK_APP" >&2
    fi
    echo "Only after confirming no restore is running: fly scale vm $ORIG_VM_SIZE --vm-memory $ORIG_VM_MEMORY --app $DB_TARGET" >&2
    exit "$rc"
  fi

  if [[ "$RESTORE_EXIT_UNKNOWN" == 1 ]]; then
    echo "Leaving restore machine $RESTORE_MACHINE for inspection. Do not repeat the restore or upload." >&2
    echo "Check the exit event and logs before taking further action: fly logs --app $BULK_APP --machine $RESTORE_MACHINE" >&2
  elif [[ -n "$RESTORE_MACHINE" ]]; then
    log "Destroying restore machine $RESTORE_MACHINE"
    fly machine destroy "$RESTORE_MACHINE" --app "$BULK_APP" --force >/dev/null 2>&1
  fi
  if [[ "$SCALED" == 1 ]]; then
    if [[ "$KEEP_SCALED" == 1 ]]; then
      log "Leaving $DB_TARGET at $RESTORE_VM_SIZE / ${RESTORE_VM_MEMORY}MB (--keep-scaled)."
      echo "    Scale back with: fly scale vm $ORIG_VM_SIZE --vm-memory $ORIG_VM_MEMORY --app $DB_TARGET"
    else
      log "Scaling $DB_TARGET back to $ORIG_VM_SIZE / ${ORIG_VM_MEMORY}MB"
      fly scale vm "$ORIG_VM_SIZE" --vm-memory "$ORIG_VM_MEMORY" --app "$DB_TARGET" \
        || echo "WARNING: scale-down failed; run: fly scale vm $ORIG_VM_SIZE --vm-memory $ORIG_VM_MEMORY --app $DB_TARGET" >&2
      wait_for_db || echo "WARNING: DB not ready after scale-down; check: fly logs --app $DB_TARGET" >&2
    fi
    fly scale show --app "$DB_TARGET"
  fi
  if [[ "$RESTORE_OK" == 1 && $rc -eq 0 ]]; then
    log "✅ Production restore complete."
    if [[ -n "$EXPECTED_PUBLIC_SHA256" ]]; then
      if ! serving_version activate "$EXPECTED_PUBLIC_SHA256" "$RESTORE_NAME"; then
        echo "Database restore succeeded. Do not repeat the restore or upload." >&2
        echo "Fix the error above, then retry activation and the figures from the release checkout:" >&2
        echo "  bulk/.venv/bin/python3 bulk/serving_version.py activate $EXPECTED_PUBLIC_SHA256 $RESTORE_NAME && npm --prefix frontend run capture:insights" >&2
        exit 4
      fi
      if ! refresh_insights; then
        echo "Database restore succeeded. Do not repeat the restore or upload." >&2
        echo "Fix the error above, then retry only the figures from the release checkout:" >&2
        echo "  npm --prefix frontend run capture:insights" >&2
        exit 3
      fi
    fi
  elif [[ "$RESTORE_EXIT_UNKNOWN" == 0 ]]; then
    log "❌ Restore did not complete (exit $rc). Check the failure before retrying."
    if [[ -n "$EXPECTED_PUBLIC_SHA256" ]]; then
      log "Production may be empty or partial. The API will omit the release hash until verification succeeds."
      echo "After you confirm that the restore failed, release its claim (see bulk/README.md):" >&2
      echo "  bulk/.venv/bin/python3 bulk/serving_version.py abandon $RESTORE_NAME --confirmed-stopped" >&2
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---------------------------------------------------------------------------
# 1. Scale the DB machine up (downtime starts here)
# ---------------------------------------------------------------------------
log "Scaling $DB_TARGET to $RESTORE_VM_SIZE / ${RESTORE_VM_MEMORY}MB"
SCALED=1
fly scale vm "$RESTORE_VM_SIZE" --vm-memory "$RESTORE_VM_MEMORY" --app "$DB_TARGET"
log "Waiting for MariaDB to come back"
wait_for_db || die "MariaDB did not become ready within ${DB_READY_TIMEOUT_SECS}s"

# ---------------------------------------------------------------------------
# 2. Run the restore on a temporary bulk machine
# ---------------------------------------------------------------------------
log "Launching restore machine $RESTORE_NAME ($BULK_VM_SIZE, MYLOADER_THREADS=$MYLOADER_THREADS)"
# Fly can accept the detached launch even if the client loses the response.
# From here on, cleanup needs a confirmed stop before it can scale the DB down.
RESTORE_RUNNING=1
fly machine run "$BULK_IMAGE" \
  --app "$BULK_APP" \
  --name "$RESTORE_NAME" \
  --region "$DB_REGION" \
  --detach \
  --restart no \
  --vm-size "$BULK_VM_SIZE" \
  --rootfs-size 40gb \
  --env MARIADB_HOST="${DB_TARGET}.internal" \
  --env MARIADB_PORT=3306 \
  --env MARIADB_USER=panda \
  --env MARIADB_DATABASE=pdx \
  --env MYLOADER_THREADS="$MYLOADER_THREADS" \
  --env EXPECTED_PUBLIC_SHA256="$EXPECTED_PUBLIC_SHA256" \
  python3 /app/restore_from_r2.py

RESTORE_MACHINE=$(fly machine list --app "$BULK_APP" --json | python3 -c '
import json, sys
name = sys.argv[1]
ids = [m["id"] for m in json.load(sys.stdin) if m.get("name") == name]
if len(ids) == 1 and isinstance(ids[0], str):
    print(ids[0])
' "$RESTORE_NAME")
[[ -n "$RESTORE_MACHINE" ]] || die "could not identify restore machine $RESTORE_NAME"
log "Restore machine id: $RESTORE_MACHINE — streaming its logs"

fly logs --app "$BULK_APP" --machine "$RESTORE_MACHINE" &
LOGS_PID=$!

# Wall clock, not a sleep counter: each poll also spends seconds inside the Fly
# API, so counting sleeps undercounts a long restore by more than an hour.
RESTORE_DEADLINE=$(( $(date +%s) + RESTORE_TIMEOUT_SECS ))
EXIT_POLLS=0
while true; do
  (( $(date +%s) < RESTORE_DEADLINE )) || die "could not confirm a stop within ${RESTORE_TIMEOUT_SECS}s"
  STATUS=$(restore_machine_status) || STATUS=""
  STATE=${STATUS%% *}
  EXIT_CODE=${STATUS#* }
  case "$STATE" in
    stopped|destroyed|failed)
      # Fly can report a stop several seconds before it publishes the exit.
      [[ "$EXIT_CODE" == "-" && "$EXIT_POLLS" -lt 6 ]] || break
      EXIT_POLLS=$((EXIT_POLLS + 1))
      sleep 5
      ;;
    *)
      # A missing machine or a failed lookup does not establish a stop.
      EXIT_POLLS=0
      sleep "$POLL_SECS"
      ;;
  esac
done
kill "$LOGS_PID" 2>/dev/null || true
LOGS_PID=""

RESTORE_RUNNING=0
if [[ -n "$EXPECTED_PUBLIC_SHA256" && "$EXIT_CODE" == "-" ]]; then
  RESTORE_EXIT_UNKNOWN=1
  die "Fly reported no restore exit code (state $STATE). The API release marker remains in maintenance."
fi
case "$EXIT_CODE" in
  0) log "restore_from_r2.py exited 0" ;;
  -) log "⚠️  Fly reported no exit code (state $STATE); the checks below decide." ;;
  *) die "restore machine exited with code $EXIT_CODE (state $STATE)" ;;
esac

# ---------------------------------------------------------------------------
# 3. Verify against the live database
# ---------------------------------------------------------------------------
log "Verifying"
wait_for_db || die "MariaDB is not answering after the restore"

# Every query here has to finish inside the `fly machine exec` deadline, so the
# corpus-wide tables are read as InnoDB estimates. restore_from_r2.py has
# already checked their exact counts against the manifest and exited nonzero if
# any table disagreed.
echo "Exact row count:"
db_sql "SELECT 'agreements', COUNT(*) FROM agreements"
echo "Large-table estimates (approximate):"
db_sql "SELECT TABLE_NAME, TABLE_ROWS FROM information_schema.TABLES WHERE TABLE_SCHEMA='pdx' AND TABLE_NAME IN ('sections','latest_sections_search','section_text_search')"

FT_INDEX=$(db_sql "SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA='pdx' AND TABLE_NAME='section_text_search' AND INDEX_TYPE='FULLTEXT'" | tr -d '[:space:]')
[[ "$FT_INDEX" == "1" ]] || die "section_text_search has no FULLTEXT index (got '$FT_INDEX')"
echo "FULLTEXT index on section_text_search: present"

# The probe has to be one rare word. A dense phrase such as "material adverse
# effect" (about 16% of the corpus) outgrows innodb_ft_result_cache_limit (64M
# in db/fly.toml) and fails with "ERROR 128: Table handler out of memory" on a
# healthy database: the API expects that and falls back to its date-ordered
# plan, so it says nothing about the restore. Even one common word in the probe
# (such as "fee", about 4.5% of the corpus) could reach the bound as the corpus
# grows. "ticking" matches about 90 sections.
SMOKE_RAW=$(db_sql "SELECT COUNT(*) FROM (SELECT 1 FROM section_text_search WHERE MATCH(normalized_text) AGAINST('+ticking' IN BOOLEAN MODE) LIMIT 5) probe")
SMOKE=$(tr -d '[:space:]' <<< "$SMOKE_RAW")
[[ "$SMOKE" =~ ^[1-5]$ ]] || die "FULLTEXT smoke query for 'ticking' returned '$SMOKE_RAW' (expected 1 to 5 rows)"
echo "FULLTEXT smoke query: $SMOKE matches found for 'ticking'"

echo "Recent MariaDB log lines:"
fly logs --app "$DB_TARGET" --no-tail 2>/dev/null | tail -n 15 || true

RESTORE_OK=1
