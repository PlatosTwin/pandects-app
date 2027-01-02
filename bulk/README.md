# Bulk

## Purpose

`bulk/` contains maintainer-oriented scripts for creating database export artifacts and publishing or restoring bulk data snapshots.

## What outside contributors can do here

- inspect the code
- improve documentation and safety checks
- review scripts for clarity or portability
- propose narrowly scoped reviewed patches

Outside contributors should not assume they can run anything in this directory.

## Runtime status

This directory is maintainer-only for actual execution.

## Public schema docs

The public download and private production restore use separate table sets:

- `public_tables.txt` — public SQL dump tables, shared by `push_to_r2.sh` and the docs generator.
- `private_restore_tables.txt` — internal serving tables added only to the private logical backup used for production restore.
- `dump_row_filters.txt` — tables dumped with a `WHERE` condition, in both dumps. `xml` is dumped with `latest = 1`: the local table keeps every superseded version, but the dumps hold only each agreement's latest version (verified or not). Every recorded row count (restore manifest, changelog stats) counts only the dumped rows.
- `table_lists.py` — the one Python reader of the three files above. Everything after `#` on a line is a comment. `push_to_r2.sh` has bash readers with the same comment and blank-line rules, and a test checks that its bash table reader gives the same result. The bash row filter loop stops the push when a line names a table but no condition, while the Python reader skips that line. The bash table reader deletes all whitespace in a line (`foo bar` becomes `foobar`), while the Python reader keeps it.
- `r2_publish.py` — the Python steps of `push_to_r2.sh`. It checks the private tables, uploads the files, promotes the public release and uploads its changelog. Run `bulk/.venv/bin/python3 bulk/r2_publish.py --help` for the arguments.
- `verify_public_dumps.py` — read-only checks for dated downloads and the latest release.
- `bulk_common.py` — code that the push and `restore_from_r2.py` share: the R2 constants and client, the FULLTEXT settings and integrity queries, the upload and download progress line, and the database option file writers. The bulk image copies it next to `restore_from_r2.py`.
- `schema_docs/table_docs.yml` — hand-written table/column descriptions.
- `schema_docs/generate_schema_docs.py` — introspects the live MariaDB schema, merges the descriptions, and regenerates two checked-in artifacts: `schema_docs/pandects.dbml` (published to [dbdocs.io](https://dbdocs.io/nmbogdan/Pandects) by `.github/workflows/publish-dbdocs.yml`) and `docs/docs/guides/bulk-data-schema.md` (deployed with the docs site).

`push_to_r2.sh` runs the generator before every dump and aborts if a dumped table or column lacks a description — so a schema change cannot reach the public dump undocumented. It also aborts if a column is NULL in every dumped row and its description does not say "Always NULL". List a column that is empty only for now under `columns_that_can_be_empty` in `table_docs.yml`. If the generated files change, commit and push them; CI updates dbdocs.io and the docs site.

To run the generator standalone:

```bash
bulk/.venv/bin/python3 bulk/schema_docs/generate_schema_docs.py
```

The promoted private manifest records both table sets and exact row counts for
every restored table. The public table counts come from the changelog precheck,
which counts the public tables once; the private table gate counts only the
private tables. Before upload, `push_to_r2.sh` requires the private search
table to match the current searchable section set (including source-content
hashes), use the expected default InnoDB FULLTEXT settings, and have its required
FULLTEXT index. `restore_from_r2.py` verifies that every non-empty table has schema
and data artifacts before resetting production, then validates all row counts,
FULLTEXT settings, and source/hash coverage after loading.

Neither script puts the database password on a command line. `push_to_r2.sh`
writes it to two option files (mode 0600, in a private temporary folder that
the script removes on exit) and passes `--defaults-extra-file` to `mydumper` and
`mysqldump`. `restore_from_r2.py` does the same for `mariadb` and passes
`--defaults-file` to `myloader`. The password must not contain a line break.
The `mydumper` and `myloader` files always put the password in double quotes,
because both programs remove one pair of quotes around a value. Before the
drop, `restore_from_r2.py` checks both files: it runs `SELECT 1` through
`mariadb`, and runs `myloader` on a folder that holds only a `metadata` file
with an empty `[config]` group. That `myloader` run connects and sets session
options, but loads nothing. A failed `SELECT 1` shows the `mariadb` error text.

Release order matters: build, converge, validate, and swap the local serving table;
publish and verify a manifest-v2 snapshot; deploy the matching restore image; restore
and verify production MariaDB; only then deploy backend and ETL code that reflects
the new serving table.

Pause section-writing ETL for the final convergence pass, integrity gate, and
logical dump. The manifest records pre-dump counts and the restore rechecks them,
so an intervening write fails closed, but quiescing avoids publishing an unusable
snapshot in the first place.

Public exports omit triggers, routines and events. The private logical backup
keeps them. For older public downloads, follow the [import guide](../docs/docs/guides/bulk-data-schema.md#download-verify-and-import)
to skip triggers that reference the original database or its users.

A filtered table is dumped in a second pass. The public SQL dump appends a
`mysqldump --where` of the table to the same gzip stream, so the file stays one
SQL script with one `CREATE TABLE` per table. The logical backup runs a second
`mydumper --where` into a temporary directory, moves the table's schema and
data files into the main directory, and merges its table section into the main
`metadata` file, so myloader restores one directory. The two passes are
separate snapshots, which is one more reason to quiesce writes during the dump.

A full push publishes to the public bucket, so it has three guards. First it
fetches `origin/main` and stops unless `HEAD` is that commit and nothing under
`bulk/`, `frontend/client/data/`, `frontend/scripts/published-dumps.json`, `docs/docs/guides/bulk-data-schema.md` or
`docs/docs/guides/changelog.md` has local changes (untracked files count;
ignored files such as `bulk/.env` and `bulk/.venv` do not). Second, it stops if
the live `dumps/changelog.json` lists a release that
`bulk/changelog/changelog.yml` lacks: merge the release PR of that push first.
Then it prints the commit and asks you to type `publish`; any other answer stops
the push before any dump or upload. `--dump-only` skips all three guards.

To try the dumps without uploading anything, run only the dump step into an
empty scratch directory (optionally limited to a few tables):

```bash
bash bulk/push_to_r2.sh --dump-only /path/to/scratch --tables naics_sectors,xml
```

`MYLOADER_THREADS` defaults to `2`, sized for the current single-vCPU,
memory-constrained production VM. Override it only after benchmarking the
restore on the target machine.

`restore_prod.sh` is the one-shot production restore: it records the
`pandects-db` machine size, scales it to `performance-2x` / 4GB, runs
`restore_from_r2.py` on a temporary `pandects-bulk` machine (with
`MYLOADER_THREADS=4` for the larger VM), verifies row counts, the FULLTEXT
index, and a boolean-mode smoke query against the live database, and scales
`pandects-db` back to its recorded size after the worker stops. Once the
launch starts, an interruption, a missing machine ID, or a timeout can leave
the worker's status unknown. The script then leaves both machines alone
and prints recovery instructions. Check the worker by name or ID before
you scale down the database or retry. Expect the load to run for hours.
The 2026-09 restore took 4h13m, most
of it building the `section_text_search` FULLTEXT index during load,
because the image's mydumper 0.10.0 cannot defer key creation.

For a test restore, set `DB_APP` to a separate database app. Changing
`BULK_APP` alone still targets production, so the script refuses that
combination. Only `pandects-bulk` can run a scripted restore to
`pandects-db`, regardless of the capitalization of the database name.

For a monthly release, run the restore in the same checkout as the publish.
Keep the publisher's R2 credentials in `bulk/.env` or the shell on that machine.
The production script checks the local download snapshot against the public
and logical manifests. It claims `serving/active.json` with the unique
restore machine name and waits 40 seconds for the API's 30-second version
cache to expire before scaling. A second restore cannot claim a pending run.
The restore machine requires `EXPECTED_PUBLIC_SHA256` for the production
host and checks it against the logical manifest before downloading the
archive. It still needs only read access to R2.

The API omits the hash during restore. The script marks the release active
only after the machine exits successfully and the database smoke test passes.
If verification is inconclusive, inspect the machine logs before proceeding.
Exit 4 means the restore passed but the marker update failed. Retry only the
printed activation and capture commands with the verified hash and the same
restore ID. Never use the newest download as a substitute for the verified hash.

If a run failed, check that the original script has exited and the named
worker has stopped or never launched. Check its logs and the database size.
Only after confirming the restore failed, release its claim with
`bulk/.venv/bin/python3 bulk/serving_version.py abandon <restore-ID> --confirmed-stopped`.
Use the exact `restore-…` name printed by the script. The API continues to
omit the hash until a subsequent restore passes verification.

After verification and machine cleanup, the script runs `npm run capture:insights`
in `frontend/` for the production apps. Use Node.js 24 with npm. No frontend
dependency install is necessary. The run also refreshes the figures for the home
page's example agreement, which takes about 40 seconds. With `--keep-scaled`, capture runs while the
database remains at the larger size.

`restore_prod.sh` stops before it changes anything unless both of these hold:

- The newest `pandects-bulk` release has an image labeled `bulk-<commit>`, and
  every file the image is built from (`bulk/Dockerfile` and its `COPY`
  sources) is the same at that commit as on `origin/main`. Deploy the image
  from a clean checkout of `origin/main`, so the label names what was built.
- The `pandects-bulk` app has a `MARIADB_PASSWORD` secret. The restore machine
  reads the password from it, so the password is never in the machine config
  or on a command line. The script does not read a password from your shell.

### Production restore setup

Set the secret once, and again whenever the `panda` password changes. The
password is read without echo and piped to `fly`, so it is not on a command
line. The import is not staged, so Fly applies the new secret right away;
then the image deploy below makes a new release with it.

```bash
read -r -s -p 'panda password: ' PW; echo
printf 'MARIADB_PASSWORD=%s\n' "$PW" | fly secrets import --app pandects-bulk; unset PW
fly secrets list --app pandects-bulk   # MARIADB_PASSWORD is listed
```

Deploy the image whenever an image file changed (the script tells you), and
after you set or change the secret:

```bash
git switch main && git pull --ff-only
cd bulk && fly deploy --app pandects-bulk --image-label "bulk-$(git rev-parse HEAD)" && cd ..
bash bulk/restore_prod.sh
```

Not yet confirmed on a real restore: that a machine made by
`fly machine run` gets the app's `MARIADB_PASSWORD` secret. The R2 keys
already reach it the same way. If it does not, `restore_from_r2.py` stops
with "Missing MARIADB_PASSWORD" before it touches the database.

Before resetting production, `restore_from_r2.py` probes `myloader --help` and passes `--optimize-keys AFTER_IMPORT_PER_TABLE`, `--innodb-optimize-keys`, or no key-optimization flag depending on what the installed build advertises; it aborts before the drop if myloader cannot run.

## Access to the logical backups

The logical backups (`logical_backups/`) go into the same R2 bucket as the
public dumps, and `bulk.pandects.org` serves that bucket. They hold more than
the public download: `section_text_search`, triggers, routines, events and
their `DEFINER` names. The push uploads them with the ACL `private`. Do not
count on that ACL: R2 sets public access for a whole bucket, not for one object.
Check from any machine:

```bash
curl -sI https://bulk.pandects.org/logical_backups/latest.json
```

A `200` means that anyone can download the backups. To block them, add a WAF
custom rule with the action Block to the `pandects.org` zone in Cloudflare:

```text
(http.host eq "bulk.pandects.org" and http.request.uri.path contains "logical_backups")
```

The rule matches the name without a slash, because Cloudflare does not decode
`%2F` in the path and R2 may. No public file has that name in its path. Then run
the check again, and also with the slash encoded. Neither may answer `200`:

```bash
curl -sI https://bulk.pandects.org/logical_backups%2Flatest.json
```

Also keep the bucket's `r2.dev` URL disabled, because
the rule does not cover it. The push and the restore are not affected: both use
the S3 endpoint with the R2 keys.

## Pointer copies from 4 GiB

The push moves each `latest.*` pointer with a copy inside R2. From 4 GiB, boto3
copies in parts and sends `x-amz-copy-source-if-match` with each part.
Cloudflare's S3 compatibility page lists that header as unsupported there, and
this copy has not been tried on R2. Before the public dump or the logical
archive reaches 4 GiB, try it on a scratch key, with the R2 keys exported:

```bash
(cd bulk && .venv/bin/python3 <<'PY'
from boto3.s3.transfer import TransferConfig
from bulk_common import R2_BUCKET_NAME, make_r2_client

client = make_r2_client()
client.copy(
    {"Bucket": R2_BUCKET_NAME, "Key": "dumps/latest.sql.gz"},
    R2_BUCKET_NAME,
    "scratch/copy-test",
    Config=TransferConfig(multipart_threshold=1024**3, multipart_chunksize=1024**3),
)
client.delete_object(Bucket=R2_BUCKET_NAME, Key="scratch/copy-test")
PY
)
```

If it fails, a push stops at the first pointer of that size, after every dated
file is uploaded, and a rerun stops there too. Set such a pointer without a
copy: upload the local file from the session folder (`logical_backup_<ts>.tar.gz`
or `public_<ts>.sql.gz`) under the `latest.*` key with boto3's `upload_file`
and the pointer's ACL. The dated upload works the same way. Then finish by hand
as in [Failure recovery](#failure-recovery).

## Changelog

Dataset, schema, and API changes are documented per dump release (design:
`changelog/DESIGN.md`):

- `changelog/changelog.yml` — source of truth. Any change that alters the
  public dataset or its meaning must append an entry under `unreleased:` in
  the same commit. Only `unreleased:` is hand-edited; `releases:` is stamped
  by `push_to_r2.sh`.
- `changelog/render_changelog.py` — validates the yml and regenerates
  `changelog/CHANGELOG.md` and `docs/docs/guides/changelog.md` (run
  `... render` standalone; `push_to_r2.sh` runs it at release time).

`push_to_r2.sh` gates every dump: it aborts if the schema fingerprint changed
since the last release without a `schema` entry (same philosophy as the
docs-coverage gate), and warns for confirmation when row counts move
anomalously without a `data` entry. After the dump artifacts upload
successfully it rolls `unreleased:` into a stamped release and publishes
`dumps/changelog.json` next to the dump (also served by `GET /v1/changelog`
and summarized in the MCP `get_server_capabilities` changelog section).
Include the rewritten changelog files in the release PR after the restore.
The next push compares the changelog against the committed state.

## Public download checks

Before moving any pointers, the publisher reads back the dated manifest and
checksum from `bulk.pandects.org` and checks the SQL response size against
the local file. Both `download_url` and `checksum_url` use the public host.
The older `_dev` fields remain aliases. Each checksum file names its matching
download so `sha256sum -c` works in the download directory.

After the changelog upload the publisher checks every dated SQL file in the
bucket, including releases older than the changelog. It checks the public
metadata, HTTP status and SQL sizes, compares recorded hashes, and verifies
that the latest pointers agree with the newest release. It uses HEAD for
SQL, so the check does not download or rehash the multi-gigabyte archives.
After all checks pass, the push writes `frontend/scripts/published-dumps.json`
for prerendering. The restore automatically refreshes the figures on the three
public data pages and the Taxonomy page's list of clause types.
Commit the JSON files in `frontend/client/data/` together with
`frontend/scripts/published-dumps.json`, the generated changelog and docs.
The [frontend guide](../frontend/README.md#public-pages-and-search)
describes the checks and the separate, dated CSV sample.
Run the same read-only check separately with the R2 credentials exported.

```bash
bulk/.venv/bin/python3 bulk/r2_publish.py verify-public
```

## Failure recovery

- **Restore succeeded but the figures failed (exit 3).** The script tries up to
  three times, 35 seconds apart. If the API still reports a different release
  hash, it retries every five minutes for up to an additional hour. Check
  any local edits in `frontend/client/data/` before retrying. Once you resolve
  the error, run only `npm --prefix frontend run capture:insights` from the
  release checkout. Do not repeat the upload or database restore.

- Push fails **before pointer promotion**. Before uploading anything, the
  publisher checks that each earlier dated SQL download, checksum, and manifest
  exists and has a nonzero size. It compares the storage listing with
  `frontend/scripts/published-dumps.json` so a missing release or a changed
  archive size stops publication even for downloads older than the changelog.
  Before replacing the snapshot, verification repeats this check and compares
  each existing release’s manifest checksum with its published checksum.
  If the check reports an incomplete upload,
  find the original session folder for that timestamp. Restore the missing
  or empty files under `dumps/` from that release. Check the SQL against its
  original checksum and manifest. If you cannot establish which files belong
  to that release, stop and investigate. A new push uses a new timestamp
  and cannot repair an older download. After repairing the older download,
  rerun the push.
  If the interrupted upload is still the release you intend to promote,
  you can instead resume step 3 with the original timestamp and artifacts.
  That step rewrites all three files for its timestamp and moves the
  pointers. Continue with the changelog and verification steps below.
- Push fails **while it updates the `latest.*` pointers** (end of step 3):
  every dated artifact is already uploaded. The script promotes the pointers
  in this order and prints each step:
  `logical_backups/latest.tar.gz`, `logical_backups/latest.tar.gz.sha256`,
  `logical_backups/latest.json`, `dumps/latest.sql.gz`,
  `dumps/latest.sql.gz.sha256`, then `dumps/latest.json`. The last copy
  updates the download manifest. The API release hash changes separately
  after a verified restore. Finish the remaining pointers by hand from
  the keys in the log
  (`logical_backups/` pointers private, `dumps/` pointers public-read).
  For a file of 4 GiB or more, read
  [Pointer copies from 4 GiB](#pointer-copies-from-4-gib) first.
  For `dumps/latest.sql.gz.sha256` write the same digest as the dated
  checksum, two spaces, `latest.sql.gz` and a newline. Then
  roll the changelog release (step 3b) by hand. The failed push keeps its
  session folder `<BACKUP_ROOT>/<ts>/` (`/tmp/db_sync_artifacts/<ts>/` unless
  `BULK_ARTIFACT_ROOT` is set), which holds the precheck's `row_counts.json`
  and the dump checksum file:

  ```bash
  TS=<ts>   # the push timestamp, YYYY-MM-DD_HH-MM-SS
  SESSION=/tmp/db_sync_artifacts/$TS
  bulk/.venv/bin/python3 bulk/changelog/render_changelog.py release \
    --version "${TS%%_*}" \
    --released "$(date -u +"%Y-%m-%dT%H:%M:%SZ")" \
    --dump-sha256 "$(cut -d' ' -f1 "$SESSION/public_$TS.sql.gz.sha256")" \
    --dump-key "dumps/public_$TS.sql.gz" \
    --dbml bulk/schema_docs/pandects.dbml \
    --counts-in "$SESSION/row_counts.json" \
    --json-out "$SESSION/changelog.json"
  ```

  Then upload `$SESSION/changelog.json` as in the next item. Or re-run the
  whole script, which publishes a new timestamp.
- Push fails **at step 3c** (roll-up done, changelog upload failed): do not
  revert the repo — the release is already stamped for a published dump.
  Re-render and upload by hand. `r2_publish.py upload-changelog` does not
  read `bulk/.env`, so export `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`
  in the shell first:

  ```bash
  bulk/.venv/bin/python3 bulk/changelog/render_changelog.py render --json-out /tmp/changelog.json
  bulk/.venv/bin/python3 bulk/r2_publish.py upload-changelog \
    --timestamp <ts> --changelog-json /tmp/changelog.json
  bulk/.venv/bin/python3 bulk/r2_publish.py verify-public --changelog-json /tmp/changelog.json \
    --snapshot-out frontend/scripts/published-dumps.json
  # <ts> is the dump timestamp (YYYY-MM-DD_HH-MM-SS). It is in the
  # "changelog_key" of dumps/latest.json.
  ```

- If **verify-public** fails after step 3c, the release is already live.
  Keep the stamped changelog. Correct the reported file or wait for a stale
  response to expire, then repeat the `verify-public` command above with
  `"$SESSION/changelog.json"` as the expected changelog. Commit the new snapshot.
- A failed push keeps its local artifacts, often several GB, in
  `/tmp/db_sync_artifacts/<timestamp>/` (or under `$BULK_ARTIFACT_ROOT` when
  that is set). The script prints the path and size on failure. Delete the
  folder when you no longer need it.

## Environment variables

This directory expects private MariaDB and Cloudflare R2 credentials for real use.

`push_to_r2.sh` and the two Python tools it runs:

| Key | Source | Default |
|---|---|---|
| `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | `bulk/.env` (see `bulk/.env.example`) or the shell | none; required for a full push |
| `MARIADB_HOST`, `MARIADB_USER`, `MARIADB_PASSWORD`, `MARIADB_DATABASE` | `backend/.env` or the shell | none; required |
| `MARIADB_PORT` | `backend/.env` or the shell | `3306` |
| `MYDUMPER_THREADS` | `backend/.env` or the shell | `6` |
| `MYDUMPER_ROWS` | `backend/.env` or the shell | `100000` |
| `BULK_ARTIFACT_ROOT` | the shell | `/tmp/db_sync_artifacts` |

`push_to_r2.sh` reads only the two R2 keys from `bulk/.env` and ignores every
other line there. It sources `backend/.env` after start-up, so a value there
wins over the same key in the shell.

`restore_from_r2.py` reads its settings from the machine's environment.
`restore_prod.sh` passes `MARIADB_HOST`, `MARIADB_PORT`, `MARIADB_USER`,
`MARIADB_DATABASE`, `EXPECTED_PUBLIC_SHA256` and `MYLOADER_THREADS` with `--env`. It does not pass
`MARIADB_PASSWORD` or the R2 keys, so they must already be secrets on the
`pandects-bulk` app. `MYLOADER_THREADS` defaults to `2` in
`restore_from_r2.py` and to `4` in `restore_prod.sh`. The other
`restore_prod.sh` overrides are listed in the comment at the top of that script.

See also the root `ENVIRONMENT.md`.

## Maintainer-only dependencies and quirks

- The bulk image (`bulk/Dockerfile`) uses Python 3.12, while the backend and
  ETL use Python 3.11. The bulk scripts run only in that image and in
  `bulk/.venv`, so the two versions do not need to match.
- requires access to the source MariaDB data
- requires R2 credentials for upload
- publishes public artifacts and should be treated as an operational workflow, not a casual contributor entrypoint

## Related docs

- root [README.md](../README.md)
- root [ENVIRONMENT.md](../ENVIRONMENT.md)
