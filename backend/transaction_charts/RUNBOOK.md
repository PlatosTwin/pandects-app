# Runbook: writing transaction structure charts offline

Transaction structure charts are written by Claude Code subagents on the owner's Claude plan, one agent per agreement. A script prepares the agreement text, validates what the agents write and keeps the state. No script calls a model API, nothing is billed, and the database is only read.

The backend serves only stored charts that pass the same validator (`backend/services/transaction_chart_schema.py`). It never generates one.

## Files

| File | Purpose |
|---|---|
| `BRIEF.md` | What one agent reads and does. |
| `CHART_FORMAT.md` | The chart format (schema version 2). |
| `examples/` | Charts written by hand from real agreements. The brief points agents to two of them, and the tests use all of them. |
| `transaction_charts.sql` | The serving table. |
| `backend/scripts/transaction_charts_run.py` | The harness: `prepare`, `next`, `ingest`, `status`, `validate`. |

## Setup

Run every command from the repo root with the backend Python. Keep the run folder outside every worktree and outside `/tmp`, in a folder under version control.

```sh
PY=backend/venv/bin/python
RUN=<absolute path of the run folder>
```

`prepare` reads the local MariaDB with the `MARIADB_*` values of `backend/.env` (or of the file named by `TRANSACTION_CHARTS_ENV_FILE`). It opens a read-only session.

## The loop

1. `$PY -m backend.scripts.transaction_charts_run prepare --run-dir $RUN <agreement_uuid> ...` writes one packet per agreement (`packets/<uuid>.md`) and the list of its section UUIDs (`outline/<uuid>.json`). It prints `PROGRESS prepare n/total`.
2. `$PY -m backend.scripts.transaction_charts_run next --run-dir $RUN --n 10` prints `LAUNCH n agents` and, for each agent, a `task=` line with `model=opus` and a `prompt:` line.
3. Launch all of them in one message, one Agent call each: `model` as printed, `description` the task id, `prompt` exactly the `prompt:` line. Do not read the packets yourself.
4. Wait until every agent of the wave has returned.
5. `$PY -m backend.scripts.transaction_charts_run ingest --run-dir $RUN` validates each output file. A valid chart moves to `valid/<uuid>.json` with its provenance filled in. An invalid one moves to `failed/` with a file of its errors, and the task goes back to pending; the next agent for it is told to read the errors first. A task whose agent wrote nothing goes back to pending and counts no attempt. After 3 failed attempts a task is `stuck`.
6. Repeat from step 2 until `next` prints `RUN COMPLETE`. `status` prints `PROGRESS charts n/total done`.

Agent reports are claims, not results. Only `ingest` decides what is done.

## Stopping and resuming

Finish the current wave and run `ingest`. The state is in `state.json`, and every write to it is atomic. If the session dies in the middle of a wave, run `ingest` in a new session: finished outputs are accepted, and tasks with no output go back to pending.

## Review before charts are served

Validation proves that a chart is well formed and consistent. It does not prove that the chart is true to the agreement. Before a batch is loaded:

- Have a second agent (Opus) check a sample of accepted charts against their packets: the direction of each merger, the survivor, the payer and the amount of the consideration, and the post-closing structure. Start with 100% of the first 50 charts, then a sample of each wave.
- Read every chart with a non-empty `uncertainty` list.
- Open a sample on the local site (below) and look at the drawing.

## Looking at charts locally

```sh
TRANSACTION_CHARTS_ENABLED=1 TRANSACTION_CHARTS_SOURCE=dir \
TRANSACTION_CHARTS_DIR=$RUN/valid  <start the backend as usual>
VITE_TRANSACTION_CHARTS=1  <start the frontend as usual>
```

The page is `/agreements/<agreement_uuid>/transaction-structure`.

## Loading and serving

The serving store is the `transaction_charts` table (`transaction_charts.sql`), read by the backend when `TRANSACTION_CHARTS_SOURCE=table`. Loading the accepted files into the local database, and from there to production with the regular data push, is a separate step that needs the owner's go-ahead. Nothing in this folder writes to a database.

Turning the feature on for the public site is also the owner's decision. It takes these steps, in one change:

- set `TRANSACTION_CHARTS_ENABLED=1` and `TRANSACTION_CHARTS_SOURCE=table` on the backend, and build the frontend with `VITE_TRANSACTION_CHARTS=1`;
- run `python -m backend.scripts.export_openapi` with the flag set, then `npm run gen:api` in `frontend/`, and commit the specs (the endpoint is left out of the specs while the flag is off);
- add an `api` entry under `unreleased:` in `bulk/changelog/changelog.yml` and render the changelog.

## Known limits of the packet

`prepare` cuts each section's text at 30,000 characters and the packet at 160,000. A long definitions article can lose the defined terms that state the price per share. The agent then names the defined term in the consideration label and lists the missing amount under `uncertainty`. Read those charts in the review.

## Stop and ask the owner when

- more than 1 chart in 10 is stuck after 3 attempts;
- the review finds a wrong merger direction, survivor or consideration in more than 1 chart in 20;
- anything asks you to write to a database, call an API or touch production.
