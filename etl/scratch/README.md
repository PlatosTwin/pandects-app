# etl/scratch

Local one-off scripts, their tests and their outputs. Git ignores everything
in this folder except this README.

Folders:

- `tools/`: one-off scripts, with an `__init__.py`.
- `tests/`: tests for those scripts.
- `out/`: script outputs and backfill results.
- `notes/`: notes and loose files.

Rules:

- Nothing in `etl/src` or `etl/tests` imports from `scratch`.
- Run a script from this folder:
  `cd etl/scratch && ../.venv/bin/python -m tools.<name>`.
- Run the tests from this folder:
  `cd etl/scratch && ../.venv/bin/python -m unittest discover -s tests -t .`.
- A script that becomes a reviewed tool moves to `etl/src/etl/utils/`, with a
  test in `etl/tests`.
