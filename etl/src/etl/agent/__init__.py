"""Plain commands that let an agent run the ETL one step at a time.

`python -m etl.agent --help` lists the commands. Each command takes an
explicit list of agreement uuids, prints `PROGRESS <step> n/total`, and
returns a machine-readable result. The commands call the same helpers as the
Dagster assets in `etl.defs`, with no Dagster run, logical run or config file.
"""
