"""Write what the pages of all agreements show, for the web server image.

A crawler can then read every page without a request to the API. ``.github/workflows/agreement-pages.yml`` runs this once for each data
release, on a copy of the public dump:

    python -m backend.scripts.export_agreement_pages <new folder>

The files hold the answers of ``/v1/agreement-pages``: ``years.json``,
``year-<year>.json`` and ``<agreement_uuid>.json``. ``frontend/nginx/pages.ts``
reads them.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, cast

from flask import Flask, Response

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
_WORKERS = 4
_apps: list[Flask] = []


def slim_page(page: dict[str, Any]) -> dict[str, Any]:
    """The page shows headings, not their ids, which are a third of the answer."""
    outline = [
        {"title": article["title"], "sections": [{"title": section["title"]} for section in article["sections"]]}
        for article in page["outline"]
    ]
    return {**page, "outline": outline}


def _app() -> Flask:
    if not _apps:
        from backend.app import create_app

        _apps.append(create_app())
    return _apps[0]


def read_view(app: Flask, name: str, query: str = "", **path_values: str) -> dict[str, Any]:
    """A view's own answer, without the rate limit and the other request hooks."""
    with app.test_request_context(f"/{query}"):
        response, _status = cast(tuple[Response, int], app.view_functions[name](**path_values))
        return cast(dict[str, Any], response.get_json())


def _write(folder: Path, name: str, data: dict[str, Any]) -> None:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    _ = (folder / f"{name}.json").write_text(text, encoding="utf-8")


def write_page(folder: Path, agreement_uuid: str) -> None:
    page = read_view(_app(), "get_agreement_page", agreement_uuid=agreement_uuid)
    _write(folder, agreement_uuid, slim_page(page))


def write_lists(app: Flask, folder: Path) -> list[str]:
    """Write the years and their lists, and return the ids of the agreements in them."""
    years = read_view(app, "get_agreement_pages")
    if not years["years"]:
        raise RuntimeError("The database has no served agreements")
    _write(folder, "years", years)
    found: list[str] = []
    for entry in years["years"]:
        listed = read_view(app, "get_agreement_pages", query=f"?year={entry['year']}")
        if len(listed["results"]) != entry["count"]:
            raise RuntimeError(f"Wrong number of agreements for {entry['year']}")
        _write(folder, f"year-{entry['year']}", listed)
        found.extend(row["agreement_uuid"] for row in listed["results"])
    return found


def main(folder: Path) -> None:
    # MAIN_DATABASE_URI wins over MARIADB_HOST in the backend.
    if os.environ.get("MARIADB_HOST") not in _LOCAL_HOSTS or os.environ.get("MAIN_DATABASE_URI"):
        raise SystemExit("This reads every agreement. Point MARIADB_HOST at a local copy of the release.")
    folder.mkdir(parents=True)
    uuids = write_lists(_app(), folder)
    print(f"PROGRESS 0/{len(uuids)}", flush=True)
    # A forked worker would share this process's database connection.
    with ProcessPoolExecutor(_WORKERS, mp_context=get_context("spawn")) as pool:
        for done, _result in enumerate(pool.map(write_page, [folder] * len(uuids), uuids, chunksize=20), 1):
            if done % 1000 == 0:
                print(f"PROGRESS {done}/{len(uuids)}", flush=True)
    print(f"Wrote {len(uuids)} agreement pages")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
