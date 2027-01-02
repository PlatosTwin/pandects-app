"""Run the published MCP text filters against the public REST section index."""

import json
from time import monotonic
from typing import cast
from urllib.parse import urlencode
from urllib.request import urlopen

from backend.mcp.tools import _tool_specs


def main() -> None:
    search = next(spec for spec in _tool_specs() if spec.name == "search_sections")
    checked = 0
    for example in search.examples:
        args = cast(dict[str, object], example["arguments"])
        if "text_query" not in args:
            continue
        # REST shares the search engine but has no MCP snippet controls.
        params = {key: value for key, value in args.items() if key != "include_snippet"}
        url = "https://api.pandects.org/v1/sections?" + urlencode(params, doseq=True)
        start = monotonic()
        with urlopen(url, timeout=45) as response:
            page = json.load(response)
        rows = len(page["results"])
        print(f"{args['text_query']!r} returned {rows} rows in {monotonic() - start:.2f}s")
        if not rows:
            raise RuntimeError(f"Published example has no matches: {url}")
        if args.get("count_mode") == "exact":
            if page["total_count_is_approximate"] or "total_agreement_count" not in page:
                raise RuntimeError(f"Published counting example did not return both exact totals: {url}")
        checked += 1
    if not checked:
        raise RuntimeError("No full-text search examples found.")


if __name__ == "__main__":
    main()
