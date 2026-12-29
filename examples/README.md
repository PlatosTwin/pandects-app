# Examples

Try the [Python example](https://docs.pandects.org/docs/guides/request-patterns#read-a-matching-section-in-python) to find SEC filings with “ticking” and “fee” in the same section and read the matching text. It uses the Python 3 standard library and needs no API key.

The Jupyter notebooks below use an API key to request larger pages or full agreement XML from `https://api.pandects.org`. See the [REST API guide](https://docs.pandects.org/docs/guides/getting-started) for access limits.

| Notebook | What it calls | What it shows |
| --- | --- | --- |
| [Python quickstart](pandects_api_quickstart.ipynb) | `GET /v1/taxonomy`, `GET /v1/sections`, `GET /v1/agreements/{uuid}` | Sample two pages of Governing Law sections, preview one section, then fetch its agreement. Set `max_pages = None` to fetch every match. |
| [Agreement attributes](pandects_api_agreement_attributes.ipynb) | `GET /v1/taxonomy`, `GET /v1/agreements` (with `include_xml=true`) | Analyze agreement length and readability over time. |
| [Governing law](pandects_api_governing_law.ipynb) | `GET /v1/taxonomy`, `GET /v1/sections`, `GET /v1/search/agreements` | Compare Governing Law and Forum Selection clauses in labeled agreements. |

## Run them

1. Sign in at [pandects.org](https://pandects.org), open your account page and create an API key. Keys start with `pdcts_`.
2. Export the key in the shell that starts Jupyter. Every notebook reads it from `PANDECTS_API_KEY` and stops if it is missing.

   ```bash
   export PANDECTS_API_KEY=pdcts_...
   ```

3. Install the packages. The quickstart needs only `requests` and `pandas`. The two analysis notebooks also need `numpy`, `matplotlib`, `seaborn` and `textstat`.

   ```bash
   pip install jupyterlab requests pandas numpy matplotlib seaborn textstat
   ```

4. Start Jupyter from this folder and run the cells in order.

   ```bash
   jupyter lab
   ```

`pandects_api_agreement_attributes.ipynb` also reads these optional variables: `PANDECTS_PAGE_SIZE` (default 25), `PANDECTS_REQUEST_PAUSE_S` (default 0.1), `PANDECTS_READ_TIMEOUT_S` (default 180) and `PANDECTS_RESET_AGREEMENT_CACHE` (set to `1` to download the agreements again instead of using its cache).

The cache path in that notebook is `examples/.cache`, relative to the kernel's working folder. Jupyter starts the kernel in the notebook's folder, so the cache lands in `examples/examples/.cache/` in this repository.

The analysis notebooks check the release hash on every data page. The agreement notebook also checks the current release before resuming or reusing a completed cache. A missing server hash means you should retry later. If the release changed or your cache predates these checks, set `PANDECTS_RESET_AGREEMENT_CACHE=1` before starting Jupyter to rebuild it. Unset that variable for later sessions. Both notebooks exclude page numbers and generated page IDs from word counts and readability scores.
