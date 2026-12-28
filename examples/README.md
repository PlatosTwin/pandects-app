# Examples

Jupyter notebooks that call the public Pandects API at `https://api.pandects.org`. The complete API reference is on the [Docs](https://docs.pandects.org/) site.

| Notebook | What it calls | What it shows |
| --- | --- | --- |
| `pandects_api_quickstart.ipynb` | `GET /v1/taxonomy`, `GET /v1/sections`, `GET /v1/agreements/{uuid}` | Sample two pages of Governing Law sections, preview one section, then fetch its agreement. Set `max_pages = None` to fetch every match. Start here. |
| `pandects_api_agreement_attributes.ipynb` | `GET /v1/taxonomy`, `GET /v1/agreements` (with `include_xml=true`) | A basic analysis of agreement length and readability. |
| `pandects_api_governing_law.ipynb` | `GET /v1/taxonomy`, `GET /v1/sections`, `GET /v1/search/agreements` | A basic analysis of Governing Law clauses. |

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
