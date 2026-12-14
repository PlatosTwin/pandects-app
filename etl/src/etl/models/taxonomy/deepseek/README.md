# deepseek: paused taxonomy research harness

This folder is a paused research harness. It holds standalone scripts for a
retrieval-limited DeepSeek-V4-Pro section classifier and the tooling for the
140-leaf `section_v2` taxonomy redesign (`taxonomy_enrichment.yaml`). It came in
with one commit, `4f8265c3` ("Not wired into the Dagster pipeline").

The live section tree is `section_v1` (`taxonomy_l1`, `taxonomy_l2`,
`taxonomy_l3`). The `section_v2` tree is not live. A frozen copy of the YAML is
at `etl/taxonomy/legacy/section_v2.yaml`.

## Who imports it

No production code imports this folder. No Dagster definition, `etl.defs`,
`etl.domain` or `etl.utils` module refers to it. The scripts are not a package:
they import each other by bare module name (`from enrichment_lib import ...`)
and must run from this folder or with it on `sys.path`. The only `etl.*` module
they import is `etl.utils.billed`, which builds every OpenAI, DeepSeek and
Voyage client. Billed providers are off by default, so a script that needs one
stops with an error unless `PANDECTS_ALLOW_BILLED_PROVIDERS=1` is set.

## Scripts that are unsafe to run

Do not run these against the live database or with real API keys unless you
mean to.

| Script | Why |
|---|---|
| `apply_results.py` | Writes `sections.section_standard_id_gold_label` and `gold_label_model` in MariaDB, for a tree that is not live. |
| `enrichment_load.py` | Calls the Voyage embedding API (billed). Writes `taxonomy_node_meta` and `taxonomy_node_embedding` in MariaDB. |
| `retrieval.py` | `HybridRetriever.from_db()` embeds queries with the Voyage API (billed). |
| `eval_retrieval.py`, `generate_batches_hybrid.py` | Use `HybridRetriever.from_db()`, so they call the Voyage API (billed). |
| `gold_generate.py`, `generate_openai_gold.py` | Call the OpenAI Responses API (billed). |
| `prompt_iter.py`, `fp8_probe.py` | Call the DeepSeek API at `api.deepseek.com` (billed). |
| `enrichment_scaffold.py` | `--merge` drops YAML nodes that are missing from the live tree, and `--force` blanks all authored content. Today the live tree has 99 leaves, so a run would damage the 140-leaf YAML. |
| `batch_inference.py`, `run_inference.sbatch` | Run DeepSeek with `sglang` on a GPU cluster (8 H200 GPUs). |

The other scripts (`compare_to_gold.py`, `enrichment_validate.py`,
`section_select.py`, `generate_batches.py`) read MariaDB. `enrichment_lib.py`
and `encoding_dsv4.py` are helper modules. `enrichment_collisions.py` reads only
the YAML.

The one-shot script `enrichment_draft.py`, which wrote the first draft of
`taxonomy_enrichment.yaml`, was deleted. It is in git history.

## Tests

`etl/tests/test_taxonomy_retrieval.py` tests the pure retrieval logic in
`retrieval.py` (12 tests, no database or API). It puts this folder on
`sys.path`. No other test covers this folder.
