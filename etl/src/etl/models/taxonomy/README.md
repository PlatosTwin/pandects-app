# Section taxonomy classifier

This folder holds model code that assigns agreement sections to the live section tree (`section_v1`: the `taxonomy_l1`, `taxonomy_l2` and `taxonomy_l3` tables, 12 / 61 / 99 nodes). It does not read the taxonomy packs in `etl/taxonomy/`. Those packs are the new provision taxonomy, and no model here uses them.

| Path | Status | Contents |
|---|---|---|
| `ml/` | Used by `h_taxonomy_asset` when `taxonomy_mode` is `ml` | The classifier, its trainer and its CLI. |
| `deepseek/` | Paused research, not wired into Dagster | Work on the 140-leaf redesign (`section_v2`). See its own README before you run anything there. |

The default `taxonomy_mode` in `etl/configs/pipeline_config.yaml` is `llm`. In that mode `h_taxonomy_asset` calls an LLM and does not load this model.

## `ml/`

| File | Contents |
|---|---|
| `inference.py` | `TaxonomyInference`. `defs/resources.py` loads it as the `TaxonomyModel` resource. Importing it does not import Optuna or seed the random generators. |
| `taxonomy.py` | `TaxonomyTrainer` (Optuna search, then a final fit and per-class threshold tuning) and the CLI. Creating a `TaxonomyTrainer` or running the CLI calls `seed_everything(42)` and sets the float32 matmul precision to `high`. Importing the module does neither. |
| `taxonomy_classes.py` | `TaxonomyClassifier` (the Lightning module) and the data modules. |
| `title_rules.py` | The title-rule lookup that the trainer and inference share. |
| `model_score.py` | The model-score weights and their checks, shared by the trainer and `TaxonomyClassifier`. |
| `taxonomy_text.py` | Title cleaning and the combined text that both modes feed to the model. |
| `taxonomy_constants.py` | Paths of the served model files. |

The served model files are in `ml/model_files/`, which git ignores:

- `dev-taxonomy-model.ckpt`: the Lightning checkpoint. `TaxonomyClassifier.load_from_checkpoint` reads it. Its hyperparameters hold the mode (`tfidf` or `transformer`), the label map and the decision thresholds.
- `taxonomy-tfidf.pkl`: the fitted scikit-learn `TfidfVectorizer` (TF-IDF mode only).
- `taxonomy-title-rules.json`: the title rules.

The checkpoint and the vectorizer pickle do not refer to any `etl.*` module path, but keep `TaxonomyClassifier` in `taxonomy_classes.py` and keep its attribute names: the checkpoint's weights load into them by name.

## Train or test the model

Run from `etl/`, with the ETL virtualenv:

```bash
.venv/bin/python -m etl.models.taxonomy.ml.taxonomy --help
```

`--mode train` reads `ml/data/taxonomy-data.parquet` (also git-ignored). It writes the checkpoint, the vectorizer (TF-IDF mode), the title rules and `ml/eval_metrics/taxonomy-eval-metrics.json`. TensorBoard logs go to `ml/logs/`. The CLI defaults are `--mode train` and `--model-mode tfidf`; the served checkpoint is a TF-IDF model.

By default, training writes over the files that production loads. To keep the served model, pass `--output-dir`:

```bash
.venv/bin/python -m etl.models.taxonomy.ml.taxonomy --mode train --model-mode tfidf \
  --output-dir src/etl/models/taxonomy/ml/model_files/candidates/2026-12-14
```

All four files then go into that folder, with the same file names. Git ignores everything under `model_files/`, so a candidate folder there stays out of commits. An explicit `--title-rules-path` or `--eval-metrics-path` still wins over `--output-dir`. `--mode test --output-dir <folder>` runs the two built-in sample sections through the model in that folder. To serve a candidate, copy its files into `ml/model_files/` by hand.
