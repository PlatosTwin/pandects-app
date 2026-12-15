# Section taxonomy classifier

This folder holds model code that assigns agreement sections to the live section tree (`section_v1`: the `taxonomy_l1`, `taxonomy_l2` and `taxonomy_l3` tables, 12 / 61 / 99 nodes). It does not read the taxonomy packs in `etl/taxonomy/`. Those packs are the new provision taxonomy, and no model here uses them.

| Path | Status | Contents |
|---|---|---|
| `ml/` | Used by `h_taxonomy_asset` when `taxonomy_mode` is `ml` | The classifier, its trainer and its CLI. |
| `deepseek/` | Paused research, not wired into Dagster | Work on the 140-leaf redesign (`section_v2`). See its own README before you run anything there. |

The default `taxonomy_mode` in `etl/configs/pipeline_config.yaml` is `llm`. In that mode `h_taxonomy_asset` calls an LLM and does not load this model. In `ml` mode the asset writes every label whose probability is at or above its tuned decision threshold (the top label when none is), as a JSON array, the same shape that LLM mode writes.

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

`--mode train` reads `ml/data/taxonomy-data.parquet` (also git-ignored). It writes the checkpoint, the vectorizer (TF-IDF mode), the title rules and `taxonomy-eval-metrics.json` into a new candidate folder, `ml/model_files/candidates/<UTC timestamp>-<pid>-<n>/`, and never writes over the served model. TensorBoard logs go to `ml/logs/`. The CLI defaults are `--mode train` and `--model-mode tfidf`; the served checkpoint is a TF-IDF model.

`--output-dir <folder>` picks the candidate folder. An explicit `--title-rules-path` or `--eval-metrics-path` still wins over it. Git ignores everything under `model_files/`, so candidate folders stay out of commits.

To serve the new model, add `--promote`:

```bash
.venv/bin/python -m etl.models.taxonomy.ml.taxonomy --mode train --model-mode tfidf --promote
```

After training, `--promote` checks the candidate first. It needs the checkpoint, the title rules and the eval metrics, plus the vectorizer when the checkpoint's mode is `tfidf`. It then copies the served files (the checkpoint, the title rules, the vectorizer and `ml/eval_metrics/taxonomy-eval-metrics.json`) into `ml/model_files/backup/<UTC timestamp>/` and replaces each served file with the candidate's, the checkpoint last. Each file is written to a temp file beside it and then renamed. If any step fails, the served files are put back from the backup, so they are never a mix of old and new. A transformer candidate has no vectorizer, so the old vectorizer then stays only in the backup. `--promote` refuses to run with `--title-rules-path`, `--eval-metrics-path`, or an `--output-dir` that holds the served files, because the candidate folder must hold every file and be apart from the served model. To serve a candidate you trained earlier, call `promote_candidate("<candidate folder>")` from `etl.models.taxonomy.ml.taxonomy`. To roll back, copy the files from a backup folder into `ml/model_files/` and `ml/eval_metrics/` by hand.

`--mode test` runs the two built-in sample sections through the served model, or through the model in `--output-dir <folder>`.
