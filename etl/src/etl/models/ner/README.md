# NER Model

This directory contains the local NER training and evaluation pipeline for structural agreement tagging:

- `ARTICLE`
- `SECTION`
- `PAGE`

The current supported pipeline is:

- parquet input by default
- fixed split manifests by `split_version`
- `boundary_mix` sampling only
- raw metrics only
- validation-set experiment sweeps
- test-set evaluation only for the final selected recipe

## HPC

The three `run-ner*.sbatch` jobs hold no account, user name or scratch path. Pass them when you submit:

```bash
MNA_SCRATCH_ROOT=/scratch/<user> sbatch --account=<account> \
  --output=<log dir>/%j.out --error=<log dir>/%j.err \
  run-ner.sbatch
```

- `MNA_SCRATCH_ROOT` is the scratch folder that holds `mna/ner/` (code, `configs/`, `data/`) and `overlays/mna.ext3`. A job without it stops at once with an error.
- `--account` is the cluster account. Slurm rejects the job if the cluster needs one and none is given. You can set `SBATCH_ACCOUNT` instead.
- Without `--output` and `--error`, Slurm writes `slurm-<job id>.out` in the folder you submit from. For the grid array, use `%A_%a` in place of `%j`.
- Add `--mail-user=<email>` to get job mail at that address. The jobs keep `--mail-type=ALL`.

## Commands

### Hyperparameter tuning

Runs Optuna on train/val only.

```bash
python ner.py tune --num-trials 10 --max-epochs 10
```

HPC:

```bash
sbatch run-ner.sbatch
```

Primary outputs:

- `configs/optuna_best_config.yaml`
- `eval_metrics/{JOB}/ner_trials/...`
- `configs/splits/ner-agreement-splits-<split_version>.json`
- `model_files/ner-model-latest-revamp.ckpt` (the file the pipeline loads)

### Experiment sweep

Runs one row from the current experiment grid against the validation set.

```bash
python ner.py grid-row --row-id 0 --split-version <version> --git-commit <hash>
```

Array entrypoint:

```bash
python run_from_grid.py
```

HPC:

```bash
sbatch run-ner-grid-array.sbatch
```

Primary outputs:

- `eval_metrics/{JOB}/runs/{run_id}/config.yaml`
- `eval_metrics/{JOB}/runs/{run_id}/metrics.yaml`
- `eval_metrics/{JOB}/runs/{run_id}/metrics.json`
- `eval_metrics/experiments_xp.csv`

Notes:

- `configs/grid.csv` is the active experiment matrix.
- `configs/frozen_experiment_config.yaml` is the fixed training recipe used by the grid.
- Keep the same `split_version` across tuning, experiment sweeps, and final training.

### Final training

Trains the selected recipe and evaluates it on the test split.

```bash
python ner.py final-train --train-docs all --decoder-mode independent --split-version <version> --git-commit <hash>
```

Add the winning architectural flags from validation to that command. For example, `--boundary-head`, `--boundary-loss-weight`, `--token-loss-mode focal`, or a different `--decoder-mode`.
If the winning experiment used non-default window settings, pass them explicitly with `--train-subsample-window`, `--val-window`, and `--val-stride` so final training matches the selected XP recipe exactly.

HPC:

```bash
sbatch run-ner-final.sbatch
```

`run-ner-final.sbatch` is a template. Set `FINAL_FLAGS`, `SPLIT_VERSION`, and `GIT_COMMIT` before submission so the final run matches the chosen validation recipe exactly.

Primary outputs:

- `model_files/ner-model-latest-revamp.ckpt` (the file the pipeline loads)
- `eval_metrics/final/config.yaml`
- `eval_metrics/final/metrics.yaml`
- `eval_metrics/final/metrics.json`

### Audit article failures

Exports problematic `ARTICLE` cases from a trained checkpoint. This does not retrain the model.

```bash
python ner.py audit-articles --ckpt-path /path/to/best.ckpt --eval-split val --split-version <version> --output-path logs/article_audit_cases.jsonl
```

Use this after a validation run to inspect strict-boundary failures quickly.

### Audit page failures

Exports problematic `PAGE` cases from a trained checkpoint. This does not retrain the model.

```bash
python ner.py audit-pages --ckpt-path /path/to/best.ckpt --eval-split test --split-version <version> --output-path logs/page_audit_cases.jsonl
```

## Data And Splits

- Default data path: `data/ner-data.parquet`
- If a split manifest for the requested `split_version` does not exist, it is created automatically.
- If it does exist, it is reused as-is.
- Splits are assigned by `agreement_uuid`, not `page_uuid`.
- Default holdouts target `6%` val and `6%` test by agreement count.
- Agreements containing only `article_upsample` rows remain train-only.
- For experiment comparisons, reuse the same `split_version`.

## Artifacts

This directory intentionally keeps active runtime artifacts nearby:

- `logs/`
- `eval_metrics/`
- `model_files/`

## Current Interface

Supported public commands:

- `tune`
- `grid-row`
- `final-train`
- `recover-run`
- `audit-articles`
- `audit-pages`

## Used by the pipeline

The Dagster pipeline imports six modules from this folder: `ner_inference.py`, `ner_classes.py`, `ner_constants.py`, `bioes.py`, `paths.py` and `torch_device.py`.

- `defs/resources.py` builds `TaggingModel`. It creates `NERInference` from `ner_inference.py` with `NER_CKPT_PATH`, `NER_LABEL_LIST` and `NER_REVIEW_THRESHOLD` from `ner_constants.py`.
- `NERInference` loads `NERTagger` (`ner_classes.py`) from `model_files/ner-model-latest-revamp.ckpt`. It passes `local_files_only=True`, so the base model and tokenizer (`answerdotai/ModernBERT-base`) load from the local Hugging Face cache and never contact the Hugging Face Hub. It uses the tokenizer that `NERTagger` loaded, with the special tokens already added. The `.sbatch` jobs set `HF_HUB_OFFLINE=1` for training on the cluster.
- `domain/c_tagging.py` calls `NERInference.label()` on page text.

Everything else here is for training and evaluation.

## Files

| File | Role |
|---|---|
| `ner.py` | Training CLI: the commands above. |
| `ner_trainer.py` | Agreement-level splits, Optuna search and Lightning training. |
| `ner_datasets.py` | Training and validation datasets and the DataModule. |
| `ner_classes.py` | `NERTagger` model, focal loss and constrained CRF decoder. Used by the pipeline. |
| `ner_inference.py` | `NERInference`: sliding-window inference. Used by the pipeline. |
| `ner_constants.py` | Checkpoint path, label list and review threshold. Used by the pipeline. |
| `bioes.py` | BIOES repair, span conversion, span metrics and decode constraints. Used by the pipeline. |
| `paths.py` | Folder layout (`configs/`, `data/`, `eval_metrics/`, `logs/`, `model_files/`). Used by the pipeline. |
| `torch_device.py` | Device choice: MPS, then CUDA, then CPU. Used by the pipeline. |
| `config.py` | Experiment config and the frozen training recipe. |
| `run_from_grid.py` | Grid array entry point. |
| `entity_audit.py` | Failure records for the audit commands. |

`paths.py` finds the folder that holds `ner.py`. Set `PANDECTS_NER_ROOT` to use another NER folder. The older name `PANDECTS_REPO_ROOT` still works; the new name wins when both are set.

On HPC, the sbatch files run a standalone copy of this folder (`cd .../ner && python ner.py ...`). The modules then import each other by bare name, so copy every `.py` file in this folder.
