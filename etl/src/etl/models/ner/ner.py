"""
NER training CLI: tuning, grid experiments, final training and audits.

Run it as a script (`python ner.py <command>`). Training only: the pipeline
imports `ner_inference.py`, not this module.
"""
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false, reportPrivateUsage=false

# Standard library
import argparse
import csv
import fcntl
import importlib
import json
import logging
import os
import time
import yaml
from typing import Callable, Literal, TYPE_CHECKING, cast

# Environment config
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import lightning.pytorch as pl
from lightning.pytorch import seed_everything
from lightning.pytorch.loggers import TensorBoardLogger

from optuna import create_study

# Local modules
if TYPE_CHECKING:
    from .entity_audit import ArticleFailureRecord, PageFailureRecord
    from .config import (
        NERExperimentConfig,
        FROZEN_EXPERIMENT_CONFIG_PATH,
        build_config,
        config_to_dict,
        load_frozen_experiment_config,
        resolve_git_commit,
    )
    from .ner_constants import NER_LABEL_LIST
    from .paths import CONFIG_NER_DIR, DATA_NER_DIR, EVAL_NER_DIR, LOG_NER_DIR, get_job_id
    from .ner_classes import NERTagger
    from .ner_datasets import NERDataModule
    from .ner_inference import NERInference
    from .ner_trainer import (
        NER_CKPT,
        NERTrainer,
        _eval_job_dir,
        _log_dir,
        _log_progress,
        _write_optuna_best_config,
    )
else:
    try:
        from .config import (
            NERExperimentConfig,
            FROZEN_EXPERIMENT_CONFIG_PATH,
            build_config,
            config_to_dict,
            load_frozen_experiment_config,
            resolve_git_commit,
        )
        from .ner_constants import NER_LABEL_LIST
        from .paths import CONFIG_NER_DIR, DATA_NER_DIR, EVAL_NER_DIR, LOG_NER_DIR, get_job_id
        from .ner_classes import NERTagger
        from .ner_datasets import NERDataModule
        from .ner_inference import NERInference
        from .ner_trainer import (
            NER_CKPT,
            NERTrainer,
            _eval_job_dir,
            _log_dir,
            _log_progress,
            _write_optuna_best_config,
        )
    except ImportError:  # pragma: no cover - supports running as a script
        from config import (
            NERExperimentConfig,
            FROZEN_EXPERIMENT_CONFIG_PATH,
            build_config,
            config_to_dict,
            load_frozen_experiment_config,
            resolve_git_commit,
        )
        from ner_constants import NER_LABEL_LIST
        from paths import CONFIG_NER_DIR, DATA_NER_DIR, EVAL_NER_DIR, LOG_NER_DIR, get_job_id
        from ner_classes import NERTagger
        from ner_datasets import NERDataModule
        from ner_inference import NERInference
        from ner_trainer import (
            NER_CKPT,
            NERTrainer,
            _eval_job_dir,
            _log_dir,
            _log_progress,
            _write_optuna_best_config,
        )


def _load_entity_audit_builders() -> tuple[
    Callable[..., list["ArticleFailureRecord"]],
    Callable[..., list["PageFailureRecord"]],
]:
    try:
        from .entity_audit import (
            build_article_failure_records,
            build_page_failure_records,
        )
    except ImportError:  # pragma: no cover - supports running as a script
        entity_audit = importlib.import_module("entity_audit")
        build_article_failure_records = entity_audit.build_article_failure_records
        build_page_failure_records = entity_audit.build_page_failure_records
    return build_article_failure_records, build_page_failure_records


EvalSplit = Literal["val", "test"]

NER_LABELS: list[str] = [str(label) for label in NER_LABEL_LIST]


def _eval_runs_dir() -> str:
    return os.path.join(_eval_job_dir(), "runs")


def _flatten_metrics(
    metrics: dict[str, object], prefix: str = ""
) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_metrics(value, f"{name}_"))
        elif isinstance(value, (int, float)):
            flat[name] = float(value)
    return flat


def _metrics_with_suffix(
    metrics: dict[str, object], suffix: str
) -> dict[str, float]:
    flat = _flatten_metrics(metrics)
    return {f"{key}_{suffix}": value for key, value in flat.items()}


def _append_experiment_row(csv_path: str, row: dict[str, object]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = list(row.keys())
    with open(csv_path, "a+", encoding="utf-8", newline="") as f:
        _ = fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            _ = f.seek(0)
            content = f.read()
            file_exists = bool(content)
            if file_exists:
                _ = f.seek(0)
                reader = csv.DictReader(f)
                header = reader.fieldnames or []
                existing_rows = list(reader)
                if header:
                    extra_fields = [key for key in row.keys() if key not in header]
                    missing_fields = [key for key in header if key not in row]
                    if extra_fields or missing_fields:
                        fieldnames = list(header) + extra_fields
                        rewritten_rows: list[dict[str, object]] = []
                        for existing_row in existing_rows:
                            normalized_row: dict[str, object] = {
                                name: existing_row.get(name, "") for name in fieldnames
                            }
                            rewritten_rows.append(normalized_row)
                        _ = f.seek(0)
                        _ = f.truncate()
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rewritten_rows)
                    else:
                        fieldnames = header
            _ = f.seek(0, os.SEEK_END)
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        finally:
            _ = fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_grid_row(row_id: int, grid_path: str | None = None) -> dict[str, str]:
    """
    Load a single grid row by row_id.
    """
    path = grid_path or str(CONFIG_NER_DIR / "grid.csv")
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["row_id"]) == row_id:
                return cast(dict[str, str], row)
    raise ValueError(f"row_id {row_id} not found in {path}")


def parse_boolish(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Unable to parse boolean value from {value!r}.")


def run_hparam_tuning(
    *,
    data_path: str,
    model_name: str,
    num_trials: int,
    max_epochs: int,
    split_version: str,
    seed: int,
    val_window: int = 510,
    val_stride: int = 256,
    boundary_head: bool = False,
    boundary_loss_weight: float = 0.0,
    git_commit: str | None = None,
    num_workers: int | None = None,
) -> dict[str, float | int]:
    """
    Run Optuna tuning on train/val, write optuna_best_config.yaml, and retrain final model.
    """
    _ = resolve_git_commit(git_commit)
    ner_trainer = NERTrainer(
        data_path=data_path,
        model_name=model_name,
        label_list=NER_LABELS,
        num_trials=num_trials,
        max_epochs=max_epochs,
        split_version=split_version,
        seed=seed,
        val_window=val_window,
        val_stride=val_stride,
        boundary_head=boundary_head,
        boundary_loss_weight=boundary_loss_weight,
        num_workers=num_workers,
    )
    ner_trainer.load_data()

    study = create_study(direction="maximize")
    study.optimize(ner_trainer.objective, n_trials=num_trials, gc_after_trial=True)

    print("Finished hyperparameter optimization 👉")
    print(f"  Best val_ent_f1: {study.best_value:.4f}")
    print("  Best hyperparameters:")
    best_params = cast(dict[str, float | int], study.best_trial.params)
    for key, value in best_params.items():
        print(f"    • {key}: {value}")
    _write_optuna_best_config(
        best_params, model_name, max_epochs, val_window, val_stride
    )

    # Retrain best model to get its checkpoint on disk
    print("\nRetraining final model with best hyperparameters...")
    data_module, model = ner_trainer.build(
        best_params, metrics_output_name="ner_test_metrics_final.yaml"
    )
    (
        checkpoint_callback,
        early_stop_callback,
        _lr_monitor,
        progress_bar_callback,
        _,
    ) = ner_trainer.get_callbacks(ckpt=NER_CKPT)

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=ner_trainer.device,
        devices=1,
        precision=ner_trainer.trainer_precision(),
        logger=TensorBoardLogger(_log_dir("final"), name="", version=""),
        callbacks=[
            checkpoint_callback,
            early_stop_callback,
            progress_bar_callback,
        ],
        log_every_n_steps=10,
    )
    trainer.fit(model, datamodule=data_module)
    _ = trainer.test(model, datamodule=data_module, ckpt_path="best")

    return best_params


def run_training_and_eval(
    config: "NERExperimentConfig",
    *,
    eval_split: EvalSplit = "val",
    run_test: bool = True,
    run_dir: str | None = None,
    ckpt_path: str | None = None,
    metrics_output_name: str = "metrics.yaml",
    log_experiment: bool = True,
    log_stage: str = "experiments",
) -> dict[str, object] | None:
    """
    Train a model and optionally evaluate on the requested split.
    """
    slurm_job_id = get_job_id()

    _ = seed_everything(config.seed, workers=True, verbose=False)
    _log_progress(
        f"starting run_training_and_eval run_id={config.run_id} "
        + f"xp_name={config.xp_name} split_version={config.split_version} eval_split={eval_split}"
    )

    ner_trainer = NERTrainer(
        data_path=config.data_path,
        model_name=config.model_name,
        label_list=NER_LABELS,
        num_trials=0,
        max_epochs=config.max_epochs,
        split_version=config.split_version,
        train_docs=config.train_docs,
        seed=config.seed,
        sampling_mode=config.sampling_mode,
        decoder_mode=config.decoder_mode,
        boundary_head=config.boundary_head,
        boundary_loss_weight=config.boundary_loss_weight,
        token_loss_mode=config.token_loss_mode,
        token_loss_weight=config.token_loss_weight,
        crf_loss_weight=config.crf_loss_weight,
        label_smoothing=config.label_smoothing,
        preserve_case=config.preserve_case,
        val_window=config.val_window,
        val_stride=config.val_stride,
        num_workers=getattr(config, "num_workers", None),
    )
    _log_progress("NERTrainer constructed")
    ner_trainer.load_data()

    run_dir = run_dir or os.path.join(_eval_runs_dir(), config.run_id)
    os.makedirs(run_dir, exist_ok=True)
    ner_trainer.metrics_output_dir = run_dir
    _log_progress(f"run directory ready at {run_dir}")

    ckpt_path = ckpt_path or os.path.join(run_dir, "best.ckpt")
    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

    eval_data = ner_trainer.val_data if eval_split == "val" else ner_trainer.test_data
    if run_test and not eval_data:
        raise RuntimeError(f"No {eval_split} data available for evaluation.")
    original_test_data = ner_trainer.test_data
    if run_test:
        ner_trainer.test_data = eval_data

    params = {
        "lr": config.learning_rate,
        "batch_size": config.batch_size,
        "train_subsample_window": config.train_subsample_window,
        "val_window": config.val_window,
        "val_stride": config.val_stride,
        "weight_decay": config.weight_decay,
        "warmup_steps_pct": config.warmup_steps_pct,
    }
    _log_progress("building datamodule/model for training")
    data_module, model = ner_trainer.build(
        params, metrics_output_name=metrics_output_name
    )
    (
        checkpoint_callback,
        early_stop_callback,
        _lr_monitor,
        progress_bar_callback,
        _,
    ) = ner_trainer.get_callbacks(ckpt=ckpt_path)

    _log_progress("constructing Lightning trainer")
    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator=ner_trainer.device,
        precision=ner_trainer.trainer_precision(),
        devices=1,
        logger=TensorBoardLogger(
            _log_dir(log_stage),
            name="",
            version=config.run_id,
        ),
        callbacks=[
            checkpoint_callback,
            early_stop_callback,
            progress_bar_callback,
        ],
        log_every_n_steps=10,
        deterministic=True,
    )
    _log_progress("starting trainer.fit()")
    trainer.fit(model, datamodule=data_module)
    _log_progress("trainer.fit() complete")

    config_payload = config_to_dict(config)
    config_payload["eval_split"] = eval_split if run_test else None
    if log_stage == "final":
        config_payload["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    config_path = os.path.join(run_dir, "config.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        _ = yaml.safe_dump(config_payload, f, sort_keys=False)
    if log_stage == "final":
        run_id_path = os.path.join(run_dir, "run_id.txt")
        with open(run_id_path, "w", encoding="utf-8") as f:
            _ = f.write(f"{config.run_id}\n")

    metrics: dict[str, object] | None = None
    if run_test:
        _log_progress(f"starting trainer.test() on eval_split={eval_split}")
        setattr(model, "eval_log_prefix", eval_split)
        _ = trainer.test(model, datamodule=data_module, ckpt_path="best")
        _log_progress("trainer.test() complete")
        metrics = cast(dict[str, object], getattr(model, "test_metrics", None))
        if not metrics:
            raise RuntimeError("Test metrics were not captured from the model.")

        metrics_path = os.path.join(run_dir, "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, sort_keys=False)

        if log_experiment and trainer.logger is not None:
            summary_metrics = _extract_headline_metrics(
                metrics, prefix=f"{eval_split}"
            )
            hparams = {
                "xp_name": config.xp_name,
                "train_docs": config.train_docs,
                "sampling_mode": config.sampling_mode,
                "decoder_mode": config.decoder_mode,
                "boundary_head": config.boundary_head,
                "boundary_loss_weight": config.boundary_loss_weight,
                "token_loss_mode": config.token_loss_mode,
                "token_loss_weight": config.token_loss_weight,
                "crf_loss_weight": config.crf_loss_weight,
                "label_smoothing": config.label_smoothing,
                "preserve_case": config.preserve_case,
                "split_version": config.split_version,
                "seed": config.seed,
                "model_name": config.model_name,
                "batch_size": config.batch_size,
                "train_subsample_window": config.train_subsample_window,
                "val_window": config.val_window,
                "val_stride": config.val_stride,
                "max_epochs": config.max_epochs,
                "learning_rate": config.learning_rate,
                "weight_decay": config.weight_decay,
                "warmup_steps_pct": config.warmup_steps_pct,
                "git_commit": config.git_commit,
            }
            trainer.logger.log_hyperparams(hparams, summary_metrics)
            trainer.logger.log_metrics(
                summary_metrics, step=int(config.train_docs)
            )

        if log_experiment:
            variants = cast(dict[str, dict[str, object]], metrics.get("variants", {}))
            flat_metrics: dict[str, float] = {}
            for variant_key in ("raw",):
                if variant_key in variants:
                    flat_metrics.update(
                        _metrics_with_suffix(variants[variant_key], variant_key)
                    )

            row: dict[str, object] = {
                "run_id": config.run_id,
                "slurm_job_id": slurm_job_id,
                "git_commit": config.git_commit,
                "xp_name": config.xp_name,
                "split_version": config.split_version,
                "train_docs": config.train_docs,
                "sampling_mode": config.sampling_mode,
                "decoder_mode": config.decoder_mode,
                "boundary_head": config.boundary_head,
                "boundary_loss_weight": config.boundary_loss_weight,
                "token_loss_mode": config.token_loss_mode,
                "token_loss_weight": config.token_loss_weight,
                "crf_loss_weight": config.crf_loss_weight,
                "label_smoothing": config.label_smoothing,
                "preserve_case": config.preserve_case,
                "seed": config.seed,
                "model_name": config.model_name,
                "batch_size": config.batch_size,
                "train_subsample_window": config.train_subsample_window,
                "val_window": config.val_window,
                "val_stride": config.val_stride,
                "max_epochs": config.max_epochs,
                "learning_rate": config.learning_rate,
                "weight_decay": config.weight_decay,
                "warmup_steps_pct": config.warmup_steps_pct,
                "run_dir": run_dir,
                **flat_metrics,
            }
            experiments_csv = str(EVAL_NER_DIR / "experiments_xp.csv")
            _append_experiment_row(experiments_csv, row)
            _log_progress(f"appended experiment row to {experiments_csv}")

    ner_trainer.test_data = original_test_data
    _log_progress(f"finished run_training_and_eval run_id={config.run_id}")
    return metrics


def _extract_headline_metrics(
    metrics: dict[str, object],
    *,
    prefix: str,
) -> dict[str, float]:
    variants = cast(dict[str, dict[str, object]], metrics["variants"])
    headline: dict[str, float] = {}
    for variant_key in ("raw",):
        variant = variants[variant_key]
        entity_level = cast(dict[str, object], variant["entity_level"])
        micro = cast(dict[str, float], entity_level["micro"])
        per_type = cast(dict[str, dict[str, float]], entity_level["per_type"])
        article_metrics = per_type.get("ARTICLE", {"f1": 0.0, "recall": 0.0})
        headline[f"{prefix}/entity_strict_f1_{variant_key}"] = float(micro["f1"])
        headline[f"{prefix}/article_strict_f1_{variant_key}"] = float(
            article_metrics["f1"]
        )
        headline[f"{prefix}/article_strict_recall_{variant_key}"] = float(
            article_metrics["recall"]
        )
    return headline


def recover_experiment_row_from_run_dir(
    *,
    run_dir: str,
    experiments_csv: str | None = None,
) -> dict[str, object]:
    config_path = os.path.join(run_dir, "config.yaml")
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(config_path):
        raise RuntimeError(f"Missing config.yaml in run dir: {run_dir}")
    if not os.path.exists(metrics_path):
        raise RuntimeError(f"Missing metrics.json in run dir: {run_dir}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_payload = cast(dict[str, object], yaml.safe_load(f))
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = cast(dict[str, object], json.load(f))

    variants = cast(dict[str, dict[str, object]], metrics.get("variants", {}))
    flat_metrics: dict[str, float] = {}
    for variant_key in ("raw",):
        if variant_key in variants:
            flat_metrics.update(_metrics_with_suffix(variants[variant_key], variant_key))

    row: dict[str, object] = {
        "run_id": config_payload["run_id"],
        "slurm_job_id": os.path.basename(os.path.dirname(run_dir)),
        "git_commit": config_payload.get("git_commit", "unknown"),
        "xp_name": config_payload["xp_name"],
        "split_version": config_payload["split_version"],
        "train_docs": config_payload["train_docs"],
        "sampling_mode": config_payload["sampling_mode"],
        "decoder_mode": config_payload["decoder_mode"],
        "boundary_head": config_payload["boundary_head"],
        "boundary_loss_weight": config_payload["boundary_loss_weight"],
        "token_loss_mode": config_payload["token_loss_mode"],
        "token_loss_weight": config_payload["token_loss_weight"],
        "crf_loss_weight": config_payload["crf_loss_weight"],
        "label_smoothing": config_payload["label_smoothing"],
        "preserve_case": config_payload.get("preserve_case", False),
        "seed": config_payload["seed"],
        "run_dir": run_dir,
        **flat_metrics,
    }
    target_csv = experiments_csv or str(EVAL_NER_DIR / "experiments_xp.csv")
    _append_experiment_row(target_csv, row)
    return row


def run_grid_row(
    *,
    row_id: int,
    split_version: str,
    seed: int,
    git_commit: str | None,
    grid_path: str | None = None,
    frozen_config_path: str | None = None,
    data_path: str | None = None,
    eval_split: EvalSplit = "val",
    num_workers: int | None = None,
) -> dict[str, object] | None:
    """
    Run a single grid row experiment using frozen hyperparameters.
    """
    row = load_grid_row(row_id, grid_path=grid_path)
    frozen = load_frozen_experiment_config(path=frozen_config_path)
    row_seed = int(row.get("seed", str(seed)))
    row_learning_rate = float(row.get("learning_rate", str(frozen["learning_rate"])))
    row_train_subsample_window = int(
        row.get("train_subsample_window", str(frozen["train_subsample_window"]))
    )
    row_val_window = int(row.get("val_window", str(frozen["val_window"])))
    row_val_stride = int(row.get("val_stride", str(frozen["val_stride"])))

    config = build_config(
        train_docs=parse_train_docs(row["train_docs"]),
        xp_name=row.get("xp_name", f"row_{row_id}"),
        sampling_mode=row.get("sampling_mode", "boundary_mix"),
        decoder_mode=row.get("decoder_mode", "independent"),
        boundary_head=parse_boolish(row.get("boundary_head", "0")),
        boundary_loss_weight=float(row.get("boundary_loss_weight", "0.0")),
        token_loss_mode=row.get("token_loss_mode", "focal"),
        token_loss_weight=float(row.get("token_loss_weight", "1.0")),
        crf_loss_weight=float(row.get("crf_loss_weight", "0.0")),
        label_smoothing=float(row.get("label_smoothing", "0.0")),
        preserve_case=parse_boolish(row.get("preserve_case", "0")),
        split_version=split_version,
        seed=row_seed,
        git_commit=git_commit,
        model_name=str(frozen["model_name"]),
        batch_size=int(frozen["batch_size"]),
        train_subsample_window=row_train_subsample_window,
        val_window=row_val_window,
        val_stride=row_val_stride,
        max_epochs=int(frozen["max_epochs"]),
        learning_rate=row_learning_rate,
        weight_decay=float(frozen["weight_decay"]),
        warmup_steps_pct=float(frozen["warmup_steps_pct"]),
        num_workers=(
            int(row.get("num_workers", str(num_workers)))
            if num_workers is not None or "num_workers" in row
            else 0
        ),
        data_path=data_path or str(DATA_NER_DIR / "ner-data.parquet"),
    )
    return run_training_and_eval(config, eval_split=eval_split, run_test=True)


def run_article_audit(
    *,
    ckpt_path: str,
    output_path: str,
    eval_split: EvalSplit,
    split_version: str,
    data_path: str,
    batch_size: int,
    val_window: int,
    val_stride: int,
    context_chars: int,
    limit: int,
) -> dict[str, int]:
    build_article_failure_records, _ = _load_entity_audit_builders()
    inference = NERInference(ckpt_path=ckpt_path, label_list=None)
    model: NERTagger = inference.model
    model_name = cast(str, getattr(model.hparams, "model_name"))

    ner_trainer = NERTrainer(
        data_path=data_path,
        model_name=model_name,
        label_list=inference.label_list,
        num_trials=0,
        max_epochs=1,
        split_version=split_version,
        train_docs=0,
        seed=42,
    )
    ner_trainer.load_data()
    eval_data = ner_trainer.val_data if eval_split == "val" else ner_trainer.test_data
    if not eval_data:
        raise RuntimeError(f"No {eval_split} data available for article audit.")

    data_module = NERDataModule(
        train_data=[],
        val_data=[],
        test_data=eval_data,
        tokenizer_name=model_name,
        label_list=inference.label_list,
        batch_size=batch_size,
        train_subsample_window=val_window,
        num_workers=0,
        val_window=val_window,
        val_stride=val_stride,
        preserve_case=bool(getattr(model.hparams, "preserve_case", False)),
    )
    data_module.setup("test")

    if hasattr(model, "hparams"):
        _ = setattr(model.hparams, "metrics_output_dir", None)
    setattr(model, "eval_log_prefix", eval_split)

    pl_trainer = pl.Trainer(
        accelerator=ner_trainer.device,
        precision=ner_trainer.trainer_precision(),
        devices=1,
        logger=False,
    )
    _ = pl_trainer.test(model, datamodule=data_module, ckpt_path=ckpt_path)

    records: list[ArticleFailureRecord] = []
    for doc in model.collect_eval_docs():
        pred_tags = doc["pred_tags_raw"]
        gold_tags = doc["gold_tags"]
        doc_records = build_article_failure_records(
            doc_id=int(doc["doc_id"]),
            pred_tags=pred_tags,
            gold_tags=gold_tags,
            raw_text=doc["raw_text"],
            token_offsets=doc["token_offsets"],
            context_chars=context_chars,
        )
        records.extend(doc_records)

    if limit > 0:
        records = records[:limit]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            _ = f.write(json.dumps(record, ensure_ascii=True) + "\n")

    counts = {
        "total": len(records),
        "boundary_mismatch": sum(
            1 for record in records if record["failure_type"] == "boundary_mismatch"
        ),
        "false_negative": sum(
            1 for record in records if record["failure_type"] == "false_negative"
        ),
        "false_positive": sum(
            1 for record in records if record["failure_type"] == "false_positive"
        ),
    }
    print(f"Wrote {counts['total']} ARTICLE audit cases to {output_path}")
    print(json.dumps(counts, indent=2, sort_keys=True))
    return counts


def run_page_audit(
    *,
    ckpt_path: str,
    output_path: str,
    eval_split: EvalSplit,
    split_version: str,
    data_path: str,
    batch_size: int,
    val_window: int,
    val_stride: int,
    context_chars: int,
    limit: int,
) -> dict[str, int]:
    _, build_page_failure_records = _load_entity_audit_builders()
    inference = NERInference(ckpt_path=ckpt_path, label_list=None)
    model: NERTagger = inference.model
    model_name = cast(str, getattr(model.hparams, "model_name"))
    ner_trainer = NERTrainer(
        data_path=data_path,
        model_name=model_name,
        label_list=inference.label_list,
        num_trials=0,
        max_epochs=1,
        split_version=split_version,
        train_docs=0,
        seed=42,
    )
    ner_trainer.load_data()

    eval_data = ner_trainer.val_data if eval_split == "val" else ner_trainer.test_data
    if not eval_data:
        raise RuntimeError(f"No {eval_split} data available for page audit.")

    data_module = NERDataModule(
        train_data=[],
        val_data=[],
        test_data=eval_data,
        tokenizer_name=model_name,
        label_list=inference.label_list,
        batch_size=batch_size,
        train_subsample_window=val_window,
        num_workers=0,
        val_window=val_window,
        val_stride=val_stride,
        preserve_case=bool(getattr(model.hparams, "preserve_case", False)),
    )
    data_module.setup("test")

    if hasattr(model, "hparams"):
        _ = setattr(model.hparams, "metrics_output_dir", None)
    setattr(model, "eval_log_prefix", eval_split)

    pl_trainer = pl.Trainer(
        accelerator=ner_trainer.device,
        precision=ner_trainer.trainer_precision(),
        devices=1,
        logger=False,
    )
    _ = pl_trainer.test(model, datamodule=data_module, ckpt_path=ckpt_path)

    records: list[PageFailureRecord] = []
    for doc in model.collect_eval_docs():
        pred_tags = doc["pred_tags_raw"]
        gold_tags = doc["gold_tags"]
        doc_records = build_page_failure_records(
            doc_id=int(doc["doc_id"]),
            pred_tags=pred_tags,
            gold_tags=gold_tags,
            raw_text=doc["raw_text"],
            token_offsets=doc["token_offsets"],
            context_chars=context_chars,
        )
        records.extend(doc_records)

    if limit > 0:
        records = records[:limit]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            _ = f.write(json.dumps(record, ensure_ascii=True) + "\n")

    counts = {
        "total": len(records),
        "boundary_mismatch": sum(
            1 for record in records if record["failure_type"] == "boundary_mismatch"
        ),
        "false_negative": sum(
            1 for record in records if record["failure_type"] == "false_negative"
        ),
        "false_positive": sum(
            1 for record in records if record["failure_type"] == "false_positive"
        ),
    }
    print(f"Wrote {counts['total']} PAGE audit cases to {output_path}")
    print(json.dumps(counts, indent=2, sort_keys=True))
    return counts


def parse_train_docs(value: str) -> int:
    lowered = value.strip().lower()
    if lowered == "all":
        return 0
    try:
        parsed = int(lowered)
    except ValueError as exc:  # pragma: no cover - defensive
        raise argparse.ArgumentTypeError(
            f"train-docs must be an int or 'all', got {value!r}"
        ) from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("train-docs must be >= 0")
    return parsed


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NER training commands")
    subparsers = parser.add_subparsers(dest="command", required=True)

    tune_parser = subparsers.add_parser("tune", help="Run Optuna hyperparameter search")
    _ = tune_parser.add_argument("--num-trials", type=int, default=10)
    _ = tune_parser.add_argument("--max-epochs", type=int, default=10)
    _ = tune_parser.add_argument("--split-version", type=str, default="default")
    _ = tune_parser.add_argument("--seed", type=int, default=42)
    _ = tune_parser.add_argument(
        "--data-path", type=str, default=str(DATA_NER_DIR / "ner-data.parquet")
    )
    _ = tune_parser.add_argument(
        "--data-csv",
        dest="data_path",
        type=str,
        default=str(DATA_NER_DIR / "ner-data.parquet"),
        help=argparse.SUPPRESS,
    )
    _ = tune_parser.add_argument(
        "--model-name", type=str, default="answerdotai/ModernBERT-base"
    )
    _ = tune_parser.add_argument("--boundary-head", action="store_true", default=False)
    _ = tune_parser.add_argument("--boundary-loss-weight", type=float, default=0.0)
    _ = tune_parser.add_argument("--git-commit", type=str, default=None)
    _ = tune_parser.add_argument("--num-workers", type=int, default=0)

    grid_parser = subparsers.add_parser("grid-row", help="Run a single grid row")
    _ = grid_parser.add_argument("--row-id", type=int, required=True)
    _ = grid_parser.add_argument(
        "--split-version", type=str, default="default"
    )
    _ = grid_parser.add_argument("--seed", type=int, default=42)
    _ = grid_parser.add_argument("--git-commit", type=str, default=None)
    _ = grid_parser.add_argument("--num-workers", type=int, default=0)
    _ = grid_parser.add_argument(
        "--grid-path", type=str, default=str(CONFIG_NER_DIR / "grid.csv")
    )
    _ = grid_parser.add_argument(
        "--frozen-config-path",
        type=str,
        default=str(FROZEN_EXPERIMENT_CONFIG_PATH),
    )
    _ = grid_parser.add_argument(
        "--data-path", type=str, default=str(DATA_NER_DIR / "ner-data.parquet")
    )
    _ = grid_parser.add_argument(
        "--eval-split", type=str, choices=["val", "test"], default="val"
    )

    final_parser = subparsers.add_parser("final-train", help="Train a final model")
    _ = final_parser.add_argument("--train-docs", type=parse_train_docs, required=True)
    _ = final_parser.add_argument("--xp-name", type=str, default="final")
    _ = final_parser.add_argument(
        "--sampling-mode",
        type=str,
        choices=["boundary_mix"],
        default="boundary_mix",
    )
    _ = final_parser.add_argument(
        "--decoder-mode",
        type=str,
        choices=["independent", "crf"],
        default="independent",
    )
    _ = final_parser.add_argument("--boundary-head", action="store_true", default=False)
    _ = final_parser.add_argument("--boundary-loss-weight", type=float, default=0.0)
    _ = final_parser.add_argument(
        "--token-loss-mode", type=str, choices=["focal", "ce"], default="focal"
    )
    _ = final_parser.add_argument("--token-loss-weight", type=float, default=1.0)
    _ = final_parser.add_argument("--crf-loss-weight", type=float, default=0.0)
    _ = final_parser.add_argument("--label-smoothing", type=float, default=0.0)
    _ = final_parser.add_argument("--preserve-case", action="store_true", default=False)
    _ = final_parser.add_argument(
        "--frozen-config-path",
        type=str,
        default=str(FROZEN_EXPERIMENT_CONFIG_PATH),
    )
    _ = final_parser.add_argument("--split-version", type=str, default="default")
    _ = final_parser.add_argument("--seed", type=int, default=42)
    _ = final_parser.add_argument("--git-commit", type=str, default=None)
    _ = final_parser.add_argument("--train-subsample-window", type=int, default=None)
    _ = final_parser.add_argument("--val-window", type=int, default=None)
    _ = final_parser.add_argument("--val-stride", type=int, default=None)
    _ = final_parser.add_argument("--num-workers", type=int, default=0)
    _ = final_parser.add_argument(
        "--data-path", type=str, default=str(DATA_NER_DIR / "ner-data.parquet")
    )

    recover_parser = subparsers.add_parser(
        "recover-run", help="Append a completed run back into experiments_xp.csv"
    )
    _ = recover_parser.add_argument("--run-dir", type=str, required=True)
    _ = recover_parser.add_argument("--experiments-csv", type=str, default=None)

    audit_parser = subparsers.add_parser(
        "audit-articles", help="Export problematic ARTICLE cases for a checkpoint"
    )
    _ = audit_parser.add_argument("--ckpt-path", type=str, required=True)
    _ = audit_parser.add_argument(
        "--output-path",
        type=str,
        default=str(LOG_NER_DIR / "article_audit_cases.jsonl"),
    )
    _ = audit_parser.add_argument(
        "--eval-split", type=str, choices=["val", "test"], default="val"
    )
    _ = audit_parser.add_argument("--split-version", type=str, default="default")
    _ = audit_parser.add_argument(
        "--data-path", type=str, default=str(DATA_NER_DIR / "ner-data.parquet")
    )
    _ = audit_parser.add_argument(
        "--data-csv",
        dest="data_path",
        type=str,
        default=str(DATA_NER_DIR / "ner-data.parquet"),
        help=argparse.SUPPRESS,
    )
    _ = audit_parser.add_argument("--batch-size", type=int, default=8)
    _ = audit_parser.add_argument("--val-window", type=int, default=510)
    _ = audit_parser.add_argument("--val-stride", type=int, default=256)
    _ = audit_parser.add_argument("--context-chars", type=int, default=160)
    _ = audit_parser.add_argument("--limit", type=int, default=500)

    page_audit_parser = subparsers.add_parser(
        "audit-pages", help="Export problematic PAGE cases for a checkpoint"
    )
    _ = page_audit_parser.add_argument("--ckpt-path", type=str, required=True)
    _ = page_audit_parser.add_argument(
        "--output-path",
        type=str,
        default=str(LOG_NER_DIR / "page_audit_cases.jsonl"),
    )
    _ = page_audit_parser.add_argument(
        "--eval-split", type=str, choices=["val", "test"], default="val"
    )
    _ = page_audit_parser.add_argument("--split-version", type=str, default="default")
    _ = page_audit_parser.add_argument(
        "--data-path", type=str, default=str(DATA_NER_DIR / "ner-data.parquet")
    )
    _ = page_audit_parser.add_argument(
        "--data-csv",
        dest="data_path",
        type=str,
        default=str(DATA_NER_DIR / "ner-data.parquet"),
        help=argparse.SUPPRESS,
    )
    _ = page_audit_parser.add_argument("--batch-size", type=int, default=8)
    _ = page_audit_parser.add_argument("--val-window", type=int, default=510)
    _ = page_audit_parser.add_argument("--val-stride", type=int, default=256)
    _ = page_audit_parser.add_argument("--context-chars", type=int, default=160)
    _ = page_audit_parser.add_argument("--limit", type=int, default=500)

    return parser


def main() -> None:
    # Seeded here, not at import, so the pipeline can import this package without
    # reseeding every RNG. `tune` and the audit commands rely on this seed.
    _ = seed_everything(42, workers=True, verbose=False)
    parser = _build_cli()
    args = parser.parse_args()

    if args.command == "tune":
        _ = run_hparam_tuning(
            data_path=args.data_path,
            model_name=args.model_name,
            num_trials=args.num_trials,
            max_epochs=args.max_epochs,
            split_version=args.split_version,
            seed=args.seed,
            boundary_head=args.boundary_head,
            boundary_loss_weight=args.boundary_loss_weight,
            git_commit=args.git_commit,
            num_workers=args.num_workers,
        )
        return

    if args.command == "grid-row":
        _ = run_grid_row(
            row_id=args.row_id,
            split_version=args.split_version,
            seed=args.seed,
            git_commit=args.git_commit,
            grid_path=args.grid_path,
            frozen_config_path=args.frozen_config_path,
            data_path=args.data_path,
            eval_split=cast(EvalSplit, args.eval_split),
            num_workers=args.num_workers,
        )
        return

    if args.command == "final-train":
        frozen = load_frozen_experiment_config(path=args.frozen_config_path)
        final_train_subsample_window = (
            args.train_subsample_window
            if args.train_subsample_window is not None
            else int(frozen["train_subsample_window"])
        )
        final_val_window = (
            args.val_window
            if args.val_window is not None
            else int(frozen["val_window"])
        )
        final_val_stride = (
            args.val_stride
            if args.val_stride is not None
            else int(frozen["val_stride"])
        )
        config = build_config(
            train_docs=args.train_docs,
            xp_name=args.xp_name,
            sampling_mode=args.sampling_mode,
            decoder_mode=args.decoder_mode,
            boundary_head=args.boundary_head,
            boundary_loss_weight=args.boundary_loss_weight,
            token_loss_mode=args.token_loss_mode,
            token_loss_weight=args.token_loss_weight,
            crf_loss_weight=args.crf_loss_weight,
            label_smoothing=args.label_smoothing,
            preserve_case=args.preserve_case,
            split_version=args.split_version,
            seed=args.seed,
            git_commit=args.git_commit,
            model_name=str(frozen["model_name"]),
            batch_size=int(frozen["batch_size"]),
            train_subsample_window=final_train_subsample_window,
            val_window=final_val_window,
            val_stride=final_val_stride,
            max_epochs=int(frozen["max_epochs"]),
            learning_rate=float(frozen["learning_rate"]),
            weight_decay=float(frozen["weight_decay"]),
            warmup_steps_pct=float(frozen["warmup_steps_pct"]),
            num_workers=args.num_workers,
            data_path=args.data_path,
        )
        final_run_dir = str(EVAL_NER_DIR / "final")
        _ = run_training_and_eval(
            config,
            eval_split="test",
            run_test=True,
            ckpt_path=NER_CKPT,
            run_dir=final_run_dir,
            metrics_output_name="metrics.yaml",
            log_experiment=False,
            log_stage="final",
        )
        return

    if args.command == "recover-run":
        _ = recover_experiment_row_from_run_dir(
            run_dir=args.run_dir,
            experiments_csv=args.experiments_csv,
        )
        return

    if args.command == "audit-articles":
        _ = run_article_audit(
            ckpt_path=args.ckpt_path,
            output_path=args.output_path,
            eval_split=cast(EvalSplit, args.eval_split),
            split_version=args.split_version,
            data_path=args.data_path,
            batch_size=args.batch_size,
            val_window=args.val_window,
            val_stride=args.val_stride,
            context_chars=args.context_chars,
            limit=args.limit,
        )
        return

    if args.command == "audit-pages":
        _ = run_page_audit(
            ckpt_path=args.ckpt_path,
            output_path=args.output_path,
            eval_split=cast(EvalSplit, args.eval_split),
            split_version=args.split_version,
            data_path=args.data_path,
            batch_size=args.batch_size,
            val_window=args.val_window,
            val_stride=args.val_stride,
            context_chars=args.context_chars,
            limit=args.limit,
        )
        return

    raise RuntimeError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    # NERTagger reports its class weights through logging.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
