"""
NER training: agreement-level data splits, Optuna search and Lightning training.

Training only: the pipeline does not import this module.
"""
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false

import hashlib
import json
import math
import os
import time
import yaml
from typing import Literal, TYPE_CHECKING, cast

import pandas as pd
from sklearn.model_selection import train_test_split

import torch
import lightning.pytorch as pl
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger

from optuna import create_study, Trial
from optuna_integration import PyTorchLightningPruningCallback

if TYPE_CHECKING:
    from .config import OPTUNA_BEST_CONFIG_PATH
    from .ner_constants import NER_CKPT_PATH
    from .utils.paths import CONFIG_NER_DIR, EVAL_NER_DIR, LOG_NER_DIR, get_job_id
    from .ner_classes import NERTagger
    from .ner_datasets import NERDataModule
else:
    try:
        from .config import OPTUNA_BEST_CONFIG_PATH
        from .ner_constants import NER_CKPT_PATH
        from .utils.paths import CONFIG_NER_DIR, EVAL_NER_DIR, LOG_NER_DIR, get_job_id
        from .ner_classes import NERTagger
        from .ner_datasets import NERDataModule
    except ImportError:  # pragma: no cover - supports running as a script
        from config import OPTUNA_BEST_CONFIG_PATH
        from ner_constants import NER_CKPT_PATH
        from utils.paths import CONFIG_NER_DIR, EVAL_NER_DIR, LOG_NER_DIR, get_job_id
        from ner_classes import NERTagger
        from ner_datasets import NERDataModule

PrecisionInput = Literal["bf16-mixed", "32-true"]

SPLITS_DIR = CONFIG_NER_DIR / "splits"

NER_CKPT: str = str(NER_CKPT_PATH)
YEAR_WINDOW = 5


def _log_progress(message: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[ner] {timestamp} {message}", flush=True)


def _split_path_for_version(split_version: str) -> str:
    version = split_version.strip() or "default"
    return str(SPLITS_DIR / f"ner-agreement-splits-{version}.json")


def _series_sum_as_int(series: pd.Series) -> int:
    total = series.astype(int).sum()
    if isinstance(total, pd.Series):
        raise ValueError("Expected a scalar Series sum.")
    return int(total)


def _hash_sorted_ids(ids: list[str], seed: int) -> list[str]:
    keyed: list[tuple[str, str]] = []
    for pid in ids:
        digest = hashlib.sha1(f"{seed}:{pid}".encode("utf-8")).hexdigest()
        keyed.append((digest, pid))
    keyed.sort()
    return [pid for _, pid in keyed]


def _bucket_agreement_lengths(page_counts: pd.Series) -> pd.Series:
    buckets = pd.cut(
        page_counts,
        bins=[0, 10, 30, 80, float("inf")],
        labels=["xs", "sm", "md", "lg"],
        include_lowest=True,
    )
    if isinstance(buckets, tuple):
        raise TypeError("pd.cut returned unexpected tuple result.")
    return cast(pd.Series, buckets.astype(str))


def _bucket_agreement_tag_density(tag_rates: pd.Series) -> pd.Series:
    bucket_count = min(3, len(tag_rates))
    if bucket_count <= 1:
        return pd.Series(["mid"] * len(tag_rates), index=tag_rates.index, dtype="object")

    labels = ["low", "mid", "high"][:bucket_count]
    ranked = tag_rates.rank(method="first")
    buckets = pd.qcut(ranked, q=bucket_count, labels=labels)
    if isinstance(buckets, tuple):
        raise TypeError("pd.qcut returned unexpected tuple result.")
    return cast(pd.Series, buckets.astype(str))


def _build_strat_labels(
    frame: pd.DataFrame,
    strat_levels: list[list[str]],
    min_count: int,
) -> pd.Series | None:
    if len(frame) < min_count:
        return None

    assigned = pd.Series(index=frame.index, dtype="object")
    for level_idx, cols in enumerate(strat_levels):
        labels = cast(pd.Series, frame[cols].astype(str).agg("|".join, axis=1))
        counts = labels.value_counts()
        count_lookup = {str(key): int(value) for key, value in counts.items()}
        eligible = labels.map(count_lookup).fillna(0).astype(int) >= min_count
        fill_mask = assigned.isna() & eligible
        if not fill_mask.any():
            continue
        label_subset = labels.loc[fill_mask]
        assigned.loc[fill_mask] = pd.Series(
            [_format_strat_label(value, level_idx) for value in label_subset.tolist()],
            index=label_subset.index,
            dtype="object",
        )

    if assigned.isna().any():
        return None
    if cast(int, assigned.value_counts().min()) < min_count:
        return None
    return assigned


def _count_non_upsample_rows(values: pd.Series) -> int:
    bool_values = values.astype(bool)
    return int((~bool_values).sum())


def _format_strat_label(value: object, level_idx: int) -> str:
    return f"level{level_idx}:{value}"


def _requested_test_count(frame_size: int, test_size: float | int) -> int:
    if isinstance(test_size, int):
        return test_size
    return int(math.ceil(frame_size * test_size))


def _split_frame_with_stratification(
    frame: pd.DataFrame,
    test_size: float | int,
    strat_levels: list[list[str]],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(frame) == 0:
        empty_df = frame.iloc[0:0].copy()
        return empty_df, empty_df

    requested_test_count = _requested_test_count(len(frame), test_size)
    if requested_test_count <= 0 or requested_test_count >= len(frame):
        raise ValueError(
            f"Invalid split request: len(frame)={len(frame)} test_size={test_size!r}"
        )

    stratify_labels: pd.Series | None = None
    max_class_count = min(requested_test_count, len(frame) - requested_test_count)
    if max_class_count >= 2:
        candidate_labels = _build_strat_labels(
            frame, strat_levels=strat_levels, min_count=2
        )
        if (
            candidate_labels is not None
            and candidate_labels.nunique() <= max_class_count
        ):
            stratify_labels = candidate_labels

    return cast(
        tuple[pd.DataFrame, pd.DataFrame],
        cast(
            object,
            train_test_split(
                frame,
                test_size=test_size,
                stratify=stratify_labels,
                random_state=seed,
            ),
        ),
    )


def _target_split_counts(
    total_items: int,
    val_split: float,
    test_split: float,
) -> tuple[int, int]:
    total_holdout = int(round(total_items * (val_split + test_split)))
    if total_holdout <= 0:
        return 0, 0
    test_target = int(round(total_holdout * (test_split / (val_split + test_split))))
    val_target = total_holdout - test_target
    return val_target, test_target


def _eval_job_dir() -> str:
    return str(EVAL_NER_DIR / get_job_id())


def _eval_trials_dir() -> str:
    return os.path.join(_eval_job_dir(), "ner_trials")


def _log_dir(stage: str) -> str:
    return str(LOG_NER_DIR / stage / get_job_id())


def _recommended_num_workers() -> int:
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus is not None:
        try:
            cpus = int(slurm_cpus)
        except ValueError:
            cpus = 4
    else:
        detected = os.cpu_count()
        cpus = detected if detected is not None else 4
    return max(1, cpus - 1)


def _write_optuna_best_config(
    best_params: dict[str, float | int],
    model_name: str,
    max_epochs: int,
    val_window: int,
    val_stride: int,
) -> None:
    payload = {
        "batch_size": int(best_params["batch_size"]),
        "learning_rate": float(best_params["lr"]),
        "train_subsample_window": int(best_params["train_subsample_window"]),
        "val_window": int(val_window),
        "val_stride": int(val_stride),
        "weight_decay": float(best_params["weight_decay"]),
        "warmup_steps_pct": float(best_params["warmup_steps_pct"]),
        "max_epochs": int(max_epochs),
        "model_name": model_name,
    }
    path = str(OPTUNA_BEST_CONFIG_PATH)
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        _ = yaml.safe_dump(payload, f, sort_keys=False)
    print(f"[optuna] wrote best hyperparameters to {path}")


class NERTrainer:
    """
    Orchestrates hyperparameter optimization and training of NERTagger.

    Uses Optuna for hyperparameter search and PyTorch Lightning for training.
    """

    def __init__(
        self,
        data_path: str,
        model_name: str,
        label_list: list[str],
        num_trials: int,
        max_epochs: int,
        split_version: str = "default",
        train_docs: int | None = None,
        seed: int = 42,
        sampling_mode: str = "boundary_mix",
        decoder_mode: str = "independent",
        boundary_head: bool = False,
        boundary_loss_weight: float = 0.0,
        token_loss_mode: str = "focal",
        token_loss_weight: float = 1.0,
        crf_loss_weight: float = 0.0,
        label_smoothing: float = 0.0,
        preserve_case: bool = False,
        val_window: int = 510,
        val_stride: int = 256,
        num_workers: int | None = None,
    ):
        """
        Initialize the NER trainer.

        Args:
            data_path: Path to the data file (.parquet or .csv)
            model_name: HuggingFace model name
            label_list: List of label names
            num_trials: Number of Optuna trials
            max_epochs: Maximum training epochs per trial
            split_version: Named split manifest to use
            train_docs: Optional number of training documents to include
            seed: Seed for split creation and training
            sampling_mode: Training sampler mode
            decoder_mode: Sequence decoder mode
            boundary_head: Whether to enable auxiliary boundary supervision
            boundary_loss_weight: Weight for boundary loss
            token_loss_mode: Token loss family
            token_loss_weight: Weight for token loss
            crf_loss_weight: Weight for CRF loss
            label_smoothing: CE label smoothing factor
            preserve_case: Whether to preserve original casing at tokenizer input
            val_window: Validation window size for evaluation
            val_stride: Validation stride size for evaluation
            num_workers: Optional dataloader worker override
        """
        self.data_path = data_path
        self.model_name = model_name
        self.num_trials = num_trials
        self.max_epochs = max_epochs
        self.label_list = label_list
        self.split_version = split_version
        self.train_docs = train_docs
        self.seed = seed
        self.sampling_mode = sampling_mode
        self.decoder_mode = decoder_mode
        self.boundary_head = boundary_head
        self.boundary_loss_weight = boundary_loss_weight
        self.token_loss_mode = token_loss_mode
        self.token_loss_weight = token_loss_weight
        self.crf_loss_weight = crf_loss_weight
        self.label_smoothing = label_smoothing
        self.preserve_case = preserve_case
        self.val_window = val_window
        self.val_stride = val_stride
        self.num_workers = (
            _recommended_num_workers() if num_workers is None else int(num_workers)
        )
        self.split_path = _split_path_for_version(split_version)

        # Device selection
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        self.train_data: list[str] = []
        self.val_data: list[str] = []
        self.test_data: list[str] = []
        self.metrics_output_dir = _eval_trials_dir()

    def _read_data_frame(self) -> pd.DataFrame:
        path = self.data_path
        suffix = os.path.splitext(path)[1].lower()
        if suffix == ".parquet":
            return pd.read_parquet(path)
        if suffix == ".csv":
            return pd.read_csv(path)
        raise ValueError(
            f"Unsupported data file extension for {path!r}. Expected .parquet or .csv."
        )

    def _validate_and_prepare_data_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        required_cols = {
            "agreement_uuid",
            "tagged_text",
            "date_announcement",
            "page_uuid",
            "tagged_section",
            "tagged_article",
            "article_upsample",
        }
        if not required_cols.issubset(df.columns):
            missing = required_cols - set(df.columns)
            raise ValueError(
                f"Data must contain columns: {sorted(required_cols)}. Missing: {sorted(missing)}"
            )

        def _has_tags(text: str) -> int:
            return 1 if "<section>" in text or "<article>" in text else 0

        df["tagged"] = df["tagged_text"].apply(_has_tags)
        df["agreement_uuid"] = df["agreement_uuid"].astype(str)
        df["page_uuid"] = df["page_uuid"].astype(str)
        announcement_dates = pd.to_datetime(df["date_announcement"], errors="raise")
        if announcement_dates.isna().any():
            raise ValueError("Found missing or invalid date_announcement values.")
        df["announcement_year"] = announcement_dates.dt.year.astype(int)
        df["announcement_window"] = (
            (df["announcement_year"] // YEAR_WINDOW) * YEAR_WINDOW
        ).astype(int)
        df["tagged_section"] = df["tagged_section"].astype(int)
        df["tagged_article"] = df["tagged_article"].astype(int)
        df["article_upsample"] = df["article_upsample"].astype(bool)

        print(f"Loaded data shape: {df.shape}")
        print(df.head(2))
        print(f"Tagged value counts:\n{df['tagged'].value_counts()}")
        print(f"Year value counts:\n{df['announcement_year'].value_counts()}")
        print(f"Year window value counts:\n{df['announcement_window'].value_counts()}")

        # For now, remove untagged pages
        # df = df[df["tagged"] == 1]
        return df

    def _load_data(self) -> None:
        """
        Load data and apply agreement-level train/val/test splits.
        """
        _log_progress(f"loading data frame from {self.data_path}")
        df = self._read_data_frame()
        _log_progress(f"data frame loaded with shape={df.shape}")
        df = self._validate_and_prepare_data_frame(df)

        _log_progress(
            f"loading or building split manifest for split_version={self.split_version}"
        )
        split = self._load_or_build_split(df, self.split_path, self.seed)
        _log_progress(f"split manifest ready at {self.split_path}")
        train_ids_list = [str(x) for x in cast(list[str], split["train"])]
        val_ids_list = [str(x) for x in cast(list[str], split["val"])]
        test_ids_list = [str(x) for x in cast(list[str], split["test"])]
        train_ids = set(train_ids_list)
        val_ids = set(val_ids_list)
        test_ids = set(test_ids_list)

        train_ids_sorted = _hash_sorted_ids(sorted(set(train_ids_list)), self.seed)
        if self.train_docs and self.train_docs > 0:
            if self.train_docs > len(train_ids_sorted):
                raise ValueError(
                    f"train_docs={self.train_docs} exceeds available train ids ({len(train_ids_sorted)})."
                )
            train_ids_sorted = train_ids_sorted[: self.train_docs]
        train_df = cast(
            pd.DataFrame, df[df["agreement_uuid"].isin(list(train_ids_sorted))].copy()
        )
        val_df = cast(pd.DataFrame, df[df["agreement_uuid"].isin(list(val_ids))].copy())
        test_df = cast(
            pd.DataFrame, df[df["agreement_uuid"].isin(list(test_ids))].copy()
        )

        if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
            raise ValueError("Split manifest has overlapping agreement_uuid values.")
        train_upsample_any = bool(train_df["article_upsample"].any())
        if not train_upsample_any:
            print("[split] warning: no article_upsample rows in train split.")
        val_upsample_any = bool(val_df["article_upsample"].any())
        test_upsample_any = bool(test_df["article_upsample"].any())
        if val_upsample_any or test_upsample_any:
            raise ValueError("Split manifest contains article_upsample rows in val/test.")

        print(
            "[split] agreements "
            + f"train={train_df['agreement_uuid'].nunique()}, "
            + f"val={val_df['agreement_uuid'].nunique()}, "
            + f"test={test_df['agreement_uuid'].nunique()}"
        )
        print(
            "[split] upsample rows "
            + "train="
            + f"{_series_sum_as_int(cast(pd.Series, train_df['article_upsample']))}, "
            + "val="
            + f"{_series_sum_as_int(cast(pd.Series, val_df['article_upsample']))}, "
            + "test="
            + f"{_series_sum_as_int(cast(pd.Series, test_df['article_upsample']))}"
        )
        print(
            f"Splits -> train: {train_df.shape}, val: {val_df.shape}, test: {test_df.shape}"
        )

        self.train_data = train_df["tagged_text"].tolist()
        self.val_data = val_df["tagged_text"].tolist()
        self.test_data = test_df["tagged_text"].tolist()
        _log_progress(
            "prepared train/val/test text lists "
            + f"train={len(self.train_data)} val={len(self.val_data)} test={len(self.test_data)}"
        )

    def _load_or_build_split(
        self, df: pd.DataFrame, split_path: str, seed: int
    ) -> dict[str, object]:
        if os.path.exists(split_path):
            _log_progress(f"found existing split manifest at {split_path}")
            with open(split_path, "r", encoding="utf-8") as f:
                split = cast(dict[str, object], json.load(f))
            for key in ("train", "val", "test"):
                if key not in split:
                    raise ValueError("Split manifest missing required keys: train/val/test.")
            df_ids = set(df["agreement_uuid"].astype(str).tolist())
            split_ids = set(cast(list[str], split["train"])) | set(
                cast(list[str], split["val"])
            ) | set(cast(list[str], split["test"]))
            missing = split_ids - df_ids
            if missing:
                raise ValueError("Split manifest contains unknown agreement_uuid values.")
            return split

        _log_progress(
            f"building new split manifest at {split_path} for {df['agreement_uuid'].nunique()} agreements"
        )

        val_split = 0.06
        test_split = 0.06
        total_split = val_split + test_split
        if total_split >= 1.0:
            raise ValueError("val_split + test_split must be < 1.0")

        base_df = cast(pd.DataFrame, df[~df["article_upsample"]].copy())
        if len(base_df) == 0:
            raise ValueError("No base rows (article_upsample=False) available for val/test.")
        date_counts = cast(
            pd.Series, df.groupby("agreement_uuid")["date_announcement"].nunique()
        )
        bad_dates = cast(pd.Series, date_counts[date_counts != 1])
        if not bad_dates.empty:
            raise ValueError(
                "Each agreement_uuid must map to exactly one date_announcement."
            )

        all_agreement_df = cast(
            pd.DataFrame,
            (
                df.groupby("agreement_uuid", as_index=False)
                .agg(
                    announcement_window=("announcement_window", "first"),
                    page_count=("page_uuid", "nunique"),
                    tagged_rate=("tagged", "mean"),
                    base_page_count=("article_upsample", _count_non_upsample_rows),
                )
                .copy()
            ),
        )
        all_agreement_df["upsample_only"] = cast(
            pd.Series, all_agreement_df["base_page_count"]
        ) == 0
        all_agreement_df["length_bucket"] = _bucket_agreement_lengths(
            cast(pd.Series, all_agreement_df["page_count"])
        )
        all_agreement_df["tag_density_bucket"] = _bucket_agreement_tag_density(
            cast(pd.Series, all_agreement_df["tagged_rate"])
        )
        base_agreement_df = cast(
            pd.DataFrame, all_agreement_df[~all_agreement_df["upsample_only"]].copy()
        )
        upsample_only_df = cast(
            pd.DataFrame, all_agreement_df[all_agreement_df["upsample_only"]].copy()
        )

        strat_levels = [
            ["announcement_window", "tag_density_bucket", "length_bucket"],
            ["announcement_window", "tag_density_bucket"],
            ["announcement_window"],
        ]

        target_val_count, target_test_count = _target_split_counts(
            total_items=len(all_agreement_df),
            val_split=val_split,
            test_split=test_split,
        )
        if target_val_count + target_test_count >= len(base_agreement_df):
            raise ValueError(
                "Not enough non-upsample agreements available to build val/test."
            )
        train_plus_test_df, val_agreement_df = _split_frame_with_stratification(
            base_agreement_df,
            test_size=target_val_count,
            strat_levels=strat_levels,
            seed=seed,
        )
        train_agreement_df, test_agreement_df = _split_frame_with_stratification(
            train_plus_test_df.reset_index(drop=True),
            test_size=target_test_count,
            strat_levels=strat_levels,
            seed=seed,
        )

        train_agreement_ids = set(
            train_agreement_df["agreement_uuid"].astype(str).tolist()
        ) | set(upsample_only_df["agreement_uuid"].astype(str).tolist())
        val_agreement_ids = set(val_agreement_df["agreement_uuid"].astype(str).tolist())
        test_agreement_ids = set(
            test_agreement_df["agreement_uuid"].astype(str).tolist()
        )

        split = {
            "train": sorted(train_agreement_ids),
            "val": sorted(val_agreement_ids),
            "test": sorted(test_agreement_ids),
            "meta": {
                "val_split": val_split,
                "test_split": test_split,
                "seed": seed,
                "stratify_cols": strat_levels[0],
                "stratify_fallback_levels": strat_levels[1:],
                "agreement_uuid_col": "agreement_uuid",
                "article_upsample_col": "article_upsample",
                "split_unit": "agreement_uuid",
                "upsample_holdout_fill": False,
                "upsample_only_train_only": True,
                "target_val_count": target_val_count,
                "target_test_count": target_test_count,
                "year_window": YEAR_WINDOW,
            },
        }
        os.makedirs(os.path.dirname(split_path), exist_ok=True)
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump(split, f, indent=2, sort_keys=True)
        print(f"[split] wrote NER split manifest to {split_path}")
        _log_progress(f"new split manifest written to {split_path}")
        return cast(dict[str, object], split)

    def _get_callbacks(
        self, trial: Trial | None = None, ckpt: str | None = None
    ) -> tuple[
        ModelCheckpoint,
        EarlyStopping,
        LearningRateMonitor,
        TQDMProgressBar,
        list[PyTorchLightningPruningCallback],
    ]:
        """
        Instantiate Lightning callbacks.

        Args:
            trial: Optuna trial for pruning callback

        Returns:
            Tuple of callbacks
        """
        # Single checkpoint callback for best val_loss
        if ckpt:
            dirpath = os.path.dirname(ckpt)
            filename = os.path.splitext(os.path.basename(ckpt))[0]
        else:
            dirpath = None
            filename = "best-{epoch:02d}-{val_ent_f1:.4f}"
        checkpoint_callback = ModelCheckpoint(
            monitor="val_ent_f1",
            mode="max",
            save_top_k=1,
            filename=filename,
            dirpath=dirpath,
        )
        early_stop_callback = EarlyStopping(
            monitor="val_ent_f1", patience=3, mode="max"
        )
        lr_monitor = LearningRateMonitor(logging_interval="step")
        pruning_callback = (
            [PyTorchLightningPruningCallback(trial, monitor="val_ent_f1")]
            if trial is not None
            else []
        )
        progress_bar_callback = TQDMProgressBar(refresh_rate=200)

        return (
            checkpoint_callback,
            early_stop_callback,
            lr_monitor,
            progress_bar_callback,
            pruning_callback,
        )

    def load_data(self) -> None:
        """Public wrapper for data loading."""
        _log_progress("entering NERTrainer.load_data()")
        self._load_data()
        _log_progress("finished NERTrainer.load_data()")

    def build(
        self,
        params: dict[str, float | int],
        metrics_output_name: str | None = None,
    ) -> tuple["NERDataModule", "NERTagger"]:
        """Public wrapper for model/datamodule creation."""
        return self._build(params, metrics_output_name=metrics_output_name)

    def get_callbacks(
        self, trial: Trial | None = None, ckpt: str | None = None
    ) -> tuple[
        ModelCheckpoint,
        EarlyStopping,
        LearningRateMonitor,
        TQDMProgressBar,
        list[PyTorchLightningPruningCallback],
    ]:
        """Public wrapper for callback creation."""
        return self._get_callbacks(trial=trial, ckpt=ckpt)

    def _build(
        self,
        params: dict[str, float | int],
        metrics_output_name: str | None = None,
    ) -> tuple["NERDataModule", "NERTagger"]:
        """
        Instantiate DataModule and Model from hyperparameters.

        Args:
            params: Dictionary of hyperparameters

        Returns:
            Tuple of (data_module, model)
        """
        _log_progress(
            "building data module "
            + f"batch_size={int(params['batch_size'])} "
            + f"train_subsample_window={int(params['train_subsample_window'])} "
            + f"val_window={int(params.get('val_window', self.val_window))} "
            + f"val_stride={int(params.get('val_stride', self.val_stride))} "
            + f"num_workers={self.num_workers}"
        )
        data_module = NERDataModule(
            train_data=self.train_data,
            val_data=self.val_data,
            test_data=self.test_data,
            tokenizer_name=self.model_name,
            label_list=self.label_list,
            batch_size=int(params["batch_size"]),
            train_subsample_window=int(params["train_subsample_window"]),
            num_workers=self.num_workers,
            sampling_mode=self.sampling_mode,
            seed=self.seed,
            val_window=int(params.get("val_window", self.val_window)),
            val_stride=int(params.get("val_stride", self.val_stride)),
            preserve_case=self.preserve_case,
        )
        _log_progress(f"building model {self.model_name}")
        model = NERTagger(
            model_name=self.model_name,
            num_labels=len(self.label_list),
            id2label={idx: label for idx, label in enumerate(self.label_list)},
            learning_rate=params["lr"],
            weight_decay=params["weight_decay"],
            warmup_steps_pct=params["warmup_steps_pct"],
            decoder_mode=self.decoder_mode,
            token_loss_mode=self.token_loss_mode,
            token_loss_weight=self.token_loss_weight,
            crf_loss_weight=self.crf_loss_weight,
            boundary_head=self.boundary_head,
            boundary_loss_weight=self.boundary_loss_weight,
            label_smoothing=self.label_smoothing,
            preserve_case=self.preserve_case,
            metrics_output_dir=self.metrics_output_dir,
            metrics_output_name=metrics_output_name or "ner_test_metrics.yaml",
        )
        _log_progress("data module and model construction complete")
        return data_module, model

    def _objective(self, trial: Trial) -> float:
        """
        Optuna objective function for hyperparameter optimization.

        Args:
            trial: Optuna trial object

        Returns:
            Validation loss
        """
        params = {
            "lr": trial.suggest_float("lr", 1e-5, 3e-4, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
            "train_subsample_window": trial.suggest_categorical(
                "train_subsample_window", [256, 512, 1024]
            ),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
            "warmup_steps_pct": trial.suggest_float("warmup_steps_pct", 0.0, 0.3),
        }

        data_module, model = self._build(params)
        (
            checkpoint_callback,
            early_stop_callback,
            lr_monitor,
            progress_bar_callback,
            pruning_callback,
        ) = self._get_callbacks(trial)

        trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator=self.device,
            precision=self._trainer_precision(),
            devices=1,
            logger=TensorBoardLogger(_log_dir("optuna"), name="", version=""),
            callbacks=[
                checkpoint_callback,
                early_stop_callback,
                progress_bar_callback,
                *pruning_callback,
            ],
            log_every_n_steps=10,
            deterministic=True,
        )
        trainer.fit(model, datamodule=data_module)
        val_ent_f1 = float(trainer.callback_metrics["val_ent_f1"].item())

        trial_metrics = {
            "trial": trial.number,
            "val_ent_f1": val_ent_f1,
            "params": params,
        }
        os.makedirs(self.metrics_output_dir, exist_ok=True)
        trial_path = os.path.join(
            self.metrics_output_dir, f"trial_{trial.number:03d}.yaml"
        )
        with open(trial_path, "w", encoding="utf-8") as f:
            _ = yaml.safe_dump(trial_metrics, f, sort_keys=False)

        # Clean up to avoid memory leaks
        del (
            model,
            data_module,
            trainer,
            checkpoint_callback,
            early_stop_callback,
            lr_monitor,
        )
        if pruning_callback:
            del pruning_callback

        return val_ent_f1

    def objective(self, trial: Trial) -> float:
        """Public wrapper for Optuna objective."""
        return self._objective(trial)

    def run(self) -> None:
        """Execute hyperparameter optimization and final training."""
        _ = seed_everything(self.seed, workers=True, verbose=False)
        self._load_data()

        study = create_study(direction="maximize")
        study.optimize(self._objective, n_trials=self.num_trials, gc_after_trial=True)

        print("Finished hyperparameter optimization 👉")
        print(f"  Best val_ent_f1: {study.best_value:.4f}")
        print("  Best hyperparameters:")
        best_params = cast(dict[str, float | int], study.best_trial.params)
        for key, value in best_params.items():
            print(f"    • {key}: {value}")
        _write_optuna_best_config(
            best_params,
            self.model_name,
            self.max_epochs,
            self.val_window,
            self.val_stride,
        )

        # Retrain best model to get its checkpoint on disk
        data_module, model = self._build(
            best_params, metrics_output_name="ner_test_metrics_final.yaml"
        )
        (
            checkpoint_callback,
            early_stop_callback,
            _lr_monitor,
            progress_bar_callback,
            _,
        ) = self._get_callbacks(ckpt=NER_CKPT)

        trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator=self.device,
            devices=1,
            precision=self._trainer_precision(),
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

    def _trainer_precision(self) -> PrecisionInput:
        if self.device in ("cuda", "mps"):
            return "bf16-mixed"
        return "32-true"

    def trainer_precision(self) -> PrecisionInput:
        """Public wrapper for trainer precision."""
        return self._trainer_precision()
