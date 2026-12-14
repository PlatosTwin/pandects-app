"""Training, evaluation and tuning CLI for the CRF page classifier."""
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false

from __future__ import annotations

import argparse
import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, Protocol, cast

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .decoding import (
    DEFAULT_ILLEGAL_TRANSITION_WEIGHT,
    LABEL_TO_INDEX,
    DecodableCRFProtocol,
    monotonic_transition_overrides,
    predict_with_transition_overrides,
)
from .features import build_agreement_documents, build_feature_sequences, fit_tfidf_vectorizer
from .page_types import PAGE_LABELS, AgreementDocument, FeatureDict
from .postprocess import (
    POSTPROCESS_ANNEX_ENTRY_MAX_RATIO,
    POSTPROCESS_BACK_WINDOW_SIZE,
    POSTPROCESS_BODY_LIKE_MIN_RATIO,
    POSTPROCESS_EARLY_BACK_RELATIVE_PAGE_MAX,
    POSTPROCESS_LATE_BACK_TRIGGER_RELATIVE_PAGE,
    PostprocessParameters,
    guard_page_sequences,
    postprocess_prediction_sequences,
)
from .splits import SplitManifest, load_or_create_split_manifest, split_dataframe_from_manifest
from .typesafe_judgments import (
    PageJudgment,
    append_typesafe_features,
    fetch_page_judgments,
    typesafe_artifact_metadata,
)

REQUIRED_COLUMNS = {
    "page_uuid",
    "agreement_uuid",
    "raw_page_content",
    "text",
    "order",
    "label",
    "date_announcement",
}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "page-data.parquet"
DEFAULT_SPLIT_PATH = BASE_DIR / "data" / "agreement-splits.json"
DEFAULT_MODEL_PATH = BASE_DIR / "model_files" / "page-classifier-crf.joblib"
DEFAULT_REPORT_PATH = BASE_DIR / "eval_metrics" / "page_classifier_revamp_classification_report.txt"
DEFAULT_METRICS_PATH = BASE_DIR / "eval_metrics" / "page_classifier_revamp_metrics.json"
DEFAULT_SPLIT_SEED = 2718
DEFAULT_OPTUNA_PATH = BASE_DIR / "eval_metrics" / "page_classifier_revamp_optuna_best.json"
DEFAULT_OPTUNA_TRIALS = 12
DEFAULT_TYPESAFE_CACHE_PATH = BASE_DIR / "data" / "typesafe-judgments.jsonl"


@dataclass(frozen=True)
class LabelViolation:
    agreement_uuid: str
    previous_label: str
    current_label: str
    previous_order: int
    current_order: int


class CRFHyperparameters(TypedDict):
    c1: float
    c2: float
    tfidf_max_features: int


def _log(message: str) -> None:
    print(message, flush=True)


class CRFModelProtocol(Protocol):
    transition_features_: dict[tuple[str, str], float]

    def fit(
        self,
        x_train: list[list[FeatureDict]],
        y_train: list[list[str]],
    ) -> object: ...

    def predict(self, x_test: list[list[FeatureDict]]) -> list[list[str]]: ...


class CRFSuiteModuleProtocol(Protocol):
    def CRF(
        self,
        *,
        algorithm: str,
        c1: float,
        c2: float,
        max_iterations: int,
        all_possible_transitions: bool,
    ) -> CRFModelProtocol: ...


class CRFMetricsModuleProtocol(Protocol):
    def flat_classification_report(
        self,
        y_true: list[list[str]],
        y_pred: list[list[str]],
        *,
        labels: list[str],
        digits: int,
    ) -> str: ...


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a monotonic CRF page classifier."
    )
    _ = parser.add_argument(
        "--mode",
        choices=("train", "tune"),
        default="train",
        help="`train` runs one fit/eval pass; `tune` runs a small Optuna search on train/val.",
    )
    _ = parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Parquet dataset path.",
    )
    _ = parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to save the trained CRF artifact.",
    )
    _ = parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Where to save the flat classification report.",
    )
    _ = parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Where to save the structured evaluation metrics JSON.",
    )
    _ = parser.add_argument(
        "--optuna-path",
        type=Path,
        default=DEFAULT_OPTUNA_PATH,
        help="Where to save the best Optuna trial summary.",
    )
    _ = parser.add_argument(
        "--split-path",
        type=Path,
        default=DEFAULT_SPLIT_PATH,
        help="Stable train/val/test agreement split manifest.",
    )
    _ = parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of GroupKFold folds used to build the manifest.",
    )
    _ = parser.add_argument(
        "--fold-index",
        type=int,
        default=0,
        help="Zero-based GroupKFold test fold index for manifest creation.",
    )
    _ = parser.add_argument(
        "--val-fold-index",
        type=int,
        default=None,
        help="Optional val fold index. Defaults to the next fold after the test fold.",
    )
    _ = parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Seed used when assigning agreements across train/val/test within strata.",
    )
    _ = parser.add_argument(
        "--fit-split",
        choices=("train", "train_val"),
        default="train",
        help="Use `train` during development. Use `train_val` only for a final model after tuning.",
    )
    _ = parser.add_argument(
        "--eval-split",
        choices=("val", "test"),
        default="val",
        help="Development should evaluate on `val`. Reserve `test` for final evaluation only.",
    )
    _ = parser.add_argument(
        "--optuna-trials",
        type=int,
        default=DEFAULT_OPTUNA_TRIALS,
        help="Number of Optuna trials when running in `tune` mode.",
    )
    _ = parser.add_argument(
        "--use-best-optuna-params",
        action="store_true",
        help="In `train` mode, load c1/c2/tfidf_max_features from the Optuna summary file.",
    )
    _ = parser.add_argument(
        "--illegal-transition-weight",
        type=float,
        default=DEFAULT_ILLEGAL_TRANSITION_WEIGHT,
        help="Weight assigned to forbidden backward transitions.",
    )
    _ = parser.add_argument(
        "--typesafe-features",
        action="store_true",
        help="Add TypeSafe page judgments as CRF features (needs TYPESAFE_API_KEY for uncached pages).",
    )
    _ = parser.add_argument(
        "--typesafe-cache-path",
        type=Path,
        default=DEFAULT_TYPESAFE_CACHE_PATH,
        help="JSONL cache of TypeSafe page judgments, read and appended to.",
    )
    _ = parser.add_argument(
        "--postprocess-early-back-relative-page-max",
        type=float,
        default=POSTPROCESS_EARLY_BACK_RELATIVE_PAGE_MAX,
        help="Maximum relative page for early back-matter guard activation.",
    )
    _ = parser.add_argument(
        "--postprocess-back-window-size",
        type=int,
        default=POSTPROCESS_BACK_WINDOW_SIZE,
        help="Window size used to estimate body-like structure near the first back-matter prediction.",
    )
    _ = parser.add_argument(
        "--postprocess-body-like-min-ratio",
        type=float,
        default=POSTPROCESS_BODY_LIKE_MIN_RATIO,
        help="Minimum body-like heading ratio required to relabel an early back-matter run.",
    )
    _ = parser.add_argument(
        "--postprocess-annex-entry-max-ratio",
        type=float,
        default=POSTPROCESS_ANNEX_ENTRY_MAX_RATIO,
        help="Maximum annex-entry ratio allowed before skipping the early back-matter relabel.",
    )
    _ = parser.add_argument(
        "--postprocess-late-back-trigger-relative-page",
        type=float,
        default=POSTPROCESS_LATE_BACK_TRIGGER_RELATIVE_PAGE,
        help="Relative page threshold that can re-enable back-matter after relabeling.",
    )
    return parser.parse_args()


def _load_crf_modules() -> tuple[CRFSuiteModuleProtocol, CRFMetricsModuleProtocol]:
    try:
        sklearn_crfsuite = cast(
            CRFSuiteModuleProtocol,
            cast(object, importlib.import_module("sklearn_crfsuite")),
        )
        crf_metrics = cast(
            CRFMetricsModuleProtocol,
            cast(object, importlib.import_module("sklearn_crfsuite.metrics")),
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing CRF dependency: install `sklearn-crfsuite` in the ETL environment "
            + "before training this pipeline."
        ) from exc
    return sklearn_crfsuite, crf_metrics


def build_postprocess_parameters(
    *,
    early_back_relative_page_max: float,
    back_window_size: int,
    body_like_min_ratio: float,
    annex_entry_max_ratio: float,
    late_back_trigger_relative_page: float,
) -> PostprocessParameters:
    if back_window_size <= 0:
        raise ValueError("postprocess_back_window_size must be positive.")
    for value, name in (
        (early_back_relative_page_max, "postprocess_early_back_relative_page_max"),
        (body_like_min_ratio, "postprocess_body_like_min_ratio"),
        (annex_entry_max_ratio, "postprocess_annex_entry_max_ratio"),
        (late_back_trigger_relative_page, "postprocess_late_back_trigger_relative_page"),
    ):
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be within [0, 1].")
    return {
        "early_back_relative_page_max": early_back_relative_page_max,
        "back_window_size": back_window_size,
        "body_like_min_ratio": body_like_min_ratio,
        "annex_entry_max_ratio": annex_entry_max_ratio,
        "late_back_trigger_relative_page": late_back_trigger_relative_page,
    }


def _coerce_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _normalize_page_text(text_value: object, raw_value: object) -> str:
    text = _coerce_text(text_value).strip()
    if text:
        return text
    return _coerce_text(raw_value).strip()


def load_page_dataframe(data_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(data_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset must contain columns {sorted(REQUIRED_COLUMNS)}. Missing: {sorted(missing)}"
        )

    working = df.copy()
    working["agreement_uuid"] = working["agreement_uuid"].astype(str)
    working["page_uuid"] = working["page_uuid"].astype(str)
    working["label"] = working["label"].astype(str)
    order_array = np.asarray(pd.to_numeric(working["order"], errors="raise"), dtype=np.int64)
    working["order"] = order_array.tolist()
    if cast(bool, (working["order"] < 0).any()):
        raise ValueError("Page `order` values must be non-negative.")

    unknown_labels = sorted(set(working["label"]) - set(PAGE_LABELS))
    if unknown_labels:
        raise ValueError(f"Unexpected labels found: {unknown_labels}")

    working["page_text"] = [
        _normalize_page_text(text_value, raw_value)
        for text_value, raw_value in zip(
            working["text"],
            working["raw_page_content"],
            strict=True,
        )
    ]
    working = working.sort_values(["agreement_uuid", "order", "page_uuid"]).reset_index(
        drop=True
    )
    return working


def find_label_monotonicity_violations(df: pd.DataFrame) -> list[LabelViolation]:
    violations: list[LabelViolation] = []
    for agreement_uuid, group in df.groupby("agreement_uuid", sort=False):
        labels = group["label"].tolist()
        orders = group["order"].tolist()
        for index in range(1, len(labels)):
            previous_label = str(labels[index - 1])
            current_label = str(labels[index])
            if LABEL_TO_INDEX[current_label] < LABEL_TO_INDEX[previous_label]:
                violations.append(
                    LabelViolation(
                        agreement_uuid=str(agreement_uuid),
                        previous_label=previous_label,
                        current_label=current_label,
                        previous_order=int(orders[index - 1]),
                        current_order=int(orders[index]),
                    )
                )
                break
    return violations


def build_label_sequences(documents: list[AgreementDocument]) -> list[list[str]]:
    return [document.labels for document in documents]


def flatten_label_sequences(label_sequences: list[list[str]]) -> list[str]:
    return [label for sequence in label_sequences for label in sequence]


def _build_agreement_level_metrics(
    documents: list[AgreementDocument],
    y_true: list[list[str]],
    y_pred: list[list[str]],
) -> dict[str, object]:
    if not (len(documents) == len(y_true) == len(y_pred)):
        raise ValueError("Agreement-level metrics inputs must have matching lengths.")

    exact_match_count = 0
    any_error_count = 0
    one_page_error_count = 0
    body_involved_error_agreement_count = 0
    total_page_errors = 0
    error_distribution: dict[str, int] = {}
    agreement_summaries: list[dict[str, object]] = []

    for document, true_labels, predicted_labels in zip(documents, y_true, y_pred, strict=True):
        if len(true_labels) != len(predicted_labels):
            raise ValueError("Predicted and true label sequences must align by page.")
        page_error_count = 0
        body_involved_page_error_count = 0
        body_false_negative_count = 0
        body_false_positive_count = 0
        for true_label, predicted_label in zip(true_labels, predicted_labels, strict=True):
            if true_label == predicted_label:
                continue
            page_error_count += 1
            if true_label == "body" or predicted_label == "body":
                body_involved_page_error_count += 1
                if true_label == "body":
                    body_false_negative_count += 1
                if predicted_label == "body":
                    body_false_positive_count += 1
        total_page_errors += page_error_count
        error_distribution[str(page_error_count)] = error_distribution.get(str(page_error_count), 0) + 1
        if page_error_count == 0:
            exact_match_count += 1
        else:
            any_error_count += 1
        if page_error_count == 1:
            one_page_error_count += 1
        if body_involved_page_error_count > 0:
            body_involved_error_agreement_count += 1
        agreement_summaries.append(
            {
                "agreement_uuid": document.agreement_uuid,
                "page_count": len(true_labels),
                "page_error_count": page_error_count,
                "exact_match": page_error_count == 0,
                "body_involved_page_error_count": body_involved_page_error_count,
                "has_body_involved_page_error": body_involved_page_error_count > 0,
                "body_false_negative_count": body_false_negative_count,
                "body_false_positive_count": body_false_positive_count,
            }
        )

    evaluated_agreement_count = len(documents)
    mean_page_errors = (
        float(total_page_errors) / float(evaluated_agreement_count)
        if evaluated_agreement_count > 0
        else 0.0
    )
    return {
        "evaluated_agreement_count": evaluated_agreement_count,
        "exact_match_agreement_count": exact_match_count,
        "exact_match_rate": (
            float(exact_match_count) / float(evaluated_agreement_count)
            if evaluated_agreement_count > 0
            else 0.0
        ),
        "agreements_with_any_page_error_count": any_error_count,
        "agreements_with_any_page_error_rate": (
            float(any_error_count) / float(evaluated_agreement_count)
            if evaluated_agreement_count > 0
            else 0.0
        ),
        "one_page_error_agreement_count": one_page_error_count,
        "one_page_error_agreement_rate": (
            float(one_page_error_count) / float(evaluated_agreement_count)
            if evaluated_agreement_count > 0
            else 0.0
        ),
        "agreements_with_body_involved_page_error_count": body_involved_error_agreement_count,
        "agreements_with_body_involved_page_error_rate": (
            float(body_involved_error_agreement_count) / float(evaluated_agreement_count)
            if evaluated_agreement_count > 0
            else 0.0
        ),
        "error_agreements_with_body_involved_page_error_count": body_involved_error_agreement_count,
        "error_agreements_with_body_involved_page_error_rate": (
            float(body_involved_error_agreement_count) / float(any_error_count)
            if any_error_count > 0
            else 0.0
        ),
        "mean_page_errors_per_agreement": mean_page_errors,
        "agreement_page_error_distribution": error_distribution,
        "agreement_summaries": sorted(
            agreement_summaries,
            key=lambda summary: (
                -cast(int, summary["page_error_count"]),
                -cast(int, summary["body_involved_page_error_count"]),
                cast(str, summary["agreement_uuid"]),
            ),
        ),
    }


def _build_body_involved_error_metrics(
    y_true_flat: list[str],
    y_pred_flat: list[str],
) -> dict[str, object]:
    if len(y_true_flat) != len(y_pred_flat):
        raise ValueError("Body-involved error metrics inputs must have matching lengths.")

    total_page_errors = 0
    body_involved_page_errors = 0
    body_false_negative_count = 0
    body_false_positive_count = 0
    pair_breakdown: dict[str, int] = {}

    for true_label, predicted_label in zip(y_true_flat, y_pred_flat, strict=True):
        if true_label == predicted_label:
            continue
        total_page_errors += 1
        if true_label != "body" and predicted_label != "body":
            continue

        body_involved_page_errors += 1
        if true_label == "body":
            body_false_negative_count += 1
        if predicted_label == "body":
            body_false_positive_count += 1
        pair_key = f"{true_label}->{predicted_label}"
        pair_breakdown[pair_key] = pair_breakdown.get(pair_key, 0) + 1

    return {
        "body_involved_page_error_count": body_involved_page_errors,
        "body_involved_page_error_rate": (
            float(body_involved_page_errors) / float(total_page_errors)
            if total_page_errors > 0
            else 0.0
        ),
        "body_false_negative_count": body_false_negative_count,
        "body_false_positive_count": body_false_positive_count,
        "body_to_non_body_count": body_false_negative_count,
        "non_body_to_body_count": body_false_positive_count,
        "pair_breakdown": dict(
            sorted(
                pair_breakdown.items(),
                key=lambda item: (-item[1], item[0]),
            )
        ),
    }


def _save_report(report_path: Path, report_text: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _ = report_path.write_text(report_text, encoding="utf-8")


def _save_metrics(metrics_path: Path, metrics_payload: dict[str, object]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    _ = metrics_path.write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _run_output_tag(*, mode: str, fit_split: str, eval_split: str) -> str:
    if mode == "tune":
        return "tune_val"
    if fit_split == "train_val" and eval_split == "test":
        return "final_test"
    if fit_split == "train" and eval_split == "val":
        return "dev_val"
    return f"{mode}_{fit_split}_{eval_split}"


def _resolve_run_output_path(
    path: Path,
    *,
    default_path: Path,
    mode: str,
    fit_split: str,
    eval_split: str,
) -> Path:
    if path != default_path:
        return path
    tag = _run_output_tag(mode=mode, fit_split=fit_split, eval_split=eval_split)
    return default_path.with_name(f"{default_path.stem}_{tag}{default_path.suffix}")


def _load_best_optuna_hyperparameters(optuna_path: Path) -> CRFHyperparameters:
    if not optuna_path.exists():
        raise ValueError(
            f"Optuna summary file not found at {optuna_path}. Run tune mode first or omit "
            + "--use-best-optuna-params."
        )
    payload = json.loads(optuna_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Optuna summary must be a mapping.")
    best_params = payload.get("best_params")
    if not isinstance(best_params, dict):
        raise ValueError("Optuna summary missing `best_params`.")
    if {"c1", "c2", "tfidf_max_features"} - set(best_params):
        raise ValueError("Optuna `best_params` must contain c1, c2, and tfidf_max_features.")

    c1_value = best_params["c1"]
    c2_value = best_params["c2"]
    tfidf_value = best_params["tfidf_max_features"]
    if isinstance(c1_value, bool) or not isinstance(c1_value, (int, float)):
        raise ValueError("Optuna best param `c1` must be numeric.")
    if isinstance(c2_value, bool) or not isinstance(c2_value, (int, float)):
        raise ValueError("Optuna best param `c2` must be numeric.")
    if isinstance(tfidf_value, bool) or not isinstance(tfidf_value, int):
        raise ValueError("Optuna best param `tfidf_max_features` must be an integer.")

    return {
        "c1": float(c1_value),
        "c2": float(c2_value),
        "tfidf_max_features": int(tfidf_value),
    }


def _run_crf_experiment(
    *,
    train_documents: list[AgreementDocument],
    eval_documents: list[AgreementDocument],
    split_manifest: SplitManifest,
    fit_split: str,
    eval_split: str,
    illegal_transition_weight: float,
    postprocess_parameters: PostprocessParameters,
    tfidf_max_features: int,
    c1: float,
    c2: float,
    max_iterations: int = 100,
    log_prefix: str | None = None,
    typesafe_cache_path: Path | None = None,
) -> dict[str, object]:
    prefix = f"{log_prefix} " if log_prefix else ""
    train_page_texts = [page_text for doc in train_documents for page_text in doc.page_texts]
    _log(
        f"{prefix}[crf] preparing features: train_agreements={len(train_documents)}, "
        + f"eval_agreements={len(eval_documents)}, tfidf_max_features={tfidf_max_features}"
    )
    vectorizer = fit_tfidf_vectorizer(train_page_texts, max_features=tfidf_max_features)
    x_train = build_feature_sequences(train_documents, vectorizer)
    y_train = build_label_sequences(train_documents)
    x_eval = build_feature_sequences(eval_documents, vectorizer)
    y_eval = build_label_sequences(eval_documents)
    typesafe_features: dict[str, str] | None = None
    eval_judgments: list[list[PageJudgment]] | None = None
    if typesafe_cache_path is not None:
        _log(f"{prefix}[crf] fetching TypeSafe page judgments (cache: {typesafe_cache_path})")
        x_train = append_typesafe_features(
            x_train,
            fetch_page_judgments(train_documents, cache_path=typesafe_cache_path),
        )
        eval_judgments = fetch_page_judgments(eval_documents, cache_path=typesafe_cache_path)
        x_eval = append_typesafe_features(x_eval, eval_judgments)
        typesafe_features = typesafe_artifact_metadata()

    sklearn_crfsuite, crf_metrics = _load_crf_modules()
    crf_model = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=max_iterations,
        all_possible_transitions=True,
    )
    _log(
        f"{prefix}[crf] fitting model: c1={c1:.6f}, c2={c2:.6f}, max_iterations={max_iterations}"
    )
    _ = crf_model.fit(x_train, y_train)
    _log(f"{prefix}[crf] fit complete")

    overwritten_transitions = monotonic_transition_overrides(
        illegal_transition_weight=illegal_transition_weight,
    )
    _log(
        f"{prefix}[crf] predicting {sum(len(doc.labels) for doc in eval_documents)} pages "
        + f"across {len(eval_documents)} agreements"
    )
    decodable_model = cast(DecodableCRFProtocol, cast(object, crf_model))
    y_pred_raw, y_pred_marginals = predict_with_transition_overrides(
        decodable_model,
        x_eval,
        overwritten_transitions,
    )
    y_pred, postprocess_modified_agreement_count, postprocess_modified_page_count = (
        postprocess_prediction_sequences(
            y_pred_raw,
            x_eval,
            postprocess_parameters=postprocess_parameters,
        )
    )
    if postprocess_modified_page_count > 0:
        _log(
            f"{prefix}[crf] postprocess adjusted {postprocess_modified_page_count} pages across "
            + f"{postprocess_modified_agreement_count} agreements"
        )
    if eval_judgments is not None:
        y_pred, _, guarded_count = guard_page_sequences(
            decodable_model,
            x_eval,
            eval_judgments,
            overwritten_transitions,
            y_pred,
            y_pred_marginals,
            postprocess_parameters=postprocess_parameters,
        )
        _log(f"{prefix}[crf] TypeSafe guards re-decoded {guarded_count} agreements")
    y_eval_flat = flatten_label_sequences(y_eval)
    y_pred_flat = flatten_label_sequences(y_pred)
    report_text = crf_metrics.flat_classification_report(
        y_eval,
        y_pred,
        labels=PAGE_LABELS,
        digits=4,
    )
    precision, recall, f1, support = cast(
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        precision_recall_fscore_support(
            y_eval_flat,
            y_pred_flat,
            labels=PAGE_LABELS,
            zero_division=cast(str, cast(object, 0)),
        ),
    )
    confusion = confusion_matrix(
        y_eval_flat,
        y_pred_flat,
        labels=PAGE_LABELS,
    )
    page_accuracy = (
        float(sum(true_label == predicted_label for true_label, predicted_label in zip(y_eval_flat, y_pred_flat, strict=True)))
        / float(len(y_eval_flat))
        if y_eval_flat
        else 0.0
    )
    body_involved_error_metrics = _build_body_involved_error_metrics(y_eval_flat, y_pred_flat)
    agreement_level_metrics = _build_agreement_level_metrics(eval_documents, y_eval, y_pred)
    report_text = (
        report_text
        + "\nAgreement-level exact match\n"
        + f"exact_match_agreements: {agreement_level_metrics['exact_match_agreement_count']}"
        + f" / {agreement_level_metrics['evaluated_agreement_count']}\n"
        + "agreements_with_any_page_error: "
        + f"{agreement_level_metrics['agreements_with_any_page_error_count']}"
        + f" / {agreement_level_metrics['evaluated_agreement_count']}\n"
        + "agreements_with_exactly_one_page_error: "
        + f"{agreement_level_metrics['one_page_error_agreement_count']}"
        + f" / {agreement_level_metrics['evaluated_agreement_count']}\n"
        + "agreements_with_any_body_involved_page_error: "
        + f"{agreement_level_metrics['agreements_with_body_involved_page_error_count']}"
        + f" / {agreement_level_metrics['evaluated_agreement_count']}\n"
    )
    metrics_payload: dict[str, object] = {
        "labels": PAGE_LABELS,
        "accuracy": page_accuracy,
        "macro_f1": float(np.mean(f1)),
        "flat_classification_report": report_text,
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(PAGE_LABELS)
        },
        "confusion_matrix": {
            "labels": PAGE_LABELS,
            "matrix": confusion.tolist(),
        },
        "body_involved_errors": body_involved_error_metrics,
        "split_meta": split_manifest["meta"],
        "split_counts": split_manifest["details"]["split_counts"],
        "agreement_level": agreement_level_metrics,
        "run_configuration": {
            "fit_split": fit_split,
            "eval_split": eval_split,
            "tfidf_max_features": tfidf_max_features,
            "c1": c1,
            "c2": c2,
            "max_iterations": max_iterations,
            "typesafe_features": typesafe_features,
        },
        "postprocess": {
            "name": "early_back_matter_guard",
            "modified_agreement_count": postprocess_modified_agreement_count,
            "modified_page_count": postprocess_modified_page_count,
            "early_back_relative_page_max": float(postprocess_parameters["early_back_relative_page_max"]),
            "back_window_size": int(postprocess_parameters["back_window_size"]),
            "body_like_min_ratio": float(postprocess_parameters["body_like_min_ratio"]),
            "annex_entry_max_ratio": float(postprocess_parameters["annex_entry_max_ratio"]),
            "late_back_trigger_relative_page": float(
                postprocess_parameters["late_back_trigger_relative_page"]
            ),
        },
    }
    _log(
        f"{prefix}[crf] evaluation complete: accuracy={page_accuracy:.4f}, "
        + f"macro_f1={float(np.mean(f1)):.4f}"
    )
    return {
        "crf_model": crf_model,
        "vectorizer": vectorizer,
        "overwritten_transitions": overwritten_transitions,
        "typesafe_features": typesafe_features,
        "report_text": report_text,
        "metrics_payload": metrics_payload,
    }


def _save_artifact(
    model_path: Path,
    *,
    crf_model: CRFModelProtocol,
    vectorizer: TfidfVectorizer,
    train_agreement_ids: list[str],
    val_agreement_ids: list[str],
    test_agreement_ids: list[str],
    fitted_agreement_ids: list[str],
    overwritten_transitions: dict[tuple[str, str], float],
    label_violations: list[LabelViolation],
    postprocess_parameters: PostprocessParameters,
    typesafe_features: dict[str, str] | None,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "crf_model": crf_model,
        "vectorizer": vectorizer,
        "labels": PAGE_LABELS,
        "train_agreement_ids": train_agreement_ids,
        "val_agreement_ids": val_agreement_ids,
        "test_agreement_ids": test_agreement_ids,
        "fitted_agreement_ids": fitted_agreement_ids,
        "overwritten_transitions": overwritten_transitions,
        "postprocess_parameters": postprocess_parameters,
        "typesafe_features": typesafe_features,
        "label_violations": [
            {
                "agreement_uuid": violation.agreement_uuid,
                "previous_label": violation.previous_label,
                "current_label": violation.current_label,
                "previous_order": violation.previous_order,
                "current_order": violation.current_order,
            }
            for violation in label_violations
        ],
    }
    _ = joblib.dump(artifact, model_path)


def train_and_evaluate(
    *,
    data_path: Path,
    split_path: Path,
    model_path: Path,
    report_path: Path,
    metrics_path: Path,
    optuna_path: Path,
    n_splits: int,
    fold_index: int,
    val_fold_index: int | None,
    split_seed: int,
    fit_split: str,
    eval_split: str,
    use_best_optuna_params: bool,
    illegal_transition_weight: float,
    postprocess_parameters: PostprocessParameters,
    typesafe_cache_path: Path | None = None,
) -> dict[str, object]:
    df = load_page_dataframe(data_path)
    _log(f"[crf] loaded dataset: rows={len(df)}, agreements={df['agreement_uuid'].nunique()}")
    label_violations = find_label_monotonicity_violations(df)
    if label_violations:
        _log(
            "Detected backward gold-label transitions in "
            + f"{len(label_violations)} agreements. "
            + "The CRF constraint will still enforce monotonic predictions, "
            + "but the labels should be reviewed."
        )

    split_manifest = load_or_create_split_manifest(
        df,
        split_path=split_path,
        n_splits=n_splits,
        test_fold_index=fold_index,
        val_fold_index=val_fold_index,
        split_seed=split_seed,
    )
    train_df, val_df, test_df = split_dataframe_from_manifest(df, split_manifest)
    _log(
        "[crf] split counts: "
        + f"train={train_df['agreement_uuid'].nunique()}, "
        + f"val={val_df['agreement_uuid'].nunique()}, "
        + f"test={test_df['agreement_uuid'].nunique()}"
    )
    train_agreement_ids = split_manifest["train"]
    val_agreement_ids = split_manifest["val"]
    test_agreement_ids = split_manifest["test"]
    if fit_split == "train":
        fit_df = train_df.copy()
        fitted_agreement_ids = list(train_agreement_ids)
    elif fit_split == "train_val":
        fit_df = pd.concat([train_df, val_df], ignore_index=True)
        fitted_agreement_ids = sorted(train_agreement_ids + val_agreement_ids)
    else:
        raise ValueError(f"Unsupported fit_split: {fit_split}")

    if eval_split == "val":
        eval_df = val_df.copy()
        eval_agreement_ids = val_agreement_ids
    elif eval_split == "test":
        eval_df = test_df.copy()
        eval_agreement_ids = test_agreement_ids
    else:
        raise ValueError(f"Unsupported eval_split: {eval_split}")

    if fit_split == "train_val" and eval_split == "val":
        raise ValueError("Cannot evaluate on `val` after fitting on `train_val`.")

    if use_best_optuna_params:
        selected_hyperparameters = _load_best_optuna_hyperparameters(optuna_path)
    else:
        selected_hyperparameters: CRFHyperparameters = {
            "tfidf_max_features": 100,
            "c1": 0.1,
            "c2": 0.1,
        }
    _log(
        f"[crf] selected hyperparameters: c1={selected_hyperparameters['c1']:.6f}, "
        + f"c2={selected_hyperparameters['c2']:.6f}, "
        + f"tfidf_max_features={selected_hyperparameters['tfidf_max_features']}, "
        + f"fit_split={fit_split}, eval_split={eval_split}"
    )

    train_documents = build_agreement_documents(fit_df)
    eval_documents = build_agreement_documents(eval_df)
    experiment = _run_crf_experiment(
        train_documents=train_documents,
        eval_documents=eval_documents,
        split_manifest=split_manifest,
        fit_split=fit_split,
        eval_split=eval_split,
        illegal_transition_weight=illegal_transition_weight,
        postprocess_parameters=postprocess_parameters,
        tfidf_max_features=selected_hyperparameters["tfidf_max_features"],
        c1=selected_hyperparameters["c1"],
        c2=selected_hyperparameters["c2"],
        log_prefix="[crf][train]",
        typesafe_cache_path=typesafe_cache_path,
    )
    report_text = cast(str, experiment["report_text"])
    metrics_payload = cast(dict[str, object], experiment["metrics_payload"])
    metrics_payload["fit_counts"] = {
        "train_agreement_count": len(train_agreement_ids),
        "val_agreement_count": len(val_agreement_ids),
        "test_agreement_count": len(test_agreement_ids),
        "fitted_agreement_count": len(fitted_agreement_ids),
        "evaluated_agreement_count": len(eval_agreement_ids),
    }
    if use_best_optuna_params:
        metrics_payload["optuna"] = {
            "best_params": selected_hyperparameters,
            "source": str(optuna_path),
        }

    _log(f"[crf] writing report to {report_path}")
    _save_report(report_path, report_text)
    _log(f"[crf] writing metrics to {metrics_path}")
    _save_metrics(metrics_path, metrics_payload)
    _save_artifact(
        model_path,
        crf_model=cast(CRFModelProtocol, experiment["crf_model"]),
        vectorizer=cast(TfidfVectorizer, experiment["vectorizer"]),
        train_agreement_ids=train_agreement_ids,
        val_agreement_ids=val_agreement_ids,
        test_agreement_ids=test_agreement_ids,
        fitted_agreement_ids=fitted_agreement_ids,
        overwritten_transitions=cast(
            dict[tuple[str, str], float],
            experiment["overwritten_transitions"],
        ),
        label_violations=label_violations,
        postprocess_parameters=postprocess_parameters,
        typesafe_features=cast(dict[str, str] | None, experiment["typesafe_features"]),
    )
    _log(f"[crf] saved artifact to {model_path}")
    print(report_text)

    return {
        "report_text": report_text,
        "metrics_path": str(metrics_path),
        "train_agreement_count": len(train_agreement_ids),
        "val_agreement_count": len(val_agreement_ids),
        "test_agreement_count": len(test_agreement_ids),
        "fitted_agreement_count": len(fitted_agreement_ids),
        "evaluated_agreement_count": len(eval_agreement_ids),
        "label_violation_count": len(label_violations),
        "used_best_optuna_params": use_best_optuna_params,
        "overwritten_transition_count": len(
            cast(dict[tuple[str, str], float], experiment["overwritten_transitions"])
        ),
    }


def tune_hyperparameters(
    *,
    data_path: Path,
    split_path: Path,
    model_path: Path,
    report_path: Path,
    metrics_path: Path,
    optuna_path: Path,
    n_splits: int,
    fold_index: int,
    val_fold_index: int | None,
    split_seed: int,
    illegal_transition_weight: float,
    optuna_trials: int,
    postprocess_parameters: PostprocessParameters,
    typesafe_cache_path: Path | None = None,
) -> dict[str, object]:
    if optuna_trials <= 0:
        raise ValueError("optuna_trials must be positive.")

    df = load_page_dataframe(data_path)
    _log(f"[crf] loaded dataset: rows={len(df)}, agreements={df['agreement_uuid'].nunique()}")
    label_violations = find_label_monotonicity_violations(df)
    split_manifest = load_or_create_split_manifest(
        df,
        split_path=split_path,
        n_splits=n_splits,
        test_fold_index=fold_index,
        val_fold_index=val_fold_index,
        split_seed=split_seed,
    )
    train_df, val_df, _ = split_dataframe_from_manifest(df, split_manifest)
    _log(
        "[crf] tuning split counts: "
        + f"train={train_df['agreement_uuid'].nunique()}, "
        + f"val={val_df['agreement_uuid'].nunique()}, "
        + f"trials={optuna_trials}"
    )
    train_agreement_ids = split_manifest["train"]
    val_agreement_ids = split_manifest["val"]
    test_agreement_ids = split_manifest["test"]
    train_documents = build_agreement_documents(train_df)
    val_documents = build_agreement_documents(val_df)

    def _objective(trial: optuna.Trial) -> float:
        c1 = float(trial.suggest_float("c1", 1e-3, 1.0, log=True))
        c2 = float(trial.suggest_float("c2", 1e-3, 1.0, log=True))
        tfidf_max_features = int(trial.suggest_int("tfidf_max_features", 50, 250, step=25))
        _log(
            f"[crf][trial {trial.number + 1}/{optuna_trials}] "
            + f"c1={c1:.6f} c2={c2:.6f} tfidf_max_features={tfidf_max_features}"
        )
        experiment = _run_crf_experiment(
            train_documents=train_documents,
            eval_documents=val_documents,
            split_manifest=split_manifest,
            fit_split="train",
            eval_split="val",
            illegal_transition_weight=illegal_transition_weight,
            postprocess_parameters=postprocess_parameters,
            tfidf_max_features=tfidf_max_features,
            c1=c1,
            c2=c2,
            log_prefix=f"[crf][trial {trial.number + 1}/{optuna_trials}]",
            typesafe_cache_path=typesafe_cache_path,
        )
        metrics_payload = cast(dict[str, object], experiment["metrics_payload"])
        macro_f1 = float(cast(float, metrics_payload["macro_f1"]))
        trial.set_user_attr("macro_f1", macro_f1)
        trial.set_user_attr("c1", c1)
        trial.set_user_attr("c2", c2)
        trial.set_user_attr("tfidf_max_features", tfidf_max_features)
        _log(f"[crf][trial {trial.number + 1}/{optuna_trials}] macro_f1={macro_f1:.4f}")
        return macro_f1

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=split_seed),
    )
    _log("[crf] starting Optuna search")
    study.optimize(_objective, n_trials=optuna_trials)
    best_c1 = float(cast(float, study.best_params["c1"]))
    best_c2 = float(cast(float, study.best_params["c2"]))
    best_tfidf_max_features = int(cast(int, study.best_params["tfidf_max_features"]))
    best_params: dict[str, object] = {
        "c1": best_c1,
        "c2": best_c2,
        "tfidf_max_features": best_tfidf_max_features,
    }

    best_experiment = _run_crf_experiment(
        train_documents=train_documents,
        eval_documents=val_documents,
        split_manifest=split_manifest,
        fit_split="train",
        eval_split="val",
        illegal_transition_weight=illegal_transition_weight,
        postprocess_parameters=postprocess_parameters,
        tfidf_max_features=best_tfidf_max_features,
        c1=best_c1,
        c2=best_c2,
        log_prefix="[crf][best]",
        typesafe_cache_path=typesafe_cache_path,
    )
    report_text = cast(str, best_experiment["report_text"])
    metrics_payload = cast(dict[str, object], best_experiment["metrics_payload"])
    metrics_payload["fit_counts"] = {
        "train_agreement_count": len(train_agreement_ids),
        "val_agreement_count": len(val_agreement_ids),
        "test_agreement_count": len(test_agreement_ids),
        "fitted_agreement_count": len(train_agreement_ids),
        "evaluated_agreement_count": len(val_agreement_ids),
    }
    metrics_payload["optuna"] = {
        "best_value": float(study.best_value),
        "best_params": best_params,
        "n_trials": optuna_trials,
    }
    best_summary = {
        "best_value": float(study.best_value),
        "best_params": best_params,
        "n_trials": optuna_trials,
        "split_meta": split_manifest["meta"],
        "run_configuration": {
            "fit_split": "train",
            "eval_split": "val",
        },
    }

    _log(
        f"[crf] best trial complete: macro_f1={float(study.best_value):.4f}, "
        + f"c1={best_c1:.6f}, c2={best_c2:.6f}, tfidf_max_features={best_tfidf_max_features}"
    )
    _log(f"[crf] writing report to {report_path}")
    _save_report(report_path, report_text)
    _log(f"[crf] writing metrics to {metrics_path}")
    _save_metrics(metrics_path, metrics_payload)
    optuna_path.parent.mkdir(parents=True, exist_ok=True)
    _ = optuna_path.write_text(
        json.dumps(best_summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _log(f"[crf] wrote Optuna summary to {optuna_path}")
    _save_artifact(
        model_path,
        crf_model=cast(CRFModelProtocol, best_experiment["crf_model"]),
        vectorizer=cast(TfidfVectorizer, best_experiment["vectorizer"]),
        train_agreement_ids=train_agreement_ids,
        val_agreement_ids=val_agreement_ids,
        test_agreement_ids=test_agreement_ids,
        fitted_agreement_ids=list(train_agreement_ids),
        overwritten_transitions=cast(
            dict[tuple[str, str], float],
            best_experiment["overwritten_transitions"],
        ),
        label_violations=label_violations,
        postprocess_parameters=postprocess_parameters,
        typesafe_features=cast(dict[str, str] | None, best_experiment["typesafe_features"]),
    )
    _log(f"[crf] saved artifact to {model_path}")
    print(report_text)

    return {
        "report_text": report_text,
        "metrics_path": str(metrics_path),
        "optuna_path": str(optuna_path),
        "best_value": float(study.best_value),
        "best_params": best_params,
    }


def main() -> None:
    args = parse_args()
    postprocess_parameters = build_postprocess_parameters(
        early_back_relative_page_max=args.postprocess_early_back_relative_page_max,
        back_window_size=args.postprocess_back_window_size,
        body_like_min_ratio=args.postprocess_body_like_min_ratio,
        annex_entry_max_ratio=args.postprocess_annex_entry_max_ratio,
        late_back_trigger_relative_page=args.postprocess_late_back_trigger_relative_page,
    )
    typesafe_cache_path = cast(Path, args.typesafe_cache_path) if args.typesafe_features else None
    resolved_model_path = _resolve_run_output_path(
        args.model_path,
        default_path=DEFAULT_MODEL_PATH,
        mode=args.mode,
        fit_split=args.fit_split if args.mode == "train" else "train",
        eval_split=args.eval_split if args.mode == "train" else "val",
    )
    resolved_report_path = _resolve_run_output_path(
        args.report_path,
        default_path=DEFAULT_REPORT_PATH,
        mode=args.mode,
        fit_split=args.fit_split if args.mode == "train" else "train",
        eval_split=args.eval_split if args.mode == "train" else "val",
    )
    resolved_metrics_path = _resolve_run_output_path(
        args.metrics_path,
        default_path=DEFAULT_METRICS_PATH,
        mode=args.mode,
        fit_split=args.fit_split if args.mode == "train" else "train",
        eval_split=args.eval_split if args.mode == "train" else "val",
    )
    if args.mode == "train":
        _ = train_and_evaluate(
            data_path=args.data_path,
            split_path=args.split_path,
            model_path=resolved_model_path,
            report_path=resolved_report_path,
            metrics_path=resolved_metrics_path,
            optuna_path=args.optuna_path,
            n_splits=args.n_splits,
            fold_index=args.fold_index,
            val_fold_index=args.val_fold_index,
            split_seed=args.split_seed,
            fit_split=args.fit_split,
            eval_split=args.eval_split,
            use_best_optuna_params=args.use_best_optuna_params,
            illegal_transition_weight=args.illegal_transition_weight,
            postprocess_parameters=postprocess_parameters,
            typesafe_cache_path=typesafe_cache_path,
        )
    else:
        _ = tune_hyperparameters(
            data_path=args.data_path,
            split_path=args.split_path,
            model_path=resolved_model_path,
            report_path=resolved_report_path,
            metrics_path=resolved_metrics_path,
            optuna_path=args.optuna_path,
            n_splits=args.n_splits,
            fold_index=args.fold_index,
            val_fold_index=args.val_fold_index,
            split_seed=args.split_seed,
            illegal_transition_weight=args.illegal_transition_weight,
            optuna_trials=args.optuna_trials,
            postprocess_parameters=postprocess_parameters,
            typesafe_cache_path=typesafe_cache_path,
        )


if __name__ == "__main__":
    main()
