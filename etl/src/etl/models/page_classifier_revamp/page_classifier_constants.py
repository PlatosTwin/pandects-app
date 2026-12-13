"""Constants for the CRF-based page classifier revamp."""

from pathlib import Path

from .page_types import PAGE_LABELS

MODEL_FILES_DIR = Path(__file__).parent / "model_files"
EVAL_METRICS_DIR = Path(__file__).parent / "eval_metrics"

CLASSIFIER_LABEL_LIST = list(PAGE_LABELS)
CLASSIFIER_CRF_PATH = str(MODEL_FILES_DIR / "page-classifier-crf-typesafe_final_test.joblib")
CLASSIFIER_CRF_TUNE_VAL_PATH = str(MODEL_FILES_DIR / "page-classifier-crf_tune_val.joblib")
# Re-saved under scikit-learn 1.9.1 from page-classifier-review-model_dev_val-typesafe.joblib
# (same model, identical predictions); 1.9 cannot load the 1.8 file.
CLASSIFIER_REVIEW_MODEL_PATH = str(MODEL_FILES_DIR / "page-classifier-review-model_dev_val-typesafe-sk19.joblib")
CLASSIFIER_REVIEW_METRICS_PATH = str(EVAL_METRICS_DIR / "page_classifier_review_model_metrics_dev_val-typesafe.json")
