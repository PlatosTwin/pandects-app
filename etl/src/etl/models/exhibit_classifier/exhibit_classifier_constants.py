"""Saved exhibit classifier model path, shared by staging, the staging CLI and training."""

from pathlib import Path
from typing import Final

EXHIBIT_CLASSIFIER_PATH: Final[Path] = Path(__file__).resolve().parent / "model_files" / "exhibit-classifier.joblib"
