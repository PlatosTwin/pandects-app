"""Re-save the page-classifier review model so scikit-learn 1.9 can load it.

scikit-learn 1.8 pickles name the Cython loss class of a GradientBoostingClassifier
by the bare module `_loss`. 1.8 registered that alias in sys.modules; 1.9 does not,
so joblib.load fails with "No module named '_loss'". This script aliases the module
for one load only and writes the same artifact to a NEW file. It never overwrites.

Run under scikit-learn 1.9.x from etl/:
    uv run python -m etl.models.page_classifier_revamp.resave_review_model_sk19
"""

import importlib
import sys
from pathlib import Path

import joblib

from etl.models.page_classifier_revamp.page_classifier_constants import (
    CLASSIFIER_REVIEW_MODEL_PATH,
    MODEL_FILES_DIR,
)

SOURCE = MODEL_FILES_DIR / "page-classifier-review-model_dev_val-typesafe.joblib"


def main() -> None:
    target = Path(CLASSIFIER_REVIEW_MODEL_PATH)
    if target.resolve() == SOURCE.resolve():
        raise SystemExit("CLASSIFIER_REVIEW_MODEL_PATH still names the source file.")
    if target.exists():
        raise SystemExit(f"{target} already exists; not overwriting.")
    _ = sys.modules.setdefault("_loss", importlib.import_module("sklearn._loss._loss"))
    artifact = cast_artifact(joblib.load(SOURCE))
    _ = joblib.dump(artifact, target)
    print(f"wrote {target}")


def cast_artifact(obj: object) -> dict[str, object]:
    if not isinstance(obj, dict) or "model" not in obj:
        raise SystemExit("Unexpected review-model artifact layout.")
    return obj


if __name__ == "__main__":
    main()
