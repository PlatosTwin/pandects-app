import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import joblib

from etl.models.page_classifier_revamp.inference import ClassifierInference, ReviewModelInference

TYPESAFE = {"model": "jev-1.13.0", "prompt_version": "v3"}


def _review_artifact(typesafe_features: dict[str, str] | None) -> dict[str, object]:
    return {
        "model": None,
        "model_name": "test",
        "feature_columns": ["review_score"],
        "threshold": 0.5,
        "page_model_hyperparameters": {"c1": 0.1, "c2": 0.1, "tfidf_max_features": 10},
        "summary_thresholds": {},
        "typesafe_features": typesafe_features,
    }


def _classifier(typesafe_features: dict[str, str] | None) -> ClassifierInference:
    return cast(ClassifierInference, cast(object, SimpleNamespace(typesafe_features=typesafe_features)))


class ReviewModelTypeSafeCheckTests(unittest.TestCase):
    def _load(
        self,
        review_typesafe: dict[str, str] | None,
        classifier: ClassifierInference | None,
    ) -> ReviewModelInference:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "review.joblib"
            _ = joblib.dump(_review_artifact(review_typesafe), path)
            return ReviewModelInference(model_path=str(path), page_classifier=classifier)

    def test_matching_typesafe_features_load(self) -> None:
        classifier = _classifier(dict(TYPESAFE))
        review = self._load(dict(TYPESAFE), classifier)
        self.assertIs(review.page_classifier, classifier)

    def test_both_without_typesafe_features_load(self) -> None:
        review = self._load(None, _classifier(None))
        self.assertIsNone(review.typesafe_features)

    def test_no_page_classifier_skips_the_check(self) -> None:
        review = self._load(dict(TYPESAFE), None)
        self.assertIsNone(review.page_classifier)

    def test_mismatched_typesafe_features_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "different TypeSafe features"):
            _ = self._load(dict(TYPESAFE), _classifier({"model": "jev-1.12.0", "prompt_version": "v3"}))
        with self.assertRaisesRegex(ValueError, "different TypeSafe features"):
            _ = self._load(None, _classifier(dict(TYPESAFE)))


if __name__ == "__main__":
    _ = unittest.main()
