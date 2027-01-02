import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest import mock

import joblib

from etl.defs import resources
from etl.models.page_classifier_revamp.inference import ClassifierInference, ReviewModelInference
from etl.models.page_classifier_revamp.review_model import _build_review_model_candidates  # pyright: ignore[reportPrivateUsage]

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

    def test_attach_later_checks_typesafe_features(self) -> None:
        review = self._load(dict(TYPESAFE), None)
        with self.assertRaisesRegex(ValueError, "different TypeSafe features"):
            review.attach_page_classifier(_classifier(None))
        self.assertIsNone(review.page_classifier)
        classifier = _classifier(dict(TYPESAFE))
        review.attach_page_classifier(classifier)
        self.assertIs(review.page_classifier, classifier)

    def test_resource_attaches_a_late_page_classifier_through_the_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "review.joblib"
            _ = joblib.dump(_review_artifact(dict(TYPESAFE)), path)
            with mock.patch.object(resources, "CLASSIFIER_REVIEW_MODEL_PATH", str(path)):
                resource = resources.ReviewModel()
                review = resource.model()
                with self.assertRaisesRegex(ValueError, "different TypeSafe features"):
                    _ = resource.model(page_classifier=_classifier(None))
                classifier = _classifier(dict(TYPESAFE))
                self.assertIs(resource.model(page_classifier=classifier), review)
                self.assertIs(review.page_classifier, classifier)

    def test_mismatched_typesafe_features_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "different TypeSafe features"):
            _ = self._load(dict(TYPESAFE), _classifier({"model": "jev-1.12.0", "prompt_version": "v3"}))
        with self.assertRaisesRegex(ValueError, "different TypeSafe features"):
            _ = self._load(None, _classifier(dict(TYPESAFE)))


EXPECTED_CANDIDATES: dict[str, dict[str, object]] = {
    "logreg_balanced_l2_c1.0": {"class_weight": "balanced", "C": 1.0},
    "logreg_balanced_l2_c0.5": {"class_weight": "balanced", "C": 0.5},
    "logreg_balanced_l2_c0.25": {"class_weight": "balanced", "C": 0.25},
    "logreg_balanced_l2_c0.15": {"class_weight": "balanced", "C": 0.15},
    "logreg_balanced_l2_c0.10": {"class_weight": "balanced", "C": 0.10},
    "logreg_balanced_l2_c0.05": {"class_weight": "balanced", "C": 0.05},
    "logreg_unweighted_l2_c1.0": {"class_weight": None, "C": 1.0},
    "logreg_unweighted_l2_c0.5": {"class_weight": None, "C": 0.5},
    "logreg_unweighted_l2_c0.25": {"class_weight": None, "C": 0.25},
    "logreg_unweighted_l2_c0.15": {"class_weight": None, "C": 0.15},
    "logreg_unweighted_l2_c0.10": {"class_weight": None, "C": 0.10},
    "logreg_unweighted_l2_c0.05": {"class_weight": None, "C": 0.05},
    "gbdt_depth2_lr0.05_n100": {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 100},
    "gbdt_depth2_lr0.10_n100": {"learning_rate": 0.10, "max_depth": 2, "n_estimators": 100},
    "gbdt_depth3_lr0.05_n150": {"learning_rate": 0.05, "max_depth": 3, "n_estimators": 150},
    "gbdt_depth3_lr0.10_n100": {"learning_rate": 0.10, "max_depth": 3, "n_estimators": 100},
}


class ReviewModelCandidateTests(unittest.TestCase):
    def test_candidate_names_and_order_are_unchanged(self) -> None:
        self.assertEqual(list(_build_review_model_candidates()), list(EXPECTED_CANDIDATES))

    def test_candidate_settings_are_unchanged(self) -> None:
        for name, pipeline in _build_review_model_candidates().items():
            scaler, estimator = (step for _, step in pipeline.steps)
            params = estimator.get_params()
            expected = EXPECTED_CANDIDATES[name]
            self.assertEqual({key: params[key] for key in expected}, expected, name)
            self.assertEqual(params["random_state"], 2718, name)
            if name.startswith("logreg"):
                self.assertEqual(params["max_iter"], 5000, name)
                self.assertEqual(type(scaler).__name__, "StandardScaler", name)
            else:
                self.assertEqual((params["min_samples_leaf"], params["subsample"]), (5, 0.8), name)
                self.assertEqual(scaler, "passthrough", name)


if __name__ == "__main__":
    _ = unittest.main()
