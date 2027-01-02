"""Characterization tests for `ExhibitClassifier` scoring.

The classifier is fitted here on synthetic text, saved and loaded again, and its scores on fixed
probe texts are pinned. No real model file is loaded. Expected values were produced by the code
as of this test's first commit.
"""

from __future__ import annotations

import tempfile
import unittest
import warnings
from pathlib import Path

from etl.models.exhibit_classifier.exhibit_classifier import ExhibitClassifier

DIGITS = 6

POSITIVES = [
    "agreement and plan of merger effective time surviving corporation stockholder approval",
    "merger agreement acquisition closing conditions merger consideration effective time",
    "asset purchase agreement acquisition consideration board of directors",
    "stock purchase agreement acquisition closing representations and warranties",
    "agreement and plan of merger antitrust clearance hsr act",
    "merger agreement merger consideration effective time board recommendation",
]
NEGATIVES = [
    "license agreement consulting services employment terms and compensation",
    "credit agreement loan agreement promissory note and collateral",
    "termination agreement cooperation agreement services agreement",
    "supply agreement lease agreement consulting agreement fees",
    "employment agreement compensation benefits and consulting obligations",
    "loan agreement credit agreement and promissory note",
]
PROBES = [
    "AGREEMENT AND PLAN OF MERGER among Alpha, Beta and Gamma. The merger consideration is payable at the effective time.",
    "VOTING AGREEMENT. The stockholder agrees to vote in favor of the merger.",
    "CREDIT AGREEMENT dated as of June 1 among the borrower, the lenders and the administrative agent.",
    "STOCK PURCHASE AGREEMENT. The buyer shall acquire all shares at the closing for the purchase price.",
    "employment agreement",
    "",
]

EXPECTED_PROBABILITIES = [0.93339, 0.783163, 0.284574, 0.873854, 0.221751, 0.01496]
EXPECTED_SHORT_BLOCKED = [0.93339, 0.0, 0.284574, 0.873854, 0.0, 0.0]


def _fit(*, min_chars_hard_negative: int) -> ExhibitClassifier:
    classifier = ExhibitClassifier(
        max_features=256,
        char_max_features=256,
        min_chars_hard_negative=min_chars_hard_negative,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = classifier.fit(POSITIVES + NEGATIVES, labels=[1] * len(POSITIVES) + [0] * len(NEGATIVES))
    return classifier


def _save_and_load(classifier: ExhibitClassifier) -> ExhibitClassifier:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "exhibit.joblib"
        classifier.save(path)
        return ExhibitClassifier.load(path)


class ExhibitClassifierCharacterizationTests(unittest.TestCase):
    def test_batch_scores_are_unchanged_after_save_and_load(self) -> None:
        loaded = _save_and_load(_fit(min_chars_hard_negative=0))
        probabilities = [round(value, DIGITS) for value in loaded.predict_proba_batch(PROBES)]
        self.assertEqual(probabilities, EXPECTED_PROBABILITIES)

    def test_single_scores_match_batch_scores(self) -> None:
        classifier = _fit(min_chars_hard_negative=0)
        batch = classifier.predict_proba_batch(PROBES)
        for text, batch_probability in zip(PROBES, batch, strict=True):
            self.assertAlmostEqual(classifier.predict_proba(text), batch_probability, places=9)

    def test_short_texts_score_zero_and_keep_their_positions(self) -> None:
        classifier = _fit(min_chars_hard_negative=0)
        classifier.min_chars_hard_negative = 80
        probabilities = [round(value, DIGITS) for value in classifier.predict_proba_batch(PROBES)]
        self.assertEqual(probabilities, EXPECTED_SHORT_BLOCKED)
        self.assertEqual(
            classifier.predict_batch(PROBES, threshold=0.0),
            [len(text) >= 80 for text in PROBES],
        )


if __name__ == "__main__":
    _ = unittest.main()
