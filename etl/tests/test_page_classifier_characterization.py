"""Characterization tests for the production page classifier and review model paths.

They pin the current output of `ClassifierInference.classify`, the review summary and frame,
`ReviewModelInference.predict_from_summaries` and `extract_page_features` on small synthetic
agreements. The models are fitted here on synthetic text; no real model file is loaded and the
TypeSafe call is replaced by a fake. Expected values live in
`fixtures/page_classifier_characterization.json`.
"""
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false

from __future__ import annotations

import json
import os
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import cast
from unittest import mock

import joblib
import numpy as np
import pandas as pd
import sklearn_crfsuite
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from etl.models.page_classifier_revamp import inference as inference_module
from etl.models.page_classifier_revamp.decoding import monotonic_transition_overrides
from etl.models.page_classifier_revamp.features import (
    build_feature_sequences,
    extract_page_features,
    fit_tfidf_vectorizer,
)
from etl.models.page_classifier_revamp.inference import (
    ClassifierInference,
    ClassifierPrediction,
    ReviewModelInference,
    build_agreement_review_summary,
    review_summaries_to_frame,
)
from etl.models.page_classifier_revamp.page_types import PAGE_LABELS, AgreementDocument
from etl.models.page_classifier_revamp.postprocess import default_postprocess_parameters
from etl.models.page_classifier_revamp.typesafe_judgments import (
    PageJudgment,
    append_typesafe_features,
    typesafe_artifact_metadata,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "page_classifier_characterization.json"
DIGITS = 6

COVER = "AGREEMENT AND PLAN OF MERGER by and among Alpha Corp, Beta Inc and Gamma LLC dated as of March 1"
TOC = (
    "TABLE OF CONTENTS\nARTICLE I DEFINITIONS ........ 1\nSection 1.1 Certain Definitions ........ 2\n"
    "ARTICLE II THE MERGER ........ 5\nSection 2.1 The Merger ........ 6\nExhibit A Form of Voting Agreement"
)
BODY_FIRST = (
    "This AGREEMENT AND PLAN OF MERGER is entered into by and among the parties. ARTICLE I DEFINITIONS\n"
    'Section 1.1 Certain Definitions. "Affiliate" means any person that controls. "Company" means Alpha.'
)
BODY_MIDDLE = (
    "ARTICLE II THE MERGER\nSection 2.1 The Merger. Upon the terms and subject to the conditions, "
    "Merger Sub shall be merged with and into the Company. Section 2.2 Closing. The closing shall occur."
)
BODY_LAST = (
    "Section 9.12 Counterparts. This Agreement may be executed in counterparts. Section 9.13 Specific "
    "Performance. The parties agree that irreparable damage would occur. [Signature page follows]"
)
SIG = (
    "IN WITNESS WHEREOF, the parties have caused this Agreement to be executed as of the date first "
    "written above.\nALPHA CORP\nBy: /s/ Jane Doe\nName: Jane Doe\nTitle: Chief Executive Officer"
)
SIG_CONTINUED = (
    "BETA INC\nBy: /s/ John Roe\nName: John Roe\nTitle: President\n"
    "[Signature Page to Agreement and Plan of Merger]"
)
EXHIBIT_START = (
    "EXHIBIT A\nFORM OF VOTING AGREEMENT\nThis Voting Agreement is entered into by the stockholder "
    "listed on Schedule A. ANNEX I"
)
EXHIBIT_BODY = (
    "Section 1. Agreement to Vote. The stockholder agrees to vote all shares in favor of the merger. "
    "Section 2. Transfer Restrictions. The stockholder shall not transfer any shares."
)
SCHEDULE = "SCHEDULE 1.1\nList of Omitted Schedules\nSchedule 3.2 Capitalization\nSchedule 4.5 Litigation"

TRAIN_DOCUMENTS = [
    AgreementDocument(
        agreement_uuid="train-a",
        page_texts=[COVER, TOC, BODY_FIRST, BODY_MIDDLE, BODY_LAST, SIG, SIG_CONTINUED, EXHIBIT_START, EXHIBIT_BODY],
        labels=["front_matter", "toc", "body", "body", "body", "sig", "sig", "back_matter", "back_matter"],
    ),
    AgreementDocument(
        agreement_uuid="train-b",
        page_texts=[COVER, BODY_FIRST, BODY_MIDDLE, BODY_MIDDLE, BODY_LAST, SIG, SCHEDULE],
        labels=["front_matter", "body", "body", "body", "body", "sig", "back_matter"],
    ),
    AgreementDocument(
        agreement_uuid="train-c",
        page_texts=[TOC, BODY_FIRST, BODY_MIDDLE, BODY_LAST, SIG, SIG_CONTINUED, EXHIBIT_START, SCHEDULE],
        labels=["toc", "body", "body", "body", "sig", "sig", "back_matter", "back_matter"],
    ),
    AgreementDocument(
        agreement_uuid="train-d",
        page_texts=[COVER, EXHIBIT_START, EXHIBIT_BODY, EXHIBIT_BODY, SCHEDULE],
        labels=["front_matter", "back_matter", "back_matter", "back_matter", "back_matter"],
    ),
]

# Inference agreements. Each page is (agreement_uuid, order, text). In "test-u" the CRF starts
# back matter early on body-like pages, so postprocessing relabels them body.
INFERENCE_PAGES: list[tuple[str, int, str]] = [
    ("test-x", 0, COVER),
    ("test-x", 1, TOC),
    ("test-x", 2, BODY_FIRST),
    ("test-x", 3, BODY_MIDDLE),
    ("test-x", 4, BODY_LAST),
    ("test-x", 5, SIG),
    ("test-x", 6, EXHIBIT_START),
    ("test-y", 0, BODY_FIRST),
    ("test-y", 1, BODY_MIDDLE),
    ("test-y", 2, SIG),
    ("test-y", 3, SIG_CONTINUED),
    ("test-y", 4, SCHEDULE),
    ("test-z", 0, COVER),
    ("test-z", 1, BODY_FIRST),
    ("test-z", 2, BODY_LAST),
    ("test-z", 3, SIG),
    ("test-z", 4, EXHIBIT_START),
    ("test-z", 5, BODY_MIDDLE),
    ("test-z", 6, EXHIBIT_BODY),
    ("test-z", 7, BODY_MIDDLE),
    ("test-v", 0, COVER),
    ("test-v", 1, EXHIBIT_START),
    ("test-v", 2, BODY_MIDDLE),
    ("test-v", 3, BODY_MIDDLE),
    ("test-v", 4, BODY_MIDDLE),
    ("test-v", 5, BODY_LAST),
    ("test-v", 6, SIG),
    ("test-w", 0, BODY_FIRST),
    ("test-w", 1, BODY_MIDDLE),
    ("test-w", 2, BODY_LAST),
    ("test-w", 3, SIG),
    ("test-w", 4, EXHIBIT_START),
    ("test-w", 5, EXHIBIT_BODY),
    ("test-u", 0, COVER),
    ("test-u", 1, EXHIBIT_START),
    ("test-u", 2, EXHIBIT_BODY),
    ("test-u", 3, EXHIBIT_BODY),
    ("test-u", 4, EXHIBIT_BODY),
    ("test-u", 5, EXHIBIT_BODY),
    ("test-t", 0, COVER),
    ("test-t", 1, BODY_FIRST),
    ("test-t", 2, BODY_MIDDLE),
    ("test-t", 3, BODY_MIDDLE),
    ("test-t", 4, BODY_LAST),
    ("test-t", 5, BODY_MIDDLE),
    ("test-t", 6, BODY_MIDDLE),
    ("test-t", 7, BODY_MIDDLE),
    ("test-t", 8, SIG),
    ("test-t", 9, SCHEDULE),
]
# TypeSafe sees no signature or attachment in "test-w", so the back-matter guard must act.
NO_EVIDENCE_AGREEMENTS = frozenset({"test-w"})
_SIG_PART = {label: 0.9 if label == "sig" else 0.05 for label in PAGE_LABELS}
_BACK_PART = {label: 0.8 if label == "back_matter" else 0.05 for label in PAGE_LABELS}
# In "test-t" TypeSafe puts the main signature on page 5 and an attachment start on page 6, while
# the text reads as body up to the attachment's own signature page, so the body-after-attachment
# guard must act.
JUDGMENT_OVERRIDES: dict[tuple[str, int], PageJudgment] = {
    ("test-t", 5): {"part_probs": _SIG_PART, "main_sig": 0.95, "attachment_start": 0.02},
    ("test-t", 6): {"part_probs": _BACK_PART, "main_sig": 0.02, "attachment_start": 0.9},
    ("test-t", 7): {"part_probs": _BACK_PART, "main_sig": 0.02, "attachment_start": 0.05},
    ("test-t", 8): {"part_probs": _BACK_PART, "main_sig": 0.02, "attachment_start": 0.05},
}
# A fixed shuffle of the rows above; the order column still holds each page's position.
SHUFFLED_ROW_ORDER = [
    17, 4, 24, 13, 46, 22, 10, 8, 3, 42, 26, 15, 45, 21, 33, 7, 36, 18, 1, 31, 16, 0, 25, 39, 27, 38,
    23, 20, 14, 41, 34, 2, 5, 9, 19, 44, 6, 40, 30, 43, 11, 12, 37, 32, 47, 29, 35, 28,
]


def fake_judgment(text: str, *, no_evidence: bool = False) -> PageJudgment:
    part = {label: 0.05 for label in PAGE_LABELS}
    if no_evidence:
        part["body"] = 0.8
        return {"part_probs": part, "main_sig": 0.02, "attachment_start": 0.03}
    if text == COVER:
        part["front_matter"] = 0.8
    elif text == TOC:
        part["toc"] = 0.8
    elif text in {SIG, SIG_CONTINUED}:
        part["sig"] = 0.8
    elif text in {EXHIBIT_START, EXHIBIT_BODY, SCHEDULE}:
        part["back_matter"] = 0.8
    else:
        part["body"] = 0.8
    return {
        "part_probs": part,
        "main_sig": 0.95 if text in {SIG, SIG_CONTINUED} else 0.02,
        "attachment_start": 0.9 if text in {EXHIBIT_START, SCHEDULE} else 0.03,
    }


def fake_fetch_page_judgments(
    documents: list[AgreementDocument], *, cache_path: object = None
) -> list[list[PageJudgment]]:
    _ = cache_path
    return [
        [
            JUDGMENT_OVERRIDES.get(
                (document.agreement_uuid, page_index),
                fake_judgment(text, no_evidence=document.agreement_uuid in NO_EVIDENCE_AGREEMENTS),
            )
            for page_index, text in enumerate(document.page_texts)
        ]
        for document in documents
    ]


def _identity_guard(
    crf_model: object,
    feature_sequence: object,
    judgments: object,
    transition_overrides: object,
    labels: list[str],
    marginals: list[dict[str, float]],
    modified_mask: list[bool],
    **_: object,
) -> tuple[list[str], list[dict[str, float]], list[bool]]:
    return labels, marginals, modified_mask


def _fit_crf_artifact(*, typesafe: bool) -> dict[str, object]:
    vectorizer = fit_tfidf_vectorizer(
        [text for document in TRAIN_DOCUMENTS for text in document.page_texts],
        max_features=40,
    )
    sequences = build_feature_sequences(TRAIN_DOCUMENTS, vectorizer)
    if typesafe:
        sequences = append_typesafe_features(sequences, fake_fetch_page_judgments(TRAIN_DOCUMENTS))
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.05,
        c2=0.05,
        max_iterations=60,
        all_possible_transitions=True,
    )
    _ = crf.fit(sequences, [document.labels for document in TRAIN_DOCUMENTS])
    return {
        "crf_model": crf,
        "vectorizer": vectorizer,
        "labels": PAGE_LABELS,
        "overwritten_transitions": monotonic_transition_overrides(),
        "postprocess_parameters": {
            "early_back_relative_page_max": 0.45,
            "back_window_size": 16,
            "body_like_min_ratio": 0.40,
            "annex_entry_max_ratio": 0.20,
            "late_back_trigger_relative_page": 0.75,
        },
        "typesafe_features": typesafe_artifact_metadata() if typesafe else None,
    }


def _load_classifier(artifact: dict[str, object], directory: Path) -> ClassifierInference:
    path = directory / "crf.joblib"
    _ = joblib.dump(artifact, path)
    return ClassifierInference(model_path=str(path))


def _inference_frame() -> pd.DataFrame:
    rows = [INFERENCE_PAGES[index] for index in SHUFFLED_ROW_ORDER]
    return pd.DataFrame(
        {
            "agreement_uuid": [row[0] for row in rows],
            "order": [row[1] for row in rows],
            "text": [row[2] for row in rows],
            "page_uuid": [f"{row[0]}-{row[1]}" for row in rows],
        }
    )


def _round(value: float) -> float:
    return round(float(value), DIGITS)


def _prediction_rows(frame: pd.DataFrame, predictions: list[ClassifierPrediction]) -> list[dict[str, object]]:
    return [
        {
            "page_uuid": str(page_uuid),
            "pred_class": prediction["pred_class"],
            "pred_probs": {label: _round(cast(float, prob)) for label, prob in prediction["pred_probs"].items()},
            "postprocess_modified": prediction["postprocess_modified"],
        }
        for page_uuid, prediction in zip(frame["page_uuid"].tolist(), predictions, strict=True)
    ]


def _summaries(frame: pd.DataFrame, predictions: list[ClassifierPrediction]) -> list[dict[str, object]]:
    by_agreement: dict[str, list[tuple[int, ClassifierPrediction]]] = {}
    for agreement_uuid, order, prediction in zip(
        frame["agreement_uuid"].tolist(), frame["order"].tolist(), predictions, strict=True
    ):
        by_agreement.setdefault(str(agreement_uuid), []).append((int(order), prediction))
    summaries = []
    for agreement_uuid in sorted(by_agreement):
        ordered = [prediction for _, prediction in sorted(by_agreement[agreement_uuid], key=lambda item: item[0])]
        summaries.append(
            build_agreement_review_summary(
                agreement_uuid,
                [prediction["pred_class"] for prediction in ordered],
                [cast(dict[str, float], dict(prediction["pred_probs"])) for prediction in ordered],
            )
        )
    return cast(list[dict[str, object]], summaries)


def _rounded_record(record: Mapping[str, object]) -> dict[str, object]:
    return {
        key: (_round(value) if isinstance(value, float) else value) for key, value in record.items()
    }


def compute_snapshot() -> dict[str, object]:
    """Run every pinned path once and return the rounded outputs."""
    frame = _inference_frame()
    snapshot: dict[str, object] = {}
    with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
        inference_module, "fetch_page_judgments", side_effect=fake_fetch_page_judgments
    ) as fetch_mock:
        plain = _load_classifier(_fit_crf_artifact(typesafe=False), Path(tmpdir))
        plain_predictions = plain.classify(frame)
        if fetch_mock.call_count != 0:
            raise AssertionError("A classifier without TypeSafe features must not fetch judgments.")
        bare_artifact = _fit_crf_artifact(typesafe=False)
        del bare_artifact["postprocess_parameters"]
        del bare_artifact["overwritten_transitions"]
        bare = _load_classifier(bare_artifact, Path(tmpdir))
        snapshot["fallback_postprocess_parameters"] = dict(bare.postprocess_parameters)
        snapshot["fallback_transition_overrides_match_default"] = (
            bare.transition_overrides == monotonic_transition_overrides()
        )
        fallback_predictions = bare.classify(frame)
        typesafe = _load_classifier(_fit_crf_artifact(typesafe=True), Path(tmpdir))
        typesafe_predictions = typesafe.classify(frame)
        with mock.patch.object(inference_module, "guard_page_sequence", side_effect=_identity_guard):
            unguarded_predictions = typesafe.classify(frame)
        snapshot["guard_changed_agreements"] = sorted(
            {
                str(agreement_uuid)
                for agreement_uuid, guarded, unguarded in zip(
                    frame["agreement_uuid"].tolist(), typesafe_predictions, unguarded_predictions, strict=True
                )
                if guarded["pred_class"] != unguarded["pred_class"]
            }
        )

        summaries = _summaries(frame, typesafe_predictions)
        review_frame = review_summaries_to_frame(cast(list[inference_module.AgreementReviewSummary], summaries))
        feature_columns = [column for column in review_frame.columns if column != "agreement_uuid"]
        review_pipeline = Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(C=1.0, max_iter=200))]
        )
        _ = review_pipeline.fit(review_frame[feature_columns], np.array([1, 0, 1, 1, 0, 1, 1]))
        review_path = Path(tmpdir) / "review.joblib"
        _ = joblib.dump(
            {
                "model": review_pipeline,
                "model_name": "characterization",
                "feature_columns": feature_columns,
                "threshold": 0.5,
                "page_model_hyperparameters": {"c1": 0.05, "c2": 0.05, "tfidf_max_features": 40},
                "summary_thresholds": {},
                "typesafe_features": typesafe_artifact_metadata(),
            },
            review_path,
        )
        review = ReviewModelInference(model_path=str(review_path), page_classifier=typesafe)
        review_predictions = review.predict_from_summaries(
            cast(list[inference_module.AgreementReviewSummary], summaries)
        )

    snapshot["plain_predictions"] = _prediction_rows(frame, plain_predictions)
    snapshot["fallback_predictions"] = _prediction_rows(frame, fallback_predictions)
    snapshot["typesafe_predictions"] = _prediction_rows(frame, typesafe_predictions)
    snapshot["review_summaries"] = [_rounded_record(summary) for summary in summaries]
    snapshot["review_frame_columns"] = [str(column) for column in review_frame.columns]
    snapshot["review_frame"] = [
        _rounded_record(cast(dict[str, object], record)) for record in review_frame.to_dict("records")
    ]
    snapshot["review_predictions"] = [
        _rounded_record(prediction) for prediction in review_predictions
    ]
    page_texts = [COVER, TOC, BODY_FIRST, BODY_LAST, SIG, EXHIBIT_START, SCHEDULE, ""]
    snapshot["page_features"] = [
        _rounded_record(
            {
                key: (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value)
                for key, value in extract_page_features(
                    page_text=text, page_number=index + 1, total_pages=len(page_texts)
                ).items()
            }
        )
        for index, text in enumerate(page_texts)
    ]
    return snapshot


class PageClassifierCharacterizationTests(unittest.TestCase):
    snapshot: dict[str, object]
    expected: dict[str, object]

    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = compute_snapshot()
        cls.expected = cast(dict[str, object], json.loads(FIXTURE_PATH.read_text(encoding="utf-8")))

    def test_plain_classifier_output_is_unchanged(self) -> None:
        self.assertEqual(self.snapshot["plain_predictions"], self.expected["plain_predictions"])

    def test_artifact_without_decode_settings_falls_back_to_defaults(self) -> None:
        self.assertEqual(
            self.snapshot["fallback_postprocess_parameters"],
            {
                "early_back_relative_page_max": 0.45,
                "back_window_size": 16,
                "body_like_min_ratio": 0.40,
                "annex_entry_max_ratio": 0.20,
                "late_back_trigger_relative_page": 0.75,
            },
        )
        self.assertTrue(self.snapshot["fallback_transition_overrides_match_default"])
        self.assertEqual(self.snapshot["fallback_predictions"], self.expected["fallback_predictions"])

    def test_typesafe_classifier_output_is_unchanged(self) -> None:
        self.assertEqual(self.snapshot["typesafe_predictions"], self.expected["typesafe_predictions"])

    def test_inputs_exercise_postprocessing_and_guards(self) -> None:
        rows = cast(list[dict[str, object]], self.snapshot["plain_predictions"])
        self.assertTrue(any(row["postprocess_modified"] for row in rows))
        # test-w needs the back-matter-start guard; test-t needs the body-after-attachment guard.
        changed = cast(list[str], self.snapshot["guard_changed_agreements"])
        self.assertIn("test-t", changed)
        self.assertIn("test-w", changed)

    def test_output_keeps_input_row_order(self) -> None:
        rows = cast(list[dict[str, object]], self.snapshot["typesafe_predictions"])
        self.assertEqual(
            [row["page_uuid"] for row in rows],
            _inference_frame()["page_uuid"].tolist(),
        )

    def test_review_summaries_are_unchanged(self) -> None:
        self.assertEqual(self.snapshot["review_summaries"], self.expected["review_summaries"])

    def test_review_frame_columns_and_values_are_unchanged(self) -> None:
        self.assertEqual(self.snapshot["review_frame_columns"], self.expected["review_frame_columns"])
        self.assertEqual(self.snapshot["review_frame"], self.expected["review_frame"])

    def test_review_predictions_are_unchanged(self) -> None:
        self.assertEqual(self.snapshot["review_predictions"], self.expected["review_predictions"])

    def test_page_features_are_unchanged(self) -> None:
        self.assertEqual(self.snapshot["page_features"], self.expected["page_features"])


class TypesafeCachePathWiringTests(unittest.TestCase):
    def test_classify_passes_the_cache_path_from_the_environment(self) -> None:
        cache_paths: list[object] = []

        def recording_fetch(
            documents: list[AgreementDocument], *, cache_path: object = None
        ) -> list[list[PageJudgment]]:
            cache_paths.append(cache_path)
            return fake_fetch_page_judgments(documents)

        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            inference_module, "fetch_page_judgments", side_effect=recording_fetch
        ), mock.patch.dict(os.environ, {"TYPESAFE_JUDGMENT_CACHE_PATH": f"{tmpdir}/judgments.jsonl"}):
            classifier = _load_classifier(_fit_crf_artifact(typesafe=True), Path(tmpdir))
            _ = classifier.classify(_inference_frame())

            self.assertEqual(cache_paths, [Path(tmpdir) / "judgments.jsonl"])


class DecodeSettingsTests(unittest.TestCase):
    """An absent decode setting falls back to the default; a malformed one stops the load."""

    def test_absent_settings_use_the_defaults_with_a_warning(self) -> None:
        with self.assertLogs(inference_module.logger, level="WARNING") as logs:
            overrides = inference_module._coerce_transition_overrides(None)
            parameters = inference_module._coerce_postprocess_parameters(None)

        self.assertEqual(overrides, monotonic_transition_overrides())
        self.assertEqual(parameters, default_postprocess_parameters())
        self.assertEqual(len(logs.records), 2)

    def test_good_settings_are_read_as_stored(self) -> None:
        stored_overrides = {("body", "toc"): -50.0}
        stored_parameters = dict(default_postprocess_parameters(), back_window_size=9)

        self.assertEqual(inference_module._coerce_transition_overrides(stored_overrides), stored_overrides)
        self.assertEqual(inference_module._coerce_postprocess_parameters(stored_parameters), stored_parameters)

    def test_malformed_transition_overrides_raise(self) -> None:
        for value in ({}, [("body", "toc")], {"body->toc": -50.0}, {("body",): -50.0}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _ = inference_module._coerce_transition_overrides(value)

    def test_malformed_postprocess_parameters_raise(self) -> None:
        partial = dict(default_postprocess_parameters())
        del partial["back_window_size"]
        for value in ("defaults", [], partial):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _ = inference_module._coerce_postprocess_parameters(value)


if __name__ == "__main__":
    _ = unittest.main()
