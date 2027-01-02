# pyright: reportPrivateUsage=false, reportAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportIncompatibleMethodOverride=false, reportImplicitOverride=false, reportUnusedCallResult=false
"""Characterization tests that pin NER inference, BIOES and dataset behavior.

The expected values were produced by the code on origin/main 926f1349. They pin
behavior, not correctness: a change in any value means the NER output changed.
"""

import contextlib
import io
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import torch

import etl.models.ner.ner as ner_cli
from etl.models.ner.ner_inference import NERInference
from etl.models.ner.ner_trainer import NERTrainer
from etl.models.ner.bioes import (
    build_bioes_constraints,
    prf1_from_spans,
    prf1_from_spans_lenient,
    repair_stray_bioes,
    spans_to_tags,
    tags_to_spans,
)
from etl.models.ner.ner_classes import NERTagger, _bootstrap_entity_f1_ci
from etl.models.ner.ner_datasets import TrainDataset, ValWindowedDataset, _process_document
from etl.models.ner.ner_constants import NER_CKPT_PATH, NER_LABEL_LIST
from etl.models.ner import paths as ner_paths

LABELS = list(NER_LABEL_LIST)
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: idx for idx, label in ID2LABEL.items()}
PAD_ID, CLS_ID, SEP_ID = 0, 1, 2
NER_DIR = Path(ner_paths.__file__).resolve().parent

TEXT = (
    "ARTICLE I DEFINITIONS\n"
    "Section 1.1 Defined Terms. The following terms have meanings.\n"
    "Section 1.2 Interpretation. Words importing the singular include plural.\n"
    "12"
)
TAGGED_DOC = (
    "<article>ARTICLE I DEFINITIONS</article>\n"
    "<section>Section 1.1 Defined Terms.</section> The following terms apply.\n"
    "ARTICLE II\n"
    "<section>Section 1.2 Interpretation.</section> Words importing the singular.\n"
    "<page>12</page>"
)


class _FakeEncoding(dict[str, object]):
    def __init__(self, data: dict[str, object], word_ids: list[int | None]) -> None:
        super().__init__(data)
        self._word_ids = word_ids

    def word_ids(self, batch_index: int = 0) -> list[int | None]:
        del batch_index
        return list(self._word_ids)


class _FakeTokenizer:
    """Splits each word into 3-character subwords with deterministic ids."""

    cls_token_id: int | None = CLS_ID
    sep_token_id: int | None = SEP_ID
    pad_token_id: int | None = PAD_ID

    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    @staticmethod
    def _split(text: str) -> tuple[list[tuple[int, int]], list[int | None]]:
        offsets: list[tuple[int, int]] = []
        word_ids: list[int | None] = []
        for wid, match in enumerate(re.finditer(r"\S+", text)):
            for start in range(match.start(), match.end(), 3):
                offsets.append((start, min(start + 3, match.end())))
                word_ids.append(wid)
        return offsets, word_ids

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        return_offsets_mapping: bool = True,
        truncation: bool = False,
        add_special_tokens: bool = False,
    ) -> _FakeEncoding:
        del return_offsets_mapping, truncation, add_special_tokens
        self.seen_texts.append(text)
        offsets, word_ids = self._split(text)
        ids = [10 + sum(ord(c) for c in text[s:e]) % 50 for s, e in offsets]
        if return_tensors == "pt":
            data: dict[str, object] = {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "offset_mapping": torch.tensor(
                    [[list(o) for o in offsets]] if offsets else [[]], dtype=torch.long
                ),
            }
        else:
            data = {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "offset_mapping": offsets,
            }
        return _FakeEncoding(data, word_ids)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [f"t{i}" for i in ids]


class _FakeTagger:
    """Logits depend on token id and window position, so overlapping windows differ."""

    def __init__(self) -> None:
        trans, start, end = build_bioes_constraints(ID2LABEL)
        self.use_crf = False
        self.crf = None
        self._crf_trans = trans
        self._crf_start = start
        self._crf_end = end
        self.batch_shapes: list[tuple[int, ...]] = []

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        del attention_mask
        self.batch_shapes.append(tuple(input_ids.shape))
        length = input_ids.shape[1]
        ids = input_ids.to(torch.float32).unsqueeze(-1)
        pos = torch.arange(length, dtype=torch.float32).view(1, length, 1)
        cls = torch.arange(len(LABELS), dtype=torch.float32).view(1, 1, -1)
        logits = torch.sin(ids * 0.7 + cls * 1.3) * 3.0 + torch.cos(pos * 0.9 + cls) * 0.8
        logits[..., 0] += 1.0
        return SimpleNamespace(logits=logits)

    def decode_constrained_doc(self, emissions: torch.Tensor) -> torch.Tensor:
        return NERTagger._viterbi_constrained_doc(self, emissions)  # pyright: ignore[reportArgumentType]


def _make_inference(
    *,
    window: int = 8,
    stride: int = 4,
    window_batch_size: int = 32,
    preserve_case: bool = False,
) -> tuple[NERInference, _FakeTokenizer, _FakeTagger]:
    inference = NERInference.__new__(NERInference)
    tokenizer = _FakeTokenizer()
    tagger = _FakeTagger()
    inference.device = "cpu"
    inference.model = tagger  # pyright: ignore[reportAttributeAccessIssue]
    inference.tokenizer = tokenizer  # pyright: ignore[reportAttributeAccessIssue]
    inference.id2label = dict(ID2LABEL)
    inference.label2id = dict(LABEL2ID)
    inference.label_list = list(LABELS)
    inference.C = len(LABELS)
    inference.review_threshold = 0.5
    inference.window_batch_size = window_batch_size
    inference.window = window
    inference.stride = stride
    inference.preserve_case = preserve_case
    return inference, tokenizer, tagger


def _rounded(value: object) -> object:
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in cast(dict[str, object], value).items()}
    if isinstance(value, list):
        return [_rounded(v) for v in cast(list[object], value)]
    return value


def _label_summary(result: dict[str, object]) -> dict[str, object]:
    token_probs = cast(list[dict[str, object]], result.get("token_probs", []))
    return {
        "tagged": result["tagged"],
        "low_count": result["low_count"],
        "spans": _rounded(result["spans"]),
        "tokens": _rounded(result["tokens"]),
        "token_probs_pred": [tp["pred_class"] for tp in token_probs],
        "token_probs_conf": [round(cast(float, tp["confidence"]), 5) for tp in token_probs],
        "token_probs_sum": [
            round(sum(cast(dict[str, float], tp["probs"]).values()), 5) for tp in token_probs
        ],
    }


EXPECTED_LABEL = {'tagged': '<section>ARTICLE I</section> <article>DEFINITIONS\nSection</article> <page>1.1 Defined Terms. The following terms</page> have <section>meanings.\nSection</section> 1.2 <article>Interpretation. Words</article> <section>importing the</section> <article>singular include</article> <section>plural.\n12</section>', 'low_count': 20, 'spans': [{'entity': 'section', 'avg_confidence': 0.33414, 'start_char': 0, 'end_char': 7}, {'entity': 'section', 'avg_confidence': 0.49424, 'start_char': 8, 'end_char': 9}, {'entity': 'article', 'avg_confidence': 0.3203, 'start_char': 10, 'end_char': 21}, {'entity': 'article', 'avg_confidence': 0.45308, 'start_char': 22, 'end_char': 29}, {'entity': 'page', 'avg_confidence': 0.36094, 'start_char': 30, 'end_char': 33}, {'entity': 'page', 'avg_confidence': 0.35906, 'start_char': 34, 'end_char': 62}, {'entity': 'page', 'avg_confidence': 0.401, 'start_char': 63, 'end_char': 68}, {'entity': 'o', 'avg_confidence': 0.45892, 'start_char': 69, 'end_char': 73}, {'entity': 'section', 'avg_confidence': 0.30316, 'start_char': 74, 'end_char': 83}, {'entity': 'section', 'avg_confidence': 0.45308, 'start_char': 84, 'end_char': 91}, {'entity': 'o', 'avg_confidence': 0.27135, 'start_char': 92, 'end_char': 95}, {'entity': 'article', 'avg_confidence': 0.43872, 'start_char': 96, 'end_char': 111}, {'entity': 'article', 'avg_confidence': 0.39551, 'start_char': 112, 'end_char': 117}, {'entity': 'section', 'avg_confidence': 0.36771, 'start_char': 118, 'end_char': 127}, {'entity': 'section', 'avg_confidence': 0.39462, 'start_char': 128, 'end_char': 131}, {'entity': 'article', 'avg_confidence': 0.39494, 'start_char': 132, 'end_char': 140}, {'entity': 'article', 'avg_confidence': 0.39933, 'start_char': 141, 'end_char': 148}], 'tokens': [{'i': 0, 'token': 'ARTICLE', 'start': 0, 'end': 7, 'entity': 'section', 'confidence': 0.33414}, {'i': 1, 'token': 'I', 'start': 8, 'end': 9, 'entity': 'section', 'confidence': 0.49424}, {'i': 2, 'token': 'DEFINITIONS', 'start': 10, 'end': 21, 'entity': 'article', 'confidence': 0.3203}, {'i': 3, 'token': 'Section', 'start': 22, 'end': 29, 'entity': 'article', 'confidence': 0.45308}, {'i': 4, 'token': '1.1', 'start': 30, 'end': 33, 'entity': 'page', 'confidence': 0.36094}, {'i': 5, 'token': 'Defined', 'start': 34, 'end': 41, 'entity': 'page', 'confidence': 0.3203}, {'i': 6, 'token': 'Terms.', 'start': 42, 'end': 48, 'entity': 'page', 'confidence': 0.36189}, {'i': 7, 'token': 'The', 'start': 49, 'end': 52, 'entity': 'page', 'confidence': 0.35944}, {'i': 8, 'token': 'following', 'start': 53, 'end': 62, 'entity': 'page', 'confidence': 0.39462}, {'i': 9, 'token': 'terms', 'start': 63, 'end': 68, 'entity': 'page', 'confidence': 0.401}, {'i': 10, 'token': 'have', 'start': 69, 'end': 73, 'entity': 'o', 'confidence': 0.45892}, {'i': 11, 'token': 'meanings.', 'start': 74, 'end': 83, 'entity': 'section', 'confidence': 0.30316}, {'i': 12, 'token': 'Section', 'start': 84, 'end': 91, 'entity': 'section', 'confidence': 0.45308}, {'i': 13, 'token': '1.2', 'start': 92, 'end': 95, 'entity': 'o', 'confidence': 0.27135}, {'i': 14, 'token': 'Interpretation.', 'start': 96, 'end': 111, 'entity': 'article', 'confidence': 0.43872}, {'i': 15, 'token': 'Words', 'start': 112, 'end': 117, 'entity': 'article', 'confidence': 0.39551}, {'i': 16, 'token': 'importing', 'start': 118, 'end': 127, 'entity': 'section', 'confidence': 0.36771}, {'i': 17, 'token': 'the', 'start': 128, 'end': 131, 'entity': 'section', 'confidence': 0.39462}, {'i': 18, 'token': 'singular', 'start': 132, 'end': 140, 'entity': 'article', 'confidence': 0.39494}, {'i': 19, 'token': 'include', 'start': 141, 'end': 148, 'entity': 'article', 'confidence': 0.39933}], 'token_probs_pred': ['B-SECTION', 'E-SECTION', 'B-ARTICLE', 'E-ARTICLE', 'B-PAGE', 'I-PAGE', 'I-PAGE', 'I-PAGE', 'I-PAGE', 'E-PAGE', 'O', 'B-SECTION', 'E-SECTION', 'O', 'B-ARTICLE', 'E-ARTICLE', 'B-SECTION', 'E-SECTION', 'B-ARTICLE', 'E-ARTICLE', 'B-SECTION', 'E-SECTION'], 'token_probs_conf': [0.33414, 0.49424, 0.3203, 0.45308, 0.36094, 0.3203, 0.36189, 0.35944, 0.39462, 0.401, 0.45892, 0.30316, 0.45308, 0.27135, 0.43872, 0.39551, 0.36771, 0.39462, 0.39494, 0.39933, 0.55778, 0.54892], 'token_probs_sum': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}
EXPECTED_BATCH_SHAPES = [(13, 10)]
EXPECTED_SMALL_BATCH_SHAPES = [(2, 10), (2, 10), (2, 10), (2, 10), (2, 10), (2, 10), (1, 7)]
EXPECTED_REPAIR_IDS = [[1, 3, 0, 1], [0, 4, 6, 1, 3], [1, 4, 6, 0], [7, 9, 10, 0, 7], [1, 2, 3, 1, 3]]
EXPECTED_TOKEN_SPANS = (7, [{'entity': 'section', 'avg_confidence': 0.4, 'start_char': 0, 'end_char': 3}, {'entity': 'section', 'avg_confidence': 0.3, 'start_char': 4, 'end_char': 7}, {'entity': 'o', 'avg_confidence': 0.15, 'start_char': 10, 'end_char': 15}, {'entity': 'article', 'avg_confidence': 0.45, 'start_char': 16, 'end_char': 20}, {'entity': 'article', 'avg_confidence': 0.49, 'start_char': 21, 'end_char': 25}, {'entity': 'page', 'avg_confidence': 0.2, 'start_char': 0, 'end_char': 0}])
EXPECTED_REPAIR_BIOES = [['B-SECTION', 'E-SECTION', 'O'], ['B-ARTICLE', 'O', 'B-PAGE'], ['B-SECTION', 'I-SECTION', 'B-ARTICLE', 'I-ARTICLE'], ['B-SECTION', 'S-PAGE', 'B-PAGE', 'O', 'B-PAGE'], ['B-SECTION', 'B-ARTICLE', 'E-ARTICLE', 'X-FOO']]
EXPECTED_BOOTSTRAP = {'n_docs': 3, 'n_bootstrap': 50, 'ci_level': 0.95, 'micro': {'f1_lo': 0.28571, 'f1_hi': 0.85714}, 'per_type': {'ARTICLE': {'f1_lo': 0.0, 'f1_hi': 0.0}, 'PAGE': {'f1_lo': 0.0, 'f1_hi': 1.0}, 'SECTION': {'f1_lo': 0.0, 'f1_hi': 1.0}}}
EXPECTED_CONSTRAINT_SUMS = (37, 5, 5)
EXPECTED_PROCESS_DOCUMENT = ('ARTICLE I DEFINITIONS\nSection 1.1 Defined Terms. The following terms apply.\nARTICLE II\nSection 1.2 Interpretation. Words importing the singular.\n12', [4, -100, -100, 5, 6, -100, -100, -100, 1, -100, -100, 2, 2, -100, -100, 3, -100, 0, 0, -100, -100, 0, -100, 0, -100, 0, -100, -100, 0, 1, -100, -100, 2, 3, -100, -100, -100, -100, 0, -100, 0, -100, -100, 0, 0, -100, -100, 10], [0, 3, 4, 8, 11, 12, 15, 17, 18, 21, 23, 25, 28, 29, 32, 33, 38, 40, 43, 44, 47])
EXPECTED_VAL_WINDOWS = [(0, 0, [1, 37, 22, 11, 15, 13, 30, 42, 35, 25, 42, 2], [-100, 4, -100, -100, 5, 6, -100, -100, -100, 1, -100, -100], [(0, 0), (0, 3), (3, 6), (6, 7), (8, 9), (10, 13), (13, 16), (16, 19), (19, 21), (22, 25), (25, 28), (0, 0)]), (0, 6, [1, 42, 35, 25, 42, 20, 54, 13, 26, 10, 41, 2], [-100, -100, -100, 1, -100, -100, 2, 2, -100, -100, 3, -100], [(0, 0), (16, 19), (19, 21), (22, 25), (25, 28), (28, 29), (30, 33), (34, 37), (37, 40), (40, 41), (42, 45), (0, 0)]), (0, 12, [1, 13, 26, 10, 41, 30, 31, 31, 48, 28, 41, 2], [-100, 2, -100, -100, 3, -100, 0, 0, -100, -100, 0, -100], [(0, 0), (34, 37), (37, 40), (40, 41), (42, 45), (45, 48), (49, 52), (53, 56), (56, 59), (59, 62), (63, 66), (0, 0)]), (0, 18, [1, 31, 48, 28, 41, 34, 31, 35, 37, 22, 11, 2], [-100, 0, -100, -100, 0, -100, 0, -100, 0, -100, -100, -100], [(0, 0), (53, 56), (56, 59), (59, 62), (63, 66), (66, 68), (69, 72), (72, 75), (76, 79), (79, 82), (82, 83), (0, 0)]), (0, 24, [1, 35, 37, 22, 11, 20, 25, 42, 20, 55, 41, 2], [-100, -100, 0, -100, -100, 0, 1, -100, -100, 2, 3, -100], [(0, 0), (72, 75), (76, 79), (79, 82), (82, 83), (84, 86), (87, 90), (90, 93), (93, 94), (95, 98), (99, 102), (0, 0)]), (0, 30, [1, 42, 20, 55, 41, 37, 41, 28, 27, 54, 25, 2], [-100, -100, -100, 2, 3, -100, -100, -100, -100, 0, -100, -100], [(0, 0), (90, 93), (93, 94), (95, 98), (99, 102), (102, 105), (105, 108), (108, 111), (111, 114), (115, 118), (118, 120), (0, 0)]), (0, 36, [1, 28, 27, 54, 25, 36, 51, 28, 31, 40, 38, 2], [-100, -100, -100, 0, -100, 0, -100, -100, 0, 0, -100, -100], [(0, 0), (108, 111), (111, 114), (115, 118), (118, 120), (121, 124), (124, 127), (127, 130), (131, 134), (135, 138), (138, 141), (0, 0)]), (0, 42, [1, 28, 31, 40, 38, 17, 59, 2], [-100, -100, 0, 0, -100, -100, 10, -100], [(0, 0), (127, 130), (131, 134), (135, 138), (138, 141), (141, 144), (145, 147), (0, 0)]), (1, 0, [1, 15, 2], [-100, 10, -100], [(0, 0), (0, 1), (0, 0)])]
EXPECTED_TRAIN_WINDOWS = [([1, 13, 30, 42, 35, 25, 42, 20, 54, 2], [-100, 6, -100, -100, -100, 1, -100, -100, 2, -100]), ([1, 25, 42, 20, 55, 41, 37, 41, 28, 2], [-100, 1, -100, -100, 2, 3, -100, -100, -100, -100]), ([1, 36, 51, 28, 31, 40, 38, 17, 59, 2], [-100, 0, -100, -100, 0, 0, -100, -100, 10, -100]), ([1, 41, 28, 27, 54, 25, 36, 51, 28, 2], [-100, -100, -100, -100, 0, -100, 0, -100, -100, -100]), ([1, 37, 22, 11, 15, 13, 30, 42, 35, 2], [-100, 4, -100, -100, 5, 6, -100, -100, -100, -100]), ([1, 37, 41, 28, 27, 54, 25, 36, 51, 2], [-100, -100, -100, -100, -100, 0, -100, 0, -100, -100]), ([1, 20, 25, 42, 20, 55, 41, 37, 41, 2], [-100, 0, 1, -100, -100, 2, 3, -100, -100, -100]), ([1, 13, 30, 42, 35, 25, 42, 20, 54, 2], [-100, 6, -100, -100, -100, 1, -100, -100, 2, -100]), ([1, 25, 42, 20, 55, 41, 37, 41, 28, 2], [-100, 1, -100, -100, 2, 3, -100, -100, -100, -100]), ([1, 36, 51, 28, 31, 40, 38, 17, 59, 2], [-100, 0, -100, -100, 0, 0, -100, -100, 10, -100]), ([1, 37, 22, 11, 15, 13, 30, 42, 35, 2], [-100, 4, -100, -100, 5, 6, -100, -100, -100, -100]), ([1, 37, 41, 28, 27, 54, 25, 36, 51, 2], [-100, -100, -100, -100, -100, 0, -100, 0, -100, -100]), ([1, 54, 13, 26, 10, 41, 30, 31, 31, 2], [-100, 2, 2, -100, -100, 3, -100, 0, 0, -100])]


class NerInferenceLabelTests(unittest.TestCase):
    def test_label_output_is_pinned(self) -> None:
        inference, tokenizer, tagger = _make_inference()

        results = inference.label([TEXT, ""], return_token_probs=True)

        self.assertEqual(len(results), 2)
        self.assertEqual(_label_summary(results[0]), EXPECTED_LABEL)
        self.assertEqual(
            results[1], {"tagged": "", "low_count": 0, "spans": [], "tokens": [], "token_probs": []}
        )
        self.assertEqual(tagger.batch_shapes, EXPECTED_BATCH_SHAPES)
        self.assertEqual(tokenizer.seen_texts[0], TEXT.lower())

    def test_window_batch_size_changes_calls_not_output(self) -> None:
        inference, _, tagger = _make_inference(window_batch_size=2)

        results = inference.label([TEXT], return_token_probs=True)

        self.assertEqual(_label_summary(results[0]), EXPECTED_LABEL)
        self.assertEqual(tagger.batch_shapes, EXPECTED_SMALL_BATCH_SHAPES)

    def test_preserve_case_sends_original_text(self) -> None:
        inference, tokenizer, _ = _make_inference(preserve_case=True)

        _ = inference.label([TEXT])

        self.assertEqual(tokenizer.seen_texts, [TEXT])

    def test_label_without_token_probs_has_four_keys(self) -> None:
        inference, _, _ = _make_inference()

        result = inference.label([TEXT])[0]

        self.assertEqual(sorted(result), ["low_count", "spans", "tagged", "tokens"])

    def test_repair_bioes_ids_is_pinned(self) -> None:
        inference, _, _ = _make_inference()
        sequences = [
            [2, 3, 0, 3],
            [0, 5, 6, 2, 3],
            [1, 5, 6, 0],
            [8, 9, 10, 0, 9],
            [1, 2, 3, 1, 3],
        ]

        repaired = [inference._repair_bioes_ids(seq) for seq in sequences]

        self.assertEqual(repaired, EXPECTED_REPAIR_IDS)

    def test_token_spans_is_pinned(self) -> None:
        inference, _, _ = _make_inference()
        preds = [1, 2, 3, 0, 0, 4, 6, 10]
        confs = [0.4, 0.3, 0.9, 0.2, 0.1, 0.45, 0.49, 0.2]
        offsets = [(0, 3), (4, 7), (8, 9), (10, 12), (13, 15), (16, 20), (21, 25), (0, 0)]

        low_count, spans = inference._token_spans(preds, confs, offsets)

        self.assertEqual((low_count, _rounded(spans)), EXPECTED_TOKEN_SPANS)


class _FakeCheckpointModel:
    def __init__(self, id2label: dict[int, str], preserve_case: bool, tokenizer: object) -> None:
        self.hparams = SimpleNamespace(
            model_name="fake/base", id2label=id2label, preserve_case=preserve_case
        )
        self.tokenizer = tokenizer
        self.model = MagicMock()
        self.devices: list[str] = []

    def to(self, device: str) -> "_FakeCheckpointModel":
        self.devices.append(device)
        return self

    def eval(self) -> "_FakeCheckpointModel":
        return self


class _FakeHFTokenizer:
    def __init__(self) -> None:
        self.pad_token_id: int | None = None
        self.cls_token_id: int | None = None
        self.sep_token_id: int | None = 5
        self.eos_token: str | None = "</s>"
        self.bos_token: str | None = None
        self.unk_token: str | None = "<unk>"
        self.pad_token: str | None = None
        self.cls_token: str | None = None
        self.sep_token: str | None = "[SEP0]"


class NerInferenceInitTests(unittest.TestCase):
    def _build(
        self,
        *,
        mps: bool,
        cuda: bool,
        label_list: list[str] | None,
    ) -> tuple[NERInference, MagicMock, _FakeCheckpointModel, _FakeHFTokenizer]:
        hf_tok = _FakeHFTokenizer()
        ckpt_model = _FakeCheckpointModel({i: lab for i, lab in ID2LABEL.items()}, True, hf_tok)
        with (
            patch("torch.backends.mps.is_available", return_value=mps),
            patch("torch.cuda.is_available", return_value=cuda),
            patch(
                "etl.models.ner.ner_inference.NERTagger.load_from_checkpoint", return_value=ckpt_model
            ) as load,
        ):
            inference = NERInference(
                ckpt_path="/fake.ckpt", label_list=label_list, review_threshold=0.8
            )
        return inference, load, ckpt_model, hf_tok

    def test_device_order_is_mps_then_cuda_then_cpu(self) -> None:
        for mps, cuda, expected in [
            (True, True, "mps"),
            (False, True, "cuda"),
            (False, False, "cpu"),
        ]:
            with self.subTest(mps=mps, cuda=cuda):
                inference, load, ckpt_model, _ = self._build(
                    mps=mps, cuda=cuda, label_list=LABELS
                )
                self.assertEqual(inference.device, expected)
                load.assert_called_once_with(
                    "/fake.ckpt", map_location=expected, local_files_only=True
                )
                self.assertEqual(ckpt_model.devices, [expected])

    def test_init_reads_labels_and_settings_from_checkpoint(self) -> None:
        inference, _, ckpt_model, hf_tok = self._build(mps=False, cuda=False, label_list=None)

        self.assertEqual(inference.label_list, LABELS)
        self.assertEqual(inference.label2id, LABEL2ID)
        self.assertEqual(inference.C, 11)
        self.assertEqual(
            (inference.review_threshold, inference.window_batch_size, inference.window, inference.stride),
            (0.8, 32, 510, 256),
        )
        self.assertTrue(inference.preserve_case)
        self.assertEqual(
            (hf_tok.pad_token, hf_tok.cls_token, hf_tok.sep_token), ("</s>", "<unk>", "[SEP0]")
        )
        ckpt_model.model.resize_token_embeddings.assert_not_called()

    def test_init_reuses_the_tokenizer_of_the_loaded_model(self) -> None:
        inference, _, ckpt_model, hf_tok = self._build(mps=False, cuda=False, label_list=None)

        self.assertIs(inference.tokenizer, hf_tok)
        ckpt_model.model.resize_token_embeddings.assert_not_called()

    def test_init_rejects_label_order_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            _ = self._build(mps=False, cuda=False, label_list=list(reversed(LABELS)))


class _StopAfterModelLoad(Exception):
    pass


class NerTaggerLoadTests(unittest.TestCase):
    def test_local_files_only_reaches_both_base_model_loads(self) -> None:
        for local_files_only in (True, False):
            with (
                self.subTest(local_files_only=local_files_only),
                patch("etl.models.ner.ner_classes.AutoTokenizer.from_pretrained") as tok,
                patch(
                    "etl.models.ner.ner_classes.AutoModelForTokenClassification.from_pretrained",
                    side_effect=_StopAfterModelLoad,
                ) as model,
            ):
                with self.assertRaises(_StopAfterModelLoad):
                    _ = NERTagger(
                        model_name="fake/base",
                        num_labels=len(LABELS),
                        id2label=dict(ID2LABEL),
                        learning_rate=1e-5,
                        weight_decay=0.0,
                        warmup_steps_pct=0.1,
                        local_files_only=local_files_only,
                    )
                self.assertEqual(tok.call_args.kwargs["local_files_only"], local_files_only)
                self.assertEqual(model.call_args.kwargs["local_files_only"], local_files_only)

    def test_class_weights_go_to_the_log_not_stdout(self) -> None:
        stdout = io.StringIO()
        with (
            patch("etl.models.ner.ner_classes.AutoTokenizer.from_pretrained"),
            patch(
                "etl.models.ner.ner_classes.AutoModelForTokenClassification.from_pretrained",
                return_value=MagicMock(),
            ),
            contextlib.redirect_stdout(stdout),
            self.assertLogs("etl.models.ner.ner_classes", level="INFO") as logs,
        ):
            _ = NERTagger(
                model_name="fake/base",
                num_labels=len(LABELS),
                id2label=dict(ID2LABEL),
                learning_rate=1e-5,
                weight_decay=0.0,
                warmup_steps_pct=0.1,
            )

        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("NER class weights: O -> 1", logs.output[0])


class NerTrainerDeviceTests(unittest.TestCase):
    def test_device_order_is_mps_then_cuda_then_cpu(self) -> None:
        for mps, cuda, expected in [
            (True, True, "mps"),
            (False, True, "cuda"),
            (False, False, "cpu"),
        ]:
            with self.subTest(mps=mps, cuda=cuda):
                with (
                    patch("torch.backends.mps.is_available", return_value=mps),
                    patch("torch.cuda.is_available", return_value=cuda),
                ):
                    trainer = NERTrainer(
                        data_path="unused.parquet",
                        model_name="fake/base",
                        label_list=LABELS,
                        num_trials=0,
                        max_epochs=1,
                        num_workers=0,
                    )
                self.assertEqual(trainer.device, expected)
                self.assertEqual(
                    trainer.trainer_precision(), "32-true" if expected == "cpu" else "bf16-mixed"
                )


class BioesHelperTests(unittest.TestCase):
    def test_repair_stray_bioes_is_pinned(self) -> None:
        cases = [
            ["I-SECTION", "E-SECTION", "O"],
            ["B-ARTICLE", "O", "E-PAGE"],
            ["B-SECTION", "I-SECTION", "B-ARTICLE", "I-ARTICLE"],
            ["E-SECTION", "S-PAGE", "I-PAGE", "O", "B-PAGE"],
            ["B-SECTION", "I-ARTICLE", "E-ARTICLE", "X-FOO"],
        ]

        self.assertEqual([repair_stray_bioes(c, LABELS) for c in cases], EXPECTED_REPAIR_BIOES)

    def test_inference_and_evaluation_repair_tags_the_same_way(self) -> None:
        inference, _, _ = _make_inference()
        for seq in ([2, 3, 0, 3], [0, 5, 6, 2, 3], [1, 5, 6, 0], [8, 9, 10, 0, 9], [3, 2, 8, 9, 6]):
            with self.subTest(seq=seq):
                tags = [ID2LABEL[i] for i in seq]
                self.assertEqual(
                    [ID2LABEL[i] for i in inference._repair_bioes_ids(seq)],
                    repair_stray_bioes(tags, LABELS),
                )

    def test_evaluation_applies_the_pipeline_repair(self) -> None:
        # The decoder returns an illegal path: the pipeline rule leaves B-SECTION open.
        path = [LABEL2ID["B-SECTION"], LABEL2ID["O"], LABEL2ID["I-PAGE"]]
        ns = SimpleNamespace(
            _tok_sum={0: torch.zeros(3, len(LABELS))},
            _tok_cnt={0: torch.ones(3)},
            _tok_gold={0: torch.tensor([LABEL2ID["S-PAGE"]] * 3)},
            _tok_offsets={0: [(0, 1), (2, 3), (4, 5)]},
            _doc_raw={0: "a b c"},
            ignore_index=-100,
            id2label=dict(ID2LABEL),
            _viterbi_constrained_doc=lambda _emissions: torch.tensor(path),
        )

        records = NERTagger.collect_eval_docs(ns)  # pyright: ignore[reportArgumentType]

        self.assertEqual(records[0]["pred_tags_raw"], ["B-SECTION", "O", "B-PAGE"])

    def test_span_round_trip(self) -> None:
        tags = ["B-SECTION", "I-SECTION", "E-SECTION", "O", "S-PAGE", "E-ARTICLE", "B-ARTICLE", "E-ARTICLE"]

        spans = tags_to_spans(tags)

        self.assertEqual(
            spans, [(0, 2, "SECTION"), (4, 4, "PAGE"), (5, 5, "ARTICLE"), (6, 7, "ARTICLE")]
        )
        self.assertEqual(
            spans_to_tags(spans, 9),
            ["B-SECTION", "I-SECTION", "E-SECTION", "O", "S-PAGE", "E-ARTICLE", "B-ARTICLE", "E-ARTICLE", "O"],
        )
        with self.assertRaises(ValueError):
            _ = spans_to_tags([(3, 9, "PAGE")], 9)

    def test_prf1_strict_and_lenient(self) -> None:
        pred = [(0, 2, "SECTION"), (4, 6, "ARTICLE"), (9, 9, "PAGE")]
        gold = [(0, 2, "SECTION"), (5, 7, "ARTICLE"), (12, 12, "PAGE"), (14, 15, "SECTION")]

        self.assertEqual(prf1_from_spans(pred, gold), (1, 2, 3))
        self.assertEqual(prf1_from_spans_lenient(pred, gold), (2, 1, 2))

    def test_bootstrap_ci_is_pinned(self) -> None:
        docs = [
            ([(0, 2, "SECTION")], [(0, 2, "SECTION")]),
            ([(0, 1, "ARTICLE")], [(0, 2, "ARTICLE")]),
            ([(3, 3, "PAGE"), (5, 6, "SECTION")], [(3, 3, "PAGE")]),
        ]

        result = _bootstrap_entity_f1_ci(docs, n_bootstrap=50, seed=3)

        self.assertEqual(_rounded(result), EXPECTED_BOOTSTRAP)
        self.assertEqual(_bootstrap_entity_f1_ci(docs[:1]), {})

    def test_constraints_are_pinned(self) -> None:
        trans, start, end = build_bioes_constraints(ID2LABEL)

        legal = (
            int((trans == 0).sum()),
            int((start == 0).sum()),
            int((end == 0).sum()),
        )
        self.assertEqual(legal, EXPECTED_CONSTRAINT_SUMS)
        self.assertEqual(float(trans[LABEL2ID["B-SECTION"], LABEL2ID["E-SECTION"]]), 0.0)
        self.assertEqual(float(trans[LABEL2ID["B-SECTION"], LABEL2ID["E-ARTICLE"]]), -1e4)


class NerDatasetTests(unittest.TestCase):
    def test_process_document_is_pinned(self) -> None:
        processed = _process_document(TAGGED_DOC, _FakeTokenizer(), LABEL2ID)  # pyright: ignore[reportArgumentType]

        summary = (
            processed["cleaned_text"],
            processed["labels"],
            processed["first_token_idx"],
        )
        self.assertEqual(summary, EXPECTED_PROCESS_DOCUMENT)

    def test_process_document_rejects_single_word_section(self) -> None:
        with self.assertRaises(ValueError):
            _ = _process_document("<section>Alone</section>", _FakeTokenizer(), LABEL2ID)  # pyright: ignore[reportArgumentType]

    def test_val_windows_are_pinned(self) -> None:
        dataset = ValWindowedDataset(
            [TAGGED_DOC, "<page>7</page>"],
            _FakeTokenizer(),  # pyright: ignore[reportArgumentType]
            LABEL2ID,
            data_collator=None,  # pyright: ignore[reportArgumentType]
            window=10,
            stride=6,
        )

        windows = [
            (ex["doc_id"], ex["window_start"], ex["input_ids"], ex["labels"], ex["offset_mapping"])
            for ex in (dataset[i] for i in range(len(dataset)))
        ]
        self.assertEqual(windows, EXPECTED_VAL_WINDOWS)

    def test_train_windows_are_pinned(self) -> None:
        dataset = TrainDataset(
            [TAGGED_DOC, TAGGED_DOC.lower()],
            _FakeTokenizer(),  # pyright: ignore[reportArgumentType]
            LABEL2ID,
            subsample_window=8,
            seed=42,
        )

        windows = [(ex["input_ids"], ex["labels"]) for ex in (dataset[i] for i in range(len(dataset)))]
        self.assertEqual(windows, EXPECTED_TRAIN_WINDOWS)


class NerPathTests(unittest.TestCase):
    def test_ner_root_is_the_ner_folder(self) -> None:
        self.assertEqual(ner_paths.REPO_ROOT, NER_DIR)
        self.assertEqual(ner_paths.MODEL_DIR, NER_DIR / "model_files")
        self.assertEqual(ner_paths.CONFIG_NER_DIR, NER_DIR / "configs")
        self.assertEqual(NER_CKPT_PATH, str(NER_DIR / "model_files" / "ner-model-latest-revamp.ckpt"))

    def test_env_var_overrides_ner_root(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("PANDECTS_NER_ROOT", "PANDECTS_REPO_ROOT")}
        with patch.dict(os.environ, {**env, "PANDECTS_NER_ROOT": "/tmp/ner-root-new"}, clear=True):
            self.assertEqual(ner_paths.get_repo_root(), Path("/tmp/ner-root-new").resolve())

    def test_old_env_var_name_still_overrides_ner_root(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("PANDECTS_NER_ROOT", "PANDECTS_REPO_ROOT")}
        with patch.dict(os.environ, {**env, "PANDECTS_REPO_ROOT": "/tmp/ner-root-old"}, clear=True):
            self.assertEqual(ner_paths.get_repo_root(), Path("/tmp/ner-root-old").resolve())

    def test_new_env_var_name_wins_when_both_are_set(self) -> None:
        both = {"PANDECTS_NER_ROOT": "/tmp/ner-root-new", "PANDECTS_REPO_ROOT": "/tmp/ner-root-old"}
        with patch.dict(os.environ, both):
            self.assertEqual(ner_paths.get_repo_root(), Path("/tmp/ner-root-new").resolve())

    def test_job_id_defaults_to_local(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(ner_paths.get_job_id(), "local")
        with patch.dict(os.environ, {"SLURM_JOB_ID": "991"}):
            self.assertEqual(ner_paths.get_job_id(), "991")


IMPORT_CHECK = """
import os, sys
import torch
before_path = list(sys.path)
before_seed = torch.initial_seed()
import {module}
assert sys.path == before_path, "sys.path changed"
assert torch.initial_seed() == before_seed, "torch was reseeded"
assert "PL_GLOBAL_SEED" not in os.environ, "lightning seed was set"
assert "HF_HUB_OFFLINE" not in os.environ, "Hugging Face offline mode was set"
"""


class NerImportSideEffectTests(unittest.TestCase):
    def test_import_leaves_sys_path_and_rng_alone(self) -> None:
        for module in ["etl.models.ner.ner", "etl.models.ner.ner_inference"]:
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-c", IMPORT_CHECK.format(module=module)],
                    capture_output=True,
                    text=True,
                    check=False,
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if not k.startswith("PL_") and k != "HF_HUB_OFFLINE"
                    },
                )
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    def test_cli_main_seeds_before_running_a_command(self) -> None:
        calls: list[object] = []
        with (
            patch.object(
                ner_cli, "seed_everything", side_effect=lambda *a, **k: calls.append(("seed", a, k))
            ),
            patch.object(
                ner_cli,
                "recover_experiment_row_from_run_dir",
                side_effect=lambda **k: calls.append(("recover", k)),
            ),
            patch.object(sys, "argv", ["ner.py", "recover-run", "--run-dir", "/x"]),
        ):
            ner_cli.main()

        self.assertEqual(
            calls,
            [
                ("seed", (42,), {"workers": True, "verbose": False}),
                ("recover", {"run_dir": "/x", "experiments_csv": None}),
            ],
        )


if __name__ == "__main__":
    _ = unittest.main()
