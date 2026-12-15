"""
Taxonomy classifier inference (the model that h_taxonomy_asset uses in ml mode).

Kept apart from the trainer in taxonomy.py, so that importing this module
does not import Optuna or seed the global random generators.
"""
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false

# Standard library
import os
import json
import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast, Literal

# Environment config
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Third-party
import torch
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

# Local modules
from etl.domain.h_taxonomy import TaxonomyInput, TaxonomyPrediction

from .taxonomy_constants import (
    TAXONOMY_VECTORIZER_PATH,
    TAXONOMY_TITLE_RULES_PATH,
)
from .taxonomy_classes import TaxonomyClassifier
from .taxonomy_text import combine_taxonomy_text
from .title_rules import resolve_title_rule_label, sort_prefix_rules


class LogitsOutput(Protocol):
    logits: torch.Tensor


def _combine_text(a: str, s: str, t: str) -> str:
    return combine_taxonomy_text(a, s, t)


def _checkpoint_mode_error(ckpt_path: str) -> ValueError | None:
    """A ValueError when the checkpoint's stored `mode` is missing or invalid, else None."""
    checkpoint_obj = cast(object, torch.load(ckpt_path, map_location="cpu"))
    hyper_parameters = (
        checkpoint_obj.get("hyper_parameters") if isinstance(checkpoint_obj, dict) else None
    )
    if not isinstance(hyper_parameters, dict):
        return ValueError(
            f"Checkpoint {ckpt_path!r} is missing a valid `hyper_parameters` mapping."
        )
    raw_mode = hyper_parameters.get("mode")
    if raw_mode not in ("transformer", "tfidf"):
        return ValueError(
            f"Checkpoint {ckpt_path!r}: mode must be 'transformer' or 'tfidf'; got {raw_mode!r}."
        )
    return None


class TaxonomyInference:
    """
    Inference for taxonomy classification. Supports transformer or tfidf modes.
    """

    def __init__(
        self,
        ckpt_path: str,
        label_list: list[str] | None,
        mode: Literal["transformer", "tfidf"] | None,
        model_name: str | None = None,
        vectorizer_path: str | None = None,
        title_rules_path: str | None = None,
        max_length: int = 1024,
        decision_threshold: float | None = None,
        decision_thresholds: list[float] | None = None,
    ) -> None:
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        try:
            model = TaxonomyClassifier.load_from_checkpoint(
                ckpt_path, map_location=self.device
            )
        except (TypeError, AssertionError) as exc:
            # Rebuilding the model from bad hyperparameters fails inside the
            # constructor. Only on this error path, read the checkpoint again
            # to name the bad `mode`.
            if mode is None:
                mode_error = _checkpoint_mode_error(ckpt_path)
                if mode_error is not None:
                    raise mode_error from exc
            raise
        if mode is None:
            if model.mode not in ("transformer", "tfidf"):
                raise ValueError(
                    f"Checkpoint {ckpt_path!r}: mode must be 'transformer' or 'tfidf'; got {model.mode!r}."
                )
            resolved_mode = model.mode
        else:
            resolved_mode = mode
        self.model: TaxonomyClassifier
        self.mode: Literal["transformer", "tfidf"]
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.section_title_rules: dict[str, str] = {}
        self.article_section_title_rules: dict[tuple[str, str], str] = {}
        self.section_title_prefix_rules: dict[str, str] = {}
        self.section_title_prefix_rules_sorted: list[tuple[str, str]] = []
        self.title_rule_boost_probability: float = 0.995

        if resolved_mode == "transformer":
            if model.mode != "transformer":
                raise ValueError("Checkpoint is not a transformer taxonomy model.")
            _ = model.eval()
            _ = model.to(self.device)
            self.model = model
            self.mode = "transformer"
            self.max_length = max_length
            hparams = cast(object, model.hparams)
            tokenizer_name = model_name or cast(
                str | None, getattr(hparams, "model_name", None)
            )
            if tokenizer_name is None:
                raise ValueError("Transformer inference requires `model_name` (or a checkpoint that saved it).")
            self.tokenizer = cast(
                PreTrainedTokenizerBase,
                AutoTokenizer.from_pretrained(
                    tokenizer_name, use_fast=True
                ),
            )
        else:
            if model.mode != "tfidf":
                raise ValueError("Checkpoint is not a TF-IDF taxonomy model.")
            _ = model.eval()
            _ = model.to(self.device)
            self.model = model
            self.mode = "tfidf"
            with open(vectorizer_path or TAXONOMY_VECTORIZER_PATH, "rb") as f:
                self.vectorizer = pickle.load(f)

        model_id2label = getattr(self.model, "id2label", None)
        if label_list is not None:
            expected_id2label = {i: l for i, l in enumerate(label_list)}
            if model_id2label is not None and model_id2label != expected_id2label:
                raise ValueError("`label_list` does not match the label mapping stored in the checkpoint.")
            self.id2label = expected_id2label
        else:
            if not isinstance(model_id2label, dict):
                raise ValueError(
                    "Checkpoint does not expose a valid `id2label`; provide `label_list` explicitly."
                )
            normalized_id2label: dict[int, str] = {}
            for raw_idx, raw_label in model_id2label.items():
                try:
                    label_idx = int(raw_idx)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Checkpoint `id2label` key is not integer-like: {raw_idx!r}"
                    ) from exc
                if not isinstance(raw_label, str):
                    raise ValueError(
                        f"Checkpoint `id2label[{label_idx}]` must be a string; got {type(raw_label)!r}."
                    )
                normalized_id2label[label_idx] = raw_label

            if not normalized_id2label:
                raise ValueError("Checkpoint `id2label` is empty.")
            max_idx = max(normalized_id2label)
            expected_keys = list(range(max_idx + 1))
            if sorted(normalized_id2label) != expected_keys:
                raise ValueError(
                    "Checkpoint `id2label` keys must be contiguous and start at 0."
                )
            self.id2label = {idx: normalized_id2label[idx] for idx in expected_keys}
        self.label2id = {label: idx for idx, label in self.id2label.items()}
        hparams = cast(object, self.model.hparams)
        resolved_thresholds: list[float] | None = decision_thresholds
        if resolved_thresholds is None:
            raw_thresholds = getattr(hparams, "decision_thresholds", None)
            if isinstance(raw_thresholds, (list, tuple)):
                resolved_thresholds = [float(t) for t in raw_thresholds]

        num_labels = len(self.id2label)
        if resolved_thresholds is not None:
            if len(resolved_thresholds) != num_labels:
                raise ValueError(
                    f"`decision_thresholds` length ({len(resolved_thresholds)}) does not match number of labels ({num_labels})."
                )
            for threshold in resolved_thresholds:
                if not 0.0 < threshold < 1.0:
                    raise ValueError(
                        f"Each value in `decision_thresholds` must be in (0, 1); got {threshold!r}."
                    )
            self.decision_thresholds = [float(t) for t in resolved_thresholds]
        else:
            threshold = decision_threshold
            if threshold is None:
                threshold = float(getattr(hparams, "decision_threshold", 0.5))
            if not 0.0 < threshold < 1.0:
                raise ValueError(f"`decision_threshold` must be in (0, 1); got {threshold!r}.")
            self.decision_thresholds = [float(threshold)] * num_labels

        self.decision_threshold = float(
            np.mean(np.asarray(self.decision_thresholds, dtype=np.float64))
        )
        self.decision_threshold_tensor = torch.tensor(
            self.decision_thresholds,
            dtype=torch.float32,
            device=self.device,
        )
        self._load_title_rules(path=title_rules_path or TAXONOMY_TITLE_RULES_PATH)

    def _combine(self, a: str, s: str, t: str) -> str:
        return _combine_text(a, s, t)

    def _load_title_rules(self, path: str) -> None:
        rules_path = Path(path)
        if not rules_path.exists():
            return
        payload = cast(object, json.loads(rules_path.read_text()))
        if not isinstance(payload, dict):
            return

        section_rules_obj = payload.get("section_title_rules")
        if isinstance(section_rules_obj, dict):
            for raw_title, raw_label in section_rules_obj.items():
                if isinstance(raw_title, str) and isinstance(raw_label, str):
                    self.section_title_rules[raw_title] = raw_label
        section_prefix_rules_obj = payload.get("section_title_prefix_rules")
        if isinstance(section_prefix_rules_obj, dict):
            for raw_prefix, raw_label in section_prefix_rules_obj.items():
                if isinstance(raw_prefix, str) and isinstance(raw_label, str):
                    self.section_title_prefix_rules[raw_prefix] = raw_label

        article_section_obj = payload.get("article_section_title_rules")
        if isinstance(article_section_obj, dict):
            for raw_article, raw_section_map in article_section_obj.items():
                if not isinstance(raw_article, str) or not isinstance(raw_section_map, dict):
                    continue
                for raw_section, raw_label in raw_section_map.items():
                    if isinstance(raw_section, str) and isinstance(raw_label, str):
                        self.article_section_title_rules[(raw_article, raw_section)] = raw_label

        config_obj = payload.get("title_rule_config")
        if isinstance(config_obj, dict):
            boost_obj = config_obj.get("boost_probability")
            if isinstance(boost_obj, (int, float)) and 0.0 < float(boost_obj) < 1.0:
                self.title_rule_boost_probability = float(boost_obj)
        self.section_title_prefix_rules_sorted = sort_prefix_rules(
            self.section_title_prefix_rules
        )

    def _resolve_title_rule_label(
        self,
        article_title: str,
        section_title: str,
    ) -> str | None:
        return resolve_title_rule_label(
            article_title,
            section_title,
            article_section_rules=self.article_section_title_rules,
            section_rules=self.section_title_rules,
            prefix_rules_sorted=self.section_title_prefix_rules_sorted,
        )

    def _apply_title_rule_boost_to_batch(
        self,
        probs: torch.Tensor,
        batch_rows: Sequence[TaxonomyInput],
    ) -> tuple[torch.Tensor, list[str | None]]:
        if probs.ndim != 2:
            raise ValueError(f"Expected rank-2 probability tensor, got ndim={probs.ndim}.")
        if probs.shape[0] != len(batch_rows):
            raise ValueError(
                "Probability batch row count does not match number of input rows."
            )
        if not self.section_title_rules and not self.article_section_title_rules:
            return probs, [None for _ in batch_rows]

        applied_rules: list[str | None] = []
        boosted = probs.clone()
        for row_idx, row in enumerate(batch_rows):
            rule_label = self._resolve_title_rule_label(
                article_title=str(row.get("article_title", "")),
                section_title=str(row.get("section_title", "")),
            )
            if rule_label is None:
                applied_rules.append(None)
                continue
            label_id = self.label2id.get(rule_label)
            if label_id is None:
                applied_rules.append(None)
                continue
            boosted[row_idx, label_id] = torch.maximum(
                boosted[row_idx, label_id],
                torch.tensor(
                    self.title_rule_boost_probability,
                    dtype=boosted.dtype,
                    device=boosted.device,
                ),
            )
            applied_rules.append(rule_label)
        return boosted, applied_rules

    def predict(self, rows: Sequence[TaxonomyInput]) -> list[TaxonomyPrediction]:
        out: list[TaxonomyPrediction] = []
        batch_size = 32
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            texts = [
                self._combine(r.get("article_title", ""), r.get("section_title", ""), r.get("section_text", ""))
                for r in batch_rows
            ]

            if self.mode == "transformer":
                if self.tokenizer is None:
                    raise RuntimeError(
                        "Tokenizer not initialized for transformer inference."
                    )
                tokenizer = self.tokenizer
                assert tokenizer is not None
                enc = cast(
                    dict[str, torch.Tensor],
                    cast(
                        object,
                        tokenizer(
                            texts,
                            truncation=True,
                            max_length=self.max_length,
                            padding=True,
                            return_tensors="pt",
                        ),
                    ),
                )
                enc_tensors: dict[str, torch.Tensor] = {
                    k: v.to(self.device) for k, v in enc.items()
                }
                with torch.no_grad():
                    outputs = cast(
                        LogitsOutput, self.model(**enc_tensors)
                    )
                    logits = outputs.logits
                    probs = torch.sigmoid(logits)
            else:
                if self.vectorizer is None:
                    raise RuntimeError("Vectorizer not initialized for TF-IDF inference.")
                features = cast(
                    csr_matrix,
                    self.vectorizer.transform(texts),
                ).astype(np.float32).toarray()
                features_tensor = torch.tensor(
                    features, dtype=torch.float32, device=self.device
                )
                with torch.no_grad():
                    outputs = cast(
                        LogitsOutput, self.model(features=features_tensor)
                    )
                    logits = outputs.logits
                    probs = torch.sigmoid(logits)

            probs, applied_rule_labels = self._apply_title_rule_boost_to_batch(
                probs=probs,
                batch_rows=batch_rows,
            )
            conf, pred = probs.max(dim=-1)

            pred_mask = probs >= self.decision_threshold_tensor.unsqueeze(0)

            for i in range(len(texts)):
                top_pred_id = int(pred[i].item())
                selected_ids = [
                    idx
                    for idx, is_selected in enumerate(
                        cast(list[bool], pred_mask[i].tolist())
                    )
                    if is_selected
                ]
                if not selected_ids:
                    selected_ids = [top_pred_id]
                selected_labels = [self.id2label[label_id] for label_id in selected_ids]
                selected_probs = [
                    float(probs[i, label_id].item())
                    for label_id in selected_ids
                ]
                ranked_ids = cast(
                    list[int],
                    torch.argsort(probs[i], descending=True).tolist(),
                )
                alt_ids = [
                    label_id for label_id in ranked_ids if label_id != top_pred_id
                ][:3]
                alt_labels = [self.id2label[label_id] for label_id in alt_ids]
                alt_probs = [float(probs[i, label_id].item()) for label_id in alt_ids]
                out.append(
                    {
                        "label": self.id2label[top_pred_id],
                        "alt_labels": alt_labels,
                        "alt_probs": alt_probs,
                        "pred_ids": selected_ids,
                        "pred_labels": selected_labels,
                        "pred_probs": selected_probs,
                        "top_pred_id": top_pred_id,
                        "top_pred_label": self.id2label[top_pred_id],
                        "top_confidence": float(conf[i].item()),
                        "title_rule_label": applied_rule_labels[i],
                    }
                )
        return out
