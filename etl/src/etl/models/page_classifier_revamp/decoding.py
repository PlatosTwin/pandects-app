"""Viterbi decoding and marginals for the page CRF, with transition and per-page label overrides."""

from __future__ import annotations

from typing import Protocol, cast

import numpy as np
from scipy.special import logsumexp

from .page_types import PAGE_LABELS, FeatureDict

LABEL_TO_INDEX = {label: idx for idx, label in enumerate(PAGE_LABELS)}
DEFAULT_ILLEGAL_TRANSITION_WEIGHT = -1000.0


class DecodableCRFProtocol(Protocol):
    @property
    def classes_(self) -> list[str]: ...

    @property
    def state_features_(self) -> dict[tuple[str, str], float]: ...

    @property
    def transition_features_(self) -> dict[tuple[str, str], float]: ...


def monotonic_transition_overrides(
    *,
    illegal_transition_weight: float = DEFAULT_ILLEGAL_TRANSITION_WEIGHT,
) -> dict[tuple[str, str], float]:
    """Weights for every backward label transition, applied by `predict_with_transition_overrides`."""
    overrides: dict[tuple[str, str], float] = {}
    for source_label in PAGE_LABELS:
        for target_label in PAGE_LABELS:
            if LABEL_TO_INDEX[target_label] >= LABEL_TO_INDEX[source_label]:
                continue
            overrides[(source_label, target_label)] = illegal_transition_weight
    return overrides


def predict_with_transition_overrides(
    crf_model: DecodableCRFProtocol,
    sequences: list[list[FeatureDict]],
    transition_overrides: dict[tuple[str, str], float],
    blocked_labels: list[list[frozenset[str]]] | None = None,
    *,
    blocked_label_weight: float = DEFAULT_ILLEGAL_TRANSITION_WEIGHT,
) -> tuple[list[list[str]], list[list[dict[str, float]]]]:
    """Viterbi labels and forward-backward marginals with some transition weights replaced.

    crfsuite's tagger decodes from its compiled model, so assigning into a fitted CRF's
    `transition_features_` never reaches `predict()` or `predict_marginals()`. This decodes in
    Python from the learned state and transition weights instead; with no overrides it
    reproduces the tagger's own output. `blocked_labels`, when given, holds per sequence and
    page the labels that page may not take; each gets `blocked_label_weight` added to its score.
    """
    if blocked_labels is not None and len(blocked_labels) != len(sequences):
        raise ValueError("blocked_labels must have one entry per sequence.")
    labels = [str(label) for label in crf_model.classes_]
    label_index = {label: index for index, label in enumerate(labels)}
    label_count = len(labels)

    attribute_weights: dict[str, np.ndarray] = {}
    for (attribute, label), weight in crf_model.state_features_.items():
        row = attribute_weights.setdefault(attribute, np.zeros(label_count))
        row[label_index[label]] = weight
    transitions = np.zeros((label_count, label_count))
    for (source_label, target_label), weight in crf_model.transition_features_.items():
        transitions[label_index[source_label], label_index[target_label]] = weight
    for (source_label, target_label), weight in transition_overrides.items():
        if source_label in label_index and target_label in label_index:
            transitions[label_index[source_label], label_index[target_label]] = weight

    predicted_sequences: list[list[str]] = []
    marginal_sequences: list[list[dict[str, float]]] = []
    for sequence_index, sequence in enumerate(sequences):
        page_count = len(sequence)
        if page_count == 0:
            predicted_sequences.append([])
            marginal_sequences.append([])
            continue
        emissions = np.zeros((page_count, label_count))
        for page_index, feature_dict in enumerate(sequence):
            for name, value in feature_dict.items():
                weights = attribute_weights.get(name)
                if weights is not None:
                    emissions[page_index] += float(value) * weights
        if blocked_labels is not None:
            sequence_blocks = blocked_labels[sequence_index]
            if len(sequence_blocks) != page_count:
                raise ValueError("blocked_labels must have one entry per page.")
            for page_index, page_blocks in enumerate(sequence_blocks):
                for label in page_blocks:
                    emissions[page_index, label_index[label]] += blocked_label_weight

        scores = emissions[0].copy()
        backpointers = np.zeros((page_count, label_count), dtype=np.int64)
        for page_index in range(1, page_count):
            candidates = scores[:, None] + transitions
            backpointers[page_index] = candidates.argmax(axis=0)
            scores = candidates.max(axis=0) + emissions[page_index]
        path = [int(scores.argmax())]
        for page_index in range(page_count - 1, 0, -1):
            path.append(int(backpointers[page_index, path[-1]]))
        path.reverse()
        predicted_sequences.append([labels[index] for index in path])

        alpha = np.zeros((page_count, label_count))
        alpha[0] = emissions[0]
        for page_index in range(1, page_count):
            alpha[page_index] = (
                logsumexp(alpha[page_index - 1][:, None] + transitions, axis=0)
                + emissions[page_index]
            )
        beta = np.zeros((page_count, label_count))
        for page_index in range(page_count - 2, -1, -1):
            beta[page_index] = logsumexp(
                transitions + (emissions[page_index + 1] + beta[page_index + 1])[None, :],
                axis=1,
            )
        # scipy types logsumexp as array-or-(array, sign) tuple; without return_sign it is a scalar.
        log_partition = cast(float, logsumexp(alpha[-1]))
        marginals = np.exp(alpha + beta - log_partition)
        marginal_sequences.append(
            [
                {label: float(row[index]) for label, index in label_index.items()}
                for row in marginals
            ]
        )
    return predicted_sequences, marginal_sequences
