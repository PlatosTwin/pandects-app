"""Postprocessing and TypeSafe guards applied to decoded page label sequences."""

from __future__ import annotations

from typing import TypedDict

from .decoding import LABEL_TO_INDEX, DecodableCRFProtocol, predict_with_transition_overrides
from .page_types import PAGE_LABELS, FeatureDict
from .typesafe_judgments import PageJudgment

POSTPROCESS_EARLY_BACK_RELATIVE_PAGE_MAX = 0.45
POSTPROCESS_BACK_WINDOW_SIZE = 16
POSTPROCESS_BODY_LIKE_MIN_RATIO = 0.40
POSTPROCESS_ANNEX_ENTRY_MAX_RATIO = 0.20
POSTPROCESS_LATE_BACK_TRIGGER_RELATIVE_PAGE = 0.75
BACK_MATTER_EVIDENCE_THRESHOLD = 0.2
BACK_MATTER_GUARD_MAX_ROUNDS = 3
MAIN_SIGNATURE_THRESHOLD = 0.8
SIGNATURE_CONTINUATION_THRESHOLD = 0.5
ATTACHMENT_START_THRESHOLD = 0.5
ATTACHMENT_SIGNATURE_GAP = 2


class PostprocessParameters(TypedDict):
    early_back_relative_page_max: float
    back_window_size: int
    body_like_min_ratio: float
    annex_entry_max_ratio: float
    late_back_trigger_relative_page: float


def _default_postprocess_parameters() -> PostprocessParameters:
    return {
        "early_back_relative_page_max": POSTPROCESS_EARLY_BACK_RELATIVE_PAGE_MAX,
        "back_window_size": POSTPROCESS_BACK_WINDOW_SIZE,
        "body_like_min_ratio": POSTPROCESS_BODY_LIKE_MIN_RATIO,
        "annex_entry_max_ratio": POSTPROCESS_ANNEX_ENTRY_MAX_RATIO,
        "late_back_trigger_relative_page": POSTPROCESS_LATE_BACK_TRIGGER_RELATIVE_PAGE,
    }


def _is_sig_context_page(feature_dict: FeatureDict) -> bool:
    return bool(
        feature_dict["has_sig_block"]
        or feature_dict["has_counterparts"]
        or feature_dict["has_executed_as_deed"]
        or feature_dict["witness_block_combo"]
        or feature_dict["has_witness_signature"]
        or feature_dict["has_witness_address"]
        or feature_dict["has_witness_occupation"]
    )


def _is_annex_entry_signal(feature_dict: FeatureDict) -> bool:
    return bool(
        feature_dict["has_annex_anchor"]
        or feature_dict["has_appendix_anchor"]
        or feature_dict["has_list_of_exhibits"]
        or feature_dict["has_list_of_schedules"]
    )


def _is_body_like_structure(feature_dict: FeatureDict) -> bool:
    return bool(feature_dict["has_section_heading"] or feature_dict["has_article_heading"])


def enforce_monotonic_prediction_sequence(
    predicted_labels: list[str],
) -> tuple[list[str], list[bool]]:
    """Apply a hard non-decreasing label-order clamp across a predicted sequence."""
    output_labels = list(predicted_labels)
    modified_mask = [False] * len(output_labels)
    highest_label_index_seen = -1

    for page_index, label in enumerate(output_labels):
        label_index = LABEL_TO_INDEX[label]
        if label_index < highest_label_index_seen:
            output_labels[page_index] = PAGE_LABELS[highest_label_index_seen]
            modified_mask[page_index] = True
            continue
        highest_label_index_seen = label_index

    return output_labels, modified_mask


def postprocess_prediction_sequence(
    predicted_labels: list[str],
    feature_sequence: list[FeatureDict],
    *,
    postprocess_parameters: PostprocessParameters | None = None,
) -> tuple[list[str], list[bool]]:
    """Apply postprocessing plus a hard monotonic clamp for inference safety."""
    if len(predicted_labels) != len(feature_sequence):
        raise ValueError("Predicted labels and feature sequence lengths must match.")
    params = _default_postprocess_parameters() if postprocess_parameters is None else postprocess_parameters

    output_labels = list(predicted_labels)
    modified_mask = [False] * len(output_labels)
    # Sequences with no back_matter skip only the early-back repair; the clamp below always runs.
    first_back_index = (
        output_labels.index("back_matter") if "back_matter" in output_labels else None
    )
    if first_back_index is not None and float(
        feature_sequence[first_back_index]["relative_page"]
    ) < float(params["early_back_relative_page_max"]):
        has_prior_sig_context = any(label == "sig" for label in output_labels[:first_back_index])
        if not has_prior_sig_context:
            window_end = min(
                len(output_labels),
                first_back_index + int(params["back_window_size"]),
            )
            candidate_window = feature_sequence[first_back_index:window_end]
            body_like_ratio = (
                float(sum(_is_body_like_structure(feature_dict) for feature_dict in candidate_window))
                / float(len(candidate_window))
                if candidate_window
                else 0.0
            )
            annex_entry_ratio = (
                float(sum(_is_annex_entry_signal(feature_dict) for feature_dict in candidate_window))
                / float(len(candidate_window))
                if candidate_window
                else 0.0
            )
            if (
                body_like_ratio >= float(params["body_like_min_ratio"])
                and annex_entry_ratio <= float(params["annex_entry_max_ratio"])
            ):
                replacement_end: int | None = None
                for page_index in range(first_back_index + 1, len(output_labels)):
                    feature_dict = feature_sequence[page_index]
                    if _is_sig_context_page(feature_dict):
                        replacement_end = page_index
                        break
                    if (
                        float(feature_dict["relative_page"]) >= float(
                            params["late_back_trigger_relative_page"]
                        )
                        and (
                            feature_dict["has_appendix_anchor"]
                            or feature_dict["has_list_of_exhibits"]
                            or feature_dict["has_list_of_schedules"]
                        )
                    ):
                        replacement_end = page_index
                        break
                if replacement_end is None:
                    replacement_end = len(output_labels)

                for page_index in range(first_back_index, replacement_end):
                    if output_labels[page_index] != "back_matter":
                        continue
                    output_labels[page_index] = "body"
                    modified_mask[page_index] = True

    output_labels, monotonic_modified_mask = enforce_monotonic_prediction_sequence(
        output_labels
    )
    for page_index, did_modify in enumerate(monotonic_modified_mask):
        if did_modify:
            modified_mask[page_index] = True

    return output_labels, modified_mask


def postprocess_prediction_sequences(
    predicted_sequences: list[list[str]],
    feature_sequences: list[list[FeatureDict]],
    *,
    postprocess_parameters: PostprocessParameters | None = None,
) -> tuple[list[list[str]], int, int]:
    if len(predicted_sequences) != len(feature_sequences):
        raise ValueError("Predicted sequence and feature sequence counts must match.")

    processed_sequences: list[list[str]] = []
    modified_agreement_count = 0
    modified_page_count = 0
    for predicted_labels, feature_sequence in zip(
        predicted_sequences, feature_sequences, strict=True
    ):
        processed_labels, modified_mask = postprocess_prediction_sequence(
            predicted_labels,
            feature_sequence,
            postprocess_parameters=postprocess_parameters,
        )
        processed_sequences.append(processed_labels)
        if any(modified_mask):
            modified_agreement_count += 1
            modified_page_count += sum(modified_mask)

    return processed_sequences, modified_agreement_count, modified_page_count


def back_matter_start_evidence(judgments: list[PageJudgment], page_index: int) -> float:
    """TypeSafe's support for back matter starting on this page: an attachment starts here, or the
    previous page is a signature page."""
    page_evidence = judgments[page_index]["attachment_start"]
    if page_index == 0:
        return page_evidence
    previous = judgments[page_index - 1]
    return max(page_evidence, previous["main_sig"], previous["part_probs"].get("sig", 0.0))


def guard_back_matter_start(
    crf_model: DecodableCRFProtocol,
    feature_sequence: list[FeatureDict],
    judgments: list[PageJudgment],
    transition_overrides: dict[tuple[str, str], float],
    labels: list[str],
    marginals: list[dict[str, float]],
    modified_mask: list[bool],
    *,
    postprocess_parameters: PostprocessParameters | None = None,
) -> tuple[list[str], list[dict[str, float]], list[bool]]:
    """Re-decode when back matter starts on a page TypeSafe gives no reason to start it on.

    The hybrid CRF's back_matter self-transition outweighs body's, so on long documents with weak
    text features it can label the whole agreement back matter even when TypeSafe calls every page
    body. When the predicted back matter starts without evidence, back matter is blocked before the
    next page that has evidence and the sequence is decoded again.
    """
    page_count = len(feature_sequence)
    floor = 0
    for _ in range(BACK_MATTER_GUARD_MAX_ROUNDS):
        if "back_matter" not in labels:
            break
        back_start = labels.index("back_matter")
        if back_matter_start_evidence(judgments, back_start) >= BACK_MATTER_EVIDENCE_THRESHOLD:
            break
        floor = max(
            floor,
            next(
                (
                    page_index
                    for page_index in range(back_start + 1, page_count)
                    if back_matter_start_evidence(judgments, page_index) >= BACK_MATTER_EVIDENCE_THRESHOLD
                ),
                page_count,
            ),
        )
        blocked = [
            frozenset({"back_matter"}) if page_index < floor else frozenset()
            for page_index in range(page_count)
        ]
        decoded, decoded_marginals = predict_with_transition_overrides(
            crf_model,
            [feature_sequence],
            transition_overrides,
            [blocked],
        )
        labels, modified_mask = postprocess_prediction_sequence(
            decoded[0],
            feature_sequence,
            postprocess_parameters=postprocess_parameters,
        )
        marginals = decoded_marginals[0]
    return labels, marginals, modified_mask


def attachment_after_main_signature(judgments: list[PageJudgment], labels: list[str]) -> int | None:
    """The page where an attachment starts right after the main signature block, if the labels
    still call it body.

    The main signature page is one TypeSafe is confident about on both signals. The attachment may
    follow it after up to ATTACHMENT_SIGNATURE_GAP further signature pages. More body must precede
    the signature than follows the attachment, so a signed cover letter in front of the agreement
    ("Exhibit 1: Merger Agreement") does not count.
    """
    page_count = len(judgments)
    for signature_index, judgment in enumerate(judgments):
        if (
            judgment["main_sig"] < MAIN_SIGNATURE_THRESHOLD
            or judgment["part_probs"].get("sig", 0.0) < MAIN_SIGNATURE_THRESHOLD
        ):
            continue
        for page_index in range(signature_index + 1, min(page_count, signature_index + 2 + ATTACHMENT_SIGNATURE_GAP)):
            candidate = judgments[page_index]
            if candidate["attachment_start"] >= ATTACHMENT_START_THRESHOLD:
                if labels[page_index] != "body":
                    break
                body_before = sum(label == "body" for label in labels[:signature_index])
                body_after = sum(label == "body" for label in labels[page_index:])
                if body_before > body_after:
                    return page_index
                break
            if max(candidate["main_sig"], candidate["part_probs"].get("sig", 0.0)) < SIGNATURE_CONTINUATION_THRESHOLD:
                break
    return None


def guard_body_after_attachment(
    crf_model: DecodableCRFProtocol,
    feature_sequence: list[FeatureDict],
    judgments: list[PageJudgment],
    transition_overrides: dict[tuple[str, str], float],
    labels: list[str],
    marginals: list[dict[str, float]],
    modified_mask: list[bool],
    *,
    postprocess_parameters: PostprocessParameters | None = None,
) -> tuple[list[str], list[dict[str, float]], list[bool]]:
    """Re-decode when body runs on into an attachment that follows the main signature block.

    An exhibit that is itself a full agreement (a transition services or escrow agreement) reads
    like body, and the CRF tends to end the body at the exhibit's own signature pages. When
    TypeSafe sees the main signature followed by an attachment start, body and sig are blocked from
    the attachment on, back matter is blocked before it (so signature pages between the main
    signature and the attachment stay sig), and the sequence is decoded again.
    """
    attachment_index = attachment_after_main_signature(judgments, labels)
    if attachment_index is None:
        return labels, marginals, modified_mask
    blocked = [
        frozenset({"body", "sig"}) if page_index >= attachment_index else frozenset({"back_matter"})
        for page_index in range(len(feature_sequence))
    ]
    decoded, decoded_marginals = predict_with_transition_overrides(
        crf_model,
        [feature_sequence],
        transition_overrides,
        [blocked],
    )
    new_labels, new_mask = postprocess_prediction_sequence(
        decoded[0],
        feature_sequence,
        postprocess_parameters=postprocess_parameters,
    )
    return new_labels, decoded_marginals[0], new_mask


def guard_page_sequence(
    crf_model: DecodableCRFProtocol,
    feature_sequence: list[FeatureDict],
    judgments: list[PageJudgment],
    transition_overrides: dict[tuple[str, str], float],
    labels: list[str],
    marginals: list[dict[str, float]],
    modified_mask: list[bool],
    *,
    postprocess_parameters: PostprocessParameters | None = None,
) -> tuple[list[str], list[dict[str, float]], list[bool]]:
    """Both TypeSafe guards in order: back-matter start, then body after an attachment."""
    labels, marginals, modified_mask = guard_back_matter_start(
        crf_model,
        feature_sequence,
        judgments,
        transition_overrides,
        labels,
        marginals,
        modified_mask,
        postprocess_parameters=postprocess_parameters,
    )
    return guard_body_after_attachment(
        crf_model,
        feature_sequence,
        judgments,
        transition_overrides,
        labels,
        marginals,
        modified_mask,
        postprocess_parameters=postprocess_parameters,
    )


def guard_page_sequences(
    crf_model: DecodableCRFProtocol,
    feature_sequences: list[list[FeatureDict]],
    judgments: list[list[PageJudgment]],
    transition_overrides: dict[tuple[str, str], float],
    label_sequences: list[list[str]],
    marginal_sequences: list[list[dict[str, float]]],
    *,
    postprocess_parameters: PostprocessParameters | None = None,
) -> tuple[list[list[str]], list[list[dict[str, float]]], int]:
    """`guard_page_sequence` over a batch; also returns how many sequences it changed."""
    guarded_labels: list[list[str]] = []
    guarded_marginals: list[list[dict[str, float]]] = []
    changed_count = 0
    for feature_sequence, document_judgments, labels, marginals in zip(
        feature_sequences, judgments, label_sequences, marginal_sequences, strict=True
    ):
        new_labels, new_marginals, _ = guard_page_sequence(
            crf_model,
            feature_sequence,
            document_judgments,
            transition_overrides,
            labels,
            marginals,
            [False] * len(labels),
            postprocess_parameters=postprocess_parameters,
        )
        changed_count += int(new_labels != labels)
        guarded_labels.append(new_labels)
        guarded_marginals.append(new_marginals)
    return guarded_labels, guarded_marginals, changed_count
