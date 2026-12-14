"""
Model-score weights shared by the taxonomy trainer and TaxonomyClassifier.

model_score = w_macro*f1_macro + w_weighted*f1_weighted + w_micro*f1_micro
              + w_subset*subset_accuracy - penalty*max(0, floor - recall_micro)
with the four weights normalized to sum to 1.
"""


def validate_model_score_weights(
    macro_weight: float,
    weighted_weight: float,
    micro_weight: float,
    subset_weight: float,
    recall_floor: float,
    recall_penalty: float,
) -> None:
    weights = [macro_weight, weighted_weight, micro_weight, subset_weight]
    if any(weight < 0.0 for weight in weights):
        raise ValueError("Model-score weights must all be non-negative.")
    if float(sum(weights)) <= 0.0:
        raise ValueError("At least one model-score weight must be positive.")
    if not 0.0 <= recall_floor <= 1.0:
        raise ValueError("`model_score_recall_floor` must be in [0, 1].")
    if recall_penalty < 0.0:
        raise ValueError("`model_score_recall_penalty` must be >= 0.")


def normalized_weights(
    macro_weight: float,
    weighted_weight: float,
    micro_weight: float,
    subset_weight: float,
) -> tuple[float, float, float, float]:
    """Return (macro, weighted, micro, subset) divided by their sum."""
    total_weight = macro_weight + weighted_weight + micro_weight + subset_weight
    return (
        macro_weight / total_weight,
        weighted_weight / total_weight,
        micro_weight / total_weight,
        subset_weight / total_weight,
    )
