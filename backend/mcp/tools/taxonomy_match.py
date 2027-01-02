"""Rank the taxonomy nodes that a concept in plain words can mean."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from backend.mcp.tools.taxonomy_aliases import NARROWER_ALIASES, TAXONOMY_ALIASES, UNLABELED_GROUP_IDS
from backend.services.taxonomy_service import (
    TaxonomyKind,
    iter_taxonomy_nodes,
    taxonomy_label_by_id,
    taxonomy_tree,
)


@dataclass(frozen=True)
class _TaxonomyEntry:
    standard_id: str
    label: str
    path: tuple[str, ...]


_WHITESPACE_RE = re.compile(r"\s+")


def _normalized_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    lowered = value.lower().replace("&", " and ")
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _taxonomy_entries(taxonomy: TaxonomyKind) -> list[_TaxonomyEntry]:
    label_by_id = taxonomy_label_by_id(taxonomy)
    entries = [
        _TaxonomyEntry(
            standard_id=standard_id,
            label=label,
            path=(*(label_by_id[ancestor] for ancestor in ancestors), label),
        )
        for standard_id, label, ancestors in iter_taxonomy_nodes(taxonomy_tree(taxonomy))
    ]
    return sorted(entries, key=lambda entry: (len(entry.path), entry.path))


def _match_form(value: object) -> str:
    """Normalized text with plural endings dropped, for whole-word comparison."""
    return " ".join(
        token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token
        for token in _normalized_text(value).split(" ")
        if token
    )


def _contains_words(haystack: str, needle: str) -> bool:
    return f" {needle} " in f" {haystack} "


def _taxonomy_alias_terms(entry: _TaxonomyEntry) -> tuple[str, ...]:
    return (*TAXONOMY_ALIASES.get(entry.standard_id, ()), *NARROWER_ALIASES.get(entry.standard_id, ()))


def _label_parts(entry: _TaxonomyEntry) -> list[str]:
    """The subjects that a combined label joins, as in "Severability; Counterparts"."""
    parts = [part.strip() for part in re.split(r"[;/]", entry.label)]
    return parts if len(parts) > 1 else []


_BROADER_LABEL_NOTE = (
    "This label is broader than the concept: some clauses with it are about something else. "
    "A count of the label is not a count of the concept."
)


def _label_is_broader(entry: _TaxonomyEntry, concept: str) -> bool:
    """Whether the concept names only a part of what the node's label covers."""
    concept_form = _match_form(concept)

    def is_alias(aliases: dict[str, tuple[str, ...]]) -> bool:
        return any(_match_form(alias) == concept_form for alias in aliases.get(entry.standard_id, ()))

    if is_alias(NARROWER_ALIASES):
        return True
    return (
        concept_form != ""
        and not is_alias(TAXONOMY_ALIASES)
        and any(_contains_words(_match_form(part), concept_form) for part in _label_parts(entry))
    )


def _score_taxonomy_entry(entry: _TaxonomyEntry, concept: str) -> tuple[float, list[str]]:
    """Score one node for a concept, from 0 to 1, with the terms that matched.

    The node's own names (label and aliases) outrank its path: every node under
    "Termination" has that word in its path, but only some are about it.
    """
    concept_form = _match_form(concept)
    if concept_form == "":
        return 0.0, []
    concept_tokens = set(concept_form.split(" "))
    for part in _label_parts(entry):
        if _match_form(part) == concept_form:
            return 1.0, [part]

    own_terms = (entry.label, *_taxonomy_alias_terms(entry))
    search_terms = own_terms if len(entry.path) < 2 else (*own_terms, " > ".join(entry.path))
    scored_terms: list[tuple[float, str]] = []
    best_score = 0.0
    for index, term in enumerate(search_terms):
        term_form = _match_form(term)
        if term_form == "":
            continue
        ratio = SequenceMatcher(None, concept_form, term_form).ratio()
        overlap = concept_tokens & set(term_form.split(" "))
        contained = _contains_words(term_form, concept_form) or _contains_words(concept_form, term_form)
        if contained:
            floor = 0.95 if index < len(own_terms) else 0.8
            ratio = floor + (1 - floor) * ratio if index < len(own_terms) else max(ratio, floor)
        term_score = (ratio * 0.7) + (len(overlap) / len(concept_tokens) * 0.3)
        best_score = max(best_score, term_score)
        if contained or overlap:
            scored_terms.append((term_score, term))
    scored_terms.sort(key=lambda item: -item[0])
    return round(best_score, 4), [term for _, term in scored_terms[:4]]


# Words of a label that do not narrow its subject.
_LABEL_FILLER = frozenset({"a", "an", "and", "for", "in", "of", "on", "the", "to", "with", "definition", "matter"})


def _names_the_label(entry: _TaxonomyEntry, concept_form: str) -> bool:
    """Whether the concept is most of the label: "vote" names little of "Force-the-Vote"."""
    label_form = _match_form(entry.label)
    if label_form == concept_form:
        return True
    subject = [word for word in label_form.split(" ") if word not in _LABEL_FILLER]
    named = [word for word in subject if _contains_words(concept_form, word)]
    return _contains_words(label_form, concept_form) and len(named) * 2 > len(subject)


def _taxonomy_fit(score: float, *, matched_terms: list[str], entry: _TaxonomyEntry, concept: str) -> str:
    if _label_is_broader(entry, concept):
        return "proxy"
    concept_form = _match_form(concept)
    if concept_form and (
        _names_the_label(entry, concept_form)
        or any(_match_form(alias) == concept_form for alias in _taxonomy_alias_terms(entry))
    ):
        return "canonical"
    if matched_terms and score >= 0.75:
        return "proxy"
    return "broad_match"


def _taxonomy_confidence(score: float) -> str:
    if score >= 0.85:
        return "high"
    if score >= 0.6:
        return "medium"
    return "low"


def _taxonomy_scope_note(*, fit: str, label_is_broader: bool) -> str:
    if label_is_broader:
        return _BROADER_LABEL_NOTE
    if fit == "canonical":
        return "This taxonomy node is a close canonical match for the concept."
    if fit == "proxy":
        return "This taxonomy node is a reasonable proxy and may be broader or narrower than the requested concept."
    return "This taxonomy node is a broad semantic match and should be verified before treating it as canonical."


def _taxonomy_coverage(matches: list[dict[str, object]]) -> tuple[str, str]:
    """Summarize how well a concept is actually represented in the taxonomy.

    The per-match `fit`/`confidence` describe each node in isolation; an agent
    still has to notice that the *best* available node is only a broad match — or
    even a near-opposite — of what was asked. This rolls that judgment up into a
    single honest signal so a weak or unrepresented concept is not silently
    treated as covered.
    """
    if not matches:
        return (
            "none",
            "No taxonomy nodes matched this concept; it is almost certainly not "
            "represented as a distinct clause family. Rephrase the concept or treat "
            "it as unsupported rather than filtering on an unrelated node.",
        )
    if matches[0]["fit"] == "canonical":
        return (
            "canonical",
            "A close canonical taxonomy node exists for this concept; the top match is a direct fit.",
        )
    proxy = next((match for match in matches if match["fit"] == "proxy"), None)
    if proxy is not None:
        return (
            "proxy",
            f"No node covers exactly this concept. {proxy['scope_note']} Confirm the "
            "returned clause text matches your concept before relying on the filter.",
        )
    return (
        "weak",
        "No close taxonomy match. The returned nodes are broad, nearest-neighbor "
        "matches that may be adjacent to — or even the opposite of — the requested "
        "concept. Treat them as leads to verify in section text, not equivalents, and consider "
        "that this concept may not be a separate clause family in the taxonomy.",
    )


def _ranked_taxonomy_matches(
    *,
    concept: str,
    taxonomy: TaxonomyKind,
    top_k: int,
) -> list[dict[str, object]]:
    entries = _taxonomy_entries(taxonomy)

    scored: list[tuple[float, str, _TaxonomyEntry, list[str]]] = []
    for entry in entries:
        if entry.standard_id in UNLABELED_GROUP_IDS:
            continue
        score, matched_terms = _score_taxonomy_entry(entry, concept)
        if score > 0:
            fit = _taxonomy_fit(score, matched_terms=matched_terms, entry=entry, concept=concept)
            scored.append((score, fit, entry, matched_terms))
    # A direct fit comes first, then a node with the concept in its label, even when an alias
    # of another node scores higher: "release" is in "press release", but it names the
    # release of claims.
    concept_form = _match_form(concept)
    scored.sort(
        key=lambda item: (
            item[1] != "canonical",
            not _contains_words(_match_form(item[2].label), concept_form)
            and not _label_is_broader(item[2], concept),
            -item[0],
            len(item[2].path),
            item[2].path,
        )
    )

    qualified_label_by_id = _qualified_labels_by_standard_id(entries)

    results: list[dict[str, object]] = []
    for score, fit, entry, matched_terms in scored[:top_k]:
        qualified_label = qualified_label_by_id.get(entry.standard_id, entry.label)
        results.append(
            {
                "standard_id": entry.standard_id,
                "label": entry.label,
                "qualified_label": qualified_label,
                "label_is_ambiguous": qualified_label != entry.label,
                "path": list(entry.path),
                "score": score,
                "matched_terms": matched_terms,
                "fit": fit,
                "scope_note": _taxonomy_scope_note(
                    fit=fit, label_is_broader=_label_is_broader(entry, concept)
                ),
                "confidence": _taxonomy_confidence(score),
                "reason": "Matched concept tokens and clause-family synonyms."
                if matched_terms
                else "Closest taxonomy path by label similarity.",
            }
        )
    return results


def _qualified_labels_by_standard_id(
    entries: list[_TaxonomyEntry],
) -> dict[str, str]:
    """Map standard_id -> a label that is unique across the taxonomy.

    Many leaf labels repeat verbatim under different parents (the reps taxonomy carries
    one copy under Buyer/Parent and another under Company/Seller), and the duplicates
    score identically, so a caller selecting by label alone has no way to break the tie.
    Colliding labels are qualified with the shallowest ancestor segment that actually
    differs between them; unique labels are returned unchanged.
    """
    entries_by_label: dict[str, list[_TaxonomyEntry]] = {}
    for entry in entries:
        entries_by_label.setdefault(entry.label, []).append(entry)

    qualified: dict[str, str] = {}
    for label, group in entries_by_label.items():
        if len(group) < 2:
            for entry in group:
                qualified[entry.standard_id] = label
            continue
        # The ancestor path excludes the node's own label, which is identical by definition.
        ancestries = [entry.path[:-1] if entry.path[-1:] == (label,) else entry.path for entry in group]
        depth = max((len(a) for a in ancestries), default=0)
        distinguishing_index: int | None = None
        for index in range(depth):
            segments = {a[index] if index < len(a) else None for a in ancestries}
            # A segment equal to the label itself qualifies nothing: one taxonomy branch
            # repeats the same label at L1, L2 and L3, so "X [X]" would be the result.
            if len(segments) > 1 and not segments <= {label, None}:
                distinguishing_index = index
                break
        candidates: dict[str, str] = {}
        for entry, ancestry in zip(group, ancestries):
            if distinguishing_index is not None and distinguishing_index < len(ancestry):
                candidates[entry.standard_id] = f"{label} [{ancestry[distinguishing_index]}]"
            else:
                # No ancestor separates them; the id is the only discriminator left.
                candidates[entry.standard_id] = f"{label} [{entry.standard_id}]"
        # The chosen segment can still repeat across the group (equal-length ancestries
        # that differ only deeper). Uniqueness is the whole point of this label, so any
        # value still shared falls back to the id, which is unique by construction.
        counts: dict[str, int] = {}
        for value in candidates.values():
            counts[value] = counts.get(value, 0) + 1
        for standard_id, value in candidates.items():
            qualified[standard_id] = (
                value if counts[value] == 1 else f"{label} [{standard_id}]"
            )
    return qualified
