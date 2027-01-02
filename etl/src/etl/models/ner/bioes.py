"""
BIOES tag helpers: repair, span conversion, span metrics and decode constraints.
"""

# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false, reportUnnecessaryComparison=false

from collections.abc import Collection

import torch


def _singleton_tag(typ: str) -> str:
    # We intentionally do NOT support S-ARTICLE / S-SECTION
    if typ in {"ARTICLE", "SECTION"}:
        return f"E-{typ}"  # close immediately
    return f"S-{typ}"


def repair_stray_bioes(tags: list[str], labels: Collection[str]) -> list[str]:
    """
    The BIOES repair the pipeline applies to NER predictions; evaluation uses it too.
    - I-* or E-* at the start, or after O, E-* or S-*: -> B-*
    - I-* or E-* after a B-* or I-* of another type: -> B-*
    A tag stays as it is when `labels` has no B-* of its type. Spans are never
    closed, so a B-* without a matching E-* stays open.
    """
    out = tags[:]
    for t in range(len(out)):
        lab = out[t]
        if lab == "O" or lab.startswith(("B-", "S-")):
            continue
        if t == 0:
            ent = lab.split("-", 1)[1]
            if f"B-{ent}" in labels:
                out[t] = f"B-{ent}"
            continue
        prev = out[t - 1]
        if prev == "O" or prev.startswith(("E-", "S-")):
            ent = lab.split("-", 1)[1]
            if f"B-{ent}" in labels:
                out[t] = f"B-{ent}"
        elif prev.startswith(("B-", "I-")):
            prev_ent = prev.split("-", 1)[1]
            cur_ent = lab.split("-", 1)[1]
            if prev_ent != cur_ent and f"B-{cur_ent}" in labels:
                out[t] = f"B-{cur_ent}"
    return out


def tags_to_spans(tags: list[str]) -> list[tuple[int, int, str]]:
    """
    Convert BIOES tags to spans as (start_idx, end_idx, type), inclusive.
    Assumes tags have been repaired (legal BIOES).
    """
    spans = []
    cur_start, cur_type = None, None
    for i, t in enumerate(tags):
        if t == "O":
            continue
        pref = t[0]
        typ = t[2:]
        if pref == "S":
            spans.append((i, i, typ))
        elif pref == "B":
            cur_start, cur_type = i, typ
        elif pref == "I":
            # continuing
            pass
        elif pref == "E":
            if cur_start is None or cur_type != typ:
                # fallback: treat as single
                spans.append((i, i, typ))
            else:
                spans.append((cur_start, i, typ))
            cur_start, cur_type = None, None
    return spans


def spans_to_tags(spans: list[tuple[int, int, str]], length: int) -> list[str]:
    """
    Convert spans back into BIOES tags of the requested length.
    """
    tags = ["O"] * length
    for start, end, typ in spans:
        if start < 0 or end >= length or end < start:
            raise ValueError("Span bounds are invalid for tag conversion.")
        if start == end:
            tags[start] = _singleton_tag(typ)
            continue
        tags[start] = f"B-{typ}"
        for i in range(start + 1, end):
            tags[i] = f"I-{typ}"
        tags[end] = f"E-{typ}"
    return tags


def prf1_from_spans(
    pred_spans: list[tuple[int, int, str]],
    gold_spans: list[tuple[int, int, str]],
) -> tuple[int, int, int]:
    """
    Exact-match micro: returns (tp, fp, fn).
    """
    pred_set = set(pred_spans)
    gold_set = set(gold_spans)
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    return tp, fp, fn


def prf1_from_spans_lenient(
    pred_spans: list[tuple[int, int, str]],
    gold_spans: list[tuple[int, int, str]],
) -> tuple[int, int, int]:
    """
    Lenient micro: overlap match within same entity type, greedy 1-to-1.
    """
    pred_by_type: dict[str, list[tuple[int, int]]] = {}
    gold_by_type: dict[str, list[tuple[int, int]]] = {}
    for s, e, t in pred_spans:
        pred_by_type.setdefault(t, []).append((s, e))
    for s, e, t in gold_spans:
        gold_by_type.setdefault(t, []).append((s, e))

    def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
        return not (a[1] < b[0] or b[1] < a[0])

    tp = fp = fn = 0
    for ent_type in set(pred_by_type) | set(gold_by_type):
        preds = pred_by_type.get(ent_type, [])
        golds = gold_by_type.get(ent_type, [])
        unmatched = golds[:]
        for p in preds:
            match_idx = None
            for i, g in enumerate(unmatched):
                if _overlaps(p, g):
                    match_idx = i
                    break
            if match_idx is None:
                fp += 1
            else:
                tp += 1
                _ = unmatched.pop(match_idx)
        fn += len(unmatched)
    return tp, fp, fn


def _parse_bioes(tag: str) -> tuple[str, str | None]:
    # "O" -> ("O", None), "B-FOO" -> ("B","FOO"), etc.
    if tag == "O":
        return "O", None
    if "-" not in tag:
        return "O", None
    p, t = tag.split("-", 1)
    return p, t


def _legal_bioes(
    prev_tag: str, prev_type: str | None, curr_tag: str, curr_type: str | None
) -> bool:
    # BIOES legality with type agreement for inside segments
    if prev_tag == "O":
        return curr_tag in ("O", "B", "S")
    if prev_tag == "B":
        return (curr_tag, curr_type) in (("I", prev_type), ("E", prev_type))
    if prev_tag == "I":
        return (curr_tag, curr_type) in (("I", prev_type), ("E", prev_type))
    if prev_tag == "E":
        return curr_tag in ("O", "B", "S")
    if prev_tag == "S":
        return curr_tag in ("O", "B", "S")
    return curr_tag in ("O", "B", "S")  # fallback


def build_bioes_constraints(
    id2label: dict[int, str],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (trans, start, end):
      trans: [C,C] add to emissions[t] when transitioning prev->curr
      start: [C]   add to emissions[0]
      end:   [C]   add at the last step
    Legal = 0.0, illegal = large negative (not -inf to avoid NaNs).
    """
    C = len(id2label)
    NEG = -1e4
    trans = torch.full((C, C), NEG)
    start = torch.full((C,), NEG)
    end = torch.full((C,), NEG)

    # pre-parse
    parts = {i: _parse_bioes(lbl) for i, lbl in id2label.items()}

    # transitions
    for i in range(C):
        pi, ti = parts[i]
        for j in range(C):
            pj, tj = parts[j]
            if _legal_bioes(pi, ti, pj, tj):
                trans[i, j] = 0.0

    # start: cannot start with I/E
    for j in range(C):
        pj, _ = parts[j]
        if pj in ("O", "B", "S"):
            start[j] = 0.0

    # end: should not end on B/I (open entity)
    for i in range(C):
        pi, _ = parts[i]
        if pi in ("O", "E", "S"):
            end[i] = 0.0

    return trans, start, end
