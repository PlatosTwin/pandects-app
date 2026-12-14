"""
BIOES tag helpers: repair, span conversion, span metrics and decode constraints.
"""

# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false, reportUnnecessaryComparison=false

import torch


def _singleton_tag(typ: str) -> str:
    # We intentionally do NOT support S-ARTICLE / S-SECTION
    if typ in {"ARTICLE", "SECTION"}:
        return f"E-{typ}"  # close immediately
    return f"S-{typ}"


def repair_bioes(tags: list[str]) -> list[str]:
    """
    Make a best-effort repair of illegal BIOES sequences.
    - Lone I-* without a preceding B-*: -> B-*
    - E-* without open entity: -> S-*, unless Article or Section,
        then E (ideally never happens)
    - B-* followed directly by O or B-*: -> S-* (close immediately),
        unless Article or Section, then E (ideally never happens)
    - I-* followed by O/B-*: -> E-* (close)
    """
    repaired = tags[:]
    open_type = None
    for i, t in enumerate(repaired):
        if t == "O":
            if open_type is not None:
                # close previous entity
                repaired[i - 1] = f"E-{open_type}"
                open_type = None
            continue

        pref = t[0]  # B/I/E/S
        typ = t[2:] if len(t) > 2 else ""
        if pref == "B":
            if open_type is not None:
                repaired[i - 1] = f"E-{open_type}"
            # peek next
            nxt = repaired[i + 1] if i + 1 < len(repaired) else "O"
            if nxt.startswith(("O", "B", "S")):
                repaired[i] = _singleton_tag(typ)
                open_type = None
            else:
                open_type = typ

        elif pref == "I":
            if open_type is None or typ != open_type:
                # convert to B
                repaired[i] = f"B-{typ}"
                # same logic as B for immediate close
                nxt = repaired[i + 1] if i + 1 < len(repaired) else "O"
                if nxt.startswith(("O", "B", "S")):
                    repaired[i] = _singleton_tag(typ)
                    open_type = None
                else:
                    open_type = typ
            else:
                # potentially close if next breaks
                nxt = repaired[i + 1] if i + 1 < len(repaired) else "O"
                if nxt.startswith(("O", "B", "S")):
                    repaired[i] = f"E-{typ}"
                    open_type = None

        elif pref == "E":
            if open_type is None or typ != open_type:
                repaired[i] = _singleton_tag(typ)
                open_type = None
            else:
                open_type = None

        elif pref == "S":
            if open_type is not None:
                repaired[i - 1] = f"E-{open_type}"
                open_type = None
            # S-* is already a closed single, nothing to do
        else:
            repaired[i] = "O"

    if open_type is not None:
        # close trailing open entity
        repaired[-1] = f"E-{open_type}"
    return repaired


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
