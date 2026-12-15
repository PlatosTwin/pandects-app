"""Safe tag repairs on XML build DataFrames, kept only when they improve the hard-rule result."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false

import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import replace
from typing import List, Protocol, Tuple, cast

import pandas as pd

from etl.domain.f_xml import generate_xml
from etl.domain.missing_heading_tags import insert_missing_section_heading_tags
from etl.domain.sentence_split_titles import repair_sentence_split_section_titles
from etl.domain.xml_hard_rules import (
    SECTION_NONSEQ_DETAIL_RE,
    SPLIT_ARTICLE_NUMBER_DIGIT_RE,
    SPLIT_SECTION_NUMBER_DIGIT_RE,
    TAGGED_SECTION_TAG_RE,
    TAGGED_STRUCTURAL_TAG_RE,
    XML_REASON_SECTION_NON_SEQUENTIAL,
    XML_REASON_XML_PARSE_FAILURE,
    XMLHardRuleViolation,
    bare_article_marker_number,
    extract_article_number,
    extract_section_numbers,
    find_hard_rule_violations,
)
from etl.domain.xml_tag_repairs import (
    SectionGap,
    XMLTagRepairStats,
    apply_body_start_tag_repairs,
    dedupe_adjacent_same_number_headings,
    merge_number_only_section_titles,
    move_split_word_tails_into_headings,
    normalize_no_space_section_prefixes,
    section_title_is_whole_number_article_heading,
    section_title_starts_with_same_article_decimal,
    split_leading_page_number_section_tags,
    split_combined_omitted_heading_tags,
    split_combined_missing_section_tags,
    unwrap_bare_article_tags_before_other_article_sections,
    unwrap_bare_number_section_tags,
    unwrap_inline_section_reference_tags,
    unwrap_same_line_cross_article_section_tags,
    unwrap_section_of_reference_tags,
    unwrap_standalone_section_label_tags,
    unwrap_stray_decimal_section_tags,
    wrap_untagged_article_headings_before_first_sections,
)


class LoggerProtocol(Protocol):
    def info(self, msg: str, *args: object) -> None: ...


class ContextProtocol(Protocol):
    @property
    def log(self) -> LoggerProtocol: ...


def _section_gaps_from_violations(
    violations: List[XMLHardRuleViolation],
) -> List[SectionGap]:
    gaps: List[SectionGap] = []
    for violation in violations:
        if violation.reason_code != XML_REASON_SECTION_NON_SEQUENTIAL:
            continue
        match = SECTION_NONSEQ_DETAIL_RE.search(violation.reason_detail)
        if not match:
            continue
        article_num = extract_article_number(match.group("title").strip("'"))
        if article_num is None:
            continue
        gaps.append(
            SectionGap(
                article_num=article_num,
                expected=int(match.group("expected")),
                found=int(match.group("found")),
            )
        )
    return gaps


def _with_toc_titles(gaps: List[SectionGap], df: pd.DataFrame) -> List[SectionGap]:
    """The gaps, each with the TOC text that gives the title printed for a section number."""
    xml_rows, _ = generate_xml(df)
    if not xml_rows:
        return gaps
    toc = ET.fromstring(xml_rows[0].xml).find("tableOfContents")
    if toc is None:
        return gaps
    toc_text = "\n".join(node.text or "" for node in toc.iter("text"))
    return [replace(gap, toc_text=toc_text) for gap in gaps]


def _hard_rule_result_for_df(
    df: pd.DataFrame,
) -> Tuple[Counter[str], List[XMLHardRuleViolation]]:
    xml_rows, generation_failures = generate_xml(df)
    counts: Counter[str] = Counter()
    violations: List[XMLHardRuleViolation] = []
    if generation_failures:
        counts["xml_generation_failure"] += len(generation_failures)
    for xml_row in xml_rows:
        try:
            root = ET.fromstring(xml_row.xml)
        except ET.ParseError:
            counts[XML_REASON_XML_PARSE_FAILURE] += 1
            continue
        row_violations = find_hard_rule_violations(root)
        violations.extend(row_violations)
        counts.update(violation.reason_code for violation in row_violations)
    return counts, violations


def _safe_hard_rule_improvement(
    before_counts: Counter[str],
    after_counts: Counter[str],
) -> bool:
    if not before_counts:
        return False
    if set(after_counts) - set(before_counts):
        return False
    if any(after_counts[reason] > before_counts[reason] for reason in after_counts):
        return False
    return sum(after_counts.values()) < sum(before_counts.values())


def _source_page_type(row: pd.Series) -> object:
    gold_label = row.get("gold_label")
    if isinstance(gold_label, str) and gold_label.strip():
        return gold_label
    return row.get("source_page_type")


def _apply_tag_repair_to_body_rows(
    df: pd.DataFrame,
    repair_name: str,
    gaps: List[SectionGap],
) -> Tuple[pd.DataFrame, XMLTagRepairStats]:
    out = df.copy()
    total_stats = XMLTagRepairStats()
    for idx, row in out.iterrows():
        if _source_page_type(row) != "body":
            continue
        tagged_output = row.get("tagged_output")
        if not isinstance(tagged_output, str) or not tagged_output.strip():
            continue
        if repair_name == "split_omitted":
            repaired, stats = split_combined_omitted_heading_tags(tagged_output)
        elif repair_name == "split_combined":
            repaired, stats = split_combined_missing_section_tags(tagged_output, gaps)
        elif repair_name == "body_start":
            repaired, stats = apply_body_start_tag_repairs(tagged_output)
        elif repair_name == "unwrap_bare_number_sections":
            repaired, stats = unwrap_bare_number_section_tags(tagged_output)
        elif repair_name == "unwrap_standalone_section_labels":
            repaired, stats = unwrap_standalone_section_label_tags(tagged_output)
        elif repair_name == "normalize_no_space_section_prefixes":
            repaired, stats = normalize_no_space_section_prefixes(tagged_output)
        elif repair_name == "move_split_word_tails_into_headings":
            repaired, stats = move_split_word_tails_into_headings(tagged_output)
        elif repair_name == "repair_sentence_split_section_titles":
            raw_page_content = row.get("raw_page_content")
            repaired, stats = repair_sentence_split_section_titles(
                tagged_output,
                raw_page_content if isinstance(raw_page_content, str) else None,
            )
        elif repair_name == "split_leading_page_number_sections":
            repaired, stats = split_leading_page_number_section_tags(tagged_output)
        elif repair_name == "unwrap_inline_section_references":
            repaired, stats = unwrap_inline_section_reference_tags(tagged_output)
        elif repair_name == "unwrap_section_of_references":
            repaired, stats = unwrap_section_of_reference_tags(tagged_output)
        elif repair_name == "merge_number_only_section_titles":
            repaired, stats = merge_number_only_section_titles(tagged_output)
        elif repair_name == "unwrap_stray_decimal_sections":
            repaired, stats = unwrap_stray_decimal_section_tags(tagged_output)
        elif repair_name == "dedupe_adjacent_headings":
            repaired, stats = dedupe_adjacent_same_number_headings(tagged_output)
        elif repair_name == "unwrap_same_line_cross_article_sections":
            repaired, stats = unwrap_same_line_cross_article_section_tags(tagged_output)
        elif repair_name == "unwrap_bare_articles_before_other_article_sections":
            repaired, stats = unwrap_bare_article_tags_before_other_article_sections(tagged_output)
        elif repair_name == "insert_missing":
            repaired, stats = insert_missing_section_heading_tags(tagged_output, gaps)
        elif repair_name == "wrap_untagged_article":
            repaired, stats = wrap_untagged_article_headings_before_first_sections(tagged_output)
        else:
            raise ValueError(f"Unknown XML tag repair: {repair_name}")
        total_stats.update(stats)
        if repaired != tagged_output:
            out.at[idx, "tagged_output"] = repaired
    return out, total_stats


def _apply_cross_row_article_heading_repairs(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, XMLTagRepairStats]:
    out = df.copy()
    stats = XMLTagRepairStats()
    body_rows = cast(pd.DataFrame, out[out.apply(_source_page_type, axis=1) == "body"])
    if body_rows.empty:
        return out, stats
    if "page_order" in body_rows.columns:
        body_rows = body_rows.sort_values(["page_order", "page_uuid"], kind="stable")

    section_positions: list[tuple[object, int, int, str]] = []
    for idx, row in body_rows.iterrows():
        tagged_output = row.get("tagged_output")
        if not isinstance(tagged_output, str) or not tagged_output.strip():
            continue
        for match in TAGGED_SECTION_TAG_RE.finditer(tagged_output):
            section_positions.append((idx, match.start(), match.end(), match.group(1).strip()))

    replacements_by_idx: dict[object, dict[tuple[int, int], str]] = {}
    for current, following in zip(section_positions, section_positions[1:]):
        idx, start, end, title = current
        _next_idx, _next_start, _next_end, next_title = following
        stats.attempts["promote_cross_row_whole_number_sections_to_articles"] += 1
        article_num = section_title_is_whole_number_article_heading(title)
        if article_num is None:
            continue
        if not section_title_starts_with_same_article_decimal(next_title, article_num):
            continue
        replacements_by_idx.setdefault(idx, {})[(start, end)] = f"<article>{title}</article>"
        stats.applied["promote_cross_row_whole_number_sections_to_articles"] += 1

    for idx, replacements in replacements_by_idx.items():
        tagged_output = out.at[idx, "tagged_output"]
        if not isinstance(tagged_output, str):
            continue
        pieces: list[str] = []
        last = 0
        for (start, end), replacement in sorted(replacements.items()):
            pieces.append(tagged_output[last:start])
            pieces.append(replacement)
            last = end
        pieces.append(tagged_output[last:])
        out.at[idx, "tagged_output"] = "".join(pieces)

    return out, stats


def _heading_article_context_number(tag_name: str, title: str) -> int | None:
    if tag_name.lower() == "article":
        return extract_article_number(title)
    article_num = section_title_is_whole_number_article_heading(title)
    if article_num is not None:
        return int(article_num)
    section_numbers = extract_section_numbers(title)
    if section_numbers is not None:
        return section_numbers[0]
    return None


def _apply_article_sequence_heading_repairs(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, XMLTagRepairStats]:
    out = df.copy()
    stats = XMLTagRepairStats()
    body_rows = cast(pd.DataFrame, out[out.apply(_source_page_type, axis=1) == "body"])
    if body_rows.empty:
        return out, stats
    if "page_order" in body_rows.columns:
        body_rows = body_rows.sort_values(["page_order", "page_uuid"], kind="stable")

    heading_positions: list[tuple[object, int, int, str, str, int | None]] = []
    for idx, row in body_rows.iterrows():
        tagged_output = row.get("tagged_output")
        if not isinstance(tagged_output, str) or not tagged_output.strip():
            continue
        for match in TAGGED_STRUCTURAL_TAG_RE.finditer(tagged_output):
            tag_name = match.group("tag").lower()
            title = match.group("title").strip()
            heading_positions.append(
                (
                    idx,
                    match.start(),
                    match.end(),
                    tag_name,
                    title,
                    _heading_article_context_number(tag_name, title),
                )
            )

    replacements_by_idx: dict[object, dict[tuple[int, int], str]] = {}
    for pos, heading in enumerate(heading_positions):
        idx, start, end, tag_name, title, _article_context_num = heading
        if tag_name != "section":
            continue
        stats.attempts["promote_sequence_whole_number_sections_to_articles"] += 1
        article_num_text = section_title_is_whole_number_article_heading(title)
        if article_num_text is None:
            continue
        article_num = int(article_num_text)
        previous_article_num = (
            heading_positions[pos - 1][5]
            if pos > 0
            else None
        )
        next_article_num = (
            heading_positions[pos + 1][5]
            if pos + 1 < len(heading_positions)
            else None
        )
        follows_previous_article = previous_article_num == article_num - 1
        precedes_next_article = next_article_num == article_num + 1
        starts_sequence = previous_article_num is None and article_num == 1 and precedes_next_article
        follows_article_sequence_gap = (
            follows_previous_article
            and (next_article_num is None or next_article_num > article_num)
        )
        if not (precedes_next_article or starts_sequence or follows_article_sequence_gap):
            continue
        replacements_by_idx.setdefault(idx, {})[(start, end)] = f"<article>{title}</article>"
        stats.applied["promote_sequence_whole_number_sections_to_articles"] += 1

    for idx, replacements in replacements_by_idx.items():
        tagged_output = out.at[idx, "tagged_output"]
        if not isinstance(tagged_output, str):
            continue
        pieces: list[str] = []
        last = 0
        for (start, end), replacement in sorted(replacements.items()):
            pieces.append(tagged_output[last:start])
            pieces.append(replacement)
            last = end
        pieces.append(tagged_output[last:])
        out.at[idx, "tagged_output"] = "".join(pieces)

    return out, stats


def _split_section_digit_title_candidates(
    title: str,
    *,
    article_num: int,
) -> list[tuple[int, str]]:
    candidates: list[tuple[int, str]] = []
    section_match = SPLIT_SECTION_NUMBER_DIGIT_RE.match(title)
    if section_match is not None and int(section_match.group("article")) == article_num:
        section_num = int(section_match.group("head") + section_match.group("tail"))
        candidates.append(
            (
                section_num,
                title[: section_match.start("gap")] + title[section_match.end("gap") :],
            )
        )

    article_match = SPLIT_ARTICLE_NUMBER_DIGIT_RE.match(title)
    if article_match is not None and int(article_match.group("head") + article_match.group("tail")) == article_num:
        candidates.append(
            (
                int(article_match.group("section")),
                title[: article_match.start("gap")] + title[article_match.end("gap") :],
            )
        )
    return candidates


def _apply_split_section_number_digit_repairs(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, XMLTagRepairStats]:
    out = df.copy()
    stats = XMLTagRepairStats()
    body_rows = cast(pd.DataFrame, out[out.apply(_source_page_type, axis=1) == "body"])
    if body_rows.empty:
        return out, stats
    if "page_order" in body_rows.columns:
        body_rows = body_rows.sort_values(["page_order", "page_uuid"], kind="stable")

    section_positions: list[tuple[object, int, int, str, int | None, int | None]] = []
    current_article_num: int | None = None
    for idx, row in body_rows.iterrows():
        tagged_output = row.get("tagged_output")
        if not isinstance(tagged_output, str) or not tagged_output.strip():
            continue
        for match in TAGGED_STRUCTURAL_TAG_RE.finditer(tagged_output):
            tag_name = match.group("tag").lower()
            title = match.group("title").strip()
            if tag_name == "article":
                current_article_num = extract_article_number(title)
                continue
            parsed_section = extract_section_numbers(title)
            parsed_section_num = (
                parsed_section[1]
                if parsed_section is not None and parsed_section[0] == current_article_num
                else None
            )
            section_positions.append(
                (
                    idx,
                    match.start(),
                    match.end(),
                    title,
                    current_article_num,
                    parsed_section_num,
                )
            )

    replacements_by_idx: dict[object, dict[tuple[int, int], str]] = {}
    for pos, section_position in enumerate(section_positions):
        idx, start, end, title, article_num, _parsed_section_num = section_position
        stats.attempts["join_split_section_number_digits"] += 1
        if article_num is None:
            continue

        previous_section_num: int | None = None
        for previous in reversed(section_positions[:pos]):
            if previous[4] != article_num:
                break
            if previous[5] is not None:
                previous_section_num = previous[5]
                break

        next_section_num: int | None = None
        for following in section_positions[pos + 1 :]:
            if following[4] != article_num:
                break
            if following[5] is not None:
                next_section_num = following[5]
                break

        if previous_section_num is None or next_section_num is None:
            continue
        for repaired_section_num, repaired_title in _split_section_digit_title_candidates(
            title,
            article_num=article_num,
        ):
            previous_supports_repair = previous_section_num == repaired_section_num - 1
            next_supports_repair = next_section_num == repaired_section_num + 1
            prior_sequence_allows_repair = previous_section_num < repaired_section_num
            following_sequence_allows_repair = next_section_num > repaired_section_num
            if not (
                (previous_supports_repair and following_sequence_allows_repair)
                or (next_supports_repair and prior_sequence_allows_repair)
            ):
                continue
            replacements_by_idx.setdefault(idx, {})[(start, end)] = (
                f"<section>{repaired_title}</section>"
            )
            stats.applied["join_split_section_number_digits"] += 1
            break

    for idx, replacements in replacements_by_idx.items():
        tagged_output = out.at[idx, "tagged_output"]
        if not isinstance(tagged_output, str):
            continue
        pieces: list[str] = []
        last = 0
        for (start, end), replacement in sorted(replacements.items()):
            pieces.append(tagged_output[last:start])
            pieces.append(replacement)
            last = end
        pieces.append(tagged_output[last:])
        out.at[idx, "tagged_output"] = "".join(pieces)

    return out, stats


def _merge_article_title_parts(left_title: str, right_title: str) -> str:
    left = left_title.strip()
    right = right_title.strip()
    if left.endswith("."):
        return f"{left} {right}"
    return f"{left}. {right}"


def _apply_split_article_title_repairs(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, XMLTagRepairStats]:
    out = df.copy()
    stats = XMLTagRepairStats()
    body_rows = cast(pd.DataFrame, out[out.apply(_source_page_type, axis=1) == "body"])
    if body_rows.empty:
        return out, stats
    if "page_order" in body_rows.columns:
        body_rows = body_rows.sort_values(["page_order", "page_uuid"], kind="stable")

    heading_positions: list[tuple[object, int, int, str, str]] = []
    for idx, row in body_rows.iterrows():
        tagged_output = row.get("tagged_output")
        if not isinstance(tagged_output, str) or not tagged_output.strip():
            continue
        for match in TAGGED_STRUCTURAL_TAG_RE.finditer(tagged_output):
            heading_positions.append(
                (
                    idx,
                    match.start(),
                    match.end(),
                    match.group("tag").lower(),
                    match.group("title").strip(),
                )
            )

    replacements_by_idx: dict[object, dict[tuple[int, int], str]] = {}
    for pos, heading in enumerate(heading_positions[:-2]):
        idx, start, end, tag_name, title = heading
        stats.attempts["merge_split_article_title_tags"] += 1
        if tag_name != "article":
            continue
        article_num = bare_article_marker_number(title)
        if article_num is None:
            continue
        next_idx, next_start, next_end, next_tag_name, next_title = heading_positions[pos + 1]
        if next_tag_name != "article":
            continue
        if extract_article_number(next_title) is not None:
            continue
        following_tag_name = heading_positions[pos + 2][3]
        following_title = heading_positions[pos + 2][4]
        if following_tag_name != "section":
            continue
        following_section_numbers = extract_section_numbers(following_title)
        if following_section_numbers is None or following_section_numbers[0] != article_num:
            continue

        replacements_by_idx.setdefault(idx, {})[(start, end)] = (
            f"<article>{_merge_article_title_parts(title, next_title)}</article>"
        )
        replacements_by_idx.setdefault(next_idx, {})[(next_start, next_end)] = ""
        stats.applied["merge_split_article_title_tags"] += 1

    for idx, replacements in replacements_by_idx.items():
        tagged_output = out.at[idx, "tagged_output"]
        if not isinstance(tagged_output, str):
            continue
        pieces: list[str] = []
        last = 0
        for (start, end), replacement in sorted(replacements.items()):
            pieces.append(tagged_output[last:start])
            pieces.append(replacement)
            last = end
        pieces.append(tagged_output[last:])
        out.at[idx, "tagged_output"] = "".join(pieces)

    return out, stats


def apply_safe_xml_tag_repairs_to_df(
    df: pd.DataFrame,
    *,
    context: ContextProtocol | None = None,
    log_prefix: str = "xml_asset",
) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    accepted_counts: Counter[str] = Counter()
    rejected_counts: Counter[str] = Counter()
    out, direct_text_stats = _apply_tag_repair_to_body_rows(
        out,
        "normalize_no_space_section_prefixes",
        [],
    )
    out, split_tail_stats = _apply_tag_repair_to_body_rows(
        out,
        "move_split_word_tails_into_headings",
        [],
    )
    direct_text_stats.update(split_tail_stats)
    out, sentence_split_stats = _apply_tag_repair_to_body_rows(
        out,
        "repair_sentence_split_section_titles",
        [],
    )
    direct_text_stats.update(sentence_split_stats)

    for agreement_uuid in out["agreement_uuid"].drop_duplicates().tolist():
        agreement_mask = out["agreement_uuid"] == agreement_uuid
        current_df = out.loc[agreement_mask].copy()
        current_counts, current_violations = _hard_rule_result_for_df(current_df)
        if not current_counts:
            continue

        for repair_name in (
            "split_omitted",
            "split_combined",
            "body_start",
            "unwrap_bare_number_sections",
            "unwrap_standalone_section_labels",
            "split_leading_page_number_sections",
            "unwrap_inline_section_references",
            "unwrap_section_of_references",
            "merge_number_only_section_titles",
            "unwrap_stray_decimal_sections",
            "dedupe_adjacent_headings",
            "unwrap_same_line_cross_article_sections",
            "unwrap_bare_articles_before_other_article_sections",
            "article_sequence",
            "join_split_digits",
            "split_article_title",
            "cross_row_article",
            "wrap_untagged_article",
            "insert_missing",
        ):
            gaps = _section_gaps_from_violations(current_violations)
            if repair_name in {"split_combined", "insert_missing"} and not gaps:
                continue
            if repair_name == "insert_missing":
                gaps = _with_toc_titles(gaps, current_df)
            if repair_name == "cross_row_article":
                candidate_df, stats = _apply_cross_row_article_heading_repairs(current_df)
                if stats.applied:
                    candidate_df, followup_stats = _apply_tag_repair_to_body_rows(
                        candidate_df,
                        "wrap_untagged_article",
                        gaps,
                    )
                    stats.update(followup_stats)
                    candidate_df, followup_stats = _apply_tag_repair_to_body_rows(
                        candidate_df,
                        "split_omitted",
                        gaps,
                    )
                    stats.update(followup_stats)
            elif repair_name == "article_sequence":
                candidate_df, stats = _apply_article_sequence_heading_repairs(current_df)
                if stats.applied:
                    candidate_df, followup_stats = _apply_tag_repair_to_body_rows(
                        candidate_df,
                        "wrap_untagged_article",
                        gaps,
                    )
                    stats.update(followup_stats)
                    candidate_df, followup_stats = _apply_tag_repair_to_body_rows(
                        candidate_df,
                        "split_omitted",
                        gaps,
                    )
                    stats.update(followup_stats)
            elif repair_name == "join_split_digits":
                candidate_df, stats = _apply_split_section_number_digit_repairs(current_df)
            elif repair_name == "split_article_title":
                candidate_df, stats = _apply_split_article_title_repairs(current_df)
            else:
                candidate_df, stats = _apply_tag_repair_to_body_rows(
                    current_df,
                    repair_name,
                    gaps,
                )
            if not stats.applied:
                continue
            candidate_counts, candidate_violations = _hard_rule_result_for_df(candidate_df)
            if _safe_hard_rule_improvement(current_counts, candidate_counts):
                current_df = candidate_df
                current_counts = candidate_counts
                current_violations = candidate_violations
                accepted_counts[repair_name] += 1
            else:
                rejected_counts[repair_name] += 1

        out.loc[agreement_mask, "tagged_output"] = current_df["tagged_output"]

    if context is not None and (direct_text_stats.applied or accepted_counts or rejected_counts):
        context.log.info(
            "%s: xml tag repairs direct_text=%s accepted=%s rejected=%s",
            log_prefix,
            dict(direct_text_stats.applied),
            dict(accepted_counts),
            dict(rejected_counts),
        )
    return out
