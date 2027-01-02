"""Page features for the CRF page classifier: text regexes, per-page features and TF-IDF."""

from __future__ import annotations

import math
import re
from typing import cast

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from .page_types import AgreementDocument, FeatureDict

TOC_DOTS_RE = re.compile(r"\.{6,}")
SIG_BLOCK_RE = re.compile(
    r"\bIN WITNESS WHEREOF\b|^\s*(?:By|Title)\s*:",
    re.IGNORECASE | re.MULTILINE,
)
ANNEX_ANCHOR_RE = re.compile(
    r"^\s*(?:EXHIBIT|SCHEDULE|ANNEX|APPENDIX|ATTACHMENT)\b(?:\s+[A-Z0-9][A-Z0-9 .()/_-]*)?\s*$"
)
APPENDIX_ANCHOR_RE = re.compile(
    r"^\s*(?:APPENDIX|ATTACHMENT)\b(?:\s+[A-Z0-9][A-Z0-9 .()/_-]*)?\s*$"
)
DEFINITIONS_HEADING_RE = re.compile(r"^\s*definitions?\s*$", re.IGNORECASE)
LIST_OF_EXHIBITS_RE = re.compile(r"\blist of exhibits\b", re.IGNORECASE)
LIST_OF_SCHEDULES_RE = re.compile(r"\blist of schedules\b", re.IGNORECASE)
PARTICULARS_RE = re.compile(r"\bparticulars of\b", re.IGNORECASE)
FORM_OF_RE = re.compile(r"\bform of\b", re.IGNORECASE)
ARTICLE_RE = re.compile(r"\barticle\b", re.IGNORECASE)
SECTION_RE = re.compile(r"\bsection\b", re.IGNORECASE)
ARTICLE_HEADING_RE = re.compile(r"^\s*article\s+[0-9ivxlcdm]+\b", re.IGNORECASE)
SECTION_HEADING_RE = re.compile(
    r"^\s*(?:section|clause)?\s*\d+(?:\.\d+)*(?:\([a-z0-9]+\))*[\.\)]?\s+[A-Z]",
    re.IGNORECASE,
)
ANNEX_KEYWORD_RE = re.compile(
    r"\b(?:schedule|schedules|exhibit|exhibits|annex|annexes|appendix|appendices|attachment|attachments)\b",
    re.IGNORECASE,
)
DEFINED_TERM_RE = re.compile(r"[\"“][A-Z][^\"”]{1,80}[\"”]")
EXECUTED_AS_DEED_RE = re.compile(r"\bexecuted\s+\(?.{0,30}as a deed\b", re.IGNORECASE)
WITNESS_SIGNATURE_RE = re.compile(r"\bsignature of witness\b", re.IGNORECASE)
WITNESS_ADDRESS_RE = re.compile(r"\bwitness name\s*:|\baddress\s*:", re.IGNORECASE)
WITNESS_OCCUPATION_RE = re.compile(r"\boccupation\s*:", re.IGNORECASE)
COUNTERPART_RE = re.compile(r"\bcounterparts?\b", re.IGNORECASE)
TABLE_OF_CONTENTS_RE = re.compile(r"^\s*table of contents\b", re.IGNORECASE)
INTENTIONALLY_OMITTED_RE = re.compile(r"\bintentionally omitted\b", re.IGNORECASE)
STANDALONE_AGREEMENT_TITLE_RE = re.compile(
    r"^\s*(?:form of\s+)?[A-Z][A-Z0-9 ,.'&()/:-]{0,120}\bagreement\b",
    re.IGNORECASE,
)
LEADING_FRAGMENT_RE = re.compile(r"[A-Z][A-Za-z&'/-]*(?:\s+[A-Z][A-Za-z&'/-]*){0,5}")


def _count_leading_heading_fragments(page_text: str) -> int:
    leading_text = page_text[:220].replace("\n", " ")
    matches = [
        match.group().strip()
        for match in LEADING_FRAGMENT_RE.finditer(leading_text)
        if len(match.group().split()) <= 6 and len(match.group().strip()) >= 4
    ]
    fragment_count = 0
    for fragment in matches:
        alpha_tokens = re.findall(r"[A-Za-z][A-Za-z&'/-]*", fragment)
        if len(alpha_tokens) < 2:
            continue
        fragment_count += 1
    return fragment_count


def extract_page_features(page_text: str, page_number: int, total_pages: int) -> FeatureDict:
    safe_total_pages = max(total_pages, 1)
    char_count = max(len(page_text), 1)
    lines = page_text.splitlines() or [page_text]
    stripped_lines = [line.strip() for line in lines]
    avg_line_length = float(sum(len(line) for line in stripped_lines)) / max(len(stripped_lines), 1)
    short_line_ratio = float(sum(len(line) <= 40 for line in stripped_lines)) / max(len(stripped_lines), 1)

    alpha_tokens = re.findall(r"[A-Za-z][A-Za-z&'.-]*", page_text)
    all_caps_tokens = [
        token
        for token in alpha_tokens
        if len(token) > 1 and token.upper() == token
    ]
    all_caps_ratio = float(len(all_caps_tokens)) / max(len(alpha_tokens), 1)

    top_lines = [line for line in stripped_lines if line][:5]
    has_annex_anchor = any(ANNEX_ANCHOR_RE.match(line.upper()) for line in top_lines)
    has_appendix_anchor = any(APPENDIX_ANCHOR_RE.match(line.upper()) for line in top_lines)
    has_definitions_heading = any(DEFINITIONS_HEADING_RE.match(line) for line in top_lines)
    has_article_heading = any(ARTICLE_HEADING_RE.match(line) for line in top_lines)
    has_section_heading = any(SECTION_HEADING_RE.match(line) for line in top_lines)
    starts_with_table_of_contents = any(TABLE_OF_CONTENTS_RE.match(line) for line in top_lines[:2])
    has_standalone_agreement_title = any(
        STANDALONE_AGREEMENT_TITLE_RE.match(line) for line in top_lines[:3]
    )
    has_intentionally_omitted = bool(INTENTIONALLY_OMITTED_RE.search(" ".join(top_lines[:3])))
    non_empty_lines = [line for line in stripped_lines if line]
    heading_like_lines = [
        line
        for line in non_empty_lines[:8]
        if any(char.isalpha() for char in line) and line == line.upper()
    ]
    heading_line_ratio = float(len(heading_like_lines)) / max(len(non_empty_lines[:8]), 1)
    quoted_term_count = len(DEFINED_TERM_RE.findall(page_text))
    annex_keyword_count = len(ANNEX_KEYWORD_RE.findall(page_text))
    section_heading_count = sum(bool(SECTION_HEADING_RE.match(line)) for line in non_empty_lines[:12])
    article_heading_count = sum(bool(ARTICLE_HEADING_RE.match(line)) for line in non_empty_lines[:12])
    leading_heading_fragment_count = _count_leading_heading_fragments(page_text)
    page_index = page_number - 1
    pages_remaining = max(total_pages - page_number, 0)
    has_executed_as_deed = bool(EXECUTED_AS_DEED_RE.search(page_text))
    has_witness_signature = bool(WITNESS_SIGNATURE_RE.search(page_text))
    has_witness_address = bool(WITNESS_ADDRESS_RE.search(page_text))
    has_witness_occupation = bool(WITNESS_OCCUPATION_RE.search(page_text))
    witness_block_combo = (
        has_executed_as_deed and (has_witness_signature or has_witness_address or has_witness_occupation)
    )

    return {
        "page_index": float(page_index),
        "pages_remaining": float(pages_remaining),
        "relative_page": float(page_number) / float(safe_total_pages),
        "in_first_quintile": page_number <= math.ceil(safe_total_pages * 0.2),
        "in_first_decile": page_number <= math.ceil(safe_total_pages * 0.1),
        "in_last_quintile": page_number > (safe_total_pages - math.ceil(safe_total_pages * 0.2)),
        "in_last_decile": page_number > (safe_total_pages - math.ceil(safe_total_pages * 0.1)),
        "whitespace_ratio": float(sum(char.isspace() for char in page_text)) / float(char_count),
        "avg_line_length": avg_line_length,
        "short_line_ratio": short_line_ratio,
        "heading_line_ratio": heading_line_ratio,
        "is_all_caps_heavy": all_caps_ratio >= 0.35,
        "has_article_heading": has_article_heading,
        "has_section_heading": has_section_heading,
        "article_heading_count": float(article_heading_count),
        "section_heading_count": float(section_heading_count),
        "section_mentions": float(len(SECTION_RE.findall(page_text))),
        "article_mentions": float(len(ARTICLE_RE.findall(page_text))),
        "has_toc_dots": bool(TOC_DOTS_RE.search(page_text)),
        "has_sig_block": bool(SIG_BLOCK_RE.search(page_text)),
        "has_annex_anchor": has_annex_anchor,
        "has_appendix_anchor": has_appendix_anchor,
        "has_definitions_heading": has_definitions_heading,
        "starts_with_table_of_contents": starts_with_table_of_contents,
        "has_standalone_agreement_title": has_standalone_agreement_title,
        "has_intentionally_omitted": has_intentionally_omitted,
        "has_list_of_exhibits": bool(LIST_OF_EXHIBITS_RE.search(page_text)),
        "has_list_of_schedules": bool(LIST_OF_SCHEDULES_RE.search(page_text)),
        "has_particulars_heading": bool(PARTICULARS_RE.search(page_text)),
        "has_form_of": bool(FORM_OF_RE.search(page_text)),
        "has_counterparts": bool(COUNTERPART_RE.search(page_text)),
        "has_executed_as_deed": has_executed_as_deed,
        "has_witness_signature": has_witness_signature,
        "has_witness_address": has_witness_address,
        "has_witness_occupation": has_witness_occupation,
        "witness_block_combo": witness_block_combo,
        "annex_keyword_count": float(annex_keyword_count),
        "leading_heading_fragment_count": float(leading_heading_fragment_count),
        "late_disclosure_heading_cluster": (
            leading_heading_fragment_count >= 3
            and (float(page_number) / float(safe_total_pages)) >= 0.55
            and not has_section_heading
            and not has_article_heading
            and not starts_with_table_of_contents
        ),
        "quoted_term_count": float(quoted_term_count),
        "quoted_term_ratio": float(quoted_term_count) / max(len(alpha_tokens), 1),
    }


def fit_tfidf_vectorizer(page_texts: list[str], *, max_features: int = 100) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(max_features=max_features)
    _ = vectorizer.fit(page_texts)
    return vectorizer


def _is_annex_context_page(feature_dict: FeatureDict) -> bool:
    return bool(
        feature_dict["has_annex_anchor"]
        or feature_dict["has_appendix_anchor"]
        or feature_dict["has_list_of_exhibits"]
        or feature_dict["has_list_of_schedules"]
        or feature_dict["has_definitions_heading"]
        or feature_dict["has_particulars_heading"]
        or float(feature_dict["annex_keyword_count"]) >= 3.0
    )


def _is_attached_subdocument_entry_page(feature_dict: FeatureDict) -> bool:
    relative_page = float(feature_dict["relative_page"])
    if relative_page < 0.45:
        return False
    return bool(
        feature_dict["has_annex_anchor"]
        or feature_dict["has_appendix_anchor"]
        or feature_dict["has_standalone_agreement_title"]
        or feature_dict["starts_with_table_of_contents"]
    )


def append_next_page_annex_feature(page_features: list[FeatureDict]) -> list[FeatureDict]:
    enriched_features: list[FeatureDict] = []
    last_annex_context_index: int | None = None
    annex_context_indices: list[int] = []
    last_attached_subdocument_index: int | None = None
    attached_subdocument_indices: list[int] = []
    for index, feature_dict in enumerate(page_features):
        enriched = dict(feature_dict)
        if _is_annex_context_page(feature_dict):
            last_annex_context_index = index
            annex_context_indices.append(index)
        if _is_attached_subdocument_entry_page(feature_dict):
            last_attached_subdocument_index = index
            attached_subdocument_indices.append(index)
        prev_page_has_annex_anchor = False
        prev_page_has_appendix_anchor = False
        prev_page_has_definitions_heading = False
        prev_page_has_section_heading = False
        prev_page_has_sig_block = False
        prev_page_has_attached_subdocument_entry = False
        prev_page_relative_page = 0.0
        if index > 0:
            prev_page_has_annex_anchor = bool(page_features[index - 1]["has_annex_anchor"])
            prev_page_has_appendix_anchor = bool(page_features[index - 1]["has_appendix_anchor"])
            prev_page_has_definitions_heading = bool(
                page_features[index - 1]["has_definitions_heading"]
            )
            prev_page_has_section_heading = bool(page_features[index - 1]["has_section_heading"])
            prev_page_has_sig_block = bool(page_features[index - 1]["has_sig_block"])
            prev_page_has_attached_subdocument_entry = _is_attached_subdocument_entry_page(
                page_features[index - 1]
            )
            prev_page_relative_page = float(page_features[index - 1]["relative_page"])
        next_page_has_annex_anchor = False
        next_page_has_appendix_anchor = False
        next_page_has_definitions_heading = False
        next_page_has_section_heading = False
        next_page_has_sig_block = False
        next_page_has_attached_subdocument_entry = False
        next_page_relative_page = 1.0
        if index + 1 < len(page_features):
            next_page_has_annex_anchor = bool(page_features[index + 1]["has_annex_anchor"])
            next_page_has_appendix_anchor = bool(page_features[index + 1]["has_appendix_anchor"])
            next_page_has_definitions_heading = bool(
                page_features[index + 1]["has_definitions_heading"]
            )
            next_page_has_section_heading = bool(page_features[index + 1]["has_section_heading"])
            next_page_has_sig_block = bool(page_features[index + 1]["has_sig_block"])
            next_page_has_attached_subdocument_entry = _is_attached_subdocument_entry_page(
                page_features[index + 1]
            )
            next_page_relative_page = float(page_features[index + 1]["relative_page"])
        annex_context_count_last_5 = sum(annex_index >= index - 4 for annex_index in annex_context_indices)
        has_prior_annex_context = last_annex_context_index is not None and last_annex_context_index < index
        attached_subdocument_count_last_8 = sum(
            attached_index >= index - 7 for attached_index in attached_subdocument_indices
        )
        has_prior_attached_subdocument = (
            last_attached_subdocument_index is not None and last_attached_subdocument_index < index
        )
        pages_since_last_attached_subdocument = (
            float(index - last_attached_subdocument_index)
            if has_prior_attached_subdocument and last_attached_subdocument_index is not None
            else float(len(page_features))
        )
        pages_since_last_annex_context = (
            float(index - last_annex_context_index)
            if has_prior_annex_context and last_annex_context_index is not None
            else float(len(page_features))
        )
        enriched["prev_page_has_annex_anchor"] = prev_page_has_annex_anchor
        enriched["prev_page_has_appendix_anchor"] = prev_page_has_appendix_anchor
        enriched["prev_page_has_definitions_heading"] = prev_page_has_definitions_heading
        enriched["prev_page_has_section_heading"] = prev_page_has_section_heading
        enriched["prev_page_has_sig_block"] = prev_page_has_sig_block
        enriched["prev_page_has_attached_subdocument_entry"] = prev_page_has_attached_subdocument_entry
        enriched["prev_page_relative_page"] = prev_page_relative_page
        enriched["has_prior_annex_context"] = has_prior_annex_context
        enriched["pages_since_last_annex_context"] = pages_since_last_annex_context
        enriched["recent_annex_context_count_5"] = float(annex_context_count_last_5)
        enriched["recent_annex_context_window_3"] = annex_context_count_last_5 >= 1 and pages_since_last_annex_context <= 3.0
        enriched["recent_annex_context_window_10"] = annex_context_count_last_5 >= 1 and pages_since_last_annex_context <= 10.0
        enriched["has_prior_attached_subdocument"] = has_prior_attached_subdocument
        enriched["pages_since_last_attached_subdocument"] = pages_since_last_attached_subdocument
        enriched["recent_attached_subdocument_count_8"] = float(attached_subdocument_count_last_8)
        enriched["recent_attached_subdocument_window_40"] = (
            attached_subdocument_count_last_8 >= 1 and pages_since_last_attached_subdocument <= 40.0
        )
        enriched["next_page_has_annex_anchor"] = next_page_has_annex_anchor
        enriched["next_page_has_appendix_anchor"] = next_page_has_appendix_anchor
        enriched["next_page_has_definitions_heading"] = next_page_has_definitions_heading
        enriched["next_page_has_section_heading"] = next_page_has_section_heading
        enriched["next_page_has_sig_block"] = next_page_has_sig_block
        enriched["next_page_has_attached_subdocument_entry"] = next_page_has_attached_subdocument_entry
        enriched["next_page_relative_page"] = next_page_relative_page
        enriched_features.append(enriched)
    return enriched_features


def build_agreement_documents(df: pd.DataFrame) -> list[AgreementDocument]:
    documents: list[AgreementDocument] = []
    for agreement_uuid, group in df.groupby("agreement_uuid", sort=False):
        documents.append(
            AgreementDocument(
                agreement_uuid=str(agreement_uuid),
                page_texts=[str(text) for text in group["page_text"].tolist()],
                labels=[str(label) for label in group["label"].tolist()],
            )
        )
    return documents


def build_feature_sequences(
    documents: list[AgreementDocument],
    vectorizer: TfidfVectorizer,
) -> list[list[FeatureDict]]:
    flattened_page_texts = [page_text for doc in documents for page_text in doc.page_texts]
    tfidf_matrix = cast(csr_matrix, vectorizer.transform(flattened_page_texts))
    feature_names = [
        f"tfidf_word_{feature_name}"
        for feature_name in vectorizer.get_feature_names_out().tolist()
    ]

    sequences: list[list[FeatureDict]] = []
    row_offset = 0
    for document in documents:
        total_pages = len(document.page_texts)
        page_features: list[FeatureDict] = []
        for page_number, page_text in enumerate(document.page_texts, start=1):
            features = extract_page_features(
                page_text=page_text,
                page_number=page_number,
                total_pages=total_pages,
            )
            tfidf_row = tfidf_matrix.getrow(row_offset)
            for column_index, score in zip(
                cast(np.ndarray, tfidf_row.indices),
                cast(np.ndarray, tfidf_row.data),
                strict=True,
            ):
                features[feature_names[int(column_index)]] = float(score)
            page_features.append(features)
            row_offset += 1
        sequences.append(append_next_page_annex_feature(page_features))
    return sequences
