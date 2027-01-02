"""
NER training and validation datasets and the Lightning DataModule.

Training only: the pipeline does not import this module.
"""

# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false, reportUnnecessaryComparison=false

import re
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
import lightning.pytorch as pl
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.data.data_collator import DataCollatorForTokenClassification

if TYPE_CHECKING:
    from .ner_constants import SPECIAL_TOKENS_TO_ADD
    from .ner_classes import ascii_lower
else:
    try:
        from .ner_constants import SPECIAL_TOKENS_TO_ADD
        from .ner_classes import ascii_lower
    except ImportError:  # pragma: no cover - supports running as a script
        from ner_constants import SPECIAL_TOKENS_TO_ADD
        from ner_classes import ascii_lower


def _process_document(
    raw: str,
    tokenizer: PreTrainedTokenizerBase,
    label2id: dict[str, int],
    preserve_case: bool = False,
) -> dict[str, object]:
    tag_pattern = re.compile(r"<(section|article|page)>(.*?)</\1>", re.DOTALL)

    # 1) Build cleaned_text while tracking spans in cleaned-text coordinates
    parts: list[str] = []
    spans: list[tuple[int, int, str]] = []  # (start_in_cleaned, end_in_cleaned, tag)
    src_pos = 0
    out_len = 0

    for m in tag_pattern.finditer(raw):
        # text before tag
        pre = raw[src_pos : m.start()]
        parts.append(pre)
        out_len += len(pre)

        tag = m.group(1)
        content = m.group(2)

        # record span in cleaned-text coords
        span_start = out_len
        parts.append(content)
        out_len += len(content)
        span_end = out_len
        spans.append((span_start, span_end, tag))

        src_pos = m.end()

    # tail after last tag
    parts.append(raw[src_pos:])
    cleaned_text = "".join(parts)

    # 2) Tokenize without specials using ASCII-only lowercase mirror; get offsets & word_ids
    norm = cleaned_text if preserve_case else ascii_lower(cleaned_text)
    encoding = tokenizer(
        norm,
        return_offsets_mapping=True,
        truncation=False,
        add_special_tokens=False,
    )
    offsets = cast(list[tuple[int, int]], encoding["offset_mapping"])
    word_ids = encoding.word_ids()
    if word_ids is None:
        raise RuntimeError(
            "Tokenizer did not return word_ids; ensure a fast tokenizer is used."
        )

    encoding_dict = cast(dict[str, object], cast(object, encoding))

    # 3) Locate first token of each word (for word-level labeling & later span logic)
    first_token_idx: list[int] = []
    seen_words = set()
    for i, wid in enumerate(word_ids):
        if wid is None:
            continue
        if wid not in seen_words:
            first_token_idx.append(i)
            seen_words.add(wid)

    # 4) Initialize labels to 'O'
    o_id = label2id["O"]
    labels = [o_id] * len(offsets)

    # 5) Apply BIOES to the FIRST token of each word overlapping each char span
    for c0, c1, tag in spans:
        wid_to_first_tok: dict[int, int] = {}
        for i, wid in enumerate(word_ids):
            if wid is None:
                continue
            t0, t1 = offsets[i]
            if max(t0, c0) < min(t1, c1):  # overlap
                if wid not in wid_to_first_tok:
                    wid_to_first_tok[wid] = i

        if not wid_to_first_tok:
            continue

        ordered_first_toks = sorted(wid_to_first_tok.values())
        if len(ordered_first_toks) == 1:
            if tag in {"section", "article"}:
                raise ValueError(
                    f"Single-token {tag} span found; S-{tag.upper()} is not supported."
                )
            labels[ordered_first_toks[0]] = label2id[f"S-{tag.upper()}"]
        else:
            labels[ordered_first_toks[0]] = label2id[f"B-{tag.upper()}"]
            labels[ordered_first_toks[-1]] = label2id[f"E-{tag.upper()}"]
            for idx in ordered_first_toks[1:-1]:
                labels[idx] = label2id[f"I-{tag.upper()}"]

    # 6) Mask non-first-subword tokens as -100; keep track of first-token indices
    final_labels: list[int] = []
    last_wid = None
    for i, wid in enumerate(word_ids):
        if wid is None:
            final_labels.append(-100)
        elif wid != last_wid:
            final_labels.append(labels[i])
        else:
            final_labels.append(-100)
        last_wid = wid

    encoding_dict["labels"] = final_labels
    encoding_dict["cleaned_text"] = cleaned_text
    encoding_dict["first_token_idx"] = first_token_idx
    return encoding_dict


_ARTICLE_HEADING_PATTERNS = [
    re.compile(r"^\s*ARTICLE\s+[IVXLCDM]+[\.,:;\-\u2014]?\s*(.*)?$", re.IGNORECASE),
    re.compile(r"^\s*ARTICLE\s+\d+[\.,:;\-\u2014]?\s*(.*)?$", re.IGNORECASE),
]
_SECTION_HEADING_PATTERNS = [
    re.compile(r"^\s*SECTION\s+\d+(?:\.\d+)*[\.,:;\-\u2014]?\s*(.*)?$", re.IGNORECASE),
    re.compile(r"^\s*SECTION\s+[A-Z][\.,:;\-\u2014]?\s*(.*)?$", re.IGNORECASE),
]


def _window_bounds(center: int, window: int, num_tokens: int) -> tuple[int, int]:
    if num_tokens <= window:
        return 0, num_tokens
    half = window // 2
    start = max(0, min(center - half, num_tokens - window))
    end = min(start + window, num_tokens)
    return start, end


def _sample_candidates(
    rng: np.random.Generator,
    candidates: list[tuple[int, int]],
    count: int,
) -> list[tuple[int, int]]:
    if count <= 0 or not candidates:
        return []
    if len(candidates) <= count:
        return candidates[:]
    idx = rng.choice(len(candidates), size=count, replace=False)
    return [candidates[int(i)] for i in idx]


def _line_text_matches_heading(line_text: str) -> bool:
    return any(p.match(line_text) for p in _ARTICLE_HEADING_PATTERNS) or any(
        p.match(line_text) for p in _SECTION_HEADING_PATTERNS
    )


class TrainDataset(Dataset[dict[str, object]]):
    """
    Training dataset for NER with token-based sub-sampling strategies.
    This version includes the fix for the off-by-one error in span collection.
    """

    def __init__(
        self,
        data: list[str],
        tokenizer: PreTrainedTokenizerBase,
        label2id: dict[str, int],
        subsample_window: int,
        sampling_mode: str = "boundary_mix",
        seed: int = 42,
        preserve_case: bool = False,
    ):
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.id2label = {idx: label for label, idx in label2id.items()}
        self.subsample_window = subsample_window
        self.sampling_mode = sampling_mode
        self.seed = seed
        self.preserve_case = preserve_case
        self.examples: list[dict[str, object]] = []

        for doc_idx, raw in enumerate(data):
            processed_doc = _process_document(
                raw,
                self.tokenizer,
                self.label2id,
                preserve_case=self.preserve_case,
            )
            rng = np.random.default_rng(seed + doc_idx)
            self._create_samples_from_doc(processed_doc, rng)

    def _entity_spans_for_doc(
        self,
        labels: list[int],
        num_tokens: int,
    ) -> list[tuple[int, int]]:
        o_id = self.label2id["O"]
        first_idxs = [i for i, lab in enumerate(labels) if lab != -100]
        is_ent_word = [labels[i] != o_id for i in first_idxs]
        entity_spans: list[tuple[int, int]] = []
        open_k: int | None = None
        for k, flag in enumerate(is_ent_word):
            if flag and open_k is None:
                open_k = k
            elif (not flag) and (open_k is not None):
                last_k = k - 1
                start_tok = first_idxs[open_k]
                end_tok = (
                    (first_idxs[last_k + 1] - 1)
                    if (last_k + 1 < len(first_idxs))
                    else (num_tokens - 1)
                )
                entity_spans.append((start_tok, end_tok))
                open_k = None
        if open_k is not None:
            entity_spans.append((first_idxs[open_k], num_tokens - 1))
        return entity_spans

    def _boundary_candidates(
        self,
        labels: list[int],
        num_tokens: int,
        rng: np.random.Generator,
    ) -> list[tuple[int, int]]:
        candidates: list[tuple[int, int]] = []
        jitter_max = 64
        target_prefixes = {
            "B-ARTICLE",
            "E-ARTICLE",
            "B-SECTION",
            "E-SECTION",
        }
        for idx, lab_id in enumerate(labels):
            if lab_id == -100:
                continue
            label = self.id2label[lab_id]
            if label not in target_prefixes:
                continue
            jitter = int(rng.integers(-jitter_max, jitter_max + 1))
            start, end = _window_bounds(idx + jitter, self.subsample_window, num_tokens)
            candidates.append((start, end))
        return candidates

    def _hard_negative_candidates(
        self,
        processed_doc: dict[str, object],
        labels: list[int],
        num_tokens: int,
    ) -> list[tuple[int, int]]:
        offsets = cast(list[tuple[int, int]], processed_doc["offset_mapping"])
        cleaned_text = cast(str, processed_doc["cleaned_text"])
        candidates: list[tuple[int, int]] = []
        search_start = 0
        for line in cleaned_text.splitlines():
            if not _line_text_matches_heading(line):
                search_start += len(line) + 1
                continue
            line_start = cleaned_text.find(line, search_start)
            if line_start == -1:
                search_start += len(line) + 1
                continue
            line_end = line_start + len(line)
            search_start = line_end + 1
            overlapping = [
                i
                for i, (start, end) in enumerate(offsets)
                if start < line_end and end > line_start
            ]
            if not overlapping:
                continue
            center = overlapping[len(overlapping) // 2]
            start, end = _window_bounds(center, self.subsample_window, num_tokens)
            if any(label != self.label2id["O"] for label in labels[start:end] if label != -100):
                continue
            candidates.append((start, end))
        return candidates

    def _random_candidates(
        self,
        num_tokens: int,
        rng: np.random.Generator,
        count: int,
    ) -> list[tuple[int, int]]:
        if num_tokens <= 0 or count <= 0:
            return []
        max_start = max(1, num_tokens - self.subsample_window + 1)
        starts = [int(rng.integers(0, max_start)) for _ in range(count)]
        return [(start, min(start + self.subsample_window, num_tokens)) for start in starts]

    def _store_unique_windows(
        self,
        input_ids: list[int],
        labels: list[int],
        windows: list[tuple[int, int]],
    ) -> None:
        seen: set[tuple[int, int]] = set()
        for start, end in windows:
            key = (max(0, start), min(end, len(input_ids)))
            if key in seen or key[0] >= key[1]:
                continue
            seen.add(key)
            self._store_chunk(input_ids[key[0] : key[1]], labels[key[0] : key[1]])

    def _create_boundary_mix_samples(
        self,
        processed_doc: dict[str, object],
        input_ids: list[int],
        labels: list[int],
        entity_spans: list[tuple[int, int]],
        rng: np.random.Generator,
    ) -> None:
        num_tokens = len(input_ids)
        entity_windows: list[tuple[int, int]] = []
        for start, end in entity_spans:
            center = (start + end) // 2
            entity_windows.append(_window_bounds(center, self.subsample_window, num_tokens))

        boundary_windows = self._boundary_candidates(labels, num_tokens, rng)
        hard_negative_windows = self._hard_negative_candidates(processed_doc, labels, num_tokens)
        random_windows = self._random_candidates(num_tokens, rng, count=2)

        base_count = max(len(entity_windows), 1)
        total_target = max(4, int(np.ceil(base_count / 0.4)))
        entity_target = min(len(entity_windows), max(1, int(round(total_target * 0.4))))
        boundary_target = max(1, int(round(total_target * 0.3)))
        hard_negative_target = max(1, int(round(total_target * 0.2)))
        random_target = max(1, total_target - entity_target - boundary_target - hard_negative_target)

        windows = []
        windows.extend(_sample_candidates(rng, entity_windows, entity_target))
        windows.extend(_sample_candidates(rng, boundary_windows, boundary_target))
        windows.extend(_sample_candidates(rng, hard_negative_windows, hard_negative_target))
        windows.extend(_sample_candidates(rng, random_windows, random_target))

        if not windows:
            windows.extend(self._random_candidates(num_tokens, rng, count=2))

        self._store_unique_windows(input_ids, labels, windows)

    def _create_samples_from_doc(
        self, processed_doc: dict[str, object], rng: np.random.Generator
    ) -> None:
        input_ids = cast(list[int], processed_doc["input_ids"])
        labels = cast(list[int], processed_doc["labels"])
        num_tokens = len(input_ids)
        entity_spans = self._entity_spans_for_doc(labels, num_tokens)

        if self.sampling_mode != "boundary_mix":
            raise ValueError(f"Unsupported sampling_mode {self.sampling_mode!r}.")
        self._create_boundary_mix_samples(
            processed_doc, input_ids, labels, entity_spans, rng
        )

    def _store_chunk(self, id_chunk: list[int], label_chunk: list[int]) -> None:
        """Adds special tokens and stores a training example."""
        if self.tokenizer.cls_token_id is None or self.tokenizer.sep_token_id is None:
            raise RuntimeError("Tokenizer is missing CLS/SEP token ids.")
        input_ids = (
            [self.tokenizer.cls_token_id] + id_chunk + [self.tokenizer.sep_token_id]
        )
        labels = [-100] + label_chunk + [-100]
        attention_mask = [1] * len(input_ids)

        self.examples.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return self.examples[idx]


class ValWindowedDataset(Dataset[dict[str, object]]):
    """
    Sliding-window NER dataset for validation, operating on tokens.
    """

    def __init__(
        self,
        data: list[str],
        tokenizer: PreTrainedTokenizerBase,
        label2id: dict[str, int],
        data_collator: DataCollatorForTokenClassification,
        window: int = 510,
        stride: int = 256,
        preserve_case: bool = False,
    ):
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.collator = data_collator
        self.window = window
        self.stride = stride
        self.preserve_case = preserve_case
        self.examples: list[dict[str, object]] = []

        for doc_id, raw in enumerate(data):
            processed_doc = _process_document(
                raw,
                self.tokenizer,
                self.label2id,
                preserve_case=self.preserve_case,
            )

            input_ids = cast(list[int], processed_doc["input_ids"])
            labels = cast(list[int], processed_doc["labels"])
            offset_mapping = cast(
                list[tuple[int, int]], processed_doc["offset_mapping"]
            )
            cleaned_text = cast(str, processed_doc["cleaned_text"])
            num_tokens = len(input_ids)

            for start in range(0, num_tokens, self.stride):
                end = min(start + self.window, num_tokens)

                id_chunk = input_ids[start:end]
                label_chunk = labels[start:end]
                offset_chunk = offset_mapping[start:end]

                if (
                    self.tokenizer.cls_token_id is None
                    or self.tokenizer.sep_token_id is None
                ):
                    raise RuntimeError("Tokenizer is missing CLS/SEP token ids.")
                final_ids = (
                    [self.tokenizer.cls_token_id]
                    + id_chunk
                    + [self.tokenizer.sep_token_id]
                )
                final_labels = [-100] + label_chunk + [-100]
                final_offsets = [(0, 0)] + offset_chunk + [(0, 0)]

                self.examples.append(
                    {
                        "doc_id": doc_id,
                        "window_start": start,
                        "input_ids": final_ids,
                        "attention_mask": [1] * len(final_ids),
                        "labels": final_labels,
                        "offset_mapping": final_offsets,
                        "raw": cleaned_text,
                    }
                )

                if end == num_tokens:
                    break

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return dict(self.examples[idx])

    def collate_fn(self, features: list[dict[str, object]]) -> dict[str, object]:
        doc_ids = [f.pop("doc_id") for f in features]
        starts = [f.pop("window_start") for f in features]
        offsets = [f.pop("offset_mapping") for f in features]
        raw = [f.pop("raw") for f in features]

        batch = self.collator(features)

        batch["doc_id"] = torch.tensor(doc_ids, dtype=torch.long)
        batch["window_start"] = torch.tensor(starts, dtype=torch.long)
        batch["offset_mapping"] = offsets
        batch["raw"] = raw

        return batch


class NERDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for NER task.

    Handles train/val dataset creation and dataloaders.
    """

    def __init__(
        self,
        train_data: list[str],
        val_data: list[str],
        test_data: list[str] | None,
        tokenizer_name: str,
        label_list: list[str],
        batch_size: int,
        train_subsample_window: int,
        num_workers: int,
        sampling_mode: str = "boundary_mix",
        seed: int = 42,
        val_window: int = 510,
        val_stride: int = 256,
        preserve_case: bool = False,
    ):
        """
        Initialize the NER data module.

        Args:
            train_data: Training data strings
            val_data: Validation data strings
            tokenizer_name: HuggingFace tokenizer name
            label_list: List of label names
            batch_size: Batch size for training
            train_subsample_window: Window size for training sub-sampling
            num_workers: Number of data loading workers
            val_window: Window size for validation
            val_stride: Stride size for validation
        """
        super().__init__()
        self.train_data = train_data
        self.val_data = val_data
        self.test_data = test_data
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_dataset: TrainDataset | None = None
        self.val_dataset: ValWindowedDataset | None = None
        self.test_dataset: ValWindowedDataset | None = None
        self.pin_memory = torch.cuda.is_available()
        self.persistent_workers = num_workers > 0

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": SPECIAL_TOKENS_TO_ADD}
        )

        self.train_subsample_window = train_subsample_window
        self.sampling_mode = sampling_mode
        self.seed = seed
        self.val_window = val_window
        self.val_stride = val_stride
        self.preserve_case = preserve_case

        self.label2id = {label: idx for idx, label in enumerate(label_list)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}

        self.data_collator = DataCollatorForTokenClassification(
            tokenizer=self.tokenizer, label_pad_token_id=-100
        )

    class _LoaderKwargs(TypedDict, total=False):
        num_workers: int
        pin_memory: bool
        persistent_workers: bool
        prefetch_factor: int

    def _loader_kwargs(self) -> _LoaderKwargs:
        kwargs: NERDataModule._LoaderKwargs = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "persistent_workers": self.persistent_workers,
        }
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = 4 if self.num_workers >= 4 else 2
        return kwargs

    def setup(self, stage: str | None = None) -> None:
        """
        Set up datasets for training and validation.

        Args:
            stage: Lightning stage
        """
        self.train_dataset = TrainDataset(
            data=self.train_data,
            tokenizer=self.tokenizer,
            label2id=self.label2id,
            subsample_window=self.train_subsample_window,
            sampling_mode=self.sampling_mode,
            seed=self.seed,
            preserve_case=self.preserve_case,
        )
        self.val_dataset = ValWindowedDataset(
            data=self.val_data,
            tokenizer=self.tokenizer,
            label2id=self.label2id,
            data_collator=self.data_collator,
            window=self.val_window,
            stride=self.val_stride,
            preserve_case=self.preserve_case,
        )
        if self.test_data is not None:
            self.test_dataset = ValWindowedDataset(
                data=self.test_data,
                tokenizer=self.tokenizer,
                label2id=self.label2id,
                data_collator=self.data_collator,
                window=self.val_window,
                stride=self.val_stride,
                preserve_case=self.preserve_case,
            )

    def train_dataloader(self) -> DataLoader[dict[str, object]]:
        """Returns DataLoader for training set."""
        if self.train_dataset is None:
            raise RuntimeError("Train dataset not initialized. Call setup() first.")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
            **self._loader_kwargs(),
        )

    def val_dataloader(self) -> DataLoader[dict[str, object]]:
        """Returns DataLoader for validation set."""
        if self.val_dataset is None:
            raise RuntimeError(
                "Validation dataset not initialized. Call setup() first."
            )
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.val_dataset.collate_fn,
            **self._loader_kwargs(),
        )

    def test_dataloader(self) -> DataLoader[dict[str, object]]:
        """Returns DataLoader for test set."""
        if self.test_dataset is None:
            raise RuntimeError("Test dataset not initialized. Call setup() first.")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self.test_dataset.collate_fn,
            **self._loader_kwargs(),
        )
