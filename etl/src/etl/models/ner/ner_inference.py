"""
Sliding-window NER inference. The pipeline loads it through `defs/resources.py`.
"""
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportAny=false

from typing import Callable, TYPE_CHECKING, TypeAlias, cast

import torch

torch.set_float32_matmul_precision("high")
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

from transformers import AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

if TYPE_CHECKING:
    from .ner_constants import SPECIAL_TOKENS_TO_ADD
    from .ner_classes import NERTagger, ascii_lower
    from .torch_device import select_torch_device
else:
    try:
        from .ner_constants import SPECIAL_TOKENS_TO_ADD
        from .ner_classes import NERTagger, ascii_lower
        from .torch_device import select_torch_device
    except ImportError:  # pragma: no cover - supports running as a script
        from ner_constants import SPECIAL_TOKENS_TO_ADD
        from ner_classes import NERTagger, ascii_lower
        from torch_device import select_torch_device

WindowItem: TypeAlias = dict[str, list[int]]

SPECIAL_TOKENS: list[str] = [str(token) for token in SPECIAL_TOKENS_TO_ADD]


class NERInference:
    """
    Token-window NER inference that returns:
      - tagged (str): XML-tagged text
      - low_count (int): number of low-confidence tokens
      - spans (list[dict]): contiguous low-confidence token spans
      - tokens (list[dict]): token-level records below threshold
    """

    def __init__(
        self,
        ckpt_path: str,
        label_list: list[str] | None,
        review_threshold: float = 0.5,
        window_batch_size: int = 32,
        window: int = 510,
        stride: int = 256,
    ) -> None:
        self.device = select_torch_device()

        self.model: NERTagger = NERTagger.load_from_checkpoint(
            ckpt_path, map_location=self.device
        )
        _ = self.model.to(self.device)
        _ = self.model.eval()

        # tokenizer consistent with training (special tokens added, no resize needed at inference)
        hparams = cast(object, self.model.hparams)
        model_name = cast(str, getattr(hparams, "model_name"))
        self.tokenizer: PreTrainedTokenizerBase = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(model_name, use_fast=True),
        )
        added_tokens = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": SPECIAL_TOKENS}
        )
        if added_tokens > 0:
            _ = self.model.model.resize_token_embeddings(len(self.tokenizer))

        # Fallbacks for essential token IDs (safe-guards)
        pad_token_id = cast(int | None, self.tokenizer.pad_token_id)
        if pad_token_id is None:
            eos_token = cast(str | None, self.tokenizer.eos_token)
            unk_token = cast(str | None, self.tokenizer.unk_token)
            self.tokenizer.pad_token = eos_token or unk_token or "[PAD]"
        cls_token_id = cast(int | None, self.tokenizer.cls_token_id)
        if cls_token_id is None:
            bos_token = cast(str | None, self.tokenizer.bos_token)
            unk_token = cast(str | None, self.tokenizer.unk_token)
            self.tokenizer.cls_token = bos_token or unk_token or "[CLS]"
        sep_token_id = cast(int | None, self.tokenizer.sep_token_id)
        if sep_token_id is None:
            eos_token = cast(str | None, self.tokenizer.eos_token)
            unk_token = cast(str | None, self.tokenizer.unk_token)
            self.tokenizer.sep_token = eos_token or unk_token or "[SEP]"

        # >>> Use id2label/label2id from checkpoint to avoid order drift
        ckpt_id2label = cast(dict[int, str], getattr(hparams, "id2label"))
        self.id2label = {int(k): str(v) for k, v in ckpt_id2label.items()}
        self.label2id = {v: k for k, v in self.id2label.items()}
        self.label_list = [self.id2label[i] for i in range(len(self.id2label))]

        # Optional: validate if user passes label_list
        if label_list is not None:
            if list(label_list) != self.label_list:
                message = f"label_list provided to NERInference does not match the checkpoint label order.\nCheckpoint: {self.label_list}\nProvided:   {list(label_list)}"
                raise ValueError(message)

        self.C = len(self.label_list)
        self.review_threshold = review_threshold
        self.window_batch_size = window_batch_size
        self.window = window
        self.stride = stride
        self.preserve_case = bool(getattr(hparams, "preserve_case", False))

    # ---------------- Token aggregation over sliding windows (logit stitching) ----------------
    def _repair_bioes_ids(self, seq: list[int]) -> list[int]:
        out = seq[:]
        for t in range(len(out)):
            lab = self.id2label[out[t]]
            if lab == "O" or lab.startswith(("B-", "S-")):
                continue
            if t == 0:
                ent = lab.split("-", 1)[1]
                out[t] = self.label2id.get(f"B-{ent}", out[t])
                continue
            prev = self.id2label[out[t - 1]]
            if prev == "O" or prev.startswith(("E-", "S-")):
                ent = lab.split("-", 1)[1]
                out[t] = self.label2id.get(f"B-{ent}", out[t])
            elif prev.startswith(("B-", "I-")):
                prev_ent = prev.split("-", 1)[1]
                cur_ent = lab.split("-", 1)[1]
                if prev_ent != cur_ent:
                    out[t] = self.label2id.get(f"B-{cur_ent}", out[t])
        return out

    def _collapse_to_word_level(
        self,
        text: str,
        preds: list[int],
        confidences: list[float],
        offsets: list[tuple[int, int]],
        avg_logits: torch.Tensor,
        word_ids: list[int | None],
    ) -> tuple[list[int], list[float], list[tuple[int, int]], list[str], torch.Tensor]:
        first_token_indices: list[int] = []
        word_offsets: list[tuple[int, int]] = []
        word_index_by_id: dict[int, int] = {}

        for tok_idx, wid in enumerate(word_ids):
            if wid is None:
                continue
            start, end = offsets[tok_idx]
            if end <= start:
                continue
            word_idx = word_index_by_id.get(wid)
            if word_idx is None:
                word_index_by_id[wid] = len(word_offsets)
                first_token_indices.append(tok_idx)
                word_offsets.append((start, end))
                continue
            cur_start, cur_end = word_offsets[word_idx]
            word_offsets[word_idx] = (min(cur_start, start), max(cur_end, end))

        if not first_token_indices:
            empty_logits = torch.zeros((0, self.C), dtype=torch.float32)
            return [], [], [], [], empty_logits

        collapsed_offsets: list[tuple[int, int]] = []
        kept_first_token_indices: list[int] = []
        for first_token_idx, (start, end) in zip(first_token_indices, word_offsets):
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if end <= start:
                continue
            collapsed_offsets.append((start, end))
            kept_first_token_indices.append(first_token_idx)

        collapsed_preds = [preds[idx] for idx in kept_first_token_indices]
        collapsed_confidences = [confidences[idx] for idx in kept_first_token_indices]
        collapsed_tokens = [text[start:end] for start, end in collapsed_offsets]
        index_tensor = torch.tensor(kept_first_token_indices, dtype=torch.long)
        collapsed_logits = avg_logits.index_select(0, index_tensor)

        return (
            collapsed_preds,
            collapsed_confidences,
            collapsed_offsets,
            collapsed_tokens,
            collapsed_logits,
        )

    def _decode_first_subwords(
        self, avg_logits: torch.Tensor, word_ids: list[int | None]
    ) -> list[int]:
        """
        Run constrained Viterbi over first-subword positions only, then copy each
        word's label onto its continuation subwords.

        Training masks continuation subwords (-100) and never scores transitions
        through them, so decoding over every subword lets untrained emissions
        force spurious E->B splits inside a heading.
        """
        o_id = self.label2id["O"]
        first_idxs: list[int] = []
        word_pos: list[int] = []  # per token: index into first_idxs, or -1
        last_wid: int | None = None
        for tok_idx, wid in enumerate(word_ids):
            if wid is None:
                word_pos.append(-1)
            elif wid != last_wid:
                first_idxs.append(tok_idx)
                word_pos.append(len(first_idxs) - 1)
            else:
                word_pos.append(len(first_idxs) - 1)
            last_wid = wid

        if not first_idxs:
            return [o_id] * len(word_ids)

        index_tensor = torch.tensor(first_idxs, dtype=torch.long)
        word_logits = avg_logits.index_select(0, index_tensor)
        word_preds = cast(
            list[int],
            self.model.decode_constrained_doc(word_logits.to(self.device))
            .detach()
            .cpu()
            .tolist(),
        )
        return [word_preds[pos] if pos >= 0 else o_id for pos in word_pos]

    def _predict_tokens(
        self, text: str
    ) -> tuple[list[int], list[float], list[tuple[int, int]], list[str], torch.Tensor]:
        """
        Stitch per-token predictions across overlapping windows by averaging LOGITS
        (to match validation), then compute confidences from softmax(avg_logits) and
        apply a light BIOES repair on the predicted tag sequence.

        Returns:
            preds        : List[int]            # predicted label ids per token
            confidences  : List[float]          # max prob per token (from softmax(avg_logits))
            offsets      : List[tuple[int,int]] # original char offsets per token
            toks         : List[str]            # token strings
            avg_logits   : torch.Tensor         # [T, C] averaged logits on CPU
        """
        norm = text if self.preserve_case else ascii_lower(text)
        encoding = cast(
            object,
            self.tokenizer(
                norm,
                return_tensors="pt",
                return_offsets_mapping=True,
                truncation=False,
                add_special_tokens=False,
            ),
        )
        enc_full = cast(dict[str, torch.Tensor], encoding)
        input_ids = enc_full["input_ids"][0]  # [T]
        offsets_tensor = enc_full["offset_mapping"][0]
        offsets_raw = cast(list[list[int]], offsets_tensor.tolist())
        offsets = [(int(s), int(e)) for s, e in offsets_raw]
        word_ids_fn = cast(Callable[[int], list[int | None]], getattr(encoding, "word_ids"))
        word_ids = word_ids_fn(0)
        convert_ids = cast(
            Callable[[list[int]], list[str]],
            getattr(self.tokenizer, "convert_ids_to_tokens"),
        )
        toks = convert_ids(cast(list[int], input_ids.tolist()))
        T = int(input_ids.numel())

        if T == 0:
            empty_logits = torch.zeros((0, self.C), dtype=torch.float32)
            return [], [], [], [], empty_logits

        # --- Accumulate LOGITS (not probabilities) across overlapping windows ---
        sum_logits = torch.zeros((T, self.C), device="cpu")
        counts = torch.zeros(T, device="cpu")

        # Build token windows; add CLS/SEP per chunk
        windows: list[WindowItem] = []
        bounds: list[tuple[int, int]] = []  # (start_tok, end_tok)
        i = 0
        while i < T:
            j = min(i + self.window, T)
            chunk_ids = cast(list[int], input_ids[i:j].tolist())
            cls_id = cast(int, self.tokenizer.cls_token_id)
            sep_id = cast(int, self.tokenizer.sep_token_id)
            windows.append(
                {
                    "input_ids": [cls_id] + chunk_ids + [sep_id],
                    "attention_mask": [1] * (len(chunk_ids) + 2),
                }
            )
            bounds.append((i, j))
            if j == T:
                break
            i += self.stride

        # Batched inference -> return LOGITS with CLS/SEP removed
        def _infer_logits(batch_items: list[WindowItem]) -> list[torch.Tensor]:
            max_len = max(len(x["input_ids"]) for x in batch_items)
            pad_id = cast(int, self.tokenizer.pad_token_id)

            ids: list[list[int]] = [
                x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"]))
                for x in batch_items
            ]
            mask: list[list[int]] = [
                x["attention_mask"] + [0] * (max_len - len(x["attention_mask"]))
                for x in batch_items
            ]

            ids_t = torch.tensor(ids, device=self.device)
            mask_t = torch.tensor(mask, device=self.device)
            with torch.no_grad():
                logits = cast(
                    torch.Tensor,
                    self.model(input_ids=ids_t, attention_mask=mask_t).logits,
                )  # [B,L,C]

            outs: list[torch.Tensor] = []
            for lg, m in zip(logits, mask_t):
                true_len = int(m.sum().item())  # includes CLS/SEP; pads are 0
                if true_len <= 2:
                    outs.append(lg[0:0])  # empty
                else:
                    outs.append(lg[1 : true_len - 1])  # strip CLS/SEP
            return outs

        all_logits: list[torch.Tensor] = []
        for k in range(0, len(windows), self.window_batch_size):
            all_logits.extend(_infer_logits(windows[k : k + self.window_batch_size]))

        # Accumulate per-token LOGITS over window overlaps
        for (s, e), lg_tok in zip(bounds, all_logits):
            span = min(e - s, lg_tok.size(0))
            if span <= 0:
                continue
            sum_logits[s : s + span] += lg_tok[:span].to("cpu")
            counts[s : s + span] += 1

        # Average logits like validation; then derive probs/confidence/preds
        avg_logits = sum_logits / counts.unsqueeze(-1).clamp(min=1.0)
        probs = torch.softmax(avg_logits, dim=-1)
        confidences = cast(list[float], probs.max(dim=-1)[0].tolist())
        preds = self._decode_first_subwords(avg_logits, word_ids)
        preds, confidences, offsets, toks, avg_logits = self._collapse_to_word_level(
            text,
            preds,
            confidences,
            offsets,
            avg_logits,
            word_ids,
        )
        preds = self._repair_bioes_ids(preds)
        return preds, confidences, offsets, toks, avg_logits

    # ---------------- Pretty print from token labels via offsets ----------------
    def _pretty_print_from_tokens(
        self, text: str, preds: list[int], offsets: list[tuple[int, int]]
    ) -> str:
        def ent(lid: int) -> str:
            tag = self.id2label.get(lid, "O")
            return "O" if tag == "O" else tag.split("-", 1)[1].lower()

        def begins_entity(lid: int) -> bool:
            return self.id2label.get(lid, "O").startswith(("B-", "S-"))

        res = []
        cur_ent = "O"
        pos = 0  # last emitted char pos in source text

        for lid, (s, e) in zip(preds, offsets):
            if e == 0 or s >= e:
                continue
            tok_ent = ent(lid)
            # A B-/S- label starts a new entity even when it has the same type
            # as the one before it (e.g. two adjacent section headings).
            if tok_ent != cur_ent or (tok_ent != "O" and begins_entity(lid)):
                if cur_ent != "O":
                    res.append(f"</{cur_ent}>")
                if pos < s:
                    res.append(text[pos:s])
                    pos = s
                if tok_ent != "O":
                    res.append(f"<{tok_ent}>")
                cur_ent = tok_ent
            elif pos < s:
                res.append(text[pos:s])
                pos = s
            res.append(text[s:e])
            pos = e

        if pos < len(text):
            res.append(text[pos:])
        if cur_ent != "O":
            res.append(f"</{cur_ent}>")
        return "".join(res)

    # ---------------- Low-confidence spans over tokens ----------------
    def _token_spans(
        self, preds: list[int], confs: list[float], offsets: list[tuple[int, int]]
    ) -> tuple[int, list[dict[str, object]]]:
        low_idxs = [i for i, c in enumerate(confs) if c < self.review_threshold]
        low_count = len(low_idxs)
        spans: list[dict[str, object]] = []
        if not low_idxs:
            return low_count, spans

        def ent_name(lid: int) -> str:
            lab = self.id2label[lid]
            return lab.split("-", 1)[1].lower() if "-" in lab else lab.lower()

        start = low_idxs[0]
        cur_lab = preds[start]
        acc = [confs[start]]
        prev = start

        for i in low_idxs[1:]:
            if i == prev + 1 and preds[i] == cur_lab:
                acc.append(confs[i])
                prev = i
            else:
                spans.append(
                    {
                        "entity": ent_name(cur_lab),
                        "avg_confidence": sum(acc) / len(acc),
                        # character offsets relative to ORIGINAL untagged text
                        "start_char": (
                            int(offsets[start][0])
                            if offsets[start][1] > 0
                            else int(offsets[start][0])
                        ),
                        "end_char": (
                            int(offsets[prev][1])
                            if offsets[prev][1] > 0
                            else int(offsets[prev][0])
                        ),
                    }
                )
                start = i
                cur_lab = preds[i]
                acc = [confs[i]]
                prev = i

        spans.append(
            {
                "entity": ent_name(cur_lab),
                "avg_confidence": sum(acc) / len(acc),
                "start_char": (
                    int(offsets[start][0])
                    if offsets[start][1] > 0
                    else int(offsets[start][0])
                ),
                "end_char": (
                    int(offsets[prev][1])
                    if offsets[prev][1] > 0
                    else int(offsets[prev][0])
                ),
            }
        )
        return low_count, spans

    # ---------------- Public API ----------------
    # 2) label() gains a flag and optionally returns token_probs
    def label(
        self,
        texts: list[str],
        verbose: bool = False,
        return_token_probs: bool = False,  # <— new flag
    ) -> list[dict[str, object]]:
        results: list[dict[str, object]] = []
        for idx, text in enumerate(texts):
            preds, confs, offsets, _, avg_logits = self._predict_tokens(text)
            tagged = self._pretty_print_from_tokens(text, preds, offsets)
            low_count, spans = self._token_spans(preds, confs, offsets)

            tokens_below: list[dict[str, object]] = []
            for i, ((s, e), conf, lid) in enumerate(zip(offsets, confs, preds)):
                if e == 0 or s >= e:
                    continue
                if conf < self.review_threshold:
                    lab = self.id2label[lid]
                    tokens_below.append(
                        {
                            "i": i,
                            "token": text[s:e],
                            "start": s,
                            "end": e,
                            "entity": (
                                lab.split("-", 1)[1].lower()
                                if "-" in lab
                                else lab.lower()
                            ),
                            "confidence": conf,
                        }
                    )

            out: dict[str, object] = {
                "tagged": tagged,
                "low_count": low_count,
                "spans": spans,
                "tokens": tokens_below,
            }

            if return_token_probs:
                # Build full per-token probability vectors (from stitched avg_logits)
                probs_full = cast(
                    list[list[float]], torch.softmax(avg_logits, dim=-1).tolist()
                )
                token_probs = []
                for i, ((s, e), lid, pv) in enumerate(zip(offsets, preds, probs_full)):
                    if e == 0 or s >= e:
                        continue
                    token_probs.append(
                        {
                            "i": i,
                            "token": text[s:e],
                            "start": s,
                            "end": e,
                            "pred_class": self.id2label[lid],
                            "confidence": max(pv),
                            "probs": {
                                self.id2label[c]: float(pv[c]) for c in range(self.C)
                            },
                        }
                    )
                out["token_probs"] = token_probs

            if verbose:
                print(f"\n=== Text #{idx} ===")
                print(tagged)
                print(
                    f"\n[low-confidence tokens < {self.review_threshold}]: {low_count}"
                )
                if spans:
                    print("\nUncertain spans (token-level):")
                    for sp in spans:
                        print(f" - {sp}")
                else:
                    print("No spans below threshold.")

            results.append(out)
        return results
