from typing import Dict, Any, List
from datasets import load_from_disk, Dataset, DatasetDict
import torch
from edgevqa.constants import SYSTEM_PROMPT
from collections import Counter


def _get_answer(row):
    """
    Pick the most frequent (majority) answer among annotators.
    For 'unanswerable' type, always return 'unanswerable'.
    """
    # If the answer_type is explicitly unanswerable
    if row.get("answer_type") == "unanswerable":
        return "unanswerable"

    answers = row.get("answers", [])
    if not answers:
        return "unanswerable"

    # Collect all non-empty answers (strings or dicts)
    collected = []
    for a in answers:
        if isinstance(a, dict):
            ans = a.get("answer", "").strip().lower()
        else:
            ans = str(a).strip().lower()
        if ans and ans != "unanswerable":
            collected.append(ans)

    if not collected:
        return "unanswerable"

    # Majority vote
    counter = Counter(collected)
    majority_answer, _ = counter.most_common(1)[0]
    return majority_answer


def format_row_to_messages(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Turn your HF row -> Qwen chat format with image + text.
    Expects columns: image (path), question (str), answers (str|list)
    """
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image", "image": row["image"]},
            {"type": "text",  "text": row["question"]},
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": _get_answer(row)}
        ]},
    ]

def load_vizwiz_hf(root: str) -> DatasetDict:
    """
    Load your already-built HF dataset from disk.
    It must contain splits like train/val/test (test may be unlabeled).
    """
    ds = load_from_disk(root)
    if isinstance(ds, Dataset):
        # If someone saved a single Dataset, wrap it
        ds = DatasetDict({"train": ds})
    return ds

def map_to_messages(ds_split: Dataset) -> List[List[Dict[str, Any]]]:
    # We keep it simple: return a Python list that TRL can consume directly
    return [format_row_to_messages(r) for r in ds_split]


def _image_token_ids_from_processor(processor) -> set:
    """
    Derive image token ids from tokenizer special tokens, robust to version changes.
    Falls back to common Qwen2-VL ids if needed.
    """
    toks = []
    special = getattr(processor.tokenizer, "special_tokens_map_extended", None) or {}
    addl = getattr(processor.tokenizer, "additional_special_tokens", None) or []
    all_special = set()
    for v in special.values():
        if isinstance(v, list): all_special.update(v)
        elif isinstance(v, str): all_special.add(v)
    all_special.update(addl)

    # Collect tokens that look like image markers
    image_like = [t for t in all_special if "image" in t.lower() or "vision" in t.lower()]
    ids = set()
    for t in image_like:
        try:
            tid = processor.tokenizer.convert_tokens_to_ids(t)
            if tid is not None and tid != processor.tokenizer.unk_token_id:
                ids.add(tid)
        except Exception:
            pass

    # Fallback to known Qwen2-VL-ish ids (harmless if absent)
    if not ids:
        ids.update({151652, 151653, 151655})
    return ids

def make_sft_collate_fn(processor):
    """
    Data collator for TRL SFTTrainer with Qwen2.5-VL:
    - Applies chat template
    - Packs vision inputs
    - Masks PAD and image tokens in labels
    """
    image_token_ids = _image_token_ids_from_processor(processor)

    def collate_fn(examples: List[List[Dict[str, Any]]]) -> Dict[str, torch.Tensor]:
        # Apply chat template per sample (no tokenization yet)
        texts = [processor.apply_chat_template(ex, tokenize=False) for ex in examples]

        # Extract (possibly multiple) image inputs for each example
        # The processor can accept `images=[...]` parallel to text
        image_inputs = []
        for ex in examples:
            # gather all image payloads in the "user" turn
            imgs = []
            for turn in ex:
                if turn["role"] == "user":
                    for c in turn["content"]:
                        if c.get("type") == "image":
                            imgs.append(c["image"])
            image_inputs.append(imgs if imgs else None)

        batch = processor(
            text=texts,
            images=image_inputs,
            return_tensors="pt",
            padding=True,
        )

        labels = batch["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        labels[labels == pad_id] = -100
        for iid in image_token_ids:
            labels[labels == iid] = -100
        batch["labels"] = labels
        return batch

    return collate_fn
