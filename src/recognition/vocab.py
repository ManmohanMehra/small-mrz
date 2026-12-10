"""MRZ character vocabulary (A-Z, 0-9, '<'), CTC decoding, and CER edit distance."""

from __future__ import annotations

import numpy as np

# Index 0 is reserved for the CTC blank token.
MRZ_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ<"
BLANK_INDEX = 0
NUM_CLASSES = len(MRZ_CHARS) + 1  # 38 classes (0=blank, 1..37=MRZ_CHARS)

CHAR_TO_IDX: dict[str, int] = {ch: idx + 1 for idx, ch in enumerate(MRZ_CHARS)}
IDX_TO_CHAR: dict[int, str] = {idx + 1: ch for idx, ch in enumerate(MRZ_CHARS)}


def encode_text(text: str) -> list[int]:
    """Encode an MRZ string (`A-Z`, `0-9`, `<`) into 1-based integer class indices."""
    try:
        return [CHAR_TO_IDX[ch] for ch in text]
    except KeyError as exc:
        raise ValueError(f"Unsupported MRZ character {exc.args[0]!r} in {text!r}") from exc


def ctc_greedy_decode(logits: np.ndarray) -> list[tuple[str, float]]:
    """Greedy CTC decode over `(B, T, C)` logits; returns `[(decoded_str, confidence), ...]`.

    Applies numerically stable softmax per frame, collapses consecutive identical class
    predictions, removes `BLANK_INDEX` (0), and reports mean frame probability across
    emitted character tokens (or mean blank probability if empty).
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (B, T, C), got shape {logits.shape}")

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    pred_ids = np.argmax(probs, axis=-1)  # (B, T)
    pred_probs = np.max(probs, axis=-1)   # (B, T)

    results: list[tuple[str, float]] = []
    for b in range(logits.shape[0]):
        chars: list[str] = []
        char_confs: list[float] = []
        prev_id = -1
        for t in range(logits.shape[1]):
            cid = int(pred_ids[b, t])
            p = float(pred_probs[b, t])
            if cid != BLANK_INDEX and cid != prev_id:
                chars.append(IDX_TO_CHAR[cid])
                char_confs.append(p)
            prev_id = cid

        conf = float(np.mean(char_confs)) if char_confs else float(np.mean(pred_probs[b]))
        results.append(("".join(chars), round(conf, 4)))
    return results


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character edit distance between strings `a` and `b`."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost # substitution
            )
        prev = curr
    return prev[-1]


def character_error_rate(predictions: list[str], targets: list[str]) -> float:
    """Compute corpus-level Character Error Rate (total edit distance / total target chars)."""
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have identical length.")
    total_edits = 0
    total_chars = 0
    for pred, tgt in zip(predictions, targets):
        total_edits += levenshtein_distance(pred, tgt)
        total_chars += len(tgt)
    return float(total_edits / total_chars) if total_chars > 0 else 0.0
