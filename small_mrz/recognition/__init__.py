"""Phase 4 MRZ Recognition package (CNN + BiLSTM + CTC).

Torch-dependent symbols (`MRZCRNN`, evaluation helpers) are imported lazily so the
production ONNX Runtime image can use `MRZRecognizer` without installing PyTorch.
"""

from __future__ import annotations

from typing import Any

from small_mrz.recognition.recognizer import MRZRecognizer, RecognitionResult
from small_mrz.recognition.vocab import (
    BLANK_INDEX,
    MRZ_CHARS,
    NUM_CLASSES,
    character_error_rate,
    ctc_greedy_decode,
    encode_text,
    levenshtein_distance,
)

_LAZY = {
    "MRZCRNN": ("small_mrz.recognition.model", "MRZCRNN"),
    "RecognizerEvalReport": ("small_mrz.recognition.evaluate", "RecognizerEvalReport"),
    "evaluate_recognizer_on_split": ("small_mrz.recognition.evaluate", "evaluate_recognizer_on_split"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module 'small_mrz.recognition' has no attribute {name!r}")


__all__ = [
    "BLANK_INDEX",
    "MRZCRNN",
    "MRZRecognizer",
    "MRZ_CHARS",
    "NUM_CLASSES",
    "RecognitionResult",
    "RecognizerEvalReport",
    "character_error_rate",
    "ctc_greedy_decode",
    "encode_text",
    "evaluate_recognizer_on_split",
    "levenshtein_distance",
]
