"""Unit tests for Phase 4 MRZ vocabulary, CTC decoding, synthetic generator, CRNN, and ONNX."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pytest
import torch

from small_mrz.parser import parse_mrz
from small_mrz.recognition import (
    BLANK_INDEX,
    MRZCRNN,
    MRZRecognizer,
    NUM_CLASSES,
    character_error_rate,
    ctc_greedy_decode,
    encode_text,
    levenshtein_distance,
)
from small_mrz.recognition.synthetic import generate_valid_mrz_lines, render_synthetic_line
from small_mrz.recognition.vocab import CHAR_TO_IDX
from scripts.train_recognizer import export_crnn_to_onnx


def test_vocab_encoding_and_ctc_repeated_filler_decode() -> None:
    encoded = encode_text("P<IND09")
    assert len(encoded) == 7
    assert all(1 <= idx < NUM_CLASSES for idx in encoded)
    with pytest.raises(ValueError):
        encode_text("p<ind")

    # Verify CTC collapses duplicates unless separated by BLANK_INDEX (0):
    # Sequence: 'P', 'P', '<', blank, '<', blank, '<' -> must decode to "P<<<"
    seq = [
        CHAR_TO_IDX["P"],
        CHAR_TO_IDX["P"],
        CHAR_TO_IDX["<"],
        BLANK_INDEX,
        CHAR_TO_IDX["<"],
        BLANK_INDEX,
        CHAR_TO_IDX["<"],
    ]
    logits = np.full((1, len(seq), NUM_CLASSES), -10.0, dtype=np.float32)
    for t, cid in enumerate(seq):
        logits[0, t, cid] = 10.0

    decoded = ctc_greedy_decode(logits)
    assert decoded[0][0] == "P<<<"
    assert decoded[0][1] > 0.99


def test_levenshtein_and_cer() -> None:
    assert levenshtein_distance("L898902C3", "L8989O2C3") == 1
    assert character_error_rate(["ABCD", "EFGH"], ["ABXD", "EFGH"]) == pytest.approx(1 / 8)


def test_synthetic_generator_produces_valid_icao_mrz_and_strips() -> None:
    rng = random.Random(123)
    for fmt in ("TD1", "TD2", "TD3"):
        for _ in range(10):
            lines = generate_valid_mrz_lines(rng, fmt=fmt)
            parsed = parse_mrz(lines, apply_corrections=False)
            assert parsed.mrz_format.value == fmt
            assert parsed.validation.all_checksums_valid is True

    strip = render_synthetic_line(lines[0], rng)
    assert strip.shape == (48, 576)
    assert strip.dtype == np.uint8


def test_crnn_forward_and_onnx_export_parity(tmp_path: Path) -> None:
    model = MRZCRNN()
    model.eval()
    dummy = torch.randn(3, 1, 48, 576)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (3, 144, NUM_CLASSES)

    pt_path = tmp_path / "crnn.pt"
    onnx_path = tmp_path / "crnn.onnx"
    torch.save({"model_state_dict": model.state_dict()}, pt_path)
    max_diff = export_crnn_to_onnx(model, onnx_path)
    assert max_diff < 1e-4

    rec_pt = MRZRecognizer(pt_path, device="cpu")
    rec_ox = MRZRecognizer(onnx_path, num_threads=2)
    for n_lines in (1, 2, 3):
        sample_strips = [np.full((48, 576), 200, dtype=np.uint8) for _ in range(n_lines)]
        res_pt = rec_pt.recognize_lines(sample_strips)
        res_ox = rec_ox.recognize_lines(sample_strips)
        assert len(res_ox.raw_lines) == n_lines
        assert res_pt.raw_lines == res_ox.raw_lines
