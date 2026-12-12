"""Unit tests for Phase 5 end-to-end pipeline, image validation, and filler alignment."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from small_mrz.detector.models import DetectionResult, MRZBox
from small_mrz.pipeline import (
    ImageValidationError,
    MRZPipeline,
    align_filler_lengths,
    validate_and_decode_image,
)
from small_mrz.recognition.recognizer import RecognitionResult

ICAO_TD3 = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
]


class _StubDetector:
    def __init__(self, boxes: list[MRZBox]) -> None:
        self._boxes = boxes

    def detect(self, image: np.ndarray, *, conf_threshold: float | None = None) -> DetectionResult:
        h, w = image.shape[:2]
        return DetectionResult(boxes=list(self._boxes), inference_ms=2.5, image_size=(w, h))


class _StubRecognizer:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def recognize_lines(self, line_images: list[np.ndarray]) -> RecognitionResult:
        out = self._lines[: len(line_images)]
        confs = [0.99] * len(out)
        return RecognitionResult(raw_lines=out, line_confidences=confs, mean_confidence=0.99, inference_ms=1.8)


def test_validate_and_decode_image_checks_bounds_and_corruption() -> None:
    with pytest.raises(ImageValidationError, match="Empty"):
        validate_and_decode_image(b"")
    with pytest.raises(ImageValidationError, match="Invalid or corrupt"):
        validate_and_decode_image(b"not-an-image")

    tiny = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ImageValidationError, match="smaller than minimum"):
        validate_and_decode_image(tiny)

    ok_img = np.full((300, 500, 3), 220, dtype=np.uint8)
    ok_bytes = cv2.imencode(".jpg", ok_img)[1].tobytes()
    val = validate_and_decode_image(ok_bytes)
    assert (val.width, val.height) == (500, 300)


def test_align_filler_lengths_is_traceable_and_never_touches_non_fillers() -> None:
    # Missing 1 trailing '<' on line 1 (43 chars instead of 44) -> padded with traceable record.
    short_l1 = [ICAO_TD3[0][:-1], ICAO_TD3[1]]
    aligned, fixes = align_filler_lengths(short_l1)
    assert aligned == ICAO_TD3
    assert len(fixes) == 1
    assert fixes[0].reason == "trailing_filler_padding"

    # Extra 1 trailing '<' -> trimmed cleanly.
    long_l1 = [ICAO_TD3[0] + "<", ICAO_TD3[1]]
    aligned2, fixes2 = align_filler_lengths(long_l1)
    assert aligned2 == ICAO_TD3
    assert len(fixes2) == 1
    assert fixes2[0].reason == "trailing_filler_trim"

    # Non-'<' character at end of 45-char line 2 must NOT be silently truncated!
    bad_l2 = [ICAO_TD3[0], ICAO_TD3[1] + "9"]
    unchanged, fixes3 = align_filler_lengths(bad_l2)
    assert unchanged == bad_l2
    assert fixes3 == []

    # A filler dropped from the middle of the long `<` run is restored and logged.
    l2_missing = ICAO_TD3[1].replace("<<<<<", "<<<<", 1)
    aligned4, fixes4 = align_filler_lengths([ICAO_TD3[0], l2_missing])
    assert aligned4 == ICAO_TD3
    assert [f.reason for f in fixes4] == ["inner_filler_restore"]


def test_end_to_end_pipeline_positive_and_negative_json_contract() -> None:
    canvas = np.full((600, 900, 3), 240, dtype=np.uint8)
    cv2.putText(canvas, ICAO_TD3[0], (60, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 15, 15), 2)
    cv2.putText(canvas, ICAO_TD3[1], (60, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (15, 15, 15), 2)

    # Corrupt 1 char ('O' instead of '0' in birth date) + drop 1 trailing '<' on line 1
    raw_ocr = [
        ICAO_TD3[0][:-1],
        "L898902C36UTO74O8122F1204159ZE184226B<<<<<10",
    ]
    pipe = MRZPipeline(
        detector=_StubDetector([MRZBox((50.0, 445.0, 860.0, 555.0), confidence=0.96)]),  # type: ignore[arg-type]
        recognizer=_StubRecognizer(raw_ocr),  # type: ignore[arg-type]
    )
    resp = pipe.process(canvas).to_dict()
    assert resp["mrz_detected"] is True
    assert resp["valid"] is True
    assert resp["primary_mrz"]["recognition"]["raw_lines"] == raw_ocr  # raw untouched!
    assert resp["primary_mrz"]["corrected_lines"] == ICAO_TD3
    assert len(resp["primary_mrz"]["corrections"]) == 2
    assert resp["primary_mrz"]["fields"]["surname"] == "ERIKSSON"

    # Negative document (0 boxes)
    neg_pipe = MRZPipeline(
        detector=_StubDetector([]),  # type: ignore[arg-type]
        recognizer=_StubRecognizer([]),  # type: ignore[arg-type]
    )
    neg_resp = neg_pipe.process(canvas).to_dict()
    assert neg_resp["mrz_detected"] is False
    assert neg_resp["valid"] is False
    assert neg_resp["primary_mrz"] is None
