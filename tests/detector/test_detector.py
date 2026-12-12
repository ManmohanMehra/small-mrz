"""Unit tests for Phase 2 MRZ detector preprocessing, decoding, NMS, and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from small_mrz.detector import (
    MRZBox,
    compute_ap,
    compute_iou_matrix,
    decode_yolo_output,
    letterbox_image,
    match_predictions,
    nms_boxes,
    preprocess_for_onnx,
)


def test_letterbox_and_preprocess_preserve_aspect_ratio() -> None:
    # 500x1000 (H=500, W=1000) -> scale=0.64 -> resized (320, 640), top/bottom pad=160.
    bgr = np.full((500, 1000, 3), 200, dtype=np.uint8)
    padded, scale, (pad_x, pad_y) = letterbox_image(bgr, new_size=640)
    assert padded.shape == (640, 640, 3)
    assert pytest.approx(scale, rel=1e-5) == 0.64
    assert (pad_x, pad_y) == (0.0, 160.0)

    blob, _, _ = preprocess_for_onnx(bgr, imgsz=640)
    assert blob.shape == (1, 3, 640, 640)
    assert blob.dtype == np.float32
    assert 0.0 <= float(blob.min()) <= float(blob.max()) <= 1.0


def test_iou_matrix_and_nms_suppress_duplicates() -> None:
    boxes = np.array(
        [
            [100.0, 800.0, 900.0, 920.0],
            [102.0, 802.0, 898.0, 918.0],  # high-IoU duplicate of box 0
            [100.0, 100.0, 900.0, 220.0],  # distinct second MRZ region
        ],
        dtype=np.float32,
    )
    scores = np.array([0.95, 0.88, 0.91], dtype=np.float32)

    ious = compute_iou_matrix(boxes[:1], boxes)
    assert ious.shape == (1, 3)
    assert ious[0, 0] == pytest.approx(1.0)
    assert ious[0, 1] > 0.90
    assert ious[0, 2] == 0.0

    kept = nms_boxes(boxes, scores, iou_threshold=0.45, max_det=5)
    assert kept == [0, 2]


def test_decode_yolo_output_unletterboxes_exact_coordinates() -> None:
    # Original image W=1000, H=500 -> scale=0.64, pad=(0, 160).
    # Target box in original image: [100, 400, 900, 480] -> cx=500, cy=440, w=800, h=80.
    # In letterbox 640x640 space: cx=320, cy=440*0.64+160=441.6, w=512, h=51.2.
    raw = np.zeros((1, 5, 10), dtype=np.float32)
    raw[0, :, 3] = [320.0, 441.6, 512.0, 51.2, 0.92]
    # Add an overlapping lower-confidence anchor that NMS must drop.
    raw[0, :, 7] = [321.0, 442.0, 510.0, 50.0, 0.60]

    boxes = decode_yolo_output(
        raw,
        conf_threshold=0.25,
        iou_threshold=0.45,
        scale=0.64,
        pad=(0.0, 160.0),
        orig_size=(1000, 500),
    )
    assert len(boxes) == 1
    assert boxes[0].confidence == pytest.approx(0.92, abs=1e-5)
    assert boxes[0].bbox_xyxy == pytest.approx((100.0, 400.0, 900.0, 480.0), abs=1e-2)


def test_decode_yolo_output_supports_end_to_end_n6_format() -> None:
    raw_e2e = np.zeros((1, 5, 6), dtype=np.float32)
    raw_e2e[0, 0] = [64.0, 416.0, 576.0, 467.2, 0.89, 0.0]

    boxes = decode_yolo_output(
        raw_e2e,
        conf_threshold=0.25,
        iou_threshold=0.45,
        scale=0.64,
        pad=(0.0, 160.0),
        orig_size=(1000, 500),
    )
    assert len(boxes) == 1
    assert boxes[0].bbox_xyxy == pytest.approx((100.0, 400.0, 900.0, 480.0), abs=1e-2)


def test_match_predictions_and_compute_ap() -> None:
    preds = [
        MRZBox((100.0, 400.0, 900.0, 480.0), confidence=0.95),
        MRZBox((10.0, 10.0, 80.0, 40.0), confidence=0.40),  # false positive
    ]
    gts = [[102.0, 402.0, 898.0, 478.0], [100.0, 200.0, 900.0, 280.0]]

    tp_flags, ious, fn_count = match_predictions(preds, gts, iou_threshold=0.50)
    assert tp_flags == [True, False]
    assert len(ious) == 1 and ious[0] > 0.90
    assert fn_count == 1

    # Perfect ranking of 2 TPs out of 2 GTs gives AP = 1.0.
    assert compute_ap([0.99, 0.85], [True, True], total_gt=2) == pytest.approx(1.0)
