"""Unit tests for MRZ locator geometry, rectification, and Label Studio pre-label tasks."""

from __future__ import annotations

import numpy as np

from src.preprocessing.mrz_locator import order_quad_points, rectify_quad
from src.preprocessing.prelabel import (
    PrelabelOutcome,
    build_ls_prelabeled_task,
    rotate_image_cw,
)


def test_order_quad_points_and_rectify_quad() -> None:
    shuffled = np.array([[90, 80], [10, 60], [10, 80], [90, 60]], dtype=np.float32)
    ordered = order_quad_points(shuffled)
    assert ordered.tolist() == [[10.0, 60.0], [90.0, 60.0], [90.0, 80.0], [10.0, 80.0]]

    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    crop = rectify_quad(img, ordered, target_height=64)
    assert crop.shape[0] == 64
    assert crop.shape[1] == 256  # 80/20 aspect ratio * 64


def test_rotate_image_cw_swaps_dims_for_90_and_270() -> None:
    img = np.zeros((40, 80, 3), dtype=np.uint8)
    assert rotate_image_cw(img, 0).shape == (40, 80, 3)
    assert rotate_image_cw(img, 90).shape == (80, 40, 3)
    assert rotate_image_cw(img, 180).shape == (40, 80, 3)
    assert rotate_image_cw(img, 270).shape == (80, 40, 3)


def test_build_ls_prelabeled_task_formats_predictions() -> None:
    row = {
        "image_id": "img_00001",
        "split": "train",
        "doc_group_id": "docgrp_00001",
        "canonical_rel_path": "IND_PASSPORT/img_00001.jpg",
        "folder": "IND_PASSPORT",
        "expected_mrz_prior": "high",
        "quality_tier": "ok",
        "width": "1000",
        "height": "500",
    }
    outcome = PrelabelOutcome(
        rotation_cw_deg=90,
        width=1000,
        height=500,
        has_mrz=True,
        mrz_format="TD3",
        quad_xy=[[100.0, 400.0], [900.0, 400.0], [900.0, 475.0], [100.0, 475.0]],
        mrz_lines=["LINE1", "LINE2"],
        confidence=0.98,
        verification_tier="checksum_valid",
    )
    task = build_ls_prelabeled_task(row, outcome)
    assert task["data"]["image"] == "http://127.0.0.1:8765/IND_PASSPORT/img_00001.jpg"
    assert task["data"]["rotation_fixed_deg"] == 90
    preds = task["predictions"][0]["result"]
    by_name = {p["from_name"]: p["value"] for p in preds}
    assert by_name["has_mrz"]["choices"] == ["yes"]
    assert by_name["mrz_format"]["choices"] == ["TD3"]
    assert by_name["mrz_quad"]["points"] == [[10.0, 80.0], [90.0, 80.0], [90.0, 95.0], [10.0, 95.0]]
    assert by_name["mrz_text"]["text"] == ["LINE1\nLINE2"]
