"""Unit tests for Phase 3 MRZ rectification, skew estimation, and line segmentation."""

from __future__ import annotations

import cv2
import numpy as np

from small_mrz.preprocessing.rectification import (
    DEFAULT_LINE_HEIGHT,
    DEFAULT_LINE_WIDTH,
    deskew_crop,
    estimate_skew_angle,
    normalize_line_image,
    rectify_from_bbox,
    rectify_from_quad,
    segment_mrz_lines,
)


def _render_synthetic_mrz_block(lines: list[str], angle_deg: float = 0.0) -> np.ndarray:
    """Render crisp dark monospaced MRZ text on a light background with optional tilt."""
    line_h = 44
    h = line_h * len(lines) + 40
    w = 760
    canvas = np.full((h, w, 3), 235, dtype=np.uint8)
    for idx, text in enumerate(lines):
        y = 48 + idx * line_h
        cv2.putText(canvas, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2)

    if abs(angle_deg) > 0.01:
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
        canvas = cv2.warpAffine(
            canvas, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
    return canvas


def test_estimate_skew_and_deskew_recovers_tilt() -> None:
    td3 = [
        "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
        "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
    ]
    tilted = _render_synthetic_mrz_block(td3, angle_deg=6.0)
    # Rotating +6 deg in OpenCV is counter-clockwise; deskewing by `-est` or `+est` levels it.
    est = estimate_skew_angle(tilted, max_angle_deg=12.0)
    leveled = deskew_crop(tilted, est)
    residual = estimate_skew_angle(leveled, max_angle_deg=8.0)
    assert abs(residual) <= 1.0


def test_segment_mrz_lines_detects_2_line_td3_and_3_line_td1() -> None:
    td3_img = _render_synthetic_mrz_block(
        [
            "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
            "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
        ]
    )
    lines_2 = segment_mrz_lines(td3_img)
    assert len(lines_2) == 2

    td1_img = _render_synthetic_mrz_block(
        [
            "I<UTOD231458907<<<<<<<<<<<<<<<",
            "7408122F1204159UTO<<<<<<<<<<<6",
            "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
        ]
    )
    lines_3 = segment_mrz_lines(td1_img)
    assert len(lines_3) == 3


def test_rectify_from_bbox_and_quad_produce_normalized_strips() -> None:
    page = np.full((600, 900, 3), 240, dtype=np.uint8)
    mrz_crop = _render_synthetic_mrz_block(
        [
            "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
            "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
        ],
        angle_deg=-3.5,
    )
    mh, mw = mrz_crop.shape[:2]
    page[420 : 420 + mh, 70 : 70 + mw] = mrz_crop

    res_bbox = rectify_from_bbox(page, (70.0, 420.0, float(70 + mw), float(420 + mh)))
    assert len(res_bbox.line_images) == 2
    for strip in res_bbox.line_images:
        assert strip.shape == (DEFAULT_LINE_HEIGHT, DEFAULT_LINE_WIDTH)
        assert strip.dtype == np.uint8

    quad = [[70.0, 420.0], [float(70 + mw), 420.0], [float(70 + mw), float(420 + mh)], [70.0, float(420 + mh)]]
    res_quad = rectify_from_quad(page, quad)
    assert len(res_quad.line_images) == 2
    assert res_quad.line_images[0].shape == (DEFAULT_LINE_HEIGHT, DEFAULT_LINE_WIDTH)


def test_normalize_line_image_handles_empty_or_wide_inputs() -> None:
    wide = np.full((30, 1200, 3), 180, dtype=np.uint8)
    out = normalize_line_image(wide)
    assert out.shape == (DEFAULT_LINE_HEIGHT, DEFAULT_LINE_WIDTH)
