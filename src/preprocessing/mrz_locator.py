"""Classical OpenCV MRZ band locator and perspective rectification.

Detects candidate MRZ regions using multi-scale blackhat morphology and
horizontal gradient closing, returning ordered 4-corner quads (TL -> TR -> BR -> BL)
and perspective-rectified crops.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MRZCandidate:
    """Candidate MRZ polygon in original image pixel coordinates."""

    quad_xy: np.ndarray  # shape (4, 2), float32, ordered TL, TR, BR, BL
    score: float
    aspect_ratio: float


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points clockwise starting from top-left: [TL, TR, BR, BL]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]      # top-left
    ordered[2] = pts[np.argmax(s)]      # bottom-right
    ordered[1] = pts[np.argmin(diff)]   # top-right
    ordered[3] = pts[np.argmax(diff)]   # bottom-left
    return ordered


def _expand_quad(
    quad: np.ndarray,
    img_w: int,
    img_h: int,
    pad_w_ratio: float = 0.03,
    pad_h_ratio: float = 0.14,
) -> np.ndarray:
    """Expand a 4-corner quad outward along its local width/height axes and clamp."""
    tl, tr, br, bl = quad
    top_vec = tr - tl
    left_vec = bl - tl
    dw = top_vec * pad_w_ratio
    dh = left_vec * pad_h_ratio

    expanded = np.array(
        [
            tl - dw - dh,
            tr + dw - dh,
            br + dw + dh,
            bl - dw + dh,
        ],
        dtype=np.float32,
    )
    expanded[:, 0] = np.clip(expanded[:, 0], 0.0, float(img_w - 1))
    expanded[:, 1] = np.clip(expanded[:, 1], 0.0, float(img_h - 1))
    return expanded


def _detect_with_kernel_scale(
    gray: np.ndarray,
    rect_w: int,
    rect_h: int,
    sq_size: int,
) -> list[tuple[np.ndarray, float, float]]:
    """Run morphological blackhat + horizontal gradient band detection at one scale."""
    h, w = gray.shape[:2]
    rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (rect_w, rect_h))
    sq_k = cv2.getStructuringElement(cv2.MORPH_RECT, (sq_size, sq_size))

    # Blackhat highlights dark OCR-B characters against light/patterned backgrounds.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, rect_k)

    # Emphasize vertical strokes of characters via horizontal Scharr gradient.
    grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    grad_x = np.abs(grad_x)
    gmin, gmax = float(grad_x.min()), float(grad_x.max())
    if gmax - gmin < 1e-6:
        return []
    grad_u8 = (255.0 * (grad_x - gmin) / (gmax - gmin)).astype(np.uint8)

    # Fuse characters horizontally into lines, threshold, then merge the 2-3 MRZ lines.
    closed = cv2.morphologyEx(grad_u8, cv2.MORPH_CLOSE, rect_k)
    _, thresh = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Wide horizontal close bridges small glare/redaction gaps inside MRZ lines.
    bridge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (rect_w * 2 + 1, max(3, rect_h)))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, bridge_k)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sq_k)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results: list[tuple[np.ndarray, float, float]] = []

    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        if rw < 10 or rh < 5:
            continue
        long_side = max(rw, rh)
        short_side = min(rw, rh)
        aspect = long_side / short_side
        width_cov = long_side / float(w)
        area_cov = (long_side * short_side) / float(w * h)

        # ICAO MRZ blocks are wide horizontal bands (TD1 ~3.5-6x, TD3 ~6-15x).
        if not (2.2 <= aspect <= 22.0):
            continue
        if not (0.24 <= width_cov <= 0.99):
            continue
        if not (0.005 <= area_cov <= 0.35):
            continue

        box = order_quad_points(cv2.boxPoints(rect))
        # Reject bands that are steeply vertical (width < height in image axes).
        box_w = float(np.linalg.norm(box[1] - box[0]))
        box_h = float(np.linalg.norm(box[3] - box[0]))
        if box_w < box_h * 2.0:
            continue

        # Score favors wide bands with realistic MRZ aspect ratio and lower-half position.
        cy_norm = float(box[:, 1].mean()) / float(h)
        pos_bonus = 1.0 if cy_norm >= 0.55 else 0.7
        aspect_bonus = 1.0 - min(abs(aspect - 6.5) / 12.0, 0.5)
        score = width_cov * pos_bonus * aspect_bonus
        results.append((box, score, aspect))

    return results


def _quad_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    """Fast axis-aligned bounding-box IoU between two quads for NMS."""
    x1a, y1a = q1[:, 0].min(), q1[:, 1].min()
    x2a, y2a = q1[:, 0].max(), q1[:, 1].max()
    x1b, y1b = q2[:, 0].min(), q2[:, 1].min()
    x2b, y2b = q2[:, 0].max(), q2[:, 1].max()
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, x2a - x1a) * max(0.0, y2a - y1a)
    area_b = max(0.0, x2b - x1b) * max(0.0, y2b - y1b)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def find_mrz_candidates(
    bgr_img: np.ndarray,
    *,
    max_candidates: int = 3,
    work_width: int = 900,
) -> list[MRZCandidate]:
    """Locate top candidate MRZ quads in an image using multi-scale morphology."""
    orig_h, orig_w = bgr_img.shape[:2]
    scale = work_width / float(max(orig_w, 1))
    work_h = max(1, int(round(orig_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(bgr_img, (work_width, work_h), interpolation=interp)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Three morphological scales cover close-up crops, full spreads, and TD1/TD3 bands.
    raw_hits = _detect_with_kernel_scale(gray, rect_w=25, rect_h=5, sq_size=21)
    raw_hits.extend(_detect_with_kernel_scale(gray, rect_w=17, rect_h=5, sq_size=15))
    raw_hits.extend(_detect_with_kernel_scale(gray, rect_w=13, rect_h=3, sq_size=11))
    raw_hits.sort(key=lambda item: item[1], reverse=True)

    kept: list[MRZCandidate] = []
    for box, score, aspect in raw_hits:
        orig_quad = box / scale
        padded = _expand_quad(orig_quad, orig_w, orig_h)
        if any(_quad_iou(padded, prev.quad_xy) > 0.45 for prev in kept):
            continue
        kept.append(MRZCandidate(quad_xy=padded, score=round(score, 4), aspect_ratio=round(aspect, 2)))
        if len(kept) >= max_candidates:
            break
    return kept


def rectify_quad(bgr_img: np.ndarray, quad_xy: np.ndarray, target_height: int = 128) -> np.ndarray:
    """Perspective-warp a 4-corner MRZ quad into a clean horizontal strip."""
    quad = order_quad_points(quad_xy)
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_left = float(np.linalg.norm(quad[3] - quad[0]))
    h_right = float(np.linalg.norm(quad[2] - quad[1]))

    src_w = max(w_top, w_bot, 1.0)
    src_h = max(h_left, h_right, 1.0)
    dst_h = max(32, target_height)
    dst_w = max(64, int(round(dst_h * (src_w / src_h))))

    dst = np.array(
        [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(bgr_img, matrix, (dst_w, dst_h), flags=cv2.INTER_CUBIC)
