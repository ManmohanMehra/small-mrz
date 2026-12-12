"""Phase 3: MRZ region extraction, skew/perspective rectification, and line segmentation.

Prepares normalized single-line grayscale strips (`H=48, W=576`) from either a
detected bounding box (`bbox_xyxy`) or a 4-corner polygon (`quad_xy`) so the
Phase 4 CNN + BiLSTM + CTC recognizer receives clean, horizontal, contrast-normalized
character sequences.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_LINE_HEIGHT = 48
DEFAULT_LINE_WIDTH = 576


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


@dataclass(frozen=True)
class RectifiedMRZ:
    """Output of Phase 3 rectification for a single MRZ region."""

    block_bgr: np.ndarray
    line_images: list[np.ndarray]  # Each uint8 grayscale shape (target_h, target_w)
    skew_angle_deg: float
    coarse_rotation_deg: int


def _compute_stroke_map(gray: np.ndarray) -> np.ndarray:
    """Highlight dark MRZ character strokes independently of uneven illumination/glare."""
    h, w = gray.shape[:2]
    kw = max(9, (w // 28) | 1)
    kh = max(5, (h // 6) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary


def estimate_skew_angle(bgr_crop: np.ndarray, max_angle_deg: float = 15.0) -> float:
    """Estimate fine text skew angle (degrees) by maximizing horizontal row-projection variance.

    When text lines are perfectly horizontal, dark stroke rows and white inter-line
    valleys align along image rows, sharply maximizing the variance of row sums.
    """
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 12 or w < 32:
        return 0.0

    # Downscale wide crops so projection search takes < 1.5 ms on CPU.
    scale = min(1.0, 360.0 / float(w))
    if scale < 1.0:
        small = cv2.resize(
            gray,
            (max(32, int(round(w * scale))), max(12, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    strokes = (_compute_stroke_map(small) > 0).astype(np.float32)
    sh, sw = strokes.shape[:2]
    center = (sw / 2.0, sh / 2.0)

    def _score_angle(ang: float) -> float:
        mat = cv2.getRotationMatrix2D(center, ang, 1.0)
        warped = cv2.warpAffine(strokes, mat, (sw, sh), flags=cv2.INTER_LINEAR)
        row_proj = warped.sum(axis=1)
        return float(np.var(row_proj))

    # Coarse 1.0-deg sweep followed by fine 0.2-deg refinement around the peak.
    coarse_angles = np.arange(-max_angle_deg, max_angle_deg + 0.5, 1.0)
    best_coarse = float(max(coarse_angles, key=_score_angle))
    fine_angles = np.arange(
        max(-max_angle_deg, best_coarse - 1.0),
        min(max_angle_deg, best_coarse + 1.0) + 0.05,
        0.2,
    )
    best_angle = float(max(fine_angles, key=_score_angle))
    return round(best_angle, 2) if abs(best_angle) >= 0.25 else 0.0


def deskew_crop(bgr_crop: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate `bgr_crop` by `angle_deg` to level horizontal text lines without clipping."""
    if abs(angle_deg) < 0.25:
        return bgr_crop
    h, w = bgr_crop.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        bgr_crop,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def segment_mrz_lines(
    block_bgr: np.ndarray,
    expected_lines: int | None = None,
) -> list[np.ndarray]:
    """Split a deskewed MRZ block into its 2 (TD2/TD3) or 3 (TD1) horizontal line crops."""
    gray = cv2.cvtColor(block_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 16 or w < 32:
        return [block_bgr]

    strokes = (_compute_stroke_map(gray) > 0).astype(np.float32)
    # Ignore outermost 4% left/right borders when measuring row ink density.
    margin_x = max(1, int(w * 0.04))
    proj = strokes[:, margin_x : w - margin_x].mean(axis=1)

    # Smooth row profile with a small box filter (~7% of block height).
    ksize = max(3, int(round(h * 0.07)) | 1)
    kernel = np.ones(ksize, dtype=np.float32) / float(ksize)
    smooth = np.convolve(proj, kernel, mode="same")

    # Trim excess top/bottom quiet margin while preserving a 6% pad.
    peak_val = float(smooth.max())
    if peak_val <= 1e-4:
        return [block_bgr]

    active = np.where(smooth >= peak_val * 0.14)[0]
    pad_tb = max(2, int(round(h * 0.06)))
    y_top = max(0, int(active[0]) - pad_tb)
    y_bot = min(h, int(active[-1]) + 1 + pad_tb)
    trimmed_bgr = block_bgr[y_top:y_bot]
    sub = smooth[y_top:y_bot]
    th = len(sub)
    if th < 16:
        return [trimmed_bgr]

    if expected_lines is None:
        expected_lines = _infer_line_count(sub, width=w, height=th)

    if expected_lines == 3:
        # Locate two inter-line valleys near ~1/3 and ~2/3 of trimmed block height.
        v1_lo, v1_hi = max(1, int(th * 0.20)), max(2, int(th * 0.46))
        v2_lo, v2_hi = max(v1_hi + 1, int(th * 0.54)), max(v1_hi + 2, int(th * 0.82))
        y1 = v1_lo + int(np.argmin(sub[v1_lo:v1_hi]))
        y2 = v2_lo + int(np.argmin(sub[v2_lo:v2_hi]))
        ov = max(1, int(round(th * 0.03)))
        return [
            trimmed_bgr[0 : min(th, y1 + ov)],
            trimmed_bgr[max(0, y1 - ov) : min(th, y2 + ov)],
            trimmed_bgr[max(0, y2 - ov) : th],
        ]

    # Default 2-line split: valley near middle (30%..70% of trimmed height).
    v_lo, v_hi = max(1, int(th * 0.30)), max(2, int(th * 0.70))
    ym = v_lo + int(np.argmin(sub[v_lo:v_hi]))
    ov = max(1, int(round(th * 0.04)))
    return [
        trimmed_bgr[0 : min(th, ym + ov)],
        trimmed_bgr[max(0, ym - ov) : th],
    ]


def _infer_line_count(profile: np.ndarray, width: int, height: int) -> int:
    """Decide whether a rectified MRZ block has 2 lines (TD2/TD3) or 3 lines (TD1).

    In a 2-line block, the middle band (44%..56% of trimmed height) is the empty
    inter-line gap, whereas in a 3-line TD1 block it sits directly on Line 2 ink
    flanked by two valleys near ~33% and ~67%.
    """
    th = len(profile)
    aspect = width / float(max(height, 1))
    # Empirical dataset bounds: 95%+ of TD1 blocks have W/H <= 5.6 (max ~6.4),
    # whereas TD3 blocks have median W/H ~ 8.1.
    if aspect > 6.6:
        return 2

    p_max = float(profile.max()) + 1e-6
    norm = profile / p_max

    c_lo = max(0, int(round(th * 0.44)))
    c_hi = max(c_lo + 1, int(round(th * 0.56)))
    v1_lo, v1_hi = max(0, int(round(th * 0.22))), max(1, int(round(th * 0.42)))
    v2_lo, v2_hi = max(v1_hi, int(round(th * 0.58))), max(v1_hi + 1, int(round(th * 0.78)))

    center_mean = float(norm[c_lo:c_hi].mean())
    v1_min = float(norm[v1_lo:v1_hi].min())
    v2_min = float(norm[v2_lo:v2_hi].min())

    # Count distinct horizontal ink bands separated by low-ink valleys.
    above = norm >= 0.22
    transitions = int(np.sum(above[1:] & ~above[:-1])) + (1 if above[0] else 0)
    if transitions == 3 and max(v1_min, v2_min) < 0.55:
        return 3
    if center_mean > 0.40 and v1_min < center_mean * 0.65 and v2_min < center_mean * 0.65:
        return 3
    return 2


def normalize_line_image(
    line_bgr: np.ndarray,
    *,
    target_height: int = DEFAULT_LINE_HEIGHT,
    target_width: int = DEFAULT_LINE_WIDTH,
) -> np.ndarray:
    """Convert a single MRZ line crop into a contrast-normalized `(H, W)` uint8 strip."""
    gray = (
        cv2.cvtColor(line_bgr, cv2.COLOR_BGR2GRAY)
        if line_bgr.ndim == 3
        else line_bgr
    )
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_height, target_width), 255, dtype=np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
    enhanced = clahe.apply(gray)

    scale = target_height / float(h)
    new_w = max(1, int(round(w * scale)))
    if new_w >= target_width:
        return cv2.resize(enhanced, (target_width, target_height), interpolation=cv2.INTER_AREA)

    resized = cv2.resize(enhanced, (new_w, target_height), interpolation=cv2.INTER_CUBIC)
    pad_val = int(np.median(resized[:, -max(1, min(8, new_w)) :]))
    padded = np.full((target_height, target_width), pad_val, dtype=np.uint8)
    padded[:, :new_w] = resized
    return padded


def rectify_from_quad(
    bgr_img: np.ndarray,
    quad_xy: list[list[float]] | np.ndarray,
    *,
    expected_lines: int | None = None,
    target_line_height: int = DEFAULT_LINE_HEIGHT,
    target_line_width: int = DEFAULT_LINE_WIDTH,
) -> RectifiedMRZ:
    """Perspective-rectify a 4-corner MRZ polygon and segment normalized line strips."""
    ordered = order_quad_points(np.asarray(quad_xy, dtype=np.float32))
    block = rectify_quad(bgr_img, ordered, target_height=144)
    skew = estimate_skew_angle(block, max_angle_deg=8.0)
    leveled = deskew_crop(block, skew)
    raw_lines = segment_mrz_lines(leveled, expected_lines=expected_lines)
    norm_lines = [
        normalize_line_image(ln, target_height=target_line_height, target_width=target_line_width)
        for ln in raw_lines
    ]
    return RectifiedMRZ(
        block_bgr=leveled,
        line_images=norm_lines,
        skew_angle_deg=skew,
        coarse_rotation_deg=0,
    )


def rectify_from_bbox(
    bgr_img: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float] | list[float],
    *,
    pad_x_ratio: float = 0.02,
    pad_y_ratio: float = 0.08,
    expected_lines: int | None = None,
    target_line_height: int = DEFAULT_LINE_HEIGHT,
    target_line_width: int = DEFAULT_LINE_WIDTH,
) -> RectifiedMRZ:
    """Extract MRZ crop from detector `bbox_xyxy`, deskew, orient, and segment lines."""
    img_h, img_w = bgr_img.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    px = bw * pad_x_ratio
    py = bh * pad_y_ratio
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(img_w, int(round(x2 + px)))
    cy2 = min(img_h, int(round(y2 + py)))

    crop = bgr_img[cy1:cy2, cx1:cx2]
    coarse_deg = 0
    if crop.shape[0] > crop.shape[1] * 1.3:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        coarse_deg = 270

    skew = estimate_skew_angle(crop, max_angle_deg=15.0)
    leveled = deskew_crop(crop, skew)
    raw_lines = segment_mrz_lines(leveled, expected_lines=expected_lines)
    norm_lines = [
        normalize_line_image(ln, target_height=target_line_height, target_width=target_line_width)
        for ln in raw_lines
    ]
    return RectifiedMRZ(
        block_bgr=leveled,
        line_images=norm_lines,
        skew_angle_deg=skew,
        coarse_rotation_deg=coarse_deg,
    )
