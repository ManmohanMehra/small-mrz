"""High-accuracy MRZ pre-labeling and coarse orientation fixing for Label Studio review.

Uses RapidOCR (bundled ONNX PP-OCR det+rec) strictly as a Phase 0 pre-labeling
assistant to locate exact text-line polygons, cluster and merge split MRZ rows
(even across glare/redactions), verify against our Phase 1 ICAO 9303 parser,
and fix 90/180/270-degree rotated images before human review in Label Studio.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.parser import MRZFormat, parse_mrz
from src.preprocessing.mrz_locator import order_quad_points

_MRZ_CLEAN_RE = re.compile(r"[^A-Z0-9<]")
_MRZ_LINE2_DATE_RE = re.compile(r"[0-9O]{6}[0-9O][MF<][0-9O]{6}[0-9O]")

# Per-process singleton RapidOCR instance (avoids reloading ONNX weights per image).
_OCR_ENGINE: Any = None


def get_ocr_engine() -> Any:
    """Lazily initialize a per-process RapidOCR engine with bounded ONNX threads."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr import RapidOCR

        _OCR_ENGINE = RapidOCR(
            params={
                "Global.use_cls": False,
                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            }
        )
    return _OCR_ENGINE


@dataclass(frozen=True)
class _TextBox:
    quad: np.ndarray  # shape (4, 2), float32, ordered TL, TR, BR, BL
    raw_text: str
    clean_text: str
    score: float
    cx: float
    cy: float
    w: float
    h: float


@dataclass(frozen=True)
class PrelabelOutcome:
    """Result of orientation detection and MRZ pre-labeling on one image."""

    rotation_cw_deg: int  # 0, 90, 180, or 270 applied to make image upright
    width: int
    height: int
    has_mrz: bool
    mrz_format: str  # TD1 | TD2 | TD3 | unknown | none
    quad_xy: list[list[float]] | None
    mrz_lines: list[str] | None
    confidence: float
    verification_tier: str  # checksum_valid | mrz_text_match | needs_review | negative


def rotate_image_cw(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Rotate image clockwise by 0, 90, 180, or 270 degrees."""
    deg = degrees_cw % 360
    if deg == 0:
        return img
    if deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported coarse rotation: {degrees_cw}")


def _extract_text_boxes(bgr_img: np.ndarray, max_side: int = 1000) -> list[_TextBox]:
    """Run RapidOCR on a bounded-resolution image and scale boxes back to full pixels."""
    h_orig, w_orig = bgr_img.shape[:2]
    scale = 1.0
    if max(h_orig, w_orig) > max_side:
        scale = max_side / float(max(h_orig, w_orig))
        inp = cv2.resize(
            bgr_img,
            (max(1, int(round(w_orig * scale))), max(1, int(round(h_orig * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        inp = bgr_img

    engine = get_ocr_engine()
    res = engine(inp)
    if res is None or res.boxes is None or res.txts is None:
        return []

    inv_scale = 1.0 / scale
    boxes: list[_TextBox] = []
    for raw_box, txt, sc in zip(res.boxes, res.txts, res.scores):
        quad = order_quad_points(np.asarray(raw_box, dtype=np.float32) * inv_scale)
        w = float(np.linalg.norm(quad[1] - quad[0]))
        h = float(np.linalg.norm(quad[3] - quad[0]))
        cx = float(quad[:, 0].mean())
        cy = float(quad[:, 1].mean())
        clean = _MRZ_CLEAN_RE.sub("", txt.upper())
        boxes.append(_TextBox(quad, txt, clean, float(sc), cx, cy, w, h))
    return boxes


def _is_strong_mrz_fragment(box: _TextBox) -> bool:
    """Return True if a horizontal text box strongly resembles an MRZ line or fragment."""
    if box.w < box.h * 1.4:
        return False
    t = box.clean_text
    if len(t) < 6:
        return False
    if "<<" in t or t.count("<") >= 3:
        return True
    if _MRZ_LINE2_DATE_RE.search(t):
        return True
    if t.startswith(("P<", "I<", "V<", "ID", "AC", "PO")) and len(t) >= 12 and "<" in t:
        return True
    # TD1 line 1 with filled optional_data_1 (e.g. UAE Emirates ID: ILARE + digits, zero '<').
    if t.startswith(("IL", "ID", "IR", "IC", "AC")) and 24 <= len(t) <= 34 and sum(c.isdigit() for c in t) >= 10:
        return True
    return False


def _merge_mrz_rows(all_boxes: list[_TextBox], seed_boxes: list[_TextBox]) -> list[tuple[str, list[_TextBox]]]:
    """Cluster MRZ fragments into horizontal rows, pulling in glare-split sibling fragments."""
    if not seed_boxes:
        return []

    # Sort seeds top-to-bottom and group into rows by vertical proximity.
    seeds_sorted = sorted(seed_boxes, key=lambda b: b.cy)
    rows: list[list[_TextBox]] = []
    for b in seeds_sorted:
        placed = False
        for row in rows:
            ref_cy = sum(x.cy for x in row) / len(row)
            ref_h = sum(x.h for x in row) / len(row)
            if abs(b.cy - ref_cy) <= max(ref_h * 0.65, 10.0):
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    # Pull in adjacent non-seed fragments along the tilted row line (handles glare splits).
    used = {id(b) for row in rows for b in row}
    for row in rows:
        # Estimate row slope from the widest box in the row.
        anchor = max(row, key=lambda b: b.w)
        dx = float(anchor.quad[1, 0] - anchor.quad[0, 0])
        dy = float(anchor.quad[1, 1] - anchor.quad[0, 1])
        slope = (dy / dx) if abs(dx) > 1e-3 else 0.0
        ref_h = sum(x.h for x in row) / len(row)

        for cand in all_boxes:
            if id(cand) in used or cand.w < cand.h * 1.1:
                continue
            expected_cy = anchor.cy + slope * (cand.cx - anchor.cx)
            if abs(cand.cy - expected_cy) <= max(ref_h * 0.75, 12.0) and 0.45 * ref_h <= cand.h <= 1.8 * ref_h:
                if len(cand.clean_text) >= 4 and (cand.clean_text.isalnum() or "<" in cand.clean_text):
                    row.append(cand)
                    used.add(id(cand))

    merged: list[tuple[str, list[_TextBox]]] = []
    for row in rows:
        row.sort(key=lambda b: b.cx)
        line_text = "".join(b.clean_text for b in row)
        merged.append((line_text, row))
    merged.sort(key=lambda item: sum(b.cy for b in item[1]) / len(item[1]))
    return merged


def _build_tight_quad(boxes: list[_TextBox], img_w: int, img_h: int) -> list[list[float]]:
    """Build a tight 4-corner polygon (TL, TR, BR, BL) enclosing all MRZ line boxes."""
    all_pts = np.vstack([b.quad for b in boxes]).astype(np.float32)
    rect = cv2.minAreaRect(all_pts)
    quad = order_quad_points(cv2.boxPoints(rect))

    # Add small safe margin (~3% width, ~12% height) so no character edges are clipped.
    top_vec = quad[1] - quad[0]
    left_vec = quad[3] - quad[0]
    dw = top_vec * 0.015
    dh = left_vec * 0.08
    padded = np.array(
        [quad[0] - dw - dh, quad[1] + dw - dh, quad[2] + dw + dh, quad[3] - dw + dh],
        dtype=np.float32,
    )
    padded[:, 0] = np.clip(padded[:, 0], 0.0, float(img_w - 1))
    padded[:, 1] = np.clip(padded[:, 1], 0.0, float(img_h - 1))
    return [[round(float(x), 2), round(float(y), 2)] for x, y in padded]


def _score_mrz_block(lines: list[str]) -> tuple[float, str, list[str], str]:
    """Validate MRZ lines with Phase 1 parser and return (confidence, format, lines, tier)."""
    # Exact Phase 1 ICAO 9303 check on 2-line or 3-line windows.
    for win_size in (2, 3):
        if len(lines) < win_size:
            continue
        for start in range(len(lines) - win_size + 1):
            window = lines[start : start + win_size]
            res = parse_mrz(window, apply_corrections=True)
            if res.mrz_format != MRZFormat.UNKNOWN:
                if res.valid or res.validation.all_checksums_valid:
                    return 0.99, res.mrz_format.value, res.corrected_lines, "checksum_valid"
                if any(res.validation.checksums.values()):
                    return 0.90, res.mrz_format.value, res.corrected_lines, "mrz_text_match"

    # Format inference when OCR missed 1-2 chars (glare/redaction).
    n = len(lines)
    max_len = max(len(x) for x in lines)
    if n >= 3 and max_len <= 34:
        return 0.80, "TD1", lines[:3], "mrz_text_match"
    if lines[0].startswith(("P<", "PO")) or max_len >= 38:
        return 0.82, "TD3", lines[:2], "mrz_text_match"
    if n == 2 and 32 <= max_len <= 37:
        return 0.78, "TD2", lines[:2], "mrz_text_match"
    return 0.72, "unknown", lines[:3], "mrz_text_match"


def _rescue_adjacent_td1_row(
    all_boxes: list[_TextBox],
    rows: list[tuple[str, list[_TextBox]]],
) -> list[tuple[str, list[_TextBox]]]:
    """If a 2-line ~30-char TD1 block is missing line 1 (above) or line 3 (below), pull it in."""
    if len(rows) != 2:
        return rows
    if not all(22 <= len(txt) <= 35 for txt, _ in rows):
        return rows

    used = {id(b) for _, r in rows for b in r}
    row_boxes = [b for _, r in rows for b in r]
    avg_h = sum(b.h for b in row_boxes) / len(row_boxes)
    min_x = min(float(b.quad[:, 0].min()) for b in row_boxes)
    max_x = max(float(b.quad[:, 0].max()) for b in row_boxes)
    cy0 = sum(b.cy for b in rows[0][1]) / len(rows[0][1])
    cy1 = sum(b.cy for b in rows[1][1]) / len(rows[1][1])
    line_step = max(abs(cy1 - cy0), avg_h * 1.1)

    # Determine whether we're missing line 1 (above rows[0]) or line 3 (below rows[1]).
    targets: list[tuple[str, float]] = []
    if _MRZ_LINE2_DATE_RE.search(rows[0][0]):
        targets.append(("above", cy0 - line_step))
    elif _MRZ_LINE2_DATE_RE.search(rows[1][0]):
        targets.append(("below", cy1 + line_step))
    else:
        return rows

    for position, target_cy in targets:
        matches: list[_TextBox] = []
        for cand in all_boxes:
            if id(cand) in used or cand.w < cand.h * 1.1:
                continue
            if abs(cand.cy - target_cy) > max(avg_h * 0.9, line_step * 0.55):
                continue
            if not (0.45 * avg_h <= cand.h <= 1.9 * avg_h):
                continue
            cx_min, cx_max = float(cand.quad[:, 0].min()), float(cand.quad[:, 0].max())
            if cx_max < min_x or cx_min > max_x:
                continue
            if len(cand.clean_text) >= 4:
                matches.append(cand)
        if matches:
            matches.sort(key=lambda b: b.cx)
            line_txt = "".join(b.clean_text for b in matches)
            if len(line_txt) >= 18:
                if position == "above":
                    return [(line_txt, matches)] + rows
                return rows + [(line_txt, matches)]
    return rows


def _evaluate_upright(bgr_img: np.ndarray) -> tuple[PrelabelOutcome | None, bool]:
    """Run RapidOCR at current orientation; returns (outcome_if_found, has_vertical_text)."""
    h, w = bgr_img.shape[:2]
    all_boxes = _extract_text_boxes(bgr_img)
    if not all_boxes:
        return None, False

    has_vertical = sum(1 for b in all_boxes if b.h > b.w * 2.0) >= 3
    seeds = [b for b in all_boxes if _is_strong_mrz_fragment(b)]
    if not seeds:
        return None, has_vertical

    rows = _merge_mrz_rows(all_boxes, seeds)
    # Keep the bottom-most contiguous cluster of 1..3 MRZ rows (closest in vertical spacing).
    if len(rows) > 3:
        rows = rows[-3:]

    # Filter out any stray row far away vertically from the main MRZ cluster.
    if len(rows) >= 2:
        avg_h = sum(b.h for _, r in rows for b in r) / sum(len(r) for _, r in rows)
        kept = [rows[-1]]
        for prev in reversed(rows[:-1]):
            prev_cy = sum(b.cy for b in prev[1]) / len(prev[1])
            next_cy = sum(b.cy for b in kept[-1][1]) / len(kept[-1][1])
            if abs(next_cy - prev_cy) <= max(avg_h * 3.0, 28.0):
                kept.append(prev)
            else:
                break
        rows = list(reversed(kept))

    rows = _rescue_adjacent_td1_row(all_boxes, rows)
    lines = [txt for txt, _ in rows]
    block_boxes = [b for _, r in rows for b in r]

    # Guard against false positives: require >= 2 lines OR 1 line with >= 4 '<' fillers.
    if len(lines) == 1 and lines[0].count("<") < 4:
        return None, has_vertical

    conf, fmt, final_lines, tier = _score_mrz_block(lines)
    quad_xy = _build_tight_quad(block_boxes, w, h)
    return (
        PrelabelOutcome(
            rotation_cw_deg=0,
            width=w,
            height=h,
            has_mrz=True,
            mrz_format=fmt,
            quad_xy=quad_xy,
            mrz_lines=final_lines,
            confidence=conf,
            verification_tier=tier,
        ),
        has_vertical,
    )


def prelabel_image(
    bgr_img: np.ndarray,
    *,
    expected_mrz_prior: str = "unknown",
    check_rotations: bool = True,
) -> PrelabelOutcome:
    """Detect orientation (0/90/180/270) and pre-label exact MRZ quad & text."""
    h, w = bgr_img.shape[:2]

    best_0, has_vertical = _evaluate_upright(bgr_img)
    if best_0 is not None and best_0.confidence >= 0.85:
        return best_0

    best_overall = best_0
    rot_angles: list[int] = []
    if check_rotations:
        if has_vertical:
            rot_angles.extend([90, 270])
        elif best_0 is None and expected_mrz_prior == "high":
            rot_angles.extend([180, 90, 270])

    if rot_angles:
        for deg in rot_angles:
            rot_img = rotate_image_cw(bgr_img, deg)
            cand, _ = _evaluate_upright(rot_img)
            if cand is not None:
                rh, rw = rot_img.shape[:2]
                wrapped = PrelabelOutcome(
                    rotation_cw_deg=deg,
                    width=rw,
                    height=rh,
                    has_mrz=True,
                    mrz_format=cand.mrz_format,
                    quad_xy=cand.quad_xy,
                    mrz_lines=cand.mrz_lines,
                    confidence=cand.confidence,
                    verification_tier=cand.verification_tier,
                )
                if best_overall is None or wrapped.confidence > best_overall.confidence:
                    best_overall = wrapped
                if wrapped.verification_tier == "checksum_valid":
                    return wrapped

    if best_overall is not None:
        return best_overall

    # Never fabricate bogus header boxes: flag high-prior misses as 'needs_review'.
    tier = "needs_review" if expected_mrz_prior == "high" else "negative"
    return PrelabelOutcome(
        rotation_cw_deg=0,
        width=w,
        height=h,
        has_mrz=False,
        mrz_format="none",
        quad_xy=None,
        mrz_lines=None,
        confidence=0.85 if expected_mrz_prior == "low" else 0.45,
        verification_tier=tier,
    )


def build_ls_prelabeled_task(
    row: dict[str, str],
    outcome: PrelabelOutcome,
    *,
    image_base_url: str = "http://127.0.0.1:8765",
    model_version: str = "phase0_rapidocr_icao_v2",
) -> dict[str, Any]:
    """Build a Label Studio task dict with pre-populated `predictions` for human review."""
    rel_path = row["canonical_rel_path"]
    base = image_base_url.rstrip("/")
    results: list[dict[str, Any]] = [
        {
            "from_name": "has_mrz",
            "to_name": "image",
            "type": "choices",
            "value": {"choices": ["yes" if outcome.has_mrz else "no"]},
        },
        {
            "from_name": "mrz_format",
            "to_name": "image",
            "type": "choices",
            "value": {"choices": [outcome.mrz_format]},
        },
    ]

    if outcome.has_mrz and outcome.quad_xy and outcome.width > 0 and outcome.height > 0:
        pts_pct = [
            [
                round((x / float(outcome.width)) * 100.0, 3),
                round((y / float(outcome.height)) * 100.0, 3),
            ]
            for x, y in outcome.quad_xy
        ]
        results.append(
            {
                "from_name": "mrz_quad",
                "to_name": "image",
                "type": "polygonlabels",
                "original_width": outcome.width,
                "original_height": outcome.height,
                "value": {"points": pts_pct, "polygonlabels": ["mrz"]},
            }
        )

    if outcome.mrz_lines:
        results.append(
            {
                "from_name": "mrz_text",
                "to_name": "image",
                "type": "textarea",
                "value": {"text": ["\n".join(outcome.mrz_lines)]},
            }
        )

    return {
        "data": {
            "image": f"{base}/{rel_path}",
            "image_id": row["image_id"],
            "split": row["split"],
            "doc_group_id": row["doc_group_id"],
            "canonical_rel_path": rel_path,
            "folder": row["folder"],
            "expected_mrz_prior": row["expected_mrz_prior"],
            "quality_tier": row["quality_tier"],
            "width": outcome.width,
            "height": outcome.height,
            "rotation_fixed_deg": outcome.rotation_cw_deg,
            "prelabel_tier": outcome.verification_tier,
        },
        "predictions": [
            {
                "model_version": model_version,
                "score": outcome.confidence,
                "result": results,
            }
        ],
    }
