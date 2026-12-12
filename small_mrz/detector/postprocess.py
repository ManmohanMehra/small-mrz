"""Pure-NumPy/OpenCV YOLO preprocessing, box decoding, IoU, and NMS utilities.

Keeping preprocessing and postprocessing independent of PyTorch/Ultralytics allows
the production ONNX Runtime detector to run with only `onnxruntime`, `numpy`, and `cv2`.
"""

from __future__ import annotations

import cv2
import numpy as np

from small_mrz.detector.models import MRZBox


def letterbox_image(
    bgr_img: np.ndarray,
    new_size: int = 640,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize image with unchanged aspect ratio using uniform padding to `(new_size, new_size)`.

    Returns:
        (padded_bgr, scale_ratio, (pad_left, pad_top))
    """
    h, w = bgr_img.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"Invalid empty image shape: {bgr_img.shape}")

    scale = min(new_size / float(h), new_size / float(w))
    resized_w = int(round(w * scale))
    resized_h = int(round(h * scale))

    if (w, h) != (resized_w, resized_h):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(bgr_img, (resized_w, resized_h), interpolation=interp)
    else:
        resized = bgr_img

    dw = (new_size - resized_w) / 2.0
    dh = (new_size - resized_h) / 2.0

    # Match Ultralytics exact half-pixel rounding convention (+/- 0.1).
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )
    return padded, scale, (float(left), float(top))


def preprocess_for_onnx(
    bgr_img: np.ndarray,
    imgsz: int = 640,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Convert BGR uint8 image to NCHW float32 RGB [0, 1] tensor + letterbox transform."""
    padded, scale, pad = letterbox_image(bgr_img, new_size=imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))
    blob = np.ascontiguousarray(chw, dtype=np.float32) / 255.0
    return blob[np.newaxis, ...], scale, pad


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise axis-aligned IoU matrix `(N, M)` between two `[x1, y1, x2, y2]` arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.asarray(boxes_a, dtype=np.float32)[:, None, :]  # (N, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float32)[None, :, :]  # (1, M, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter_area
    return np.where(union > 0.0, inter_area / union, 0.0).astype(np.float32)


def nms_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    max_det: int = 10,
) -> list[int]:
    """Greedy Non-Maximum Suppression in pure NumPy; returns kept indices sorted by score."""
    if len(boxes_xyxy) == 0:
        return []

    order = np.argsort(-scores)
    keep: list[int] = []

    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = compute_iou_matrix(boxes_xyxy[i : i + 1], boxes_xyxy[rest])[0]
        order = rest[ious <= iou_threshold]

    return keep


def decode_yolo_output(
    raw_output: np.ndarray,
    *,
    conf_threshold: float,
    iou_threshold: float,
    scale: float,
    pad: tuple[float, float],
    orig_size: tuple[int, int],
    max_det: int = 5,
) -> list[MRZBox]:
    """Decode raw YOLO ONNX output into un-letterboxed `MRZBox` list.

    Supports both standard anchor-free `(1, 4+C, N)` outputs (YOLO11/YOLOv8)
    and end-to-end NMS-baked `(1, max_det, 6)` outputs (`[x1, y1, x2, y2, conf, cls]`).
    """
    pred = np.squeeze(raw_output, axis=0)
    if pred.ndim != 2:
        raise ValueError(f"Expected 2D squeezed YOLO prediction tensor, got shape {pred.shape}")

    pad_x, pad_y = pad
    orig_w, orig_h = orig_size

    # Case A: End-to-end NMS-baked output shape (N, 6) -> [x1, y1, x2, y2, score, class_id].
    if pred.shape[1] == 6 and pred.shape[0] <= 500:
        mask = pred[:, 4] >= conf_threshold
        if not np.any(mask):
            return []
        sel = pred[mask][:max_det]
        x1 = np.clip((sel[:, 0] - pad_x) / scale, 0.0, float(orig_w))
        y1 = np.clip((sel[:, 1] - pad_y) / scale, 0.0, float(orig_h))
        x2 = np.clip((sel[:, 2] - pad_x) / scale, 0.0, float(orig_w))
        y2 = np.clip((sel[:, 3] - pad_y) / scale, 0.0, float(orig_h))
        return [
            MRZBox(
                bbox_xyxy=(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
                confidence=float(sel[i, 4]),
                class_id=int(sel[i, 5]),
            )
            for i in range(len(sel))
            if (x2[i] - x1[i] > 2.0) and (y2[i] - y1[i] > 2.0)
        ]

    # Case B: Standard anchor-free output shape (4+C, N) -> transpose to (N, 4+C).
    if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 64:
        pred = pred.T

    class_scores = pred[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(len(pred)), class_ids]

    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    filtered = pred[mask, :4]
    scores = scores[mask]
    class_ids = class_ids[mask]

    # Convert [cx, cy, w, h] in letterbox space -> [x1, y1, x2, y2] in original image pixels.
    cx, cy, bw, bh = filtered[:, 0], filtered[:, 1], filtered[:, 2], filtered[:, 3]
    pad_x, pad_y = pad
    orig_w, orig_h = orig_size

    x1 = np.clip((cx - bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + bw / 2.0 - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + bh / 2.0 - pad_y) / scale, 0.0, float(orig_h))

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
    valid_geom = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0] > 2.0) & (
        boxes_xyxy[:, 3] - boxes_xyxy[:, 1] > 2.0
    )
    if not np.any(valid_geom):
        return []

    boxes_xyxy = boxes_xyxy[valid_geom]
    scores = scores[valid_geom]
    class_ids = class_ids[valid_geom]

    keep = nms_boxes(boxes_xyxy, scores, iou_threshold=iou_threshold, max_det=max_det)
    return [
        MRZBox(
            bbox_xyxy=(
                float(boxes_xyxy[idx, 0]),
                float(boxes_xyxy[idx, 1]),
                float(boxes_xyxy[idx, 2]),
                float(boxes_xyxy[idx, 3]),
            ),
            confidence=float(scores[idx]),
            class_id=int(class_ids[idx]),
        )
        for idx in keep
    ]
