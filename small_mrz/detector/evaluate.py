"""Real-world evaluation, false-positive analysis, and CPU latency benchmarking."""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from small_mrz.detector.detector import MRZDetector
from small_mrz.detector.models import LatencyBenchmark, MRZBox, SplitEvalReport
from small_mrz.detector.postprocess import compute_iou_matrix


def match_predictions(
    pred_boxes: list[MRZBox],
    gt_boxes: list[list[float]],
    iou_threshold: float = 0.50,
) -> tuple[list[bool], list[float], int]:
    """Match sorted predictions greedily to ground-truth boxes at `iou_threshold`.

    Returns:
        (tp_flags_per_pred, matched_ious, unmatched_gt_count)
    """
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)
    if n_pred == 0:
        return [], [], n_gt
    if n_gt == 0:
        return [False] * n_pred, [], 0

    preds_sorted = sorted(pred_boxes, key=lambda b: b.confidence, reverse=True)
    pred_arr = np.array([b.bbox_xyxy for b in preds_sorted], dtype=np.float32)
    gt_arr = np.asarray(gt_boxes, dtype=np.float32)
    iou_mat = compute_iou_matrix(pred_arr, gt_arr)

    matched_gt: set[int] = set()
    tp_flags: list[bool] = []
    matched_ious: list[float] = []

    for p_idx in range(n_pred):
        best_gt = -1
        best_iou = iou_threshold
        for g_idx in range(n_gt):
            if g_idx in matched_gt:
                continue
            iou = float(iou_mat[p_idx, g_idx])
            if iou >= best_iou:
                best_iou = iou
                best_gt = g_idx
        if best_gt >= 0:
            matched_gt.add(best_gt)
            tp_flags.append(True)
            matched_ious.append(best_iou)
        else:
            tp_flags.append(False)

    return tp_flags, matched_ious, n_gt - len(matched_gt)


def compute_ap(scores: list[float], tp_flags: list[bool], total_gt: int) -> float:
    """Compute all-point interpolated Average Precision (VOC/COCO continuous style)."""
    if total_gt <= 0 or not scores:
        return 0.0

    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    tp = np.asarray(tp_flags, dtype=np.float64)[order]
    fp = 1.0 - tp

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    # Sentinel endpoints + monotone precision envelope.
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detector_on_split(
    detector: MRZDetector,
    *,
    split: str,
    splits_dir: Path,
    annotations_jsonl: Path,
    canonical_dir: Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> SplitEvalReport:
    """Evaluate detector recall, precision, AP@50, negative FPs, and difficult subsets."""
    split_csv = splits_dir / f"{split}.csv"
    split_rows = {
        r["image_id"]: r
        for r in csv.DictReader(split_csv.open("r", encoding="utf-8", newline=""))
    }
    anns_by_id = {
        rec["image_id"]: rec
        for line in annotations_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for rec in (json.loads(line),)
        if rec["image_id"] in split_rows
    }

    report = SplitEvalReport(
        split=split,
        backend=detector.backend,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )

    all_scores: list[float] = []
    all_tp_flags: list[bool] = []
    all_ious: list[float] = []
    # Also run a low-threshold pass internally if needed? No: for AP@50 we use conf>=0.01,
    # while operating-point precision/recall/FPs use `conf_threshold`!
    ap_scores: list[float] = []
    ap_tp_flags: list[bool] = []

    subset_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [tp, total_gt]

    for image_id in sorted(split_rows):
        s_row = split_rows[image_id]
        ann = anns_by_id[image_id]
        img_path = canonical_dir / ann["rel_path"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        report.total_images += 1
        gt_boxes = [a["bbox_xyxy"] for a in ann["annotations"]] if ann["has_mrz"] else []

        # Query once at conf=0.01 to compute smooth AP@50, then filter at `conf_threshold`.
        raw_det = detector.detect(bgr, conf_threshold=min(0.01, conf_threshold))
        ap_tps, _, _ = match_predictions(raw_det.boxes, gt_boxes, iou_threshold=iou_threshold)
        ap_scores.extend(b.confidence for b in raw_det.boxes)
        ap_tp_flags.extend(ap_tps)

        op_boxes = [b for b in raw_det.boxes if b.confidence >= conf_threshold]
        op_tps, matched_ious, fn_count = match_predictions(
            op_boxes, gt_boxes, iou_threshold=iou_threshold
        )
        tp_count = sum(op_tps)
        fp_count = len(op_boxes) - tp_count

        all_scores.extend(b.confidence for b in op_boxes)
        all_tp_flags.extend(op_tps)
        all_ious.extend(matched_ious)

        if ann["has_mrz"] and gt_boxes:
            report.positive_images += 1
            report.total_gt_boxes += len(gt_boxes)
            report.true_positives += tp_count
            report.false_positives += fp_count
            report.false_negatives += fn_count

            # Track difficult & format subsets for granular error analysis.
            tags = {f"format:{ann['mrz_format']}"}
            if s_row.get("quality_tier") in ("blurry", "very_low_res"):
                tags.add(f"quality:{s_row['quality_tier']}")
            for qf in ann.get("quality_flags", []):
                tags.add(f"flag:{qf}")
            if any(a.get("occluded") for a in ann["annotations"]):
                tags.add("difficult:occluded")
            if len(gt_boxes) > 1:
                tags.add("difficult:multi_mrz")

            for tag in tags:
                subset_totals[tag][0] += tp_count
                subset_totals[tag][1] += len(gt_boxes)

            if fn_count > 0:
                report.missed_positives.append(
                    {
                        "image_id": image_id,
                        "rel_path": ann["rel_path"],
                        "mrz_format": ann["mrz_format"],
                        "quality_tier": s_row.get("quality_tier", ""),
                        "gt_boxes": len(gt_boxes),
                        "detected_boxes": tp_count,
                    }
                )
        else:
            report.negative_images += 1
            report.false_positives += fp_count
            if len(op_boxes) > 0:
                report.negative_fp_images += 1
                report.negative_fp_boxes += len(op_boxes)
                report.false_positive_negatives.append(
                    {
                        "image_id": image_id,
                        "rel_path": ann["rel_path"],
                        "folder": s_row.get("folder", ""),
                        "max_confidence": round(max(b.confidence for b in op_boxes), 4),
                        "num_fp_boxes": len(op_boxes),
                    }
                )

    denom_p = report.true_positives + report.false_positives
    denom_r = report.total_gt_boxes
    report.precision = round(report.true_positives / denom_p, 4) if denom_p > 0 else 0.0
    report.recall = round(report.true_positives / denom_r, 4) if denom_r > 0 else 0.0
    if report.precision + report.recall > 0:
        report.f1 = round(
            2.0 * report.precision * report.recall / (report.precision + report.recall), 4
        )
    report.ap50 = round(compute_ap(ap_scores, ap_tp_flags, report.total_gt_boxes), 4)
    report.mean_matched_iou = round(float(np.mean(all_ious)), 4) if all_ious else 0.0
    if report.negative_images > 0:
        report.negative_fp_rate = round(
            report.negative_fp_images / float(report.negative_images), 4
        )

    for tag, (tp_s, gt_s) in sorted(subset_totals.items()):
        report.subset_recall[tag] = {
            "tp": tp_s,
            "gt": gt_s,
            "recall": round(tp_s / float(gt_s), 4) if gt_s > 0 else 0.0,
        }
    return report


def benchmark_cpu_latency(
    detector: MRZDetector,
    image_paths: list[Path],
    *,
    warmup_runs: int = 10,
) -> LatencyBenchmark:
    """Benchmark single-image (batch=1) end-to-end CPU detection latency."""
    loaded = [cv2.imread(str(p)) for p in image_paths]
    images = [im for im in loaded if im is not None]
    if not images:
        raise ValueError("No valid images loaded for CPU latency benchmark.")

    for i in range(warmup_runs):
        detector.detect(images[i % len(images)])

    timings_ms: list[float] = []
    for img in images:
        t0 = time.perf_counter()
        detector.detect(img)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return LatencyBenchmark(
        backend=detector.backend,
        model_path=str(detector.model_path),
        imgsz=detector.imgsz,
        num_images=len(images),
        warmup_runs=warmup_runs,
        mean_ms=round(mean_ms, 2),
        std_ms=round(float(np.std(arr)), 2),
        p50_ms=round(float(np.percentile(arr, 50)), 2),
        p95_ms=round(float(np.percentile(arr, 95)), 2),
        p99_ms=round(float(np.percentile(arr, 99)), 2),
        fps=round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
    )
