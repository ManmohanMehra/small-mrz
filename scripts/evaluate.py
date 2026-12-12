#!/usr/bin/env python3
"""Phase 5 CLI: End-to-end image-to-JSON pipeline evaluation on real `val` & `test` splits."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from small_mrz.detector import MRZDetector
from small_mrz.parser import parse_mrz
from small_mrz.pipeline import MRZPipeline
from small_mrz.recognition import MRZRecognizer, character_error_rate

FIELD_NAMES = (
    "document_type",
    "issuing_country",
    "document_number",
    "nationality",
    "birth_date",
    "sex",
    "expiry_date",
    "surname",
    "given_names",
)


def evaluate_end_to_end_split(
    pipeline: MRZPipeline,
    *,
    split: str,
    splits_dir: Path,
    annotations_jsonl: Path,
    canonical_dir: Path,
) -> dict[str, Any]:
    """Evaluate complete image -> detector -> rectifier -> recognizer -> parser -> JSON."""
    split_rows = {
        r["image_id"]: r
        for r in csv.DictReader((splits_dir / f"{split}.csv").open("r", encoding="utf-8", newline=""))
    }
    anns = {
        rec["image_id"]: rec
        for line in annotations_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for rec in (json.loads(line),)
        if rec["image_id"] in split_rows
    }

    total_images = 0
    neg_images = 0
    neg_clean_no_detect = 0
    neg_clean_no_valid_mrz = 0

    pos_legible_images = 0
    pos_detected = 0
    exact_mrz_raw = 0
    exact_mrz_corr = 0
    # Subset whose ground-truth transcript itself passes ICAO checksums (trustworthy labels).
    ver_total = 0
    ver_exact_raw = 0
    ver_exact_corr = 0

    raw_preds_all: list[str] = []
    corr_preds_all: list[str] = []
    gt_lines_all: list[str] = []
    field_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [correct, total]
    latencies_ms: list[float] = []
    stage_sums: dict[str, float] = defaultdict(float)

    for image_id in sorted(split_rows):
        ann = anns[image_id]
        img_path = canonical_dir / ann["rel_path"]
        if not img_path.exists():
            continue

        resp = pipeline.process(img_path)
        payload = resp.to_dict()
        total_images += 1
        latencies_ms.append(payload["timings_ms"]["total_ms"])
        for k, v in payload["timings_ms"].items():
            stage_sums[k] += float(v)

        if not ann["has_mrz"]:
            neg_images += 1
            if not payload["mrz_detected"]:
                neg_clean_no_detect += 1
            if not payload["valid"]:
                neg_clean_no_valid_mrz += 1
            continue

        # Evaluate positive images with legible ground-truth mrz_lines on primary region.
        legible_anns = [
            a for a in ann["annotations"] if a.get("legible") and a.get("mrz_lines")
        ]
        if not legible_anns:
            continue

        pos_legible_images += 1
        gt_lines = legible_anns[0]["mrz_lines"]
        primary = payload["primary_mrz"]
        if primary is None:
            if parse_mrz(gt_lines, apply_corrections=False).valid:
                ver_total += 1
            raw_preds_all.extend([""] * len(gt_lines))
            corr_preds_all.extend([""] * len(gt_lines))
            gt_lines_all.extend(gt_lines)
            continue

        pos_detected += 1
        pred_raw = primary["recognition"]["raw_lines"]
        pred_corr = primary["corrected_lines"]

        if pred_raw == gt_lines:
            exact_mrz_raw += 1
        if pred_corr == gt_lines:
            exact_mrz_corr += 1

        if parse_mrz(gt_lines, apply_corrections=False).valid:
            ver_total += 1
            ver_exact_raw += int(pred_raw == gt_lines)
            ver_exact_corr += int(pred_corr == gt_lines)

        # Pad/align line lists to equal length for corpus CER accounting.
        for idx, g_ln in enumerate(gt_lines):
            gt_lines_all.append(g_ln)
            raw_preds_all.append(pred_raw[idx] if idx < len(pred_raw) else "")
            corr_preds_all.append(pred_corr[idx] if idx < len(pred_corr) else "")

        gt_parsed = parse_mrz(gt_lines, apply_corrections=False).to_dict()["fields"]
        pred_fields = primary["fields"]
        if gt_parsed is not None:
            for fname in FIELD_NAMES:
                field_hits[fname][1] += 1
                if pred_fields is not None and pred_fields.get(fname) == gt_parsed.get(fname):
                    field_hits[fname][0] += 1

    arr_lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)
    n_pos = max(1, pos_legible_images)
    n_neg = max(1, neg_images)
    n_tot = max(1, total_images)

    return {
        "split": split,
        "total_images": total_images,
        "positive_legible_images": pos_legible_images,
        "negative_images": neg_images,
        "detection_rate_on_positives": round(pos_detected / float(n_pos), 4),
        "exact_mrz_accuracy_raw": round(exact_mrz_raw / float(n_pos), 4),
        "exact_mrz_accuracy_validated": round(exact_mrz_corr / float(n_pos), 4),
        "verified_gt_blocks": ver_total,
        "verified_gt_exact_mrz_raw": round(ver_exact_raw / float(max(1, ver_total)), 4),
        "verified_gt_exact_mrz_validated": round(ver_exact_corr / float(max(1, ver_total)), 4),
        "end_to_end_cer_raw": round(character_error_rate(raw_preds_all, gt_lines_all), 5),
        "end_to_end_cer_validated": round(character_error_rate(corr_preds_all, gt_lines_all), 5),
        "negative_specificity_detector": round(neg_clean_no_detect / float(n_neg), 4),
        "negative_specificity_validated": round(neg_clean_no_valid_mrz / float(n_neg), 4),
        "field_accuracy": {
            fn: round(ok / float(max(1, tot)), 4) for fn, (ok, tot) in field_hits.items()
        },
        "latency_ms": {
            "mean": round(float(np.mean(arr_lat)), 2),
            "p50": round(float(np.percentile(arr_lat, 50)), 2),
            "p95": round(float(np.percentile(arr_lat, 95)), 2),
            "p99": round(float(np.percentile(arr_lat, 99)), 2),
            "fps": round(1000.0 / float(np.mean(arr_lat)), 1) if np.mean(arr_lat) > 0 else 0.0,
            "mean_by_stage": {k: round(v / float(n_tot), 2) for k, v in stage_sums.items()},
        },
    }


def _render_md(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Phase 5 — End-to-End MRZ Pipeline Evaluation Report (ONNX Runtime CPU)",
        "",
        "## 1. End-to-End Accuracy & Latency Summary",
        "",
        "| Split | Images (Pos/Neg) | Det Recall | E2E CER (Validated) | Exact-MRZ (Raw) | Exact-MRZ (Validated) | Exact-MRZ on ICAO-verified GT (Raw / Validated, n) | Neg Specificity (Validated) | Mean / P50 / P95 CPU (ms) |",
        "|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in reports:
        lat = r["latency_ms"]
        lines.append(
            f"| `{r['split']}` | {r['total_images']} ({r['positive_legible_images']}/{r['negative_images']}) | "
            f"**{r['detection_rate_on_positives']*100:.2f}%** | **{r['end_to_end_cer_validated']*100:.2f}%** | "
            f"**{r['exact_mrz_accuracy_raw']*100:.2f}%** | **{r['exact_mrz_accuracy_validated']*100:.2f}%** | "
            f"{r['verified_gt_exact_mrz_raw']*100:.2f}% / **{r['verified_gt_exact_mrz_validated']*100:.2f}%** (n={r['verified_gt_blocks']}) | "
            f"**{r['negative_specificity_validated']*100:.2f}%** | "
            f"**{lat['mean']:.2f}** / **{lat['p50']:.2f}** / {lat['p95']:.2f} ({lat['fps']:.1f} FPS) |"
        )

    for r in reports:
        lines += [
            "",
            f"## 2. Field-Level End-to-End Accuracy (`{r['split']}`)",
            "",
            "| Field | Accuracy |",
            "|---|---:|",
        ]
        for fname, acc in r["field_accuracy"].items():
            lines.append(f"| `{fname}` | **{acc*100:.2f}%** |")
        lines += [
            "",
            f"### Mean Per-Stage CPU Latency (`{r['split']}`)",
            "",
            f"`{r['latency_ms']['mean_by_stage']}`",
        ]
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate complete end-to-end MRZ pipeline.")
    parser.add_argument(
        "--detector-model", type=Path, default=Path("models/detector/mrz_yolo11n.onnx")
    )
    parser.add_argument(
        "--recognizer-model", type=Path, default=Path("models/recognizer/mrz_crnn.onnx")
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/annotations/annotations.jsonl")
    )
    parser.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/pipeline_eval"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    detector = MRZDetector(args.detector_model, num_threads=args.threads)
    recognizer = MRZRecognizer(args.recognizer_model, num_threads=args.threads)
    pipeline = MRZPipeline(detector=detector, recognizer=recognizer, apply_corrections=True)

    reports = []
    for split in ("val", "test"):
        print(f"Evaluating end-to-end pipeline on '{split}'...", flush=True)
        rep = evaluate_end_to_end_split(
            pipeline,
            split=split,
            splits_dir=args.splits_dir,
            annotations_jsonl=args.annotations,
            canonical_dir=args.canonical_dir,
        )
        reports.append(rep)
        print(
            f"  [{split}] Exact-MRZ={rep['exact_mrz_accuracy_validated']*100:.2f}% | "
            f"CER={rep['end_to_end_cer_validated']*100:.2f}% | "
            f"NegSpec={rep['negative_specificity_validated']*100:.2f}% | "
            f"CPU={rep['latency_ms']['mean']:.2f}ms (p50={rep['latency_ms']['p50']:.2f}ms)",
            flush=True,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "pipeline_eval.json").write_text(
        json.dumps({"reports": reports}, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "pipeline_eval.md").write_text(_render_md(reports), encoding="utf-8")
    print(f"Saved Phase 5 evaluation to {args.output_dir}")


if __name__ == "__main__":
    main()
