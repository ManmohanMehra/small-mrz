#!/usr/bin/env python3
"""Phase 2 CLI: Evaluate MRZ detector recall, false positives, ONNX parity, and CPU latency."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from small_mrz.detector.detector import MRZDetector
from small_mrz.detector.evaluate import benchmark_cpu_latency, evaluate_detector_on_split
from small_mrz.detector.models import LatencyBenchmark, SplitEvalReport


def _render_markdown(
    evals: list[SplitEvalReport],
    benchmarks: list[LatencyBenchmark],
    parity: dict[str, Any] | None,
) -> str:
    lines = [
        "# Phase 2 — MRZ Detector Evaluation & CPU Benchmark Report",
        "",
        "## 1. Split Detection Metrics",
        "",
        "| Split | Backend | Conf | Images (Pos/Neg) | GT Boxes | Recall | Precision | F1 | AP@50 | Mean IoU | Neg FP Images (Rate) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in evals:
        lines.append(
            f"| `{r.split}` | `{r.backend}` | {r.conf_threshold:.2f} | "
            f"{r.total_images} ({r.positive_images}/{r.negative_images}) | {r.total_gt_boxes} | "
            f"**{r.recall*100:.2f}%** | **{r.precision*100:.2f}%** | **{r.f1*100:.2f}%** | "
            f"**{r.ap50*100:.2f}%** | {r.mean_matched_iou:.3f} | "
            f"{r.negative_fp_images}/{r.negative_images} ({r.negative_fp_rate*100:.2f}%) |"
        )

    lines += [
        "",
        "## 2. CPU Inference Latency Benchmark (Batch = 1)",
        "",
        "| Backend | Images | Mean (ms) | Std (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput (FPS) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in benchmarks:
        lines.append(
            f"| `{b.backend}` | {b.num_images} | **{b.mean_ms:.2f}** | {b.std_ms:.2f} | "
            f"**{b.p50_ms:.2f}** | {b.p95_ms:.2f} | {b.p99_ms:.2f} | **{b.fps:.1f}** |"
        )

    if parity is not None:
        lines += [
            "",
            "## 3. PyTorch vs ONNX Runtime Parity Check",
            "",
            f"- **Sample size:** {parity['num_images']} validation images",
            f"- **Exact box-count agreement:** {parity['count_agreement_rate']*100:.2f}%",
            f"- **Mean top-box IoU between PyTorch & ONNX:** {parity['mean_top1_iou']:.4f}",
            f"- **Max confidence delta:** {parity['max_conf_abs_diff']:.5f}",
        ]

    for r in evals:
        if r.backend != "onnxruntime":
            continue
        lines += [
            "",
            f"## 4. Difficult & Format Subsets (`{r.split}` — ONNX Runtime)",
            "",
            "| Subset | Detected / GT | Recall |",
            "|---|---:|---:|",
        ]
        for tag, stats in sorted(r.subset_recall.items()):
            lines.append(
                f"| `{tag}` | {stats['tp']} / {stats['gt']} | {stats['recall']*100:.2f}% |"
            )
        if r.missed_positives:
            lines += ["", f"### Missed Positives on `{r.split}` ({len(r.missed_positives)})", ""]
            for m in r.missed_positives[:15]:
                lines.append(
                    f"- `{m['image_id']}` (`{m['rel_path']}`, format=`{m['mrz_format']}`, "
                    f"quality=`{m['quality_tier']}`): detected {m['detected_boxes']}/{m['gt_boxes']}"
                )
        if r.false_positive_negatives:
            lines += [
                "",
                f"### False Positives on Negative Docs on `{r.split}` ({len(r.false_positive_negatives)})",
                "",
            ]
            for fp in r.false_positive_negatives[:15]:
                lines.append(
                    f"- `{fp['image_id']}` (`{fp['rel_path']}`): {fp['num_fp_boxes']} box(es), "
                    f"max_conf={fp['max_confidence']:.3f}"
                )

    lines.append("")
    return "\n".join(lines)


def _check_pt_onnx_parity(
    pt_det: MRZDetector,
    onnx_det: MRZDetector,
    image_paths: list[Path],
) -> dict[str, Any]:
    """Compare PyTorch vs ONNX Runtime predictions on identical images."""
    from small_mrz.detector.postprocess import compute_iou_matrix
    import numpy as np

    same_count = 0
    top1_ious: list[float] = []
    conf_diffs: list[float] = []

    for p in image_paths:
        r_pt = pt_det.detect(p)
        r_ox = onnx_det.detect(p)
        if len(r_pt.boxes) == len(r_ox.boxes):
            same_count += 1
        if r_pt.boxes and r_ox.boxes:
            b1 = np.array([r_pt.boxes[0].bbox_xyxy], dtype=np.float32)
            b2 = np.array([r_ox.boxes[0].bbox_xyxy], dtype=np.float32)
            top1_ious.append(float(compute_iou_matrix(b1, b2)[0, 0]))
            conf_diffs.append(abs(r_pt.boxes[0].confidence - r_ox.boxes[0].confidence))

    n = max(1, len(image_paths))
    return {
        "num_images": len(image_paths),
        "count_agreement_rate": round(same_count / float(n), 4),
        "mean_top1_iou": round(float(np.mean(top1_ious)), 4) if top1_ious else 1.0,
        "max_conf_abs_diff": round(float(max(conf_diffs)), 5) if conf_diffs else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MRZ detector & benchmark CPU inference.")
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=Path("models/detector/mrz_yolo11n.onnx"),
    )
    parser.add_argument(
        "--pt-model",
        type=Path,
        default=Path("models/detector/mrz_yolo11n.pt"),
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/annotations/annotations.jsonl")
    )
    parser.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed/detector_eval")
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--bench-images", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    onnx_det_4t = MRZDetector(args.onnx_model, conf_threshold=args.conf, num_threads=4)
    onnx_det_1t = MRZDetector(args.onnx_model, conf_threshold=args.conf, num_threads=1)
    pt_det_cpu = (
        MRZDetector(args.pt_model, conf_threshold=args.conf, device="cpu")
        if args.pt_model.exists()
        else None
    )

    evals: list[SplitEvalReport] = []
    for split in ("val", "test"):
        print(f"Evaluating ONNX Runtime detector on '{split}' split...")
        rep = evaluate_detector_on_split(
            onnx_det_4t,
            split=split,
            splits_dir=args.splits_dir,
            annotations_jsonl=args.annotations,
            canonical_dir=args.canonical_dir,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
        )
        evals.append(rep)
        print(
            f"  [{split}] Recall={rep.recall*100:.2f}% | Precision={rep.precision*100:.2f}% | "
            f"F1={rep.f1*100:.2f}% | AP@50={rep.ap50*100:.2f}% | "
            f"Neg FP={rep.negative_fp_images}/{rep.negative_images} ({rep.negative_fp_rate*100:.2f}%)"
        )

    # Collect real validation images for CPU latency benchmarking and parity check.
    val_rows = list(
        csv.DictReader((args.splits_dir / "val.csv").open("r", encoding="utf-8", newline=""))
    )
    sample_paths = [
        args.canonical_dir / r["canonical_rel_path"] for r in val_rows[: args.bench_images]
    ]

    benchmarks: list[LatencyBenchmark] = []
    print(f"Benchmarking ONNX Runtime CPU (4 threads) on {len(sample_paths)} images...")
    b_ox4 = benchmark_cpu_latency(onnx_det_4t, sample_paths)
    benchmarks.append(
        LatencyBenchmark(**{**b_ox4.to_dict(), "backend": "onnxruntime_cpu_4threads"})
    )

    print(f"Benchmarking ONNX Runtime CPU (1 thread) on {len(sample_paths)} images...")
    b_ox1 = benchmark_cpu_latency(onnx_det_1t, sample_paths)
    benchmarks.append(
        LatencyBenchmark(**{**b_ox1.to_dict(), "backend": "onnxruntime_cpu_1thread"})
    )

    parity: dict[str, Any] | None = None
    if pt_det_cpu is not None:
        print(f"Benchmarking PyTorch CPU on {len(sample_paths)} images...")
        b_pt = benchmark_cpu_latency(pt_det_cpu, sample_paths)
        benchmarks.append(b_pt)
        parity = _check_pt_onnx_parity(pt_det_cpu, onnx_det_4t, sample_paths[:50])

    payload = {
        "evaluations": [r.to_dict() for r in evals],
        "cpu_latency_benchmarks": [b.to_dict() for b in benchmarks],
        "pytorch_onnx_parity": parity,
    }
    json_path = args.output_dir / "detector_eval.json"
    md_path = args.output_dir / "detector_eval.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(evals, benchmarks, parity), encoding="utf-8")
    print(f"\nSaved evaluation reports:\n  - {json_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
