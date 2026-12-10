#!/usr/bin/env python3
"""Parallel orientation-fixing and MRZ pre-labeling CLI for Label Studio review.

Runs classical OpenCV MRZ localization + Tesseract OCR + Phase 1 ICAO validation
across all canonical images, optionally applies verified 90/180/270-degree
orientation fixes in-place, updates split dimensions, and writes Label Studio
import tasks with pre-drawn `predictions` ready for human review.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.dataset_prep import SPLIT_NAMES
from src.preprocessing.label_studio import load_split_rows
from src.preprocessing.prelabel import (
    PrelabelOutcome,
    build_ls_prelabeled_task,
    prelabel_image,
    rotate_image_cw,
)


def _process_one(
    row: dict[str, str],
    canonical_dir: Path,
    apply_orientation_fix: bool,
    image_base_url: str,
) -> tuple[dict[str, str], PrelabelOutcome, dict[str, Any]]:
    """Worker function: pre-label one canonical image and optionally fix coarse rotation."""
    img_path = canonical_dir / row["canonical_rel_path"]
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        outcome = PrelabelOutcome(
            rotation_cw_deg=0,
            width=int(row["width"]),
            height=int(row["height"]),
            has_mrz=False,
            mrz_format="none",
            quad_xy=None,
            mrz_lines=None,
            confidence=0.0,
            verification_tier="negative",
        )
        return row, outcome, build_ls_prelabeled_task(row, outcome, image_base_url=image_base_url)

    outcome = prelabel_image(
        bgr,
        expected_mrz_prior=row.get("expected_mrz_prior", "unknown"),
        check_rotations=True,
    )

    updated_row = dict(row)
    if apply_orientation_fix and outcome.rotation_cw_deg != 0:
        rotated = rotate_image_cw(bgr, outcome.rotation_cw_deg)
        cv2.imwrite(str(img_path), rotated, [cv2.IMWRITE_JPEG_QUALITY, 95])
        updated_row["width"] = str(outcome.width)
        updated_row["height"] = str(outcome.height)

    task = build_ls_prelabeled_task(updated_row, outcome, image_base_url=image_base_url)
    return updated_row, outcome, task


def _write_updated_splits(splits_dir: Path, updated_rows: list[dict[str, str]]) -> None:
    """Persist updated width/height back into data/splits/{train,val,test}.csv."""
    if not updated_rows:
        return
    fieldnames = list(updated_rows[0].keys())
    by_split: dict[str, list[dict[str, str]]] = {s: [] for s in SPLIT_NAMES}
    for row in updated_rows:
        by_split[row["split"]].append(row)

    for split_name in SPLIT_NAMES:
        rows = sorted(by_split[split_name], key=lambda r: r["image_id"])
        csv_path = splits_dir / f"{split_name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-orient & pre-label dataset for Label Studio.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/annotations/label_studio_prelabeled.json"),
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("data/annotations/prelabel_summary.json"),
    )
    parser.add_argument(
        "--orientation-log",
        type=Path,
        default=Path("data/processed/audit/orientation_fixes.json"),
    )
    parser.add_argument("--image-base-url", type=str, default="http://127.0.0.1:8765")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 4))),
    )
    parser.add_argument(
        "--no-rotate",
        action="store_true",
        help="Do not modify canonical images in-place when coarse rotations are detected.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_split_rows(args.splits_dir)
    if args.limit > 0:
        rows = rows[: args.limit]
    total = len(rows)
    # Prevent ONNX Runtime / OpenMP thread oversubscription across worker processes.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    print(f"Pre-labeling {total} images with {args.workers} worker(s)...", flush=True)

    updated_rows: list[dict[str, str]] = []
    tasks: list[dict[str, Any]] = []
    orientation_fixes: list[dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    has_mrz_counts: Counter[bool] = Counter()

    apply_fix = not args.no_rotate
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(_process_one, row, args.canonical_dir, apply_fix, args.image_base_url)
            for row in rows
        ]
        for fut in as_completed(futures):
            u_row, outcome, task = fut.result()
            updated_rows.append(u_row)
            tasks.append(task)
            tier_counts[outcome.verification_tier] += 1
            format_counts[outcome.mrz_format] += 1
            has_mrz_counts[outcome.has_mrz] += 1
            if outcome.rotation_cw_deg != 0:
                orientation_fixes.append(
                    {
                        "image_id": u_row["image_id"],
                        "canonical_rel_path": u_row["canonical_rel_path"],
                        "rotation_cw_deg": outcome.rotation_cw_deg,
                        "tier": outcome.verification_tier,
                    }
                )
            done += 1
            if done % 100 == 0 or done == total:
                print(
                    f"Pre-labeled {done}/{total} images... (tiers: {dict(tier_counts)})",
                    flush=True,
                )

    tasks.sort(key=lambda t: t["data"]["image_id"])
    orientation_fixes.sort(key=lambda x: x["image_id"])

    if apply_fix and orientation_fixes and args.limit == 0:
        _write_updated_splits(args.splits_dir, updated_rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")

    args.orientation_log.parent.mkdir(parents=True, exist_ok=True)
    args.orientation_log.write_text(json.dumps(orientation_fixes, indent=2) + "\n", encoding="utf-8")

    summary = {
        "total_images": total,
        "orientation_fixes_applied": len(orientation_fixes) if apply_fix else 0,
        "has_mrz_counts": {"yes": has_mrz_counts[True], "no": has_mrz_counts[False]},
        "verification_tiers": dict(tier_counts),
        "mrz_formats": dict(format_counts),
    }
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\nPre-labeling complete!")
    print(f"  - Orientation fixes applied: {summary['orientation_fixes_applied']}")
    print(f"  - Verification tiers:        {summary['verification_tiers']}")
    print(f"  - MRZ formats:               {summary['mrz_formats']}")
    print(f"  - Label Studio import JSON:  {args.output}")


if __name__ == "__main__":
    main()
