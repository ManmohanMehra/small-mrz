#!/usr/bin/env python3
"""Phase 0: Dataset preparation CLI for small-mrz.

Reads the Phase 0 audit inventory, deduplicates exact copies, performs
leakage-free document-group-aware 70/15/15 splitting, optionally exports
EXIF-baked canonical RGB JPEGs, and generates an initial annotation template.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Allow running directly via `uv run python scripts/prepare_dataset.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.dataset_prep import (
    SPLIT_NAMES,
    assign_group_splits,
    build_annotation_template_record,
    canonical_rel_path,
    canonicalize_image,
    load_deduped_inventory,
    summarize_splits,
)

SPLIT_CSV_COLUMNS = [
    "split",
    "image_id",
    "doc_group_id",
    "canonical_rel_path",
    "source_rel_path",
    "folder",
    "country_code",
    "doc_type",
    "expected_mrz_prior",
    "quality_tier",
    "width",
    "height",
    "sha256",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare canonical dataset & 70/15/15 splits.")
    parser.add_argument(
        "--inventory-csv",
        type=Path,
        default=Path("data/processed/audit/inventory.csv"),
        help="Path to Phase 0 audit inventory CSV.",
    )
    parser.add_argument(
        "--canonical-dir",
        type=Path,
        default=Path("data/processed/canonical"),
        help="Output directory for EXIF-baked RGB JPEGs.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/splits"),
        help="Output directory for train/val/test CSVs and split_summary.json.",
    )
    parser.add_argument(
        "--annotation-template",
        type=Path,
        default=Path("data/annotations/annotations_template.jsonl"),
        help="Output path for unannotated schema v1.0 JSONL template.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Generate splits and annotation template without writing canonical JPEG copies.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.inventory_csv.exists():
        raise SystemExit(f"Audit inventory not found: {args.inventory_csv}. Run scripts/audit_dataset.py first.")

    rows, dedup_stats = load_deduped_inventory(args.inventory_csv)
    print(
        f"Loaded {dedup_stats['kept_rows']} unique readable images "
        f"(skipped {dedup_stats['skipped_exact_dup']} exact dups, "
        f"{dedup_stats['skipped_unreadable']} unreadable)."
    )

    splits = assign_group_splits(
        rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    args.splits_dir.mkdir(parents=True, exist_ok=True)
    args.annotation_template.parent.mkdir(parents=True, exist_ok=True)

    template_records: list[dict] = []
    processed = 0
    total = dedup_stats["kept_rows"]

    for split_name in SPLIT_NAMES:
        split_csv = args.splits_dir / f"{split_name}.csv"
        with split_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SPLIT_CSV_COLUMNS)
            writer.writeheader()

            for row in splits[split_name]:
                rel_canon = canonical_rel_path(row)
                width = int(row["width"])
                height = int(row["height"])

                if not args.skip_images:
                    src = Path(row["abs_path"])
                    dst = args.canonical_dir / rel_canon
                    width, height = canonicalize_image(src, dst, jpeg_quality=args.jpeg_quality)

                writer.writerow(
                    {
                        "split": split_name,
                        "image_id": row["image_id"],
                        "doc_group_id": row.get("near_dup_group") or row["image_id"],
                        "canonical_rel_path": rel_canon,
                        "source_rel_path": row["rel_path"],
                        "folder": row["folder"],
                        "country_code": row["country_code"],
                        "doc_type": row["doc_type"],
                        "expected_mrz_prior": row["expected_mrz_prior"],
                        "quality_tier": row["quality_tier"],
                        "width": width,
                        "height": height,
                        "sha256": row["sha256"],
                    }
                )
                template_records.append(
                    build_annotation_template_record(row, rel_canon, width, height)
                )
                processed += 1
                if processed % 500 == 0 or processed == total:
                    print(f"Prepared {processed}/{total} images...")

    # Write schema v1.0 unannotated JSONL template sorted by image_id.
    template_records.sort(key=lambda rec: rec["image_id"])
    with args.annotation_template.open("w", encoding="utf-8") as f:
        for rec in template_records:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    summary = summarize_splits(splits, dedup_stats=dedup_stats, seed=args.seed)
    summary_path = args.splits_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\nDataset preparation complete!")
    for name in SPLIT_NAMES:
        s = summary["splits"][name]
        print(
            f"  - {name:5s}: {s['images']:4d} images ({s['image_ratio']*100:5.1f}%), "
            f"{s['doc_groups']:4d} doc groups ({s['group_ratio']*100:5.1f}%)"
        )
    print(f"  - Summary:  {summary_path}")
    print(f"  - Template: {args.annotation_template}")


if __name__ == "__main__":
    main()
