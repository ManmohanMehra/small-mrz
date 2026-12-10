"""Label Studio task export, JSON export import, and YOLO dataset export for small-mrz."""

from __future__ import annotations

import csv
import os
from collections import Counter
from pathlib import Path
from typing import Any

from src.parser import MRZFormat, parse_mrz
from src.preprocessing.dataset_prep import SPLIT_NAMES

SCHEMA_QUALITY_FLAGS = {
    "blurry",
    "very_low_res",
    "glare",
    "heavy_skew",
    "rotated",
    "cropped_mrz",
    "synthetic_or_mockup",
    "redacted",
}


def load_split_rows(splits_dir: Path) -> list[dict[str, str]]:
    """Load all rows from train.csv, val.csv, and test.csv in deterministic order."""
    rows: list[dict[str, str]] = []
    for split_name in SPLIT_NAMES:
        csv_path = splits_dir / f"{split_name}.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def build_ls_tasks(
    rows: list[dict[str, str]],
    *,
    local_files_prefix: str = "",
    image_base_url: str | None = None,
    splits: set[str] | None = None,
    priors: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build Label Studio import task JSON records.

    When `image_base_url` is provided (e.g. 'http://127.0.0.1:8765'), tasks use
    direct HTTP URLs served by our CORS static server. Otherwise they reference
    Label Studio's `/data/local-files/?d=...` endpoint.
    """
    prefix = local_files_prefix.strip("/")
    base_url = image_base_url.rstrip("/") if image_base_url else None
    tasks: list[dict[str, Any]] = []

    for row in rows:
        if splits and row["split"] not in splits:
            continue
        if priors and row["expected_mrz_prior"] not in priors:
            continue

        rel_path = row["canonical_rel_path"]
        if base_url:
            image_url = f"{base_url}/{rel_path}"
        else:
            storage_rel = f"{prefix}/{rel_path}" if prefix else rel_path
            image_url = f"/data/local-files/?d={storage_rel}"
        tasks.append(
            {
                "data": {
                    "image": image_url,
                    "image_id": row["image_id"],
                    "split": row["split"],
                    "doc_group_id": row["doc_group_id"],
                    "canonical_rel_path": rel_path,
                    "folder": row["folder"],
                    "expected_mrz_prior": row["expected_mrz_prior"],
                    "quality_tier": row["quality_tier"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
            }
        )
    return tasks


def quad_from_ls_polygon(
    points_pct: list[list[float]], width: int, height: int
) -> list[list[float]]:
    """Convert Label Studio percentage polygon points (0..100) to pixel coordinates."""
    return [
        [
            round(max(0.0, min(float(width), (px / 100.0) * width)), 2),
            round(max(0.0, min(float(height), (py / 100.0) * height)), 2),
        ]
        for px, py in points_pct
    ]


def bbox_from_quad(quad_xy: list[list[float]], width: int, height: int) -> list[float]:
    """Compute tight clamped axis-aligned [x1, y1, x2, y2] from a polygon."""
    xs = [pt[0] for pt in quad_xy]
    ys = [pt[1] for pt in quad_xy]
    return [
        round(max(0.0, min(xs)), 2),
        round(max(0.0, min(ys)), 2),
        round(min(float(width), max(xs)), 2),
        round(min(float(height), max(ys)), 2),
    ]


def _extract_latest_annotation(task: dict[str, Any]) -> dict[str, Any] | None:
    """Return the latest non-cancelled Label Studio annotation for a task."""
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled", False)]
    return anns[-1] if anns else None


def convert_ls_export(
    ls_tasks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert Label Studio JSON export tasks into canonical schema v1.0 records.

    Returns (canonical_records, warnings). Any transcribed MRZ lines are verified
    against the Phase 1 ICAO 9303 parser so typos are surfaced immediately.
    """
    records: list[dict[str, Any]] = []
    warnings: list[str] = []

    for task in ls_tasks:
        data = task.get("data", {})
        image_id = data.get("image_id", "")
        rel_path = data.get("canonical_rel_path", "")
        doc_group_id = data.get("doc_group_id", image_id)
        width = int(data.get("width", 0))
        height = int(data.get("height", 0))

        latest = _extract_latest_annotation(task)
        if latest is None:
            continue

        polygons: list[list[list[float]]] = []
        has_mrz_choice: str | None = None
        mrz_format: str | None = None
        raw_flags: set[str] = set()
        mrz_lines: list[str] | None = None

        for item in latest.get("result", []):
            from_name = item.get("from_name")
            val = item.get("value", {})
            if width == 0 and item.get("original_width"):
                width = int(item["original_width"])
            if height == 0 and item.get("original_height"):
                height = int(item["original_height"])

            if from_name == "mrz_quad" and val.get("points"):
                polygons.append(val["points"])
            elif from_name == "has_mrz" and val.get("choices"):
                has_mrz_choice = val["choices"][0]
            elif from_name == "mrz_format" and val.get("choices"):
                mrz_format = val["choices"][0]
            elif from_name == "quality_flags" and val.get("choices"):
                raw_flags.update(val["choices"])
            elif from_name == "mrz_text" and val.get("text"):
                text_block = "\n".join(val["text"])
                lines = [ln.strip().upper() for ln in text_block.splitlines() if ln.strip()]
                if lines:
                    mrz_lines = lines

        has_mrz = has_mrz_choice == "yes" if has_mrz_choice else bool(polygons)
        if not has_mrz:
            mrz_format = "none"
        elif mrz_format in (None, "none"):
            mrz_format = "unknown"

        legible = "illegible" not in raw_flags
        occluded = "occluded" in raw_flags
        glare = "glare" in raw_flags
        truncated = "truncated" in raw_flags

        quality_flags = sorted(raw_flags & SCHEMA_QUALITY_FLAGS)
        if truncated and "cropped_mrz" not in quality_flags:
            quality_flags.append("cropped_mrz")
            quality_flags.sort()

        ann_entries: list[dict[str, Any]] = []
        if has_mrz and not polygons:
            warnings.append(f"{image_id}: marked has_mrz=yes but has no MRZ polygon.")

        for p_idx, pts_pct in enumerate(polygons):
            if len(pts_pct) != 4:
                warnings.append(
                    f"{image_id}: polygon #{p_idx + 1} has {len(pts_pct)} points (expected 4)."
                )
            quad_xy = quad_from_ls_polygon(pts_pct, width, height)
            bbox_xyxy = bbox_from_quad(quad_xy, width, height)
            # Attach transcribed mrz_lines to the first MRZ region.
            region_lines = mrz_lines if (p_idx == 0 and legible) else None

            if region_lines is not None:
                parsed = parse_mrz(region_lines, apply_corrections=False)
                if mrz_format == "unknown" and parsed.mrz_format != MRZFormat.UNKNOWN:
                    mrz_format = parsed.mrz_format.value
                if not parsed.valid:
                    warnings.append(
                        f"{image_id}: transcribed MRZ failed Phase 1 validation: "
                        f"{'; '.join(parsed.validation.errors)}"
                    )

            ann_entries.append(
                {
                    "bbox_xyxy": bbox_xyxy,
                    "quad_xy": quad_xy,
                    "rotation_deg_approx": 0,
                    "mrz_lines": region_lines,
                    "legible": legible,
                    "occluded": occluded,
                    "glare": glare,
                    "truncated": truncated,
                }
            )

        if not has_mrz:
            status = "verified_full"
        elif ann_entries and (all(a["mrz_lines"] is not None or not a["legible"] for a in ann_entries)):
            status = "verified_full"
        elif ann_entries:
            status = "detection_only"
        else:
            status = "unannotated"

        records.append(
            {
                "schema_version": "1.0",
                "image_id": image_id,
                "rel_path": rel_path,
                "doc_group_id": doc_group_id,
                "width": width,
                "height": height,
                "has_mrz": has_mrz,
                "mrz_format": mrz_format,
                "annotations": ann_entries,
                "quality_flags": quality_flags,
                "annotation_status": status,
                "notes": "",
            }
        )

    records.sort(key=lambda r: r["image_id"])
    return records, warnings


def export_yolo_dataset(
    annotations: list[dict[str, Any]],
    split_by_image_id: dict[str, str],
    canonical_dir: Path,
    yolo_dir: Path,
) -> dict[str, int]:
    """Export annotated records into YOLO detection format (class 0 = mrz).

    Uses symlinks for images to avoid duplicating disk storage and writes empty
    .txt label files for verified negative samples (has_mrz=False).
    """
    counts: Counter[str] = Counter()
    for split_name in SPLIT_NAMES:
        (yolo_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    for rec in annotations:
        if rec["annotation_status"] not in ("detection_only", "verified_full"):
            continue
        image_id = rec["image_id"]
        split_name = split_by_image_id.get(image_id)
        if not split_name:
            continue

        src_img = (canonical_dir / rec["rel_path"]).resolve()
        dst_img = yolo_dir / "images" / split_name / f"{image_id}.jpg"
        dst_lbl = yolo_dir / "labels" / split_name / f"{image_id}.txt"

        if dst_img.exists() or dst_img.is_symlink():
            dst_img.unlink()
        if src_img.exists():
            os.symlink(src_img, dst_img)

        w, h = float(rec["width"]), float(rec["height"])
        lines: list[str] = []
        if rec["has_mrz"] and w > 0 and h > 0:
            for ann in rec["annotations"]:
                x1, y1, x2, y2 = ann["bbox_xyxy"]
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                if bw > 0 and bh > 0:
                    lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        counts[split_name] += 1
        counts["positive" if lines else "negative"] += 1

    data_yaml = (
        f"path: {yolo_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: mrz\n"
    )
    (yolo_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")
    return dict(counts)
