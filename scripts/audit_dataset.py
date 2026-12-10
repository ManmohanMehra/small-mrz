#!/usr/bin/env python3
"""Phase 0: Dataset audit script for small-mrz.

Inventories all files in the raw dataset directory, checks image readability,
computes dimensions, EXIF orientation, blur & exposure metrics, detects exact
(SHA-256) and perceptual (pHash) duplicates, groups near-duplicate images into
candidate document groups, and classifies folders by heuristic MRZ likelihood.

Outputs written to --output-dir (default: data/processed/audit):
  - inventory.csv
  - duplicates.json
  - audit_summary.json
  - audit_summary.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IGNORED_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}

# Heuristic folder-name priors for MRZ presence.
# These are triage hints only and must be verified during annotation.
LOW_MRZ_PATTERNS = (
    "PASSPORT_BACK",
    "AADHAAR",
    "PAN_CARD",
    "VOTER",
    "DL",
    "DLS",
    "RC",
    "TIN",
    "HEALTH",
    "POSTAL",
    "SENIOR",
    "PROFESSIONAL",
    "UMID",
    "OFW",
    "ONF",
)
HIGH_MRZ_PATTERNS = (
    "PASSPORT",
    "VISA",
    "BRP",
    "RESIDENT",
    "RESIDENY",
    "PR",
)


@dataclass
class ImageRecord:
    image_id: str
    rel_path: str
    abs_path: str
    folder: str
    country_code: str
    doc_type: str
    expected_mrz_prior: str
    filename: str
    extension: str
    file_size_bytes: int
    readable: bool
    error: str
    pil_format: str
    color_mode: str
    exif_orientation: int
    width: int
    height: int
    aspect_ratio: float
    min_dim: int
    laplacian_var_raw: float
    laplacian_var_norm: float
    mean_brightness: float
    std_contrast: float
    quality_tier: str
    sha256: str
    phash: str
    dhash: str
    is_exact_dup: bool
    exact_dup_group: str
    near_dup_group: str


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def parse_folder_metadata(folder_name: str) -> tuple[str, str, str]:
    """Extract (country_code, doc_type, expected_mrz_prior) from folder name."""
    upper = folder_name.upper()
    parts = upper.split("_", 1)
    country_code = parts[0] if len(parts[0]) == 3 and parts[0].isalpha() else "UNK"
    doc_type = parts[1] if len(parts) > 1 else upper

    # Check explicit low-MRZ patterns first (e.g., IND_PASSPORT_BACK)
    tokens = set(re.split(r"[^A-Z0-9]+", doc_type))
    if any(pat in doc_type for pat in ("PASSPORT_BACK", "AADHAAR", "PAN_CARD", "VOTER", "HEALTH", "POSTAL", "SENIOR", "PROFESSIONAL")):
        prior = "low"
    elif tokens & {"DL", "DLS", "RC", "TIN", "UMID", "OFW", "ONF"}:
        prior = "low"
    elif any(pat in doc_type for pat in ("PASSPORT", "VISA", "BRP", "RESIDENT", "RESIDENY")) or "PR" in tokens:
        prior = "high"
    elif "ID" in tokens or "IDS" in tokens or "CARD" in tokens or "PERMANENT" in doc_type:
        prior = "medium"
    else:
        prior = "unknown"

    return country_code, doc_type, prior


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_quality(
    readable: bool,
    min_dim: int,
    laplacian_var_norm: float,
    low_res_threshold: int,
    blur_threshold: float,
) -> str:
    if not readable:
        return "unreadable"
    if min_dim < low_res_threshold:
        return "very_low_res"
    if laplacian_var_norm < blur_threshold:
        return "blurry"
    return "ok"


def compute_blur_and_exposure(rgb_img: np.ndarray, norm_max_side: int = 1000) -> tuple[float, float, float, float]:
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    lap_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    h, w = gray.shape[:2]
    max_side = max(h, w)
    if max_side > 0 and max_side != norm_max_side:
        scale = norm_max_side / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        gray_norm = cv2.resize(gray, (new_w, new_h), interpolation=interp)
    else:
        gray_norm = gray

    lap_norm = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    mean_b = float(gray.mean())
    std_c = float(gray.std())
    return lap_raw, lap_norm, mean_b, std_c


def audit_file(
    path: Path,
    dataset_root: Path,
    idx: int,
    low_res_threshold: int,
    blur_threshold: float,
) -> ImageRecord:
    rel_path = path.relative_to(dataset_root).as_posix()
    folder = path.relative_to(dataset_root).parts[0] if len(path.relative_to(dataset_root).parts) > 1 else ""
    country_code, doc_type, mrz_prior = parse_folder_metadata(folder)
    file_size = path.stat().st_size
    ext = path.suffix.lstrip(".").lower()
    sha256 = compute_sha256(path)
    image_id = f"img_{idx:05d}"

    try:
        with Image.open(path) as img:
            pil_format = img.format or ""
            color_mode = img.mode or ""
            exif = img.getexif()
            exif_orientation = int(exif.get(274, 1)) if exif else 1

            # Normalize EXIF orientation and convert to RGB (handles GIF/RGBA/CMYK/P)
            img_oriented = ImageOps.exif_transpose(img)
            rgb_pil = img_oriented.convert("RGB")
            width, height = rgb_pil.size
            ph = str(imagehash.phash(rgb_pil))
            dh = str(imagehash.dhash(rgb_pil))
            rgb_arr = np.asarray(rgb_pil)

        lap_raw, lap_norm, mean_b, std_c = compute_blur_and_exposure(rgb_arr)
        min_dim = min(width, height)
        aspect_ratio = round(width / height, 4) if height > 0 else 0.0
        quality = classify_quality(True, min_dim, lap_norm, low_res_threshold, blur_threshold)

        return ImageRecord(
            image_id=image_id,
            rel_path=rel_path,
            abs_path=str(path),
            folder=folder,
            country_code=country_code,
            doc_type=doc_type,
            expected_mrz_prior=mrz_prior,
            filename=path.name,
            extension=ext,
            file_size_bytes=file_size,
            readable=True,
            error="",
            pil_format=pil_format,
            color_mode=color_mode,
            exif_orientation=exif_orientation,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            min_dim=min_dim,
            laplacian_var_raw=round(lap_raw, 2),
            laplacian_var_norm=round(lap_norm, 2),
            mean_brightness=round(mean_b, 2),
            std_contrast=round(std_c, 2),
            quality_tier=quality,
            sha256=sha256,
            phash=ph,
            dhash=dh,
            is_exact_dup=False,
            exact_dup_group="",
            near_dup_group="",
        )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageRecord(
            image_id=image_id,
            rel_path=rel_path,
            abs_path=str(path),
            folder=folder,
            country_code=country_code,
            doc_type=doc_type,
            expected_mrz_prior=mrz_prior,
            filename=path.name,
            extension=ext,
            file_size_bytes=file_size,
            readable=False,
            error=f"{type(exc).__name__}: {exc}",
            pil_format="",
            color_mode="",
            exif_orientation=0,
            width=0,
            height=0,
            aspect_ratio=0.0,
            min_dim=0,
            laplacian_var_raw=0.0,
            laplacian_var_norm=0.0,
            mean_brightness=0.0,
            std_contrast=0.0,
            quality_tier="unreadable",
            sha256=sha256,
            phash="",
            dhash="",
            is_exact_dup=False,
            exact_dup_group="",
            near_dup_group="",
        )


def group_duplicates(
    records: list[ImageRecord],
    phash_threshold: int = 8,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Assign exact_dup_group and near_dup_group in-place and return group dicts."""
    # 1. Exact duplicates by SHA-256
    sha_map: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        sha_map[rec.sha256].append(idx)

    exact_groups: dict[str, list[str]] = {}
    dup_counter = 0
    for sha, indices in sorted(sha_map.items(), key=lambda kv: kv[1][0]):
        if len(indices) > 1:
            dup_counter += 1
            gid = f"exact_{dup_counter:04d}"
            exact_groups[gid] = [records[i].rel_path for i in indices]
            for pos, i in enumerate(indices):
                records[i].exact_dup_group = gid
                records[i].is_exact_dup = pos > 0

    # 2. Near-duplicates by pHash Hamming distance (vectorized over 64-bit hashes)
    valid_indices = [i for i, r in enumerate(records) if r.readable and r.phash]
    uf = UnionFind(len(records))

    if valid_indices:
        # Convert 16-hex-char phash to 64-bit uint64 array
        hashes_u64 = np.array([int(records[i].phash, 16) for i in valid_indices], dtype=np.uint64)
        # Precompute lookup table for 8-bit popcount
        pop_lut = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)

        n = len(valid_indices)
        for a in range(n - 1):
            xor = hashes_u64[a] ^ hashes_u64[a + 1 :]
            xor_bytes = xor.view(np.uint8).reshape(-1, 8)
            dists = pop_lut[xor_bytes].sum(axis=1)
            matches = np.nonzero(dists <= phash_threshold)[0]
            for offset in matches:
                b = a + 1 + int(offset)
                uf.union(valid_indices[a], valid_indices[b])

    # Also ensure exact duplicates are always in the same near_dup_group
    for indices in sha_map.values():
        if len(indices) > 1:
            for other in indices[1:]:
                uf.union(indices[0], other)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(records)):
        clusters[uf.find(idx)].append(idx)

    near_groups: dict[str, list[str]] = {}
    doc_counter = 0
    for root, indices in sorted(clusters.items(), key=lambda kv: kv[1][0]):
        doc_counter += 1
        gid = f"docgrp_{doc_counter:05d}"
        for i in indices:
            records[i].near_dup_group = gid
        if len(indices) > 1:
            near_groups[gid] = [records[i].rel_path for i in indices]

    return exact_groups, near_groups


def percentile_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "p10": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "p90": 0.0, "max": 0.0}
    arr = np.array(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "p10": round(float(np.percentile(arr, 10)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.median(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def build_summary(
    dataset_root: Path,
    records: list[ImageRecord],
    exact_groups: dict[str, list[str]],
    near_groups: dict[str, list[str]],
    phash_threshold: int,
    low_res_threshold: int,
    blur_threshold: float,
) -> dict[str, Any]:
    readable_recs = [r for r in records if r.readable]
    unreadable_recs = [r for r in records if not r.readable]
    unique_doc_groups = len({r.near_dup_group for r in records})

    folder_counts = Counter(r.folder for r in records)
    ext_counts = Counter(r.extension for r in records)
    format_counts = Counter(r.pil_format for r in readable_recs)
    quality_counts = Counter(r.quality_tier for r in records)
    mrz_prior_counts = Counter(r.expected_mrz_prior for r in records)
    exif_rotated = sum(1 for r in readable_recs if r.exif_orientation not in (0, 1))

    cross_folder_exact = {
        gid: paths
        for gid, paths in exact_groups.items()
        if len({p.split("/")[0] for p in paths}) > 1
    }
    cross_folder_near = {
        gid: paths
        for gid, paths in near_groups.items()
        if len({p.split("/")[0] for p in paths}) > 1
    }

    folder_breakdown: list[dict[str, Any]] = []
    by_folder: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        by_folder[r.folder].append(r)

    for folder, frecs in sorted(by_folder.items()):
        folder_breakdown.append(
            {
                "folder": folder,
                "country_code": frecs[0].country_code,
                "doc_type": frecs[0].doc_type,
                "expected_mrz_prior": frecs[0].expected_mrz_prior,
                "total": len(frecs),
                "readable": sum(1 for r in frecs if r.readable),
                "exact_dups": sum(1 for r in frecs if r.is_exact_dup),
                "unique_doc_groups": len({r.near_dup_group for r in frecs}),
                "blurry": sum(1 for r in frecs if r.quality_tier == "blurry"),
                "very_low_res": sum(1 for r in frecs if r.quality_tier == "very_low_res"),
            }
        )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "thresholds": {
            "phash_hamming_threshold": phash_threshold,
            "low_res_min_dim_px": low_res_threshold,
            "blur_laplacian_var_norm": blur_threshold,
        },
        "totals": {
            "total_files": len(records),
            "total_folders": len(folder_counts),
            "readable_images": len(readable_recs),
            "unreadable_files": len(unreadable_recs),
            "exact_duplicate_groups": len(exact_groups),
            "exact_duplicate_extra_files": sum(len(v) - 1 for v in exact_groups.values()),
            "near_duplicate_clusters_gt1": len(near_groups),
            "images_in_near_dup_clusters": sum(len(v) for v in near_groups.values()),
            "estimated_unique_doc_groups": unique_doc_groups,
            "cross_folder_exact_dup_groups": len(cross_folder_exact),
            "cross_folder_near_dup_clusters": len(cross_folder_near),
            "exif_rotated_images": exif_rotated,
        },
        "counts_by_extension": dict(ext_counts.most_common()),
        "counts_by_pil_format": dict(format_counts.most_common()),
        "counts_by_quality_tier": dict(quality_counts.most_common()),
        "counts_by_expected_mrz_prior": dict(mrz_prior_counts.most_common()),
        "distributions": {
            "width": percentile_summary([float(r.width) for r in readable_recs]),
            "height": percentile_summary([float(r.height) for r in readable_recs]),
            "min_dim": percentile_summary([float(r.min_dim) for r in readable_recs]),
            "laplacian_var_norm": percentile_summary([r.laplacian_var_norm for r in readable_recs]),
            "mean_brightness": percentile_summary([r.mean_brightness for r in readable_recs]),
        },
        "unreadable_files": [
            {"rel_path": r.rel_path, "error": r.error} for r in unreadable_recs
        ],
        "folder_breakdown": folder_breakdown,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    t = summary["totals"]
    d = summary["distributions"]
    lines: list[str] = [
        "# Dataset Audit Report",
        "",
        f"- **Dataset root:** `{summary['dataset_root']}`",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Thresholds:** `pHash <= {summary['thresholds']['phash_hamming_threshold']}`, "
        f"`min_dim < {summary['thresholds']['low_res_min_dim_px']}px` (very_low_res), "
        f"`laplacian_var_norm < {summary['thresholds']['blur_laplacian_var_norm']}` (blurry)",
        "",
        "## Overview",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Total files | {t['total_files']} |",
        f"| Total folders | {t['total_folders']} |",
        f"| Readable images | {t['readable_images']} |",
        f"| Unreadable files | {t['unreadable_files']} |",
        f"| Exact duplicate groups | {t['exact_duplicate_groups']} ({t['exact_duplicate_extra_files']} extra files) |",
        f"| Near-duplicate clusters (size > 1) | {t['near_duplicate_clusters_gt1']} ({t['images_in_near_dup_clusters']} images) |",
        f"| Estimated unique document groups | {t['estimated_unique_doc_groups']} |",
        f"| Cross-folder exact duplicate groups | {t['cross_folder_exact_dup_groups']} |",
        f"| Cross-folder near-duplicate clusters | {t['cross_folder_near_dup_clusters']} |",
        f"| EXIF-rotated images | {t['exif_rotated_images']} |",
        "",
        "## Quality & Heuristic MRZ Prior",
        "",
        "### Quality Tiers",
        "",
        "| Tier | Count |",
        "|---|---:|",
    ]
    for k, v in summary["counts_by_quality_tier"].items():
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "### Expected MRZ Prior (Folder-Name Heuristic — Verify During Annotation)",
        "",
        "| Prior | Count |",
        "|---|---:|",
    ]
    for k, v in summary["counts_by_expected_mrz_prior"].items():
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "## Image Metric Distributions (Readable Images)",
        "",
        "| Metric | Min | P10 | P25 | Median | P75 | P90 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in d.items():
        lines.append(
            f"| `{name}` | {stats['min']} | {stats['p10']} | {stats['p25']} | "
            f"{stats['median']} | {stats['p75']} | {stats['p90']} | {stats['max']} |"
        )

    lines += [
        "",
        "## Formats & Extensions",
        "",
        f"- **Extensions:** {summary['counts_by_extension']}",
        f"- **Decoded PIL formats:** {summary['counts_by_pil_format']}",
        "",
    ]

    if summary["unreadable_files"]:
        lines += ["## Unreadable Files", ""]
        for item in summary["unreadable_files"]:
            lines.append(f"- `{item['rel_path']}` — {item['error']}")
        lines.append("")

    top_folders = sorted(summary["folder_breakdown"], key=lambda x: x["total"], reverse=True)[:25]
    lines += [
        "## Top 25 Folders by File Count",
        "",
        "| Folder | MRZ Prior | Total | Readable | Exact Dups | Unique Groups | Blurry | Low Res |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in top_folders:
        lines.append(
            f"| `{f['folder']}` | `{f['expected_mrz_prior']}` | {f['total']} | {f['readable']} | "
            f"{f['exact_dups']} | {f['unique_doc_groups']} | {f['blurry']} | {f['very_low_res']} |"
        )
    lines.append("")
    return "\n".join(lines)


def collect_files(dataset_root: Path) -> list[Path]:
    files: list[Path] = []
    for root, dirs, filenames in os.walk(dataset_root):
        dirs.sort()
        for name in sorted(filenames):
            if name in IGNORED_NAMES or name.startswith("."):
                continue
            files.append(Path(root) / name)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit raw MRZ dataset (Phase 0).")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to raw dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/audit"),
        help="Directory to write audit outputs.",
    )
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=8,
        help="Max pHash Hamming distance (0-64) to group near-duplicates.",
    )
    parser.add_argument(
        "--low-res-threshold",
        type=int,
        default=300,
        help="Minimum dimension (px) below which an image is flagged very_low_res.",
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=50.0,
        help="Normalized Laplacian variance below which an image is flagged blurry.",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_dir.expanduser().resolve()
    if not dataset_root.exists():
        raise SystemExit(f"Dataset directory not found: {dataset_root}")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    files = collect_files(dataset_root)
    print(f"Found {len(files)} files under {dataset_root}")

    records: list[ImageRecord] = []
    for idx, path in enumerate(files, start=1):
        rec = audit_file(
            path=path,
            dataset_root=dataset_root,
            idx=idx,
            low_res_threshold=args.low_res_threshold,
            blur_threshold=args.blur_threshold,
        )
        records.append(rec)
        if idx % 500 == 0 or idx == len(files):
            print(f"Processed {idx}/{len(files)} files...")

    exact_groups, near_groups = group_duplicates(records, phash_threshold=args.phash_threshold)

    # Write inventory.csv
    csv_path = output_dir / "inventory.csv"
    fieldnames = list(asdict(records[0]).keys()) if records else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    # Write duplicates.json
    dup_path = output_dir / "duplicates.json"
    with dup_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "exact_duplicate_groups": exact_groups,
                "near_duplicate_clusters": near_groups,
            },
            f,
            indent=2,
        )

    # Write audit_summary.json & audit_summary.md
    summary = build_summary(
        dataset_root=dataset_root,
        records=records,
        exact_groups=exact_groups,
        near_groups=near_groups,
        phash_threshold=args.phash_threshold,
        low_res_threshold=args.low_res_threshold,
        blur_threshold=args.blur_threshold,
    )
    summary_json_path = output_dir / "audit_summary.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_md_path = output_dir / "audit_summary.md"
    summary_md_path.write_text(render_markdown_report(summary), encoding="utf-8")

    print("\nAudit complete! Outputs written to:")
    print(f"  - {csv_path}")
    print(f"  - {dup_path}")
    print(f"  - {summary_json_path}")
    print(f"  - {summary_md_path}")


if __name__ == "__main__":
    main()
