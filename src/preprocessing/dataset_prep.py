"""Dataset preparation utilities: deduplication, canonicalization, and group-aware splitting."""

from __future__ import annotations

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

SPLIT_NAMES = ("train", "val", "test")
_PRIOR_RANK = {"high": 0, "medium": 1, "low": 2, "unknown": 3}


def load_deduped_inventory(inventory_csv: Path) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Load Phase 0 audit CSV, keeping only readable, non-exact-duplicate rows."""
    kept: list[dict[str, str]] = []
    stats = {"total_rows": 0, "skipped_unreadable": 0, "skipped_exact_dup": 0}

    with inventory_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stats["total_rows"] += 1
            if row.get("readable", "").lower() != "true":
                stats["skipped_unreadable"] += 1
                continue
            if row.get("is_exact_dup", "").lower() == "true":
                stats["skipped_exact_dup"] += 1
                continue
            kept.append(row)

    stats["kept_rows"] = len(kept)
    return kept, stats


def _group_stratum(group_rows: list[dict[str, str]]) -> str:
    """Pick a deterministic primary MRZ-prior stratum for a document group.

    If a near-duplicate cluster spans folders with different priors, prefer the
    highest MRZ likelihood ('high' > 'medium' > 'low' > 'unknown') so positive
    candidates stay balanced across splits.
    """
    priors = [r.get("expected_mrz_prior", "unknown") for r in group_rows]
    return min(priors, key=lambda p: _PRIOR_RANK.get(p, 99))


def assign_group_splits(
    rows: list[dict[str, str]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Split rows into train/val/test without splitting any document group.

    Uses stratified greedy allocation per MRZ-prior stratum: groups are shuffled
    deterministically and assigned to whichever split is furthest behind its
    target image count, guaranteeing zero document-group leakage while keeping
    split ratios close to 70/15/15 both overall and within each stratum.
    """
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-6):
        raise ValueError("Split ratios must sum to 1.0.")

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    # Bucket rows by document group ID (near_dup_group from Phase 0 audit).
    groups_by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        gid = row.get("near_dup_group") or row["image_id"]
        groups_by_id[gid].append(row)

    # Organize document groups by stratum for stratified allocation.
    strata: dict[str, list[tuple[str, list[dict[str, str]]]]] = defaultdict(list)
    for gid in sorted(groups_by_id):
        g_rows = groups_by_id[gid]
        strata[_group_stratum(g_rows)].append((gid, g_rows))

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, str]]] = {name: [] for name in SPLIT_NAMES}

    for stratum in sorted(strata, key=lambda s: _PRIOR_RANK.get(s, 99)):
        stratum_groups = strata[stratum]
        rng.shuffle(stratum_groups)
        # Assign larger clusters first to avoid late overshoot on val/test.
        stratum_groups.sort(key=lambda item: len(item[1]), reverse=True)

        stratum_total = sum(len(g_rows) for _, g_rows in stratum_groups)
        targets = {s: stratum_total * ratios[s] for s in SPLIT_NAMES}
        counts = {s: 0 for s in SPLIT_NAMES}

        for _, g_rows in stratum_groups:
            # Pick the split with the largest remaining fractional deficit.
            best_split = max(
                SPLIT_NAMES,
                key=lambda s: (targets[s] - counts[s]) / max(ratios[s], 1e-9),
            )
            splits[best_split].extend(g_rows)
            counts[best_split] += len(g_rows)

    for name in SPLIT_NAMES:
        splits[name].sort(key=lambda r: r["image_id"])

    verify_no_leakage(splits)
    return splits


def verify_no_leakage(splits: dict[str, list[dict[str, str]]]) -> None:
    """Assert that no doc_group_id, sha256, or image_id appears in multiple splits."""
    seen_groups: dict[str, str] = {}
    seen_shas: dict[str, str] = {}
    seen_ids: dict[str, str] = {}

    for split_name, rows in splits.items():
        for row in rows:
            img_id = row["image_id"]
            gid = row.get("near_dup_group") or img_id
            sha = row.get("sha256", "")

            if img_id in seen_ids and seen_ids[img_id] != split_name:
                raise AssertionError(f"Image leakage detected: {img_id} in {seen_ids[img_id]} and {split_name}")
            seen_ids[img_id] = split_name

            if gid in seen_groups and seen_groups[gid] != split_name:
                raise AssertionError(f"Doc-group leakage detected: {gid} in {seen_groups[gid]} and {split_name}")
            seen_groups[gid] = split_name

            if sha and sha in seen_shas and seen_shas[sha] != split_name:
                raise AssertionError(f"SHA-256 leakage detected: {sha} in {seen_shas[sha]} and {split_name}")
            if sha:
                seen_shas[sha] = split_name


def canonical_rel_path(row: dict[str, str]) -> str:
    """Return a clean, deterministic relative path for the canonical RGB JPEG."""
    folder = row.get("folder") or "root"
    return f"{folder}/{row['image_id']}.jpg"


def canonicalize_image(src_path: Path, dst_path: Path, jpeg_quality: int = 95) -> tuple[int, int]:
    """Decode any supported image, bake EXIF orientation, and save as clean RGB JPEG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        oriented = ImageOps.exif_transpose(img)
        rgb = oriented.convert("RGB")
        width, height = rgb.size
        # Saving without passing exif= strips orientation tags now baked into pixels.
        rgb.save(dst_path, format="JPEG", quality=jpeg_quality, subsampling=0)
    return width, height


def build_annotation_template_record(
    row: dict[str, str],
    rel_path: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Create a schema v1.0 unannotated JSONL record pre-filled with audit metadata."""
    quality_flags: list[str] = []
    tier = row.get("quality_tier", "")
    if tier in ("blurry", "very_low_res"):
        quality_flags.append(tier)
    if row.get("exif_orientation", "1") not in ("0", "1", ""):
        quality_flags.append("rotated")

    return {
        "schema_version": "1.0",
        "image_id": row["image_id"],
        "rel_path": rel_path,
        "doc_group_id": row.get("near_dup_group") or row["image_id"],
        "width": width,
        "height": height,
        "has_mrz": False,
        "mrz_format": "unknown",
        "annotations": [],
        "quality_flags": quality_flags,
        "annotation_status": "unannotated",
        "notes": f"prior={row.get('expected_mrz_prior', 'unknown')};folder={row.get('folder', '')}",
    }


def summarize_splits(
    splits: dict[str, list[dict[str, str]]],
    dedup_stats: dict[str, int],
    seed: int,
) -> dict[str, Any]:
    """Build a JSON-serializable summary of split counts, ratios, and strata."""
    total_images = sum(len(rows) for rows in splits.values())
    total_groups = sum(len({r.get("near_dup_group") or r["image_id"] for r in rows}) for rows in splits.values())

    per_split: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        rows = splits[name]
        groups = {r.get("near_dup_group") or r["image_id"] for r in rows}
        per_split[name] = {
            "images": len(rows),
            "image_ratio": round(len(rows) / total_images, 4) if total_images else 0.0,
            "doc_groups": len(groups),
            "group_ratio": round(len(groups) / total_groups, 4) if total_groups else 0.0,
            "by_mrz_prior": dict(Counter(r.get("expected_mrz_prior", "unknown") for r in rows)),
            "by_quality_tier": dict(Counter(r.get("quality_tier", "unknown") for r in rows)),
        }

    return {
        "seed": seed,
        "dedup_stats": dedup_stats,
        "total_images": total_images,
        "total_doc_groups": total_groups,
        "leakage_verified": True,
        "splits": per_split,
    }
