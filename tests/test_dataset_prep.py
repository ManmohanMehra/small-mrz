"""Unit tests for Phase 0 dataset preparation and leakage-free splitting."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from src.preprocessing.dataset_prep import (
    assign_group_splits,
    build_annotation_template_record,
    canonicalize_image,
    load_deduped_inventory,
    verify_no_leakage,
)


def _make_row(
    idx: int,
    group_id: str,
    prior: str = "high",
    readable: bool = True,
    is_exact_dup: bool = False,
    sha: str | None = None,
) -> dict[str, str]:
    return {
        "image_id": f"img_{idx:05d}",
        "rel_path": f"IND_PASSPORT/f{idx}.jpg",
        "abs_path": f"/tmp/f{idx}.jpg",
        "folder": "IND_PASSPORT",
        "country_code": "IND",
        "doc_type": "PASSPORT",
        "expected_mrz_prior": prior,
        "readable": str(readable),
        "is_exact_dup": str(is_exact_dup),
        "near_dup_group": group_id,
        "sha256": sha or f"sha_{idx:05d}",
        "quality_tier": "ok",
        "exif_orientation": "1",
        "width": "1000",
        "height": "700",
    }


def test_load_deduped_inventory_filters_exact_dups_and_unreadable(tmp_path: Path) -> None:
    rows = [
        _make_row(1, "g1", readable=True, is_exact_dup=False),
        _make_row(2, "g1", readable=True, is_exact_dup=True, sha="sha_00001"),
        _make_row(3, "g2", readable=False, is_exact_dup=False),
        _make_row(4, "g3", readable=True, is_exact_dup=False),
    ]
    csv_path = tmp_path / "inventory.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    kept, stats = load_deduped_inventory(csv_path)
    assert [r["image_id"] for r in kept] == ["img_00001", "img_00004"]
    assert stats == {
        "total_rows": 4,
        "skipped_unreadable": 1,
        "skipped_exact_dup": 1,
        "kept_rows": 2,
    }


def test_assign_group_splits_preserves_groups_and_ratios() -> None:
    rows: list[dict[str, str]] = []
    idx = 1
    for prior in ("high", "medium", "low"):
        for g in range(40):
            # Mix singletons and multi-image document groups (sizes 1..3).
            size = (g % 3) + 1
            for _ in range(size):
                rows.append(_make_row(idx, f"{prior}_grp_{g:03d}", prior=prior))
                idx += 1

    splits = assign_group_splits(rows, 0.70, 0.15, 0.15, seed=42)
    verify_no_leakage(splits)

    total = len(rows)
    assert abs(len(splits["train"]) / total - 0.70) < 0.03
    assert abs(len(splits["val"]) / total - 0.15) < 0.03
    assert abs(len(splits["test"]) / total - 0.15) < 0.03

    # Deterministic given same seed.
    splits_repeat = assign_group_splits(rows, 0.70, 0.15, 0.15, seed=42)
    assert [r["image_id"] for r in splits["val"]] == [r["image_id"] for r in splits_repeat["val"]]


def test_verify_no_leakage_catches_group_overlap() -> None:
    bad_splits = {
        "train": [_make_row(1, "shared_grp", sha="sha_a")],
        "val": [_make_row(2, "shared_grp", sha="sha_b")],
        "test": [],
    }
    with pytest.raises(AssertionError, match="Doc-group leakage"):
        verify_no_leakage(bad_splits)


def test_canonicalize_image_bakes_exif_rotation(tmp_path: Path) -> None:
    # Create a 60x30 image with EXIF Orientation=6 (90 deg CW -> should become 30x60).
    src = tmp_path / "rotated.jpg"
    dst = tmp_path / "canonical" / "rotated.jpg"
    img = Image.new("RGB", (60, 30), color=(20, 120, 200))
    exif = img.getexif()
    exif[274] = 6
    img.save(src, format="JPEG", exif=exif)

    w, h = canonicalize_image(src, dst)
    assert (w, h) == (30, 60)
    with Image.open(dst) as out:
        assert out.size == (30, 60)
        assert out.mode == "RGB"
        assert out.getexif().get(274, 1) == 1


def test_build_annotation_template_record_schema_fields() -> None:
    row = _make_row(7, "docgrp_00007", prior="high")
    row["quality_tier"] = "blurry"
    row["exif_orientation"] = "6"
    rec = build_annotation_template_record(row, "IND_PASSPORT/img_00007.jpg", 1000, 700)

    assert rec["schema_version"] == "1.0"
    assert rec["image_id"] == "img_00007"
    assert rec["doc_group_id"] == "docgrp_00007"
    assert rec["annotation_status"] == "unannotated"
    assert rec["quality_flags"] == ["blurry", "rotated"]
    assert rec["annotations"] == []
