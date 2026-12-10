"""Unit tests for Label Studio task export, annotation import, and YOLO export."""

from __future__ import annotations

from pathlib import Path

from src.preprocessing.label_studio import (
    bbox_from_quad,
    build_ls_tasks,
    convert_ls_export,
    export_yolo_dataset,
    quad_from_ls_polygon,
)

ICAO_TD3_TEXT = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<\n"
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
)


def test_build_ls_tasks_filters_and_formats_local_files_url() -> None:
    rows = [
        {
            "split": "train",
            "image_id": "img_00001",
            "doc_group_id": "docgrp_00001",
            "canonical_rel_path": "IND_PASSPORT/img_00001.jpg",
            "folder": "IND_PASSPORT",
            "expected_mrz_prior": "high",
            "quality_tier": "ok",
            "width": "1000",
            "height": "700",
        },
        {
            "split": "val",
            "image_id": "img_00002",
            "doc_group_id": "docgrp_00002",
            "canonical_rel_path": "IND_AADHAAR/img_00002.jpg",
            "folder": "IND_AADHAAR",
            "expected_mrz_prior": "low",
            "quality_tier": "ok",
            "width": "800",
            "height": "500",
        },
    ]

    tasks = build_ls_tasks(rows, splits={"train"}, priors={"high"})
    assert len(tasks) == 1
    assert tasks[0]["data"]["image"] == "/data/local-files/?d=IND_PASSPORT/img_00001.jpg"
    assert tasks[0]["data"]["width"] == 1000

    http_tasks = build_ls_tasks(rows, image_base_url="http://127.0.0.1:8765", splits={"train"})
    assert http_tasks[0]["data"]["image"] == "http://127.0.0.1:8765/IND_PASSPORT/img_00001.jpg"


def test_polygon_percentage_to_pixel_and_bbox() -> None:
    quad = quad_from_ls_polygon([[10.0, 80.0], [90.0, 80.0], [90.0, 95.0], [10.0, 95.0]], 1000, 500)
    assert quad == [[100.0, 400.0], [900.0, 400.0], [900.0, 475.0], [100.0, 475.0]]
    assert bbox_from_quad(quad, 1000, 500) == [100.0, 400.0, 900.0, 475.0]


def test_convert_ls_export_positive_negative_and_yolo(tmp_path: Path) -> None:
    ls_export = [
        {
            "data": {
                "image_id": "img_00001",
                "canonical_rel_path": "IND_PASSPORT/img_00001.jpg",
                "doc_group_id": "docgrp_00001",
                "width": 1000,
                "height": 500,
            },
            "annotations": [
                {
                    "was_cancelled": False,
                    "result": [
                        {
                            "from_name": "mrz_quad",
                            "value": {
                                "points": [[10.0, 80.0], [90.0, 80.0], [90.0, 95.0], [10.0, 95.0]],
                                "polygonlabels": ["mrz"],
                            },
                        },
                        {"from_name": "has_mrz", "value": {"choices": ["yes"]}},
                        {"from_name": "mrz_format", "value": {"choices": ["TD3"]}},
                        {"from_name": "mrz_text", "value": {"text": [ICAO_TD3_TEXT]}},
                    ],
                }
            ],
        },
        {
            "data": {
                "image_id": "img_00002",
                "canonical_rel_path": "IND_AADHAAR/img_00002.jpg",
                "doc_group_id": "docgrp_00002",
                "width": 800,
                "height": 500,
            },
            "annotations": [
                {
                    "was_cancelled": False,
                    "result": [
                        {"from_name": "has_mrz", "value": {"choices": ["no"]}},
                    ],
                }
            ],
        },
    ]

    records, warnings = convert_ls_export(ls_export)
    assert warnings == []
    assert len(records) == 2

    pos, neg = records
    assert pos["has_mrz"] is True
    assert pos["mrz_format"] == "TD3"
    assert pos["annotation_status"] == "verified_full"
    assert pos["annotations"][0]["bbox_xyxy"] == [100.0, 400.0, 900.0, 475.0]
    assert pos["annotations"][0]["mrz_lines"] == ICAO_TD3_TEXT.splitlines()

    assert neg["has_mrz"] is False
    assert neg["mrz_format"] == "none"
    assert neg["annotations"] == []
    assert neg["annotation_status"] == "verified_full"

    # Verify YOLO export produces normalized box for positive and empty .txt for negative.
    canon = tmp_path / "canonical"
    (canon / "IND_PASSPORT").mkdir(parents=True)
    (canon / "IND_AADHAAR").mkdir(parents=True)
    (canon / "IND_PASSPORT/img_00001.jpg").write_bytes(b"fake")
    (canon / "IND_AADHAAR/img_00002.jpg").write_bytes(b"fake")

    yolo_dir = tmp_path / "yolo"
    counts = export_yolo_dataset(
        records,
        split_by_image_id={"img_00001": "train", "img_00002": "val"},
        canonical_dir=canon,
        yolo_dir=yolo_dir,
    )
    assert counts == {"train": 1, "positive": 1, "val": 1, "negative": 1}
    assert (yolo_dir / "labels/train/img_00001.txt").read_text().strip() == "0 0.500000 0.875000 0.800000 0.150000"
    assert (yolo_dir / "labels/val/img_00002.txt").read_text() == ""
    assert (yolo_dir / "data.yaml").exists()


def test_convert_ls_export_warns_on_invalid_mrz_checksum() -> None:
    bad_text = ICAO_TD3_TEXT[:-1] + "9"  # corrupt composite check digit
    ls_export = [
        {
            "data": {
                "image_id": "img_00003",
                "canonical_rel_path": "IND_PASSPORT/img_00003.jpg",
                "doc_group_id": "docgrp_00003",
                "width": 1000,
                "height": 500,
            },
            "annotations": [
                {
                    "was_cancelled": False,
                    "result": [
                        {
                            "from_name": "mrz_quad",
                            "value": {
                                "points": [[10.0, 80.0], [90.0, 80.0], [90.0, 95.0], [10.0, 95.0]],
                                "polygonlabels": ["mrz"],
                            },
                        },
                        {"from_name": "has_mrz", "value": {"choices": ["yes"]}},
                        {"from_name": "mrz_text", "value": {"text": [bad_text]}},
                    ],
                }
            ],
        }
    ]
    _, warnings = convert_ls_export(ls_export)
    assert any("failed Phase 1 validation" in w for w in warnings)
