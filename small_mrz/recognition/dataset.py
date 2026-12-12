"""Real MRZ line-crop extraction and PyTorch datasets for CRNN + CTC training/evaluation."""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SPLIT_NAMES = ("train", "val", "test")
from small_mrz.preprocessing.rectification import (
    DEFAULT_LINE_HEIGHT,
    DEFAULT_LINE_WIDTH,
    rectify_from_bbox,
    rectify_from_quad,
)
from small_mrz.parser import parse_mrz
from small_mrz.recognition.synthetic import generate_valid_mrz_lines, render_synthetic_line
from small_mrz.recognition.vocab import encode_text

_VALID_MRZ_LINE_RE = re.compile(r"^[A-Z0-9<]{20,48}$")


def prepare_real_recognition_crops(
    *,
    annotations_jsonl: Path,
    splits_dir: Path,
    canonical_dir: Path,
    output_dir: Path,
    verified_only: bool = True,
) -> dict[str, int]:
    """Extract normalized `(48, 576)` real MRZ line strips strictly grouped by split.

    Only includes legible MRZ annotations with valid `mrz_lines` (`2` or `3` lines
    matching ICAO alphabet `A-Z0-9<`), preserving document-level split isolation.
    With `verified_only`, transcripts must also pass every ICAO check digit so noisy
    auto-OCR labels never enter training or evaluation. For the train split, an extra
    crop is cut from the axis-aligned box (as the detector would provide at inference).
    """
    split_lookup: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        csv_path = splits_dir / f"{split_name}.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                split_lookup[row["image_id"]] = split_name

    counts = {f"{s}_blocks": 0 for s in SPLIT_NAMES}
    counts.update({f"{s}_lines": 0 for s in SPLIT_NAMES})
    manifests: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLIT_NAMES}

    for s in SPLIT_NAMES:
        (output_dir / s).mkdir(parents=True, exist_ok=True)

    for raw_line in annotations_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        rec = json.loads(raw_line)
        if not rec.get("has_mrz"):
            continue
        image_id = rec["image_id"]
        split_name = split_lookup.get(image_id)
        if not split_name:
            continue

        img_path = canonical_dir / rec["rel_path"]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        for r_idx, ann in enumerate(rec.get("annotations", [])):
            if not ann.get("legible", False):
                continue
            gt_lines = ann.get("mrz_lines")
            if not gt_lines or len(gt_lines) not in (2, 3):
                continue
            if not all(_VALID_MRZ_LINE_RE.match(ln) for ln in gt_lines):
                continue
            if verified_only and not parse_mrz(gt_lines, apply_corrections=False).valid:
                continue

            variants = [("", rectify_from_quad(
                bgr,
                ann["quad_xy"],
                expected_lines=len(gt_lines),
                target_line_height=DEFAULT_LINE_HEIGHT,
                target_line_width=DEFAULT_LINE_WIDTH,
            ))]
            if split_name == "train":
                variants.append(("b", rectify_from_bbox(
                    bgr,
                    ann["bbox_xyxy"],
                    expected_lines=len(gt_lines),
                    target_line_height=DEFAULT_LINE_HEIGHT,
                    target_line_width=DEFAULT_LINE_WIDTH,
                )))

            for tag, rectified in variants:
                if len(rectified.line_images) != len(gt_lines):
                    continue
                block_id = f"{image_id}_r{r_idx}{tag}"
                counts[f"{split_name}_blocks"] += 1
                for l_idx, (strip, text) in enumerate(zip(rectified.line_images, gt_lines)):
                    rel_crop = f"{split_name}/{block_id}_l{l_idx}.png"
                    cv2.imwrite(str(output_dir / rel_crop), strip)
                    manifests[split_name].append(
                        {
                            "line_id": f"{block_id}_l{l_idx}",
                            "block_id": block_id,
                            "image_id": image_id,
                            "line_index": l_idx,
                            "num_lines": len(gt_lines),
                            "mrz_format": rec["mrz_format"],
                            "crop_rel_path": rel_crop,
                            "text": text,
                        }
                    )
                    counts[f"{split_name}_lines"] += 1

    for split_name in SPLIT_NAMES:
        manifest_path = output_dir / f"{split_name}_manifest.jsonl"
        with manifest_path.open("w", encoding="utf-8") as f:
            for item in manifests[split_name]:
                f.write(json.dumps(item, ensure_ascii=True) + "\n")

    return counts


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Load JSONL recognition manifest records."""
    return [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def augment_real_strip(gray_u8: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply realistic photometric & geometric jitter to real `48x576` training strips."""
    img = gray_u8.astype(np.float32)
    h, w = img.shape[:2]

    # Contrast, brightness, and uneven illumination / glare gradient jitter.
    alpha = rng.uniform(0.75, 1.25)
    beta = rng.uniform(-22.0, 22.0)
    img = img * alpha + beta

    if rng.random() < 0.45:
        grad = np.linspace(rng.uniform(-20, 20), rng.uniform(-20, 20), w, dtype=np.float32)[None, :]
        img = img + grad

    if rng.random() < 0.25:
        gx = rng.uniform(0.1, 0.9) * w
        gw = rng.uniform(0.05, 0.16) * w
        xs = np.arange(w, dtype=np.float32)[None, :]
        img = img + np.exp(-0.5 * ((xs - gx) / max(1.0, gw)) ** 2) * rng.uniform(18.0, 50.0)

    if rng.random() < 0.45:
        rng_np = np.random.default_rng(rng.getrandbits(32))
        img = img + rng_np.normal(0.0, rng.uniform(2.0, 8.0), size=img.shape).astype(np.float32)

    out = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.4, 1.1))

    if rng.random() < 0.30:
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(45, 88)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                out = dec

    # Small random affine shift/rotation without clipping right-edge check digits.
    if rng.random() < 0.55:
        ang = rng.uniform(-1.5, 1.5)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, rng.uniform(0.97, 1.02))
        mat[0, 2] += rng.uniform(-4.0, 4.0)
        mat[1, 2] += rng.uniform(-2.5, 2.5)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def strip_to_tensor(gray_u8: np.ndarray) -> torch.Tensor:
    """Normalize `(H, W)` uint8 grayscale strip to `(1, H, W)` float32 in `[-1, 1]`."""
    norm = (gray_u8.astype(np.float32) / 127.5) - 1.0
    return torch.from_numpy(norm).unsqueeze(0)


class MRZRecognitionDataset(Dataset):
    """Dataset of real MRZ line crops (optionally mixed with on-the-fly synthetic samples)."""

    def __init__(
        self,
        data_root: Path,
        records: list[dict[str, Any]],
        *,
        augment: bool = False,
        synthetic_samples: int = 0,
        seed: int = 42,
    ) -> None:
        self.data_root = data_root
        self.records = records
        self.augment = augment
        self.synthetic_samples = max(0, synthetic_samples)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records) + self.synthetic_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, list[int], str]:
        if idx < len(self.records):
            rec = self.records[idx]
            strip = cv2.imread(str(self.data_root / rec["crop_rel_path"]), cv2.IMREAD_GRAYSCALE)
            if strip is None:
                raise RuntimeError(f"Missing recognition strip: {rec['crop_rel_path']}")
            if self.augment:
                rng = random.Random()
                strip = augment_real_strip(strip, rng)
            text = rec["text"]
        else:
            # Generate fresh diverse synthetic ICAO-valid line on every epoch access.
            rng = random.Random()
            lines = generate_valid_mrz_lines(rng)
            text = rng.choice(lines)
            strip = render_synthetic_line(text, rng)

        return strip_to_tensor(strip), encode_text(text), text


def ctc_collate_fn(
    batch: list[tuple[torch.Tensor, list[int], str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Collate variable-length target token sequences into flat 1D CTC targets."""
    images = torch.stack([item[0] for item in batch], dim=0)
    target_lengths = torch.tensor([len(item[1]) for item in batch], dtype=torch.long)
    flat_targets = torch.tensor([tok for item in batch for tok in item[1]], dtype=torch.long)
    texts = [item[2] for item in batch]
    return images, flat_targets, target_lengths, texts
