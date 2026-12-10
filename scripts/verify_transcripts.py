#!/usr/bin/env python3
"""Verify/repair MRZ transcripts by fusing several OCR sources under ICAO check digits.

Per unverified annotation we rectify the labelled quad, then gather candidate text per
line from (a) the existing label, (b) our CRNN recognizer, (c) RapidOCR on the line strip.
Every combination goes through traceable `<`-filler alignment + constrained OCR
correction; a transcript is accepted ONLY if the result passes all ICAO check digits.
Anything else is written to a review queue (with line crops) for visual inspection.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.parser import parse_mrz
from src.pipeline.engine import align_filler_lengths
from src.preprocessing.prelabel import get_ocr_engine
from src.preprocessing.rectification import rectify_from_quad
from src.recognition import MRZRecognizer

import re

_CLEAN = re.compile(r"[^A-Z0-9<]")


def ocr_strip(strip_gray: np.ndarray) -> str:
    """RapidOCR on one normalized line strip (upscaled, padded); returns cleaned MRZ text."""
    big = cv2.resize(strip_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 24, 24, 32, 32, cv2.BORDER_CONSTANT, value=int(np.median(big)))
    res = get_ocr_engine()(cv2.cvtColor(big, cv2.COLOR_GRAY2BGR))
    if res is None or res.boxes is None or res.txts is None:
        return ""
    items = sorted(zip(res.boxes, res.txts), key=lambda it: float(np.asarray(it[0])[:, 0].mean()))
    return _CLEAN.sub("", "".join(t for _, t in items).upper())


def try_validate(lines: list[str]) -> list[str] | None:
    """Return ICAO-valid corrected lines for `lines`, or None."""
    aligned, _ = align_filler_lengths(lines)
    for cand in (lines, aligned):
        res = parse_mrz(cand, apply_corrections=True)
        if res.valid:
            return res.corrected_lines
    return None


def expected_line_count(fmt: str, old_lines: list[str]) -> int:
    if fmt == "TD1":
        return 3
    if fmt in ("TD2", "TD3"):
        return 2
    return 3 if len(old_lines) == 3 else 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, default=Path("data/annotations/annotations.jsonl"))
    ap.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    ap.add_argument("--recognizer", type=Path, default=Path("models/recognizer/mrz_crnn.onnx"))
    ap.add_argument("--review-dir", type=Path, default=Path("data/annotations/review_queue"))
    args = ap.parse_args()

    backup = args.annotations.with_suffix(".pre_verify.jsonl")
    if not backup.exists():
        shutil.copy2(args.annotations, backup)
    args.review_dir.mkdir(parents=True, exist_ok=True)

    rec_model = MRZRecognizer(args.recognizer, num_threads=4)
    records = [json.loads(l) for l in args.annotations.read_text(encoding="utf-8").splitlines() if l.strip()]

    fixed = still_bad = 0
    queue: list[dict] = []
    for rec in records:
        for a_idx, ann in enumerate(rec.get("annotations", [])):
            old = ann.get("mrz_lines")
            if not old or not ann.get("legible"):
                continue
            if parse_mrz(old, apply_corrections=False).valid:
                continue

            n = expected_line_count(rec["mrz_format"], old)
            bgr = cv2.imread(str(args.canonical_dir / rec["rel_path"]))
            rect = rectify_from_quad(bgr, ann["quad_xy"], expected_lines=n)
            strips = rect.line_images
            if len(strips) != n:
                still_bad += 1
                queue.append({"image_id": rec["image_id"], "reason": "segmentation", "old": old})
                continue

            crnn = rec_model.recognize_lines(strips).raw_lines
            cands: list[list[str]] = []
            for i in range(n):
                opts = [crnn[i], ocr_strip(strips[i])]
                if len(old) == n:
                    opts.append(old[i])
                cands.append(list(dict.fromkeys(o for o in opts if o)))

            accepted = None
            for combo in itertools.product(*cands):
                accepted = try_validate(list(combo))
                if accepted:
                    break

            if accepted:
                ann["mrz_lines"] = accepted
                rec["notes"] = (rec.get("notes", "") + ";verified_by=multi_source_icao").lstrip(";")
                fixed += 1
            else:
                still_bad += 1
                ids = f"{rec['image_id']}_a{a_idx}"
                cv2.imwrite(str(args.review_dir / f"{ids}.png"), np.vstack(strips))
                queue.append(
                    {
                        "id": ids,
                        "image_id": rec["image_id"],
                        "folder": rec["rel_path"].split("/")[0],
                        "format": rec["mrz_format"],
                        "old": old,
                        "crnn": crnn,
                        "candidates": cands,
                    }
                )

    args.annotations.write_text(
        "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in records), encoding="utf-8"
    )
    (args.review_dir / "queue.json").write_text(json.dumps(queue, indent=1), encoding="utf-8")
    print(f"auto-verified now: {fixed} | remaining for visual review: {still_bad}")


if __name__ == "__main__":
    main()
