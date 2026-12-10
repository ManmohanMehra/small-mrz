#!/usr/bin/env python3
"""Heal noisy auto-OCR MRZ transcripts using deterministic ICAO validation.

A transcript is replaced ONLY when the original fails ICAO checks and the Phase 1
parser's constrained OCR correction produces a fully valid MRZ (all check digits pass).
Originals are backed up and every change is recorded in the record's `notes` field.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.parser import parse_mrz


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", type=Path, default=Path("data/annotations/annotations.jsonl"))
    args = ap.parse_args()

    backup = args.annotations.with_suffix(".pre_heal.jsonl")
    if not backup.exists():  # never overwrite the first pristine backup
        shutil.copy2(args.annotations, backup)

    records = [json.loads(l) for l in args.annotations.read_text(encoding="utf-8").splitlines() if l.strip()]
    healed = already_valid = unverifiable = 0
    for rec in records:
        for ann in rec.get("annotations", []):
            lines = ann.get("mrz_lines")
            if not lines:
                continue
            if parse_mrz(lines, apply_corrections=False).valid:
                already_valid += 1
                continue
            fixed = parse_mrz(lines, apply_corrections=True)
            if fixed.valid and fixed.corrected_lines != lines:
                ann["mrz_lines"] = fixed.corrected_lines
                rec["notes"] = (rec.get("notes", "") + f";healed_from={'|'.join(lines)}").lstrip(";")
                healed += 1
            else:
                unverifiable += 1

    args.annotations.write_text(
        "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in records), encoding="utf-8"
    )
    print(f"already ICAO-valid: {already_valid} | healed: {healed} | still unverifiable: {unverifiable}")
    print(f"backup: {backup}")


if __name__ == "__main__":
    main()
