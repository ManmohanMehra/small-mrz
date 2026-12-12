"""Phase 4 evaluation on real-world MRZ crops: CER, exact-line, and exact-MRZ accuracy."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from small_mrz.parser import parse_mrz
from small_mrz.recognition.dataset import load_manifest
from small_mrz.recognition.recognizer import MRZRecognizer
from small_mrz.recognition.vocab import character_error_rate


@dataclass
class RecognizerEvalReport:
    """Real-world evaluation metrics for an MRZ recognizer on `val` or `test`."""

    split: str
    backend: str
    num_blocks: int = 0
    num_lines: int = 0
    cer_raw: float = 0.0
    cer_after_parser_correction: float = 0.0
    exact_line_accuracy_raw: float = 0.0
    exact_mrz_accuracy_raw: float = 0.0
    exact_mrz_accuracy_corrected: float = 0.0
    icao_valid_rate_raw: float = 0.0
    icao_valid_rate_corrected: float = 0.0
    mean_block_latency_ms: float = 0.0
    p50_block_latency_ms: float = 0.0
    p95_block_latency_ms: float = 0.0
    by_format: dict[str, dict[str, Any]] = field(default_factory=dict)
    sample_errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_recognizer_on_split(
    recognizer: MRZRecognizer,
    *,
    split: str,
    recognition_dir: Path,
) -> RecognizerEvalReport:
    """Evaluate recognizer strictly on real-world crops from `split` (never synthetic)."""
    manifest = load_manifest(recognition_dir / f"{split}_manifest.jsonl")
    by_block: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest:
        by_block[row["block_id"]].append(row)

    report = RecognizerEvalReport(split=split, backend=recognizer.backend)
    all_raw_preds: list[str] = []
    all_corr_preds: list[str] = []
    all_targets: list[str] = []

    exact_lines_raw = 0
    exact_blocks_raw = 0
    exact_blocks_corr = 0
    valid_raw_count = 0
    valid_corr_count = 0
    latencies_ms: list[float] = []
    fmt_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [raw_ok, corr_ok, total]

    for block_id in sorted(by_block):
        items = sorted(by_block[block_id], key=lambda x: x["line_index"])
        strips = [
            cv2.imread(str(recognition_dir / it["crop_rel_path"]), cv2.IMREAD_GRAYSCALE)
            for it in items
        ]
        if any(s is None for s in strips):
            continue

        gt_lines = [it["text"] for it in items]
        fmt = items[0]["mrz_format"]

        t0 = time.perf_counter()
        rec_res = recognizer.recognize_lines(strips)  # type: ignore[arg-type]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        raw_lines = rec_res.raw_lines
        parsed_raw = parse_mrz(raw_lines, apply_corrections=False)
        parsed_corr = parse_mrz(raw_lines, apply_corrections=True)
        corr_lines = parsed_corr.corrected_lines

        report.num_blocks += 1
        report.num_lines += len(gt_lines)
        all_raw_preds.extend(raw_lines)
        all_corr_preds.extend(corr_lines)
        all_targets.extend(gt_lines)

        for p_ln, g_ln in zip(raw_lines, gt_lines):
            if p_ln == g_ln:
                exact_lines_raw += 1

        raw_exact = raw_lines == gt_lines
        corr_exact = corr_lines == gt_lines
        if raw_exact:
            exact_blocks_raw += 1
        if corr_exact:
            exact_blocks_corr += 1
        if parsed_raw.valid:
            valid_raw_count += 1
        if parsed_corr.valid:
            valid_corr_count += 1

        fmt_stats[fmt][0] += int(raw_exact)
        fmt_stats[fmt][1] += int(corr_exact)
        fmt_stats[fmt][2] += 1

        if not corr_exact and len(report.sample_errors) < 20:
            report.sample_errors.append(
                {
                    "block_id": block_id,
                    "mrz_format": fmt,
                    "gt_lines": gt_lines,
                    "raw_lines": raw_lines,
                    "corrected_lines": corr_lines,
                }
            )

    if report.num_lines > 0:
        report.cer_raw = round(character_error_rate(all_raw_preds, all_targets), 5)
        report.cer_after_parser_correction = round(
            character_error_rate(all_corr_preds, all_targets), 5
        )
        report.exact_line_accuracy_raw = round(exact_lines_raw / float(report.num_lines), 4)

    if report.num_blocks > 0:
        nb = float(report.num_blocks)
        report.exact_mrz_accuracy_raw = round(exact_blocks_raw / nb, 4)
        report.exact_mrz_accuracy_corrected = round(exact_blocks_corr / nb, 4)
        report.icao_valid_rate_raw = round(valid_raw_count / nb, 4)
        report.icao_valid_rate_corrected = round(valid_corr_count / nb, 4)

    if latencies_ms:
        arr = np.asarray(latencies_ms, dtype=np.float64)
        report.mean_block_latency_ms = round(float(np.mean(arr)), 2)
        report.p50_block_latency_ms = round(float(np.percentile(arr, 50)), 2)
        report.p95_block_latency_ms = round(float(np.percentile(arr, 95)), 2)

    for fmt, (r_ok, c_ok, tot) in sorted(fmt_stats.items()):
        report.by_format[fmt] = {
            "blocks": tot,
            "exact_mrz_raw": round(r_ok / float(tot), 4) if tot else 0.0,
            "exact_mrz_corrected": round(c_ok / float(tot), 4) if tot else 0.0,
        }
    return report
