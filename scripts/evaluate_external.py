"""Evaluate the end-to-end MRZ pipeline on an external unlabeled folder dataset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

from src.detector.detector import MRZDetector
from src.pipeline.engine import MRZPipeline
from src.recognition.recognizer import MRZRecognizer

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
EXCLUDED_DIRS = {"_non_card", "_review"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_known_hashes(canonical_dir: Path) -> set[str]:
    if not canonical_dir.exists():
        return set()
    return {_sha256_file(p) for p in canonical_dir.iterdir() if p.is_file()}


def evaluate_external(
    dataset_dir: Path,
    output_dir: Path,
    detector_path: Path,
    recognizer_path: Path,
    canonical_dir: Path,
    check_overlap: bool = True,
) -> dict:
    """Run MRZPipeline over all non-excluded subfolders and summarize results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = MRZDetector(detector_path)
    recognizer = MRZRecognizer(recognizer_path)
    engine = MRZPipeline(detector, recognizer)

    known_hashes = _load_known_hashes(canonical_dir) if check_overlap else set()

    folders = sorted(
        p for p in dataset_dir.iterdir() if p.is_dir() and p.name not in EXCLUDED_DIRS and not p.name.startswith(".")
    )

    records: list[dict] = []
    folder_stats: dict[str, dict] = defaultdict(
        lambda: {
            "total": 0,
            "unreadable": 0,
            "detected": 0,
            "valid_icao": 0,
            "all_checksums_ok": 0,
            "overlap_with_canonical": 0,
            "formats": Counter(),
            "latencies_ms": [],
        }
    )

    t0 = time.perf_counter()
    for folder in folders:
        files = sorted(
            p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
        )
        for img_path in files:
            st = folder_stats[folder.name]
            st["total"] += 1

            is_overlap = False
            if known_hashes:
                is_overlap = _sha256_file(img_path) in known_hashes
                if is_overlap:
                    st["overlap_with_canonical"] += 1

            try:
                resp = engine.process(img_path)
            except Exception as exc:
                st["unreadable"] += 1
                records.append(
                    {
                        "folder": folder.name,
                        "file": str(img_path),
                        "error": str(exc),
                        "overlap": is_overlap,
                    }
                )
                continue

            st["latencies_ms"].append(resp.timings_ms.total_ms)
            detected = resp.mrz_detected
            if detected:
                st["detected"] += 1

            valid_any = any(r.parse_result.valid for r in resp.regions)
            if valid_any:
                st["valid_icao"] += 1

            checksums_any = any(
                bool(r.parse_result.validation.checksums) and all(r.parse_result.validation.checksums.values())
                for r in resp.regions
            )
            if checksums_any:
                st["all_checksums_ok"] += 1

            for r in resp.regions:
                st["formats"][r.parse_result.mrz_format.value] += 1

            regions_out = []
            for r in resp.regions:
                regions_out.append(
                    {
                        "det_conf": round(r.detection.confidence, 4),
                        "rec_conf": round(r.recognition_confidence, 4),
                        "format": r.parse_result.mrz_format.value,
                        "valid": r.parse_result.valid,
                        "raw_lines": r.raw_lines,
                        "corrected_lines": r.parse_result.corrected_lines,
                        "checksums": r.parse_result.validation.checksums,
                        "errors": r.parse_result.validation.errors,
                        "corrections": len(r.parse_result.corrections),
                        "fields": r.to_dict()["fields"],
                    }
                )

            records.append(
                {
                    "folder": folder.name,
                    "file": str(img_path),
                    "overlap": is_overlap,
                    "mrz_count": len(resp.regions),
                    "valid_icao": valid_any,
                    "total_ms": round(resp.timings_ms.total_ms, 2),
                    "regions": regions_out,
                }
            )

    elapsed_s = time.perf_counter() - t0

    # Aggregate summary
    total_imgs = sum(s["total"] for s in folder_stats.values())
    total_unread = sum(s["unreadable"] for s in folder_stats.values())
    total_det = sum(s["detected"] for s in folder_stats.values())
    total_valid = sum(s["valid_icao"] for s in folder_stats.values())
    total_cs = sum(s["all_checksums_ok"] for s in folder_stats.values())
    total_overlap = sum(s["overlap_with_canonical"] for s in folder_stats.values())
    all_lat = [ms for s in folder_stats.values() for ms in s["latencies_ms"]]
    all_formats = Counter()
    for s in folder_stats.values():
        all_formats.update(s["formats"])

    folder_rows = []
    for fname in sorted(folder_stats):
        s = folder_stats[fname]
        lats = s["latencies_ms"]
        folder_rows.append(
            {
                "folder": fname,
                "total": s["total"],
                "unreadable": s["unreadable"],
                "detected": s["detected"],
                "valid_icao": s["valid_icao"],
                "all_checksums_ok": s["all_checksums_ok"],
                "overlap": s["overlap_with_canonical"],
                "formats": dict(s["formats"]),
                "mean_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
            }
        )

    summary = {
        "dataset_dir": str(dataset_dir),
        "excluded_dirs": sorted(EXCLUDED_DIRS),
        "folder_count": len(folders),
        "total_images": total_imgs,
        "unreadable_images": total_unread,
        "detected_images": total_det,
        "valid_icao_images": total_valid,
        "all_checksums_ok_images": total_cs,
        "overlap_with_canonical": total_overlap,
        "formats": dict(all_formats),
        "mean_latency_ms": round(sum(all_lat) / len(all_lat), 2) if all_lat else 0.0,
        "wall_time_s": round(elapsed_s, 2),
        "folders": folder_rows,
    }

    (output_dir / "external_eval_summary.json").write_text(json.dumps(summary, indent=2))
    with (output_dir / "external_eval_records.jsonl").open("w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    lines = [
        "# External Dataset Evaluation",
        "",
        f"- **Dataset:** `{dataset_dir}` (excluding `{', '.join(sorted(EXCLUDED_DIRS))}`)",
        f"- **Folders:** {len(folders)}",
        f"- **Total images:** {total_imgs} (unreadable: {total_unread}, canonical hash overlap: {total_overlap})",
        f"- **Detected MRZ:** {total_det}/{total_imgs} ({100.0 * total_det / max(total_imgs, 1):.2f}%)",
        f"- **Valid ICAO 9303:** {total_valid}/{total_imgs} ({100.0 * total_valid / max(total_imgs, 1):.2f}% of all, {100.0 * total_valid / max(total_det, 1):.2f}% of detected)",
        f"- **All Checksums OK:** {total_cs}/{total_imgs}",
        f"- **Formats:** {dict(all_formats)}",
        f"- **Mean CPU Latency:** {summary['mean_latency_ms']:.2f} ms/image (total wall time: {elapsed_s:.2f}s)",
        "",
        "| Folder | Total | Detected | Valid ICAO | Checksums OK | Formats | Mean ms |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in folder_rows:
        fmt_str = ", ".join(f"{k}:{v}" for k, v in sorted(row["formats"].items())) or "-"
        lines.append(
            f"| {row['folder']} | {row['total']} | {row['detected']} | {row['valid_icao']} | "
            f"{row['all_checksums_ok']} | {fmt_str} | {row['mean_ms']:.1f} |"
        )
    (output_dir / "external_eval.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate small-mrz on an external dataset folder.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to external folder-structured image dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/external_eval"),
    )
    parser.add_argument("--detector", type=Path, default=Path("models/detector/mrz_yolo11n.onnx"))
    parser.add_argument("--recognizer", type=Path, default=Path("models/recognizer/mrz_crnn.onnx"))
    parser.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    args = parser.parse_args()

    summary = evaluate_external(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        detector_path=args.detector,
        recognizer_path=args.recognizer,
        canonical_dir=args.canonical_dir,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "folders"}, indent=2))


if __name__ == "__main__":
    main()
