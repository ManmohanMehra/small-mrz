#!/usr/bin/env python3
"""Phase 6 CLI: Measure FastAPI + ONNX Runtime CPU latency, RSS memory, and load throughput."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from small_mrz.api.app import app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    ap.add_argument("--num-images", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--output-dir", type=Path, default=Path("data/processed/api_benchmark"))
    args = ap.parse_args()

    val_rows = list(csv.DictReader((args.splits_dir / "val.csv").open("r", encoding="utf-8", newline="")))
    payloads = [
        (r["image_id"], (args.canonical_dir / r["canonical_rel_path"]).read_bytes())
        for r in val_rows[: args.num_images]
        if (args.canonical_dir / r["canonical_rel_path"]).exists()
    ]
    if not payloads:
        raise SystemExit("No sample images found for API benchmark.")

    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    with TestClient(app) as client:
        # Warmup
        for _, raw in payloads[:5]:
            client.post("/v1/mrz", files={"file": ("w.jpg", raw, "image/jpeg")})

        rss_loaded_mb = proc.memory_info().rss / (1024 * 1024)

        # Sequential latency
        seq_ms: list[float] = []
        for img_id, raw in payloads:
            t0 = time.perf_counter()
            r = client.post("/v1/mrz", files={"file": (f"{img_id}.jpg", raw, "image/jpeg")})
            if r.status_code != 200:
                raise RuntimeError(f"Unexpected status {r.status_code}: {r.text}")
            seq_ms.append((time.perf_counter() - t0) * 1000.0)

        # Concurrent load test
        def _hit(item: tuple[str, bytes]) -> float:
            img_id, raw = item
            t0 = time.perf_counter()
            r = client.post("/v1/mrz", files={"file": (f"{img_id}.jpg", raw, "image/jpeg")})
            if r.status_code != 200:
                raise RuntimeError(f"Load test error {r.status_code}")
            return (time.perf_counter() - t0) * 1000.0

        t_load0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            conc_ms = list(pool.map(_hit, payloads))
        load_wall_s = time.perf_counter() - t_load0

        rss_peak_mb = proc.memory_info().rss / (1024 * 1024)

    arr_seq = np.asarray(seq_ms, dtype=np.float64)
    arr_conc = np.asarray(conc_ms, dtype=np.float64)
    summary = {
        "num_images": len(payloads),
        "concurrency": args.concurrency,
        "memory_mb": {
            "before_load": round(rss_before_mb, 1),
            "after_load": round(rss_loaded_mb, 1),
            "after_load_test": round(rss_peak_mb, 1),
        },
        "sequential_ms": {
            "mean": round(float(np.mean(arr_seq)), 2),
            "p50": round(float(np.percentile(arr_seq, 50)), 2),
            "p95": round(float(np.percentile(arr_seq, 95)), 2),
            "p99": round(float(np.percentile(arr_seq, 99)), 2),
            "rps": round(len(payloads) / (float(np.sum(arr_seq)) / 1000.0), 2),
        },
        "concurrent_ms": {
            "mean": round(float(np.mean(arr_conc)), 2),
            "p50": round(float(np.percentile(arr_conc, 50)), 2),
            "p95": round(float(np.percentile(arr_conc, 95)), 2),
            "throughput_rps": round(len(payloads) / max(1e-6, load_wall_s), 2),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "api_benchmark.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
