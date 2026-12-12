#!/usr/bin/env python3
"""Phase 4 CLI: Prepare real recognition crops, train CRNN+CTC, export ONNX, and evaluate."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from small_mrz.recognition.dataset import (
    MRZRecognitionDataset,
    ctc_collate_fn,
    load_manifest,
    prepare_real_recognition_crops,
)
from small_mrz.recognition.evaluate import RecognizerEvalReport, evaluate_recognizer_on_split
from small_mrz.recognition.model import MRZCRNN
from small_mrz.recognition.recognizer import MRZRecognizer
from small_mrz.recognition.vocab import BLANK_INDEX, character_error_rate, ctc_greedy_decode


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def export_crnn_to_onnx(model: MRZCRNN, onnx_path: Path) -> float:
    """Export trained `MRZCRNN` to dynamic-batch ONNX and verify parity against PyTorch."""
    import onnxruntime as ort

    cpu_model = MRZCRNN()
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()

    # Export with dummy batch=1 so ONNX LSTM initial hidden states broadcast cleanly
    # to arbitrary dynamic batch sizes (1, 2 for TD2/TD3, 3 for TD1, etc.).
    dummy = torch.randn(1, 1, 48, 576, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        cpu_model,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )

    test_batch = torch.randn(3, 1, 48, 576, dtype=torch.float32)
    with torch.no_grad():
        pt_out = cpu_model(test_batch).numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ox_out = sess.run(None, {"input": test_batch.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ox_out)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: max abs logit diff = {max_diff}")
    return max_diff


def _validate_epoch(
    model: MRZCRNN,
    loader: DataLoader,
    device: str,
) -> tuple[float, float]:
    """Return `(val_cer, val_exact_line_acc)` strictly on real-world validation crops."""
    model.eval()
    preds: list[str] = []
    targets: list[str] = []
    with torch.no_grad():
        for images, _, _, texts in loader:
            logits = model(images.to(device)).detach().cpu().numpy()
            decoded = ctc_greedy_decode(logits)
            preds.extend(txt for txt, _ in decoded)
            targets.extend(texts)

    cer = character_error_rate(preds, targets)
    exact = sum(p == t for p, t in zip(preds, targets)) / max(1, len(targets))
    return cer, exact


def _render_eval_markdown(
    evals: list[RecognizerEvalReport],
    onnx_max_diff: float,
    crop_counts: dict[str, int],
) -> str:
    lines = [
        "# Phase 4 — MRZ Recognizer (CNN + BiLSTM + CTC) Evaluation Report",
        "",
        "## 1. Real-World Dataset Crop Summary",
        "",
        f"- **Train:** {crop_counts.get('train_blocks', 0)} MRZ blocks ({crop_counts.get('train_lines', 0)} lines) + on-the-fly synthetic ICAO lines",
        f"- **Val (100% real):** {crop_counts.get('val_blocks', 0)} MRZ blocks ({crop_counts.get('val_lines', 0)} lines)",
        f"- **Test (100% real):** {crop_counts.get('test_blocks', 0)} MRZ blocks ({crop_counts.get('test_lines', 0)} lines)",
        f"- **PyTorch vs ONNX max logit diff:** `{onnx_max_diff:.6f}`",
        "",
        "## 2. Real-World Recognition Accuracy & CPU Latency",
        "",
        "| Split | Backend | Blocks | Lines | CER (Raw) | CER (Validated) | Exact-Line (Raw) | Exact-MRZ (Raw) | Exact-MRZ (Validated) | ICAO Valid Rate | Mean / P50 / P95 CPU (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in evals:
        lines.append(
            f"| `{r.split}` | `{r.backend}` | {r.num_blocks} | {r.num_lines} | "
            f"**{r.cer_raw*100:.2f}%** | **{r.cer_after_parser_correction*100:.2f}%** | "
            f"**{r.exact_line_accuracy_raw*100:.2f}%** | **{r.exact_mrz_accuracy_raw*100:.2f}%** | "
            f"**{r.exact_mrz_accuracy_corrected*100:.2f}%** | {r.icao_valid_rate_corrected*100:.2f}% | "
            f"{r.mean_block_latency_ms:.2f} / {r.p50_block_latency_ms:.2f} / {r.p95_block_latency_ms:.2f} |"
        )

    for r in evals:
        lines += [
            "",
            f"### Breakdown by MRZ Format (`{r.split}`)",
            "",
            "| Format | Blocks | Exact-MRZ (Raw) | Exact-MRZ (Validated) |",
            "|---|---:|---:|---:|",
        ]
        for fmt, st in sorted(r.by_format.items()):
            lines.append(
                f"| `{fmt}` | {st['blocks']} | {st['exact_mrz_raw']*100:.2f}% | "
                f"{st['exact_mrz_corrected']*100:.2f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CRNN+CTC MRZ recognizer & export ONNX.")
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/annotations/annotations.jsonl")
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--canonical-dir", type=Path, default=Path("data/processed/canonical"))
    parser.add_argument(
        "--recognition-dir", type=Path, default=Path("data/processed/recognition")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("models/recognizer"))
    parser.add_argument(
        "--eval-dir", type=Path, default=Path("data/processed/recognizer_eval")
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--synthetic-per-epoch", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-crop-prep",
        action="store_true",
        help="Use existing manifests and PNGs under --recognition-dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.skip_crop_prep:
        crop_counts = {
            f"{s}_lines": len(load_manifest(args.recognition_dir / f"{s}_manifest.jsonl"))
            for s in ("train", "val", "test")
        }
        print(f"Using existing recognition manifests: {crop_counts}", flush=True)
    else:
        print("Preparing normalized real-world MRZ line crops...", flush=True)
        crop_counts = prepare_real_recognition_crops(
            annotations_jsonl=args.annotations,
            splits_dir=args.splits_dir,
            canonical_dir=args.canonical_dir,
            output_dir=args.recognition_dir,
        )
        print(f"Real crops extracted: {crop_counts}", flush=True)

    train_records = load_manifest(args.recognition_dir / "train_manifest.jsonl")
    val_records = load_manifest(args.recognition_dir / "val_manifest.jsonl")

    # Oversample real training crops 2x alongside fresh synthetic ICAO-valid samples.
    train_ds = MRZRecognitionDataset(
        args.recognition_dir,
        train_records * 2,
        augment=True,
        synthetic_samples=args.synthetic_per_epoch,
        seed=args.seed,
    )
    val_ds = MRZRecognitionDataset(args.recognition_dir, val_records, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=ctc_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=ctc_collate_fn,
    )

    device = select_device(args.device)
    print(f"Training MRZCRNN on device='{device}' for {args.epochs} epochs...", flush=True)

    model = MRZCRNN().to(device)
    # Note: PyTorch MPS does not natively implement `aten::_ctc_loss`; compute CTC loss
    # cleanly on CPU float32 (a tiny `(144, B, 38)` tensor -> <0.3 ms overhead per batch!).
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pt_path = args.output_dir / "mrz_crnn.pt"
    onnx_path = args.output_dir / "mrz_crnn.onnx"

    best_cer = float("inf")
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0

        for images, flat_targets, target_lengths, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))  # (B, T, C)
            log_probs = logits.float().cpu().log_softmax(dim=-1).permute(1, 0, 2)  # (T, B, C)
            input_lengths = torch.full(
                size=(logits.size(0),), fill_value=logits.size(1), dtype=torch.long
            )
            loss = ctc_loss_fn(log_probs, flat_targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_cer, val_exact = _validate_epoch(model, val_loader, device=device)
        avg_loss = running_loss / max(1, len(train_loader))
        dt = time.perf_counter() - t0
        marker = ""
        if val_cer < best_cer:
            best_cer = val_cer
            stale_epochs = 0
            torch.save({"model_state_dict": model.state_dict(), "best_cer": best_cer}, pt_path)
            marker = " *best*"
        else:
            stale_epochs += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({dt:4.1f}s) | loss={avg_loss:.4f} | "
            f"val_CER={val_cer*100:5.2f}% | val_exact_line={val_exact*100:5.2f}%{marker}",
            flush=True,
        )
        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (best val_CER={best_cer*100:.2f}%).", flush=True)
            break

    # Load best checkpoint and export to ONNX Runtime.
    best_ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    onnx_diff = export_crnn_to_onnx(model, onnx_path)
    print(f"Exported ONNX recognizer -> {onnx_path} (max logit diff={onnx_diff:.6f})", flush=True)

    onnx_rec = MRZRecognizer(onnx_path, num_threads=4)
    evals = [
        evaluate_recognizer_on_split(onnx_rec, split="val", recognition_dir=args.recognition_dir),
        evaluate_recognizer_on_split(onnx_rec, split="test", recognition_dir=args.recognition_dir),
    ]
    for r in evals:
        print(
            f"  [{r.split}] CER(raw)={r.cer_raw*100:.2f}% | CER(corr)={r.cer_after_parser_correction*100:.2f}% | "
            f"Exact-Line={r.exact_line_accuracy_raw*100:.2f}% | "
            f"Exact-MRZ(raw->corr)={r.exact_mrz_accuracy_raw*100:.2f}%->{r.exact_mrz_accuracy_corrected*100:.2f}% | "
            f"CPU={r.mean_block_latency_ms:.2f}ms",
            flush=True,
        )

    args.eval_dir.mkdir(parents=True, exist_ok=True)
    (args.eval_dir / "recognizer_eval.json").write_text(
        json.dumps(
            {
                "crop_counts": crop_counts,
                "onnx_max_logit_diff": onnx_diff,
                "evaluations": [r.to_dict() for r in evals],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.eval_dir / "recognizer_eval.md").write_text(
        _render_eval_markdown(evals, onnx_diff, crop_counts),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
