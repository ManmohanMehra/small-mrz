#!/usr/bin/env python3
"""Phase 2 CLI: Train lightweight YOLO MRZ detector and export to ONNX."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".yolo_config"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".yolo_config" / "matplotlib"))

import torch
from ultralytics import YOLO


def select_training_device(requested: str) -> str:
    """Pick best available accelerator ('mps' on Apple Silicon, '0' on CUDA, else 'cpu')."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11n MRZ detector & export ONNX.")
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=Path("data/processed/yolo/data.yaml"),
        help="Path to YOLO data.yaml.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="yolo11n.pt",
        help="Pretrained lightweight YOLO backbone.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/detector"),
        help="Destination directory for exported .pt and .onnx models.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted training from runs/detect/<run-name>/weights/last.pt.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="mrz_yolo11n",
        help="Experiment run name under runs/detect/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = args.data_yaml.resolve()
    if not data_yaml.exists():
        raise SystemExit(f"YOLO data.yaml not found at {data_yaml}")

    device = select_training_device(args.device)
    print(f"Training {args.base_model} on {data_yaml} using device='{device}'...")

    if args.resume:
        last_pt = PROJECT_ROOT / "runs" / "detect" / args.run_name / "weights" / "last.pt"
        if not last_pt.exists():
            raise SystemExit(f"Cannot resume: {last_pt} not found")
        print(f"Resuming interrupted training from {last_pt}...")
        results = YOLO(str(last_pt)).train(resume=True)
    else:
        results = YOLO(args.base_model).train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=device,
        workers=args.workers,
        seed=args.seed,
        single_cls=True,
        # MRZ-appropriate augmentations: preserve document reading orientation (no flips),
        # simulate realistic camera tilt, scale variation, and lighting/glare changes.
        degrees=10.0,
        translate=0.1,
        scale=0.35,
        perspective=0.0002,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        project=str((PROJECT_ROOT / "runs" / "detect").resolve()),
        name=args.run_name,
        exist_ok=True,
        plots=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise SystemExit(f"Expected trained checkpoint missing: {best_pt}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_pt = args.output_dir / f"{args.run_name}.pt"
    shutil.copy2(best_pt, target_pt)
    print(f"Saved best PyTorch weights -> {target_pt}")

    # Export standalone CPU-ready ONNX model from best.pt.
    best_model = YOLO(str(target_pt))
    exported_onnx = Path(
        best_model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=17,
            simplify=False,
            dynamic=False,
        )
    )
    target_onnx = args.output_dir / f"{args.run_name}.onnx"
    if exported_onnx.resolve() != target_onnx.resolve():
        shutil.move(str(exported_onnx), str(target_onnx))
    print(f"Exported ONNX weights -> {target_onnx}")


if __name__ == "__main__":
    main()
