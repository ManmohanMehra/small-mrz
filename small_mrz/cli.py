"""CLI entrypoint for single-image MRZ detection, recognition, and ICAO 9303 validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from small_mrz import __version__, create_pipeline, default_model_paths


def build_parser() -> argparse.ArgumentParser:
    default_det, default_rec = default_model_paths()
    parser = argparse.ArgumentParser(
        prog="small-mrz",
        description="Lightweight CPU-first MRZ detector, recognizer, and ICAO 9303 validator.",
    )
    parser.add_argument("image", type=Path, help="Path to an identity document image (JPEG/PNG/WebP).")
    parser.add_argument(
        "--detector",
        type=Path,
        default=default_det,
        help="Path to detector ONNX model (defaults to bundled mrz_yolo11n.onnx).",
    )
    parser.add_argument(
        "--recognizer",
        type=Path,
        default=default_rec,
        help="Path to recognizer ONNX model (defaults to bundled mrz_crnn.onnx).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional detector confidence threshold override (0.0-1.0).",
    )
    parser.add_argument(
        "--no-corrections",
        action="store_true",
        help="Disable constrained ICAO OCR corrections and validate raw recognizer output only.",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit single-line compact JSON instead of pretty-printed JSON.",
    )
    parser.add_argument("--version", action="version", version=f"small-mrz {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.image.is_file():
        print(f"Error: image not found: {args.image}", file=sys.stderr)
        return 1

    pipeline = create_pipeline(
        detector_path=args.detector,
        recognizer_path=args.recognizer,
        apply_corrections=not args.no_corrections,
    )
    response = pipeline.process(args.image, conf_threshold=args.conf)
    indent = None if args.compact else 2
    print(json.dumps(response.to_dict(), indent=indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
