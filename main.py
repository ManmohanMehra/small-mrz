"""CLI entrypoint for single-image MRZ detection, recognition, and ICAO 9303 validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from src.detector.detector import MRZDetector
from src.pipeline.engine import MRZPipeline
from src.recognition.recognizer import MRZRecognizer

DEFAULT_DETECTOR_PATH = Path("models/detector/mrz_yolo11n.onnx")
DEFAULT_RECOGNIZER_PATH = Path("models/recognizer/mrz_crnn.onnx")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="small-mrz",
        description="Lightweight CPU-first MRZ detector, recognizer, and ICAO 9303 validator.",
    )
    parser.add_argument("image", type=Path, help="Path to an identity document image (JPEG/PNG/WebP).")
    parser.add_argument(
        "--detector",
        type=Path,
        default=DEFAULT_DETECTOR_PATH,
        help=f"Path to detector ONNX model (default: {DEFAULT_DETECTOR_PATH}).",
    )
    parser.add_argument(
        "--recognizer",
        type=Path,
        default=DEFAULT_RECOGNIZER_PATH,
        help=f"Path to recognizer ONNX model (default: {DEFAULT_RECOGNIZER_PATH}).",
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.image.is_file():
        print(f"Error: image not found: {args.image}", file=sys.stderr)
        return 1

    detector = MRZDetector(args.detector)
    recognizer = MRZRecognizer(args.recognizer)
    pipeline = MRZPipeline(
        detector=detector,
        recognizer=recognizer,
        apply_corrections=not args.no_corrections,
    )
    response = pipeline.process(args.image, conf_threshold=args.conf)
    indent = None if args.compact else 2
    print(json.dumps(response.to_dict(), indent=indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
