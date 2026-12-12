"""small-mrz: Lightweight CPU-first ONNX MRZ detector, recognizer, and ICAO 9303 validator."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from small_mrz.detector.detector import MRZDetector
from small_mrz.parser import parse_mrz
from small_mrz.pipeline.engine import MRZPipeline
from small_mrz.pipeline.models import PipelineResponse
from small_mrz.recognition.recognizer import MRZRecognizer

__version__ = "0.1.0"

_DETECTOR_REL = Path("models/detector/mrz_yolo11n.onnx")
_RECOGNIZER_REL = Path("models/recognizer/mrz_crnn.onnx")


def default_model_paths() -> tuple[Path, Path]:
    """Resolve bundled ONNX model paths (installed wheel first, then local repo root)."""
    pkg_dir = Path(__file__).resolve().parent
    for base in (pkg_dir, pkg_dir.parent, Path.cwd()):
        det = base / _DETECTOR_REL
        rec = base / _RECOGNIZER_REL
        if det.is_file() and rec.is_file():
            return det, rec
    return pkg_dir / _DETECTOR_REL, pkg_dir / _RECOGNIZER_REL


@lru_cache(maxsize=1)
def _cached_default_pipeline() -> MRZPipeline:
    det_path, rec_path = default_model_paths()
    return MRZPipeline(
        detector=MRZDetector(det_path),
        recognizer=MRZRecognizer(rec_path),
    )


def create_pipeline(
    detector_path: str | Path | None = None,
    recognizer_path: str | Path | None = None,
    *,
    apply_corrections: bool = True,
) -> MRZPipeline:
    """Create a configured `MRZPipeline` using bundled ONNX weights by default."""
    default_det, default_rec = default_model_paths()
    return MRZPipeline(
        detector=MRZDetector(Path(detector_path) if detector_path else default_det),
        recognizer=MRZRecognizer(Path(recognizer_path) if recognizer_path else default_rec),
        apply_corrections=apply_corrections,
    )


def extract_mrz(
    image: bytes | bytearray | np.ndarray | str | Path,
    *,
    conf_threshold: float | None = None,
) -> dict[str, Any]:
    """One-line helper: run end-to-end MRZ detection, OCR, and ICAO 9303 validation."""
    return _cached_default_pipeline().process(image, conf_threshold=conf_threshold).to_dict()


__all__ = [
    "MRZDetector",
    "MRZPipeline",
    "MRZRecognizer",
    "PipelineResponse",
    "__version__",
    "create_pipeline",
    "default_model_paths",
    "extract_mrz",
    "parse_mrz",
]
