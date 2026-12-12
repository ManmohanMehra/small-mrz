"""Data models for MRZ detection outputs, evaluation metrics, and CPU benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MRZBox:
    """Single detected MRZ bounding box in original image pixel coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": [round(v, 2) for v in self.bbox_xyxy],
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
        }


@dataclass(frozen=True)
class DetectionResult:
    """Detector output for a single image, including end-to-end latency."""

    boxes: list[MRZBox]
    inference_ms: float
    image_size: tuple[int, int]  # (width, height)

    @property
    def has_mrz(self) -> bool:
        return len(self.boxes) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_mrz": self.has_mrz,
            "boxes": [b.to_dict() for b in self.boxes],
            "inference_ms": round(self.inference_ms, 3),
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
        }


@dataclass(frozen=True)
class LatencyBenchmark:
    """Single-image (batch=1) CPU inference latency statistics."""

    backend: str
    model_path: str
    imgsz: int
    num_images: int
    warmup_runs: int
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    fps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SplitEvalReport:
    """Comprehensive detection metrics on a real-world dataset split."""

    split: str
    backend: str
    conf_threshold: float
    iou_threshold: float
    total_images: int = 0
    positive_images: int = 0
    negative_images: int = 0
    total_gt_boxes: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    ap50: float = 0.0
    mean_matched_iou: float = 0.0
    negative_fp_images: int = 0
    negative_fp_rate: float = 0.0
    negative_fp_boxes: int = 0
    subset_recall: dict[str, dict[str, Any]] = field(default_factory=dict)
    missed_positives: list[dict[str, Any]] = field(default_factory=list)
    false_positive_negatives: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
