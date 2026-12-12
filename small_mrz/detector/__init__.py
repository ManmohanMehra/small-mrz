"""MRZ Detector package: YOLO preprocessing, ONNX/PyTorch inference, and evaluation."""

from small_mrz.detector.detector import MRZDetector
from small_mrz.detector.evaluate import (
    benchmark_cpu_latency,
    compute_ap,
    evaluate_detector_on_split,
    match_predictions,
)
from small_mrz.detector.models import DetectionResult, LatencyBenchmark, MRZBox, SplitEvalReport
from small_mrz.detector.postprocess import (
    compute_iou_matrix,
    decode_yolo_output,
    letterbox_image,
    nms_boxes,
    preprocess_for_onnx,
)

__all__ = [
    "DetectionResult",
    "LatencyBenchmark",
    "MRZBox",
    "MRZDetector",
    "SplitEvalReport",
    "benchmark_cpu_latency",
    "compute_ap",
    "compute_iou_matrix",
    "decode_yolo_output",
    "evaluate_detector_on_split",
    "letterbox_image",
    "match_predictions",
    "nms_boxes",
    "preprocess_for_onnx",
]
