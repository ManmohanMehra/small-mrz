"""Unified MRZ Detector supporting standalone ONNX Runtime (CPU) and PyTorch YOLO weights."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from small_mrz.detector.models import DetectionResult, MRZBox
from small_mrz.detector.postprocess import decode_yolo_output, preprocess_for_onnx


class MRZDetector:
    """Lightweight MRZ region detector with ONNX Runtime (production) and PyTorch backends."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 5,
        device: str = "cpu",
        num_threads: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Detector weights not found: {self.model_path}")

        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_det = max_det
        self.device = device
        self._session: Any = None
        self._input_name: str = ""
        self._yolo: Any = None

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            self.backend = "onnxruntime"
            self._init_onnx_session(num_threads=num_threads)
        elif suffix == ".pt":
            self.backend = f"pytorch_{device}"
            self._init_pytorch_model()
        else:
            raise ValueError(f"Unsupported detector weight format {suffix!r}; expected .onnx or .pt")

    def _init_onnx_session(self, num_threads: int) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, num_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        # If static square shape is baked into the ONNX graph, sync self.imgsz to it.
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self.imgsz = int(shape[2])

    def _init_pytorch_model(self) -> None:
        import os

        os.environ.setdefault(
            "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[2] / ".yolo_config")
        )
        from ultralytics import YOLO

        self._yolo = YOLO(str(self.model_path))

    @staticmethod
    def _load_bgr(image: np.ndarray | str | Path) -> np.ndarray:
        if isinstance(image, np.ndarray):
            return image
        bgr = cv2.imread(str(image))
        if bgr is None:
            raise ValueError(f"Failed to decode image from {image}")
        return bgr

    def detect(
        self,
        image: np.ndarray | str | Path,
        *,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> DetectionResult:
        """Detect MRZ bounding boxes in a single document image."""
        bgr = self._load_bgr(image)
        orig_h, orig_w = bgr.shape[:2]
        conf = self.conf_threshold if conf_threshold is None else conf_threshold
        iou = self.iou_threshold if iou_threshold is None else iou_threshold

        t0 = time.perf_counter()
        if self.backend == "onnxruntime":
            blob, scale, pad = preprocess_for_onnx(bgr, imgsz=self.imgsz)
            raw_out = self._session.run(None, {self._input_name: blob})[0]
            boxes = decode_yolo_output(
                raw_out,
                conf_threshold=conf,
                iou_threshold=iou,
                scale=scale,
                pad=pad,
                orig_size=(orig_w, orig_h),
                max_det=self.max_det,
            )
        else:
            preds = self._yolo.predict(
                source=bgr,
                imgsz=self.imgsz,
                conf=conf,
                iou=iou,
                max_det=self.max_det,
                device=self.device,
                verbose=False,
            )
            boxes = []
            if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
                xyxy = preds[0].boxes.xyxy.detach().cpu().numpy()
                confs = preds[0].boxes.conf.detach().cpu().numpy()
                clss = preds[0].boxes.cls.detach().cpu().numpy()
                for i in range(len(xyxy)):
                    boxes.append(
                        MRZBox(
                            bbox_xyxy=(
                                float(xyxy[i, 0]),
                                float(xyxy[i, 1]),
                                float(xyxy[i, 2]),
                                float(xyxy[i, 3]),
                            ),
                            confidence=float(confs[i]),
                            class_id=int(clss[i]),
                        )
                    )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            boxes=boxes,
            inference_ms=elapsed_ms,
            image_size=(orig_w, orig_h),
        )
