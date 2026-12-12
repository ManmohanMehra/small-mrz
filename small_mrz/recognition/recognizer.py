"""Unified MRZ Recognizer supporting standalone ONNX Runtime (CPU) and PyTorch CRNN weights."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from small_mrz.preprocessing.rectification import (
    DEFAULT_LINE_HEIGHT,
    DEFAULT_LINE_WIDTH,
    normalize_line_image,
)
from small_mrz.recognition.vocab import ctc_greedy_decode


@dataclass(frozen=True)
class RecognitionResult:
    """Raw recognition output across the segmented lines of a single MRZ block."""

    raw_lines: list[str]
    line_confidences: list[float]
    mean_confidence: float
    inference_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MRZRecognizer:
    """Lightweight CNN+BiLSTM+CTC MRZ recognizer with ONNX Runtime (CPU) and PyTorch backends."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        num_threads: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Recognizer weights not found: {self.model_path}")

        self.device = device
        self._session: Any = None
        self._input_name: str = ""
        self._torch_model: Any = None

        suffix = self.model_path.suffix.lower()
        if suffix == ".onnx":
            self.backend = "onnxruntime"
            self._init_onnx_session(num_threads=num_threads)
        elif suffix in (".pt", ".pth"):
            self.backend = f"pytorch_{device}"
            self._init_pytorch_model()
        else:
            raise ValueError(f"Unsupported recognizer weight format {suffix!r}")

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
        self._input_name = self._session.get_inputs()[0].name

    def _init_pytorch_model(self) -> None:
        import torch
        from small_mrz.recognition.model import MRZCRNN

        ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model = MRZCRNN()
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        self._torch_model = model

    @staticmethod
    def _prepare_batch(line_images: list[np.ndarray]) -> np.ndarray:
        """Convert a list of line crops into a `(B, 1, 48, 576)` float32 tensor in `[-1, 1]`."""
        strips: list[np.ndarray] = []
        for img in line_images:
            if img.ndim == 2 and img.shape == (DEFAULT_LINE_HEIGHT, DEFAULT_LINE_WIDTH):
                norm_u8 = img
            else:
                norm_u8 = normalize_line_image(img)
            strips.append((norm_u8.astype(np.float32) / 127.5) - 1.0)
        stacked = np.stack(strips, axis=0)[:, np.newaxis, :, :]
        return np.ascontiguousarray(stacked, dtype=np.float32)

    def recognize_lines(self, line_images: list[np.ndarray]) -> RecognitionResult:
        """Run batched sequence recognition on 2 or 3 normalized MRZ line strips."""
        if not line_images:
            return RecognitionResult([], [], 0.0, 0.0)

        t0 = time.perf_counter()
        batch_arr = self._prepare_batch(line_images)

        if self.backend == "onnxruntime":
            logits = self._session.run(None, {self._input_name: batch_arr})[0]
        else:
            import torch

            with torch.no_grad():
                inp = torch.from_numpy(batch_arr).to(self.device)
                logits = self._torch_model(inp).detach().cpu().numpy()

        decoded = ctc_greedy_decode(logits)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        raw_lines = [txt for txt, _ in decoded]
        confs = [conf for _, conf in decoded]
        mean_conf = round(float(np.mean(confs)), 4) if confs else 0.0
        return RecognitionResult(
            raw_lines=raw_lines,
            line_confidences=confs,
            mean_confidence=mean_conf,
            inference_ms=round(elapsed_ms, 3),
        )
