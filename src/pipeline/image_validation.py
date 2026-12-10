"""Input image validation, EXIF-safe decoding, and quality diagnostics for the MRZ pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MIN_IMAGE_DIM = 80
MAX_IMAGE_DIM = 10000
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB safety ceiling


class ImageValidationError(ValueError):
    """Raised when an input image is corrupt, unsupported, or outside valid dimensions."""


@dataclass(frozen=True)
class ValidatedImage:
    """Decoded BGR image paired with input geometry and blur diagnostics."""

    bgr: np.ndarray
    width: int
    height: int
    exif_transposed: bool
    blur_score: float
    is_blurry: bool

    def info_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "exif_transposed": self.exif_transposed,
            "blur_score": round(self.blur_score, 2),
            "is_blurry": self.is_blurry,
        }


def _compute_norm_laplacian(bgr: np.ndarray, norm_side: int = 800) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    scale = norm_side / float(max(h, w, 1))
    if scale != 1.0:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        gray = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=interp,
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def validate_and_decode_image(
    source: bytes | bytearray | np.ndarray | str | Path,
    *,
    blur_threshold: float = 50.0,
) -> ValidatedImage:
    """Validate and decode an input image into an EXIF-oriented BGR uint8 array."""
    exif_transposed = False

    if isinstance(source, np.ndarray):
        if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
            raise ImageValidationError(
                f"Expected HxWx3 uint8 BGR numpy array, got shape={source.shape}, dtype={source.dtype}."
            )
        bgr = source
    else:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ImageValidationError(f"Image file not found: {path}")
            raw_bytes = path.read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            raw_bytes = bytes(source)
        else:
            raise ImageValidationError(f"Unsupported image source type: {type(source).__name__}")

        if not raw_bytes:
            raise ImageValidationError("Empty image payload.")
        if len(raw_bytes) > MAX_FILE_BYTES:
            raise ImageValidationError(
                f"Image payload ({len(raw_bytes)} bytes) exceeds {MAX_FILE_BYTES}-byte limit."
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                exif_orient = int(pil_img.getexif().get(274, 1))
                exif_transposed = exif_orient not in (0, 1)
                oriented = ImageOps.exif_transpose(pil_img)
                rgb = np.asarray(oriented.convert("RGB"), dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError(f"Invalid or corrupt image file: {exc}") from exc

    h, w = bgr.shape[:2]
    if min(h, w) < MIN_IMAGE_DIM:
        raise ImageValidationError(
            f"Image dimensions ({w}x{h}) are smaller than minimum {MIN_IMAGE_DIM}px."
        )
    if max(h, w) > MAX_IMAGE_DIM:
        raise ImageValidationError(
            f"Image dimensions ({w}x{h}) exceed maximum {MAX_IMAGE_DIM}px."
        )

    blur_score = _compute_norm_laplacian(bgr)
    return ValidatedImage(
        bgr=bgr,
        width=w,
        height=h,
        exif_transposed=exif_transposed,
        blur_score=blur_score,
        is_blurry=blur_score < blur_threshold,
    )
