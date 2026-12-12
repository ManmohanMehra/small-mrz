"""Structured output models for the Phase 5 end-to-end MRZ recognition pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from small_mrz.detector.models import MRZBox
from small_mrz.parser.models import MRZParseResult


@dataclass(frozen=True)
class StageTimingsMs:
    """Per-stage wall-clock latency breakdown in milliseconds."""

    preprocess_ms: float
    detection_ms: float
    rectification_ms: float
    recognition_ms: float
    validation_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 3) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class MRZRegionOutput:
    """Complete recognition + deterministic validation payload for one detected MRZ region."""

    detection: MRZBox
    skew_angle_deg: float
    coarse_rotation_deg: int
    raw_lines: list[str]
    line_confidences: list[float]
    recognition_confidence: float
    parse_result: MRZParseResult

    @property
    def valid(self) -> bool:
        return self.parse_result.valid

    def to_dict(self) -> dict[str, Any]:
        parsed_dict = self.parse_result.to_dict()
        return {
            "valid": self.valid,
            "mrz_format": parsed_dict["mrz_format"],
            "detection": self.detection.to_dict(),
            "rectification": {
                "skew_angle_deg": round(self.skew_angle_deg, 2),
                "coarse_rotation_deg": self.coarse_rotation_deg,
            },
            "recognition": {
                "raw_lines": list(self.raw_lines),
                "line_confidences": [round(c, 4) for c in self.line_confidences],
                "mean_confidence": round(self.recognition_confidence, 4),
            },
            "corrected_lines": parsed_dict["corrected_lines"],
            "corrections": parsed_dict["corrections"],
            "fields": parsed_dict["fields"],
            "validation": parsed_dict["validation"],
        }


@dataclass(frozen=True)
class PipelineResponse:
    """Top-level structured JSON response returned by `MRZPipeline.process(...)`."""

    mrz_detected: bool
    valid: bool
    regions: list[MRZRegionOutput]
    image_info: dict[str, Any]
    timings_ms: StageTimingsMs

    def to_dict(self) -> dict[str, Any]:
        region_dicts = [r.to_dict() for r in self.regions]
        # Select highest-priority primary region: prefer ICAO-valid, then highest confidence.
        primary = None
        if region_dicts:
            best_idx = max(
                range(len(self.regions)),
                key=lambda i: (
                    int(self.regions[i].valid),
                    sum(self.regions[i].parse_result.validation.checksums.values()),
                    self.regions[i].recognition_confidence,
                ),
            )
            primary = region_dicts[best_idx]

        return {
            "mrz_detected": self.mrz_detected,
            "valid": self.valid,
            "num_regions": len(region_dicts),
            "primary_mrz": primary,
            "regions": region_dicts,
            "image_info": dict(self.image_info),
            "timings_ms": self.timings_ms.to_dict(),
        }
