"""Phase 5 End-to-End MRZ Engine connecting Detector, Rectification, Recognizer, and Parser."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import re
import time

import numpy as np

from small_mrz.detector.detector import MRZDetector
from small_mrz.detector.models import MRZBox
from small_mrz.parser import CorrectionRecord, MRZFormat, MRZParseResult, parse_mrz
from small_mrz.pipeline.image_validation import validate_and_decode_image
from small_mrz.pipeline.models import MRZRegionOutput, PipelineResponse, StageTimingsMs
from small_mrz.preprocessing.rectification import (
    DEFAULT_LINE_HEIGHT,
    DEFAULT_LINE_WIDTH,
    RectifiedMRZ,
    normalize_line_image,
    rectify_from_bbox,
    segment_mrz_lines,
)
from small_mrz.recognition.recognizer import MRZRecognizer, RecognitionResult

_TARGET_LEN_BY_LINES = {3: (30,), 2: (44, 36)}
_MAX_FILLER_DRIFT = 8


def align_filler_lengths(
    raw_lines: list[str],
) -> tuple[list[str], list[CorrectionRecord]]:
    """Align ±2-char CTC length drift ONLY via trailing `<` fillers (100% traceable).

    Never invents or deletes alphanumeric characters: only appends missing `<`
    fillers on `<`-terminated lines or trims 1-2 extra trailing `<` fillers so
    2x44 / 2x36 / 3x30 structural parsing can run while keeping `raw_lines` untouched.
    """
    candidates = _TARGET_LEN_BY_LINES.get(len(raw_lines))
    if not candidates:
        return list(raw_lines), []

    # Pick target length closest to mean line length. Drift is tolerated only when every
    # line ends in '<' fillers (CTC commonly drops long trailing '<' runs); alphanumeric
    # content is never added/removed and ICAO checksums still gate final validity.
    mean_len = sum(len(x) for x in raw_lines) / len(raw_lines)
    target_len = min(candidates, key=lambda t: abs(mean_len - t))
    if any(abs(len(ln) - target_len) > _MAX_FILLER_DRIFT for ln in raw_lines):
        return list(raw_lines), []

    aligned: list[str] = []
    records: list[CorrectionRecord] = []
    for l_idx, ln in enumerate(raw_lines):
        diff = target_len - len(ln)
        if diff == 0:
            aligned.append(ln)
        elif 0 < diff <= _MAX_FILLER_DRIFT and ln.endswith("<"):
            for offset in range(diff):
                records.append(
                    CorrectionRecord(
                        line_index=l_idx,
                        char_index=len(ln) + offset,
                        field="line_length",
                        raw_char="",
                        corrected_char="<",
                        reason="trailing_filler_padding",
                    )
                )
            aligned.append(ln + ("<" * diff))
        elif 0 < diff <= _MAX_FILLER_DRIFT and "<<<" in ln:
            # CTC often drops 1-2 fillers inside a long `<` run (e.g. empty personal
            # number on TD3 line 2). Restore them inside the longest `<` run;
            # ICAO checksums still gate final validity.
            runs = [(m.start(), m.end()) for m in re.finditer(r"<{3,}", ln)]
            _, e = max(runs, key=lambda r: r[1] - r[0])
            for offset in range(diff):
                records.append(
                    CorrectionRecord(
                        line_index=l_idx,
                        char_index=e + offset,
                        field="line_length",
                        raw_char="",
                        corrected_char="<",
                        reason="inner_filler_restore",
                    )
                )
            aligned.append(ln[:e] + ("<" * diff) + ln[e:])
        elif -_MAX_FILLER_DRIFT <= diff < 0 and set(ln[target_len:]) <= {"<"}:
            for pos in range(target_len, len(ln)):
                records.append(
                    CorrectionRecord(
                        line_index=l_idx,
                        char_index=pos,
                        field="line_length",
                        raw_char="<",
                        corrected_char="",
                        reason="trailing_filler_trim",
                    )
                )
            aligned.append(ln[:target_len])
        else:
            return list(raw_lines), []

    return aligned, records


def _parse_with_raw_preserved(
    raw_lines: list[str],
    *,
    apply_corrections: bool,
    reference_date: date | None,
) -> MRZParseResult:
    """Run traceable filler alignment + Phase 1 `parse_mrz`, keeping `raw_lines` verbatim."""
    if not apply_corrections:
        return parse_mrz(raw_lines, apply_corrections=False, reference_date=reference_date)

    aligned_lines, len_fixes = align_filler_lengths(raw_lines)
    parsed = parse_mrz(aligned_lines, apply_corrections=True, reference_date=reference_date)
    if not len_fixes:
        return parsed

    return MRZParseResult(
        mrz_format=parsed.mrz_format,
        raw_lines=list(raw_lines),
        corrected_lines=parsed.corrected_lines,
        corrections=len_fixes + list(parsed.corrections),
        fields=parsed.fields,
        validation=parsed.validation,
    )


class MRZPipeline:
    """Production MRZ pipeline connecting independent detector, recognizer, and parser."""

    def __init__(
        self,
        detector: MRZDetector,
        recognizer: MRZRecognizer,
        *,
        apply_corrections: bool = True,
        reference_date: date | None = None,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.apply_corrections = apply_corrections
        self.reference_date = reference_date

    def _recognize_and_parse(
        self,
        line_strips: list[np.ndarray],
    ) -> tuple[RecognitionResult, MRZParseResult, float]:
        rec_res = self.recognizer.recognize_lines(line_strips)
        t_val0 = time.perf_counter()
        parsed = _parse_with_raw_preserved(
            rec_res.raw_lines,
            apply_corrections=self.apply_corrections,
            reference_date=self.reference_date,
        )
        val_ms = (time.perf_counter() - t_val0) * 1000.0
        return rec_res, parsed, val_ms

    def _try_two_line_pairs(
        self,
        rec_res: RecognitionResult,
        parsed: MRZParseResult,
    ) -> tuple[RecognitionResult, MRZParseResult]:
        """Recover a 2-line TD2/TD3 block when tilted-box over-segmentation emits 3 lines."""
        if parsed.valid or len(rec_res.raw_lines) != 3:
            return rec_res, parsed

        for s, e in ((1, 3), (0, 2)):
            cand = _parse_with_raw_preserved(
                rec_res.raw_lines[s:e],
                apply_corrections=self.apply_corrections,
                reference_date=self.reference_date,
            )
            if cand.valid:
                confs = rec_res.line_confidences[s:e]
                sliced = RecognitionResult(
                    raw_lines=rec_res.raw_lines[s:e],
                    line_confidences=confs,
                    mean_confidence=sum(confs) / float(len(confs)) if confs else 0.0,
                    inference_ms=rec_res.inference_ms,
                )
                return sliced, cand
        return rec_res, parsed

    def _process_single_box(
        self,
        bgr: np.ndarray,
        box: MRZBox,
    ) -> tuple[MRZRegionOutput, float, float, float]:
        """Rectify, recognize, and validate one detected MRZ box (with 2/3-line fallback)."""
        t_rect0 = time.perf_counter()
        rect: RectifiedMRZ = rectify_from_bbox(bgr, box.bbox_xyxy)
        rect_ms = (time.perf_counter() - t_rect0) * 1000.0

        rec_res, parsed, val_ms = self._recognize_and_parse(rect.line_images)
        rec_ms = rec_res.inference_ms

        if not parsed.valid and len(rec_res.raw_lines) == 3:
            t_pair0 = time.perf_counter()
            rec_res, parsed = self._try_two_line_pairs(rec_res, parsed)
            val_ms += (time.perf_counter() - t_pair0) * 1000.0

        # Borderline aspect-ratio safety net: if validation failed and W/H could be
        # either 3-line TD1 or 2-line TD2/TD3 (3.6..7.2), test the alternate line split.
        bh, bw = rect.block_bgr.shape[:2]
        aspect = bw / float(max(bh, 1))
        if not parsed.valid and 3.6 <= aspect <= 7.2:
            alt_n = 3 if len(rect.line_images) == 2 else 2
            t_alt0 = time.perf_counter()
            alt_raw = segment_mrz_lines(rect.block_bgr, expected_lines=alt_n)
            alt_strips = [
                normalize_line_image(
                    ln, target_height=DEFAULT_LINE_HEIGHT, target_width=DEFAULT_LINE_WIDTH
                )
                for ln in alt_raw
            ]
            rect_ms += (time.perf_counter() - t_alt0) * 1000.0

            alt_rec, alt_parsed, alt_val_ms = self._recognize_and_parse(alt_strips)
            rec_ms += alt_rec.inference_ms
            val_ms += alt_val_ms

            prim_score = (
                int(parsed.valid),
                int(parsed.mrz_format != MRZFormat.UNKNOWN),
                sum(parsed.validation.checksums.values()),
            )
            alt_score = (
                int(alt_parsed.valid),
                int(alt_parsed.mrz_format != MRZFormat.UNKNOWN),
                sum(alt_parsed.validation.checksums.values()),
            )
            if alt_score > prim_score:
                rec_res, parsed = alt_rec, alt_parsed

        region = MRZRegionOutput(
            detection=box,
            skew_angle_deg=rect.skew_angle_deg,
            coarse_rotation_deg=rect.coarse_rotation_deg,
            raw_lines=rec_res.raw_lines,
            line_confidences=rec_res.line_confidences,
            recognition_confidence=rec_res.mean_confidence,
            parse_result=parsed,
        )
        return region, rect_ms, rec_ms, val_ms

    def process(
        self,
        image: bytes | bytearray | np.ndarray | str | Path,
        *,
        conf_threshold: float | None = None,
    ) -> PipelineResponse:
        """Run complete image-to-JSON MRZ detection, rectification, recognition, and validation."""
        t_start = time.perf_counter()

        t_pre0 = time.perf_counter()
        validated = validate_and_decode_image(image)
        preprocess_ms = (time.perf_counter() - t_pre0) * 1000.0

        det_res = self.detector.detect(validated.bgr, conf_threshold=conf_threshold)
        detection_ms = det_res.inference_ms

        # Sort multiple MRZ detections top-to-bottom, left-to-right for deterministic output.
        sorted_boxes = sorted(
            det_res.boxes, key=lambda b: (round(b.bbox_xyxy[1] / 40.0), b.bbox_xyxy[0])
        )

        regions: list[MRZRegionOutput] = []
        rect_ms_total = 0.0
        rec_ms_total = 0.0
        val_ms_total = 0.0

        for box in sorted_boxes:
            reg, r_ms, c_ms, v_ms = self._process_single_box(validated.bgr, box)
            regions.append(reg)
            rect_ms_total += r_ms
            rec_ms_total += c_ms
            val_ms_total += v_ms

        total_ms = (time.perf_counter() - t_start) * 1000.0
        timings = StageTimingsMs(
            preprocess_ms=preprocess_ms,
            detection_ms=detection_ms,
            rectification_ms=rect_ms_total,
            recognition_ms=rec_ms_total,
            validation_ms=val_ms_total,
            total_ms=total_ms,
        )
        return PipelineResponse(
            mrz_detected=len(regions) > 0,
            valid=any(r.valid for r in regions),
            regions=regions,
            image_info=validated.info_dict(),
            timings_ms=timings,
        )
