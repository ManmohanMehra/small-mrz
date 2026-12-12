"""High-level standalone MRZ parser combining parsing, OCR repair, and validation."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from small_mrz.parser.formats import detect_format, extract_fields
from small_mrz.parser.models import CorrectionRecord, MRZFormat, MRZParseResult
from small_mrz.validation.correction import correct_mrz_lines
from small_mrz.validation.validator import validate_mrz


def _normalize_input_lines(raw_input: str | Sequence[str]) -> list[str]:
    """Convert raw string or sequence of strings into a list of stripped lines."""
    if isinstance(raw_input, str):
        return [line.strip() for line in raw_input.strip().splitlines() if line.strip()]
    return [line.strip() for line in raw_input if line.strip()]


def _uppercase_with_history(lines: list[str]) -> tuple[list[str], list[CorrectionRecord]]:
    """Uppercase lowercase ASCII letters while recording each change."""
    out: list[str] = []
    history: list[CorrectionRecord] = []
    for l_idx, line in enumerate(lines):
        chars = list(line)
        for c_idx, ch in enumerate(chars):
            if "a" <= ch <= "z":
                up = ch.upper()
                chars[c_idx] = up
                history.append(
                    CorrectionRecord(
                        line_index=l_idx,
                        char_index=c_idx,
                        field="line",
                        raw_char=ch,
                        corrected_char=up,
                        reason="uppercase_normalization",
                    )
                )
        out.append("".join(chars))
    return out, history


def parse_mrz(
    raw_input: str | Sequence[str],
    *,
    apply_corrections: bool = True,
    reference_date: date | None = None,
) -> MRZParseResult:
    """Parse and validate a TD1, TD2, or TD3 MRZ block.

    Always preserves `raw_lines` separately from `corrected_lines`, with every
    automatic substitution recorded in `corrections`.
    """
    raw_lines = _normalize_input_lines(raw_input)
    mrz_format = detect_format(raw_lines)

    corrections: list[CorrectionRecord] = []
    working_lines = list(raw_lines)

    if apply_corrections and mrz_format != MRZFormat.UNKNOWN:
        working_lines, case_fixes = _uppercase_with_history(working_lines)
        corrections.extend(case_fixes)
        working_lines, ocr_fixes = correct_mrz_lines(working_lines, mrz_format)
        corrections.extend(ocr_fixes)

    fields = extract_fields(working_lines, mrz_format, reference_date=reference_date)
    validation = validate_mrz(
        working_lines, mrz_format, fields, reference_date=reference_date
    )

    return MRZParseResult(
        mrz_format=mrz_format,
        raw_lines=raw_lines,
        corrected_lines=working_lines,
        corrections=corrections,
        fields=fields,
        validation=validation,
    )
