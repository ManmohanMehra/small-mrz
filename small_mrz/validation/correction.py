"""Constrained, traceable OCR-confusion correction for ICAO 9303 MRZ lines.

Principles:
1. Never mutate raw lines; always return new corrected lines + CorrectionRecord list.
2. Apply only field-typed OCR mappings (numeric-only fields, alpha-only fields).
3. For checksum-protected fields that still fail, only apply a single-character
   OCR-confusion repair when there is a UNIQUE valid candidate that passes the
   field check digit (and calendar date check for date fields).
"""

from __future__ import annotations

from dataclasses import dataclass

from small_mrz.parser.models import CorrectionRecord, MRZFormat
from small_mrz.validation.checksum import verify_check_digit
from small_mrz.validation.dates import is_valid_calendar_yymmdd

# Unambiguous OCR confusion maps for strictly typed fields.
ALPHA_TO_DIGIT: dict[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

DIGIT_TO_ALPHA: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

# High-precision OCR-B confusion pairs (alpha<->digit & near-identical glyphs).
# Deliberately excludes digit<->digit swaps (e.g. 0<->8) to avoid mutating valid digits.
OCR_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "0": ("O", "D", "Q"),
    "O": ("0", "D", "Q"),
    "D": ("0", "O"),
    "Q": ("0", "O"),
    "1": ("I", "L"),
    "I": ("1", "L"),
    "L": ("1", "I"),
    "2": ("Z",),
    "Z": ("2",),
    "5": ("S",),
    "S": ("5",),
    "6": ("G",),
    "G": ("6", "C"),
    "C": ("G",),
    "8": ("B",),
    "B": ("8",),
    "U": ("V",),
    "V": ("U",),
}


@dataclass(frozen=True)
class _FieldSpan:
    line_idx: int
    start: int
    end: int
    name: str
    kind: str  # "digit" | "alpha"


@dataclass(frozen=True)
class _ChecksumSpan:
    line_idx: int
    start: int
    end: int
    check_idx: int
    name: str
    is_date: bool = False
    allow_filler_when_empty: bool = False


def _typed_spans(fmt: MRZFormat, lines: list[str]) -> list[_FieldSpan]:
    if fmt == MRZFormat.TD1:
        spans = [
            _FieldSpan(0, 2, 5, "issuing_country", "alpha"),
            _FieldSpan(1, 0, 6, "birth_date", "digit"),
            _FieldSpan(1, 6, 7, "birth_date_check", "digit"),
            _FieldSpan(1, 8, 14, "expiry_date", "digit"),
            _FieldSpan(1, 14, 15, "expiry_date_check", "digit"),
            _FieldSpan(1, 15, 18, "nationality", "alpha"),
            _FieldSpan(1, 29, 30, "composite_check", "digit"),
            _FieldSpan(2, 0, 30, "names", "alpha"),
        ]
        # Preserve '<' in pos 14 for TD1 extended document numbers.
        if lines[0][14] != "<":
            spans.append(_FieldSpan(0, 14, 15, "document_number_check", "digit"))
        return spans

    if fmt == MRZFormat.TD2:
        return [
            _FieldSpan(0, 2, 5, "issuing_country", "alpha"),
            _FieldSpan(0, 5, 36, "names", "alpha"),
            _FieldSpan(1, 9, 10, "document_number_check", "digit"),
            _FieldSpan(1, 10, 13, "nationality", "alpha"),
            _FieldSpan(1, 13, 19, "birth_date", "digit"),
            _FieldSpan(1, 19, 20, "birth_date_check", "digit"),
            _FieldSpan(1, 21, 27, "expiry_date", "digit"),
            _FieldSpan(1, 27, 28, "expiry_date_check", "digit"),
            _FieldSpan(1, 35, 36, "composite_check", "digit"),
        ]

    if fmt == MRZFormat.TD3:
        spans = [
            _FieldSpan(0, 2, 5, "issuing_country", "alpha"),
            _FieldSpan(0, 5, 44, "names", "alpha"),
            _FieldSpan(1, 9, 10, "document_number_check", "digit"),
            _FieldSpan(1, 10, 13, "nationality", "alpha"),
            _FieldSpan(1, 13, 19, "birth_date", "digit"),
            _FieldSpan(1, 19, 20, "birth_date_check", "digit"),
            _FieldSpan(1, 21, 27, "expiry_date", "digit"),
            _FieldSpan(1, 27, 28, "expiry_date_check", "digit"),
            _FieldSpan(1, 43, 44, "composite_check", "digit"),
        ]
        if not (set(lines[1][28:42]) <= {"<"} and lines[1][42] == "<"):
            spans.append(_FieldSpan(1, 42, 43, "optional_data_check", "digit"))
        return spans

    return []


def _checksum_spans(fmt: MRZFormat, lines: list[str]) -> list[_ChecksumSpan]:
    if fmt == MRZFormat.TD1:
        spans = [
            _ChecksumSpan(1, 0, 6, 6, "birth_date", is_date=True),
            _ChecksumSpan(1, 8, 14, 14, "expiry_date", is_date=True),
        ]
        if lines[0][14] != "<":
            spans.insert(0, _ChecksumSpan(0, 5, 14, 14, "document_number"))
        return spans

    if fmt == MRZFormat.TD2:
        return [
            _ChecksumSpan(1, 0, 9, 9, "document_number"),
            _ChecksumSpan(1, 13, 19, 19, "birth_date", is_date=True),
            _ChecksumSpan(1, 21, 27, 27, "expiry_date", is_date=True),
        ]

    if fmt == MRZFormat.TD3:
        return [
            _ChecksumSpan(1, 0, 9, 9, "document_number"),
            _ChecksumSpan(1, 13, 19, 19, "birth_date", is_date=True),
            _ChecksumSpan(1, 21, 27, 27, "expiry_date", is_date=True),
            _ChecksumSpan(1, 28, 42, 42, "optional_data", allow_filler_when_empty=True),
        ]

    return []


def _composite_passes(lines: list[str], fmt: MRZFormat) -> bool:
    """Evaluate the ICAO composite check digit for `lines`."""
    if fmt == MRZFormat.TD1:
        l1, l2, _ = lines
        return verify_check_digit(l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29], l2[29])
    if fmt == MRZFormat.TD2:
        l2 = lines[1]
        return verify_check_digit(l2[0:10] + l2[13:20] + l2[21:35], l2[35])
    if fmt == MRZFormat.TD3:
        l2 = lines[1]
        return verify_check_digit(l2[0:10] + l2[13:20] + l2[21:43], l2[43])
    return False


def _try_unique_checksum_repair(
    grid: list[list[str]],
    fmt: MRZFormat,
    span: _ChecksumSpan,
) -> tuple[int, str, str] | None:
    """Return (char_idx, old_char, new_char) if a unique 1-char OCR fix passes checksum."""
    line_chars = grid[span.line_idx]
    data = "".join(line_chars[span.start : span.end])
    chk = line_chars[span.check_idx]
    if verify_check_digit(data, chk, allow_filler_when_empty=span.allow_filler_when_empty):
        if not span.is_date or is_valid_calendar_yymmdd(data):
            return None

    candidates: list[tuple[int, str, str, bool]] = []
    # Test single-char substitutions across the data positions and the check digit.
    positions = list(range(span.start, span.end)) + [span.check_idx]
    for pos in positions:
        orig = line_chars[pos]
        for alt in OCR_CONFUSIONS.get(orig, ()):
            if pos == span.check_idx and not alt.isdigit():
                continue
            if span.is_date and not alt.isdigit():
                continue
            line_chars[pos] = alt
            cand_data = "".join(line_chars[span.start : span.end])
            cand_chk = line_chars[span.check_idx]
            ok = verify_check_digit(
                cand_data, cand_chk, allow_filler_when_empty=span.allow_filler_when_empty
            )
            if ok and (not span.is_date or is_valid_calendar_yymmdd(cand_data)):
                comp_ok = _composite_passes(["".join(r) for r in grid], fmt)
                candidates.append((pos, orig, alt, comp_ok))
            line_chars[pos] = orig

    # Prefer a unique candidate that also satisfies the composite check digit.
    comp_matches = [c for c in candidates if c[3]]
    if len(comp_matches) == 1:
        return comp_matches[0][:3]
    if len(candidates) == 1:
        return candidates[0][:3]
    return None


def correct_mrz_lines(
    raw_lines: list[str],
    mrz_format: MRZFormat,
) -> tuple[list[str], list[CorrectionRecord]]:
    """Apply constrained OCR corrections, returning (corrected_lines, correction_history)."""
    if mrz_format == MRZFormat.UNKNOWN:
        return list(raw_lines), []

    grid = [list(line) for line in raw_lines]
    corrections: list[CorrectionRecord] = []

    # Step 1: Deterministic field-typed OCR normalization.
    for span in _typed_spans(mrz_format, raw_lines):
        mapping = ALPHA_TO_DIGIT if span.kind == "digit" else DIGIT_TO_ALPHA
        reason = f"ocr_{span.kind}_field_normalization"
        row = grid[span.line_idx]
        for pos in range(span.start, span.end):
            ch = row[pos]
            if ch in mapping:
                fixed = mapping[ch]
                row[pos] = fixed
                corrections.append(
                    CorrectionRecord(
                        line_index=span.line_idx,
                        char_index=pos,
                        field=span.name,
                        raw_char=ch,
                        corrected_char=fixed,
                        reason=reason,
                    )
                )

    # Step 2: Checksum-guided unique single-character OCR repair.
    current_lines = ["".join(r) for r in grid]
    for cspan in _checksum_spans(mrz_format, current_lines):
        repair = _try_unique_checksum_repair(grid, mrz_format, cspan)
        if repair is not None:
            pos, old_ch, new_ch = repair
            grid[cspan.line_idx][pos] = new_ch
            corrections.append(
                CorrectionRecord(
                    line_index=cspan.line_idx,
                    char_index=pos,
                    field=cspan.name,
                    raw_char=old_ch,
                    corrected_char=new_ch,
                    reason="unique_checksum_guided_ocr_repair",
                )
            )

    return ["".join(r) for r in grid], corrections
