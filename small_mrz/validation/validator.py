"""Structural, ICAO 9303 checksum, and logical validation for parsed MRZ lines."""

from __future__ import annotations

import re
from datetime import date

from small_mrz.parser.models import FORMAT_SPECS, MRZFields, MRZFormat, ValidationReport
from small_mrz.validation.checksum import verify_check_digit
from small_mrz.validation.dates import parse_birth_date, parse_expiry_date, validate_date_logic

_ALLOWED_MRZ_RE = re.compile(r"^[A-Z0-9<]+$")
_COUNTRY_CODE_RE = re.compile(r"^[A-Z<]{3}$")
_VALID_SEX = {"M", "F", "<"}


def validate_structure(lines: list[str], mrz_format: MRZFormat) -> list[str]:
    """Check line count, exact line lengths, and allowed ICAO alphabet (A-Z, 0-9, '<')."""
    errors: list[str] = []
    if mrz_format not in FORMAT_SPECS:
        return [f"Unsupported or unrecognized MRZ geometry ({len(lines)} lines, lengths {[len(x) for x in lines]})."]

    expected_count, expected_len = FORMAT_SPECS[mrz_format]
    if len(lines) != expected_count:
        errors.append(f"Expected {expected_count} lines for {mrz_format.value}, got {len(lines)}.")
        return errors

    for idx, line in enumerate(lines):
        if len(line) != expected_len:
            errors.append(
                f"Line {idx + 1} length {len(line)} != expected {expected_len} for {mrz_format.value}."
            )
        if not _ALLOWED_MRZ_RE.match(line):
            bad = sorted({ch for ch in line if not ("A" <= ch <= "Z" or "0" <= ch <= "9" or ch == "<")})
            errors.append(f"Line {idx + 1} contains invalid MRZ characters: {bad}.")
    return errors


def validate_checksums(lines: list[str], mrz_format: MRZFormat) -> dict[str, bool]:
    """Evaluate all ICAO 9303 field check digits and the composite check digit."""
    if mrz_format == MRZFormat.TD1:
        l1, l2, _ = lines
        if l1[14] == "<" and "<" in l1[15:30]:
            ext_part = l1[15:30].split("<", 1)[0]
            doc_ok = (
                len(ext_part) >= 2
                and verify_check_digit(l1[5:14] + ext_part[:-1], ext_part[-1])
            )
        else:
            doc_ok = verify_check_digit(l1[5:14], l1[14])

        composite_data = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
        return {
            "document_number": doc_ok,
            "birth_date": verify_check_digit(l2[0:6], l2[6]),
            "expiry_date": verify_check_digit(l2[8:14], l2[14]),
            "composite": verify_check_digit(composite_data, l2[29]),
        }

    if mrz_format == MRZFormat.TD2:
        _, l2 = lines
        composite_data = l2[0:10] + l2[13:20] + l2[21:35]
        return {
            "document_number": verify_check_digit(l2[0:9], l2[9]),
            "birth_date": verify_check_digit(l2[13:19], l2[19]),
            "expiry_date": verify_check_digit(l2[21:27], l2[27]),
            "composite": verify_check_digit(composite_data, l2[35]),
        }

    if mrz_format == MRZFormat.TD3:
        _, l2 = lines
        composite_data = l2[0:10] + l2[13:20] + l2[21:43]
        return {
            "document_number": verify_check_digit(l2[0:9], l2[9]),
            "birth_date": verify_check_digit(l2[13:19], l2[19]),
            "expiry_date": verify_check_digit(l2[21:27], l2[27]),
            "optional_data": verify_check_digit(l2[28:42], l2[42], allow_filler_when_empty=True),
            "composite": verify_check_digit(composite_data, l2[43]),
        }

    return {}


def validate_logic(
    lines: list[str],
    mrz_format: MRZFormat,
    fields: MRZFields,
    reference_date: date | None = None,
) -> tuple[list[str], list[str]]:
    """Run semantic/logical validation checks; returns (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []

    if fields.sex not in _VALID_SEX:
        errors.append(f"Invalid sex code: {fields.sex!r} (expected 'M', 'F', or '<').")

    # Issuing country and nationality raw 3-char slices must contain only A-Z or '<'.
    if mrz_format == MRZFormat.TD1:
        raw_issuing, raw_nat = lines[0][2:5], lines[1][15:18]
    else:
        raw_issuing, raw_nat = lines[0][2:5], lines[1][10:13]

    if not _COUNTRY_CODE_RE.match(raw_issuing) or not fields.issuing_country:
        errors.append(f"Invalid issuing country code: {raw_issuing!r}.")
    if not _COUNTRY_CODE_RE.match(raw_nat) or not fields.nationality:
        errors.append(f"Invalid nationality code: {raw_nat!r}.")

    if not fields.document_type:
        errors.append("Missing document type.")
    if not fields.document_number:
        errors.append("Missing document number.")
    if not fields.surname:
        warnings.append("Empty surname field.")

    birth_dt = parse_birth_date(fields.birth_date_raw, reference_date=reference_date)
    expiry_dt = parse_expiry_date(fields.expiry_date_raw, reference_date=reference_date)
    errors.extend(validate_date_logic(birth_dt, expiry_dt, reference_date=reference_date))

    ref = reference_date or date.today()
    if expiry_dt is not None and expiry_dt < ref:
        warnings.append(f"Document expired on {expiry_dt.isoformat()}.")

    return errors, warnings


def validate_mrz(
    lines: list[str],
    mrz_format: MRZFormat,
    fields: MRZFields | None,
    reference_date: date | None = None,
) -> ValidationReport:
    """Run full structural, ICAO checksum, and logical validation."""
    report = ValidationReport()

    struct_errors = validate_structure(lines, mrz_format)
    report.structure_valid = len(struct_errors) == 0
    report.errors.extend(struct_errors)
    if not report.structure_valid or fields is None:
        return report

    report.checksums = validate_checksums(lines, mrz_format)
    report.all_checksums_valid = bool(report.checksums) and all(report.checksums.values())
    for name, passed in report.checksums.items():
        if not passed:
            report.errors.append(f"ICAO check digit failed for '{name}'.")

    logic_errors, logic_warnings = validate_logic(
        lines, mrz_format, fields, reference_date=reference_date
    )
    report.logical_valid = len(logic_errors) == 0
    report.errors.extend(logic_errors)
    report.warnings.extend(logic_warnings)
    return report
