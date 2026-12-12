"""ICAO 9303 format detection, field slicing, and name parsing for TD1, TD2, TD3."""

from __future__ import annotations

from datetime import date

from small_mrz.parser.models import FORMAT_SPECS, MRZFields, MRZFormat
from small_mrz.validation.dates import parse_birth_date, parse_expiry_date


def detect_format(lines: list[str]) -> MRZFormat:
    """Detect MRZ format from line count and uniform line lengths."""
    if not lines:
        return MRZFormat.UNKNOWN
    line_count = len(lines)
    lengths = {len(line) for line in lines}
    if len(lengths) != 1:
        return MRZFormat.UNKNOWN
    line_len = next(iter(lengths))
    for fmt, (expected_count, expected_len) in FORMAT_SPECS.items():
        if line_count == expected_count and line_len == expected_len:
            return fmt
    return MRZFormat.UNKNOWN


def parse_names(name_field: str) -> tuple[str, str]:
    """Split ICAO name field (`SURNAME<<GIVEN<NAMES<<<`) into (surname, given_names)."""
    parts = name_field.split("<<", 1)
    surname = " ".join(tok for tok in parts[0].split("<") if tok)
    given_raw = parts[1] if len(parts) > 1 else ""
    given_names = " ".join(tok for tok in given_raw.split("<") if tok)
    return surname, given_names


def _clean_field(raw: str) -> str:
    """Strip trailing MRZ filler characters `<`."""
    return raw.rstrip("<")


def extract_td1(lines: list[str], reference_date: date | None = None) -> MRZFields:
    """Parse TD1 (3 x 30) fields, including extended document number if check == '<'."""
    l1, l2, l3 = lines
    doc_num_raw = l1[5:14]
    doc_num_chk = l1[14]
    opt1_raw = l1[15:30]

    # ICAO 9303 Part 5: when document number exceeds 9 chars, pos 14 is '<' and
    # the remaining digits + check digit spill into optional_data_1 before '<'.
    if doc_num_chk == "<" and "<" in opt1_raw:
        ext_part, opt1_rest = opt1_raw.split("<", 1)
        if len(ext_part) >= 2:
            doc_num = _clean_field(doc_num_raw + ext_part[:-1])
            doc_num_chk = ext_part[-1]
            opt1_clean = _clean_field(opt1_rest)
        else:
            doc_num = _clean_field(doc_num_raw)
            opt1_clean = _clean_field(opt1_raw)
    else:
        doc_num = _clean_field(doc_num_raw)
        opt1_clean = _clean_field(opt1_raw)

    surname, given_names = parse_names(l3)
    birth_raw = l2[0:6]
    expiry_raw = l2[8:14]
    birth_dt = parse_birth_date(birth_raw, reference_date=reference_date)
    expiry_dt = parse_expiry_date(expiry_raw, reference_date=reference_date)

    return MRZFields(
        document_type=_clean_field(l1[0:2]),
        issuing_country=_clean_field(l1[2:5]),
        surname=surname,
        given_names=given_names,
        document_number=doc_num,
        document_number_check=doc_num_chk,
        nationality=_clean_field(l2[15:18]),
        birth_date_raw=birth_raw,
        birth_date=birth_dt.isoformat() if birth_dt else None,
        birth_date_check=l2[6],
        sex=l2[7],
        expiry_date_raw=expiry_raw,
        expiry_date=expiry_dt.isoformat() if expiry_dt else None,
        expiry_date_check=l2[14],
        optional_data_1=opt1_clean,
        optional_data_2=_clean_field(l2[18:29]),
        optional_data_check=None,
        composite_check=l2[29],
    )


def extract_td2(lines: list[str], reference_date: date | None = None) -> MRZFields:
    """Parse TD2 (2 x 36) fields."""
    l1, l2 = lines
    surname, given_names = parse_names(l1[5:36])
    birth_raw = l2[13:19]
    expiry_raw = l2[21:27]
    birth_dt = parse_birth_date(birth_raw, reference_date=reference_date)
    expiry_dt = parse_expiry_date(expiry_raw, reference_date=reference_date)

    return MRZFields(
        document_type=_clean_field(l1[0:2]),
        issuing_country=_clean_field(l1[2:5]),
        surname=surname,
        given_names=given_names,
        document_number=_clean_field(l2[0:9]),
        document_number_check=l2[9],
        nationality=_clean_field(l2[10:13]),
        birth_date_raw=birth_raw,
        birth_date=birth_dt.isoformat() if birth_dt else None,
        birth_date_check=l2[19],
        sex=l2[20],
        expiry_date_raw=expiry_raw,
        expiry_date=expiry_dt.isoformat() if expiry_dt else None,
        expiry_date_check=l2[27],
        optional_data_1=_clean_field(l2[28:35]),
        optional_data_2="",
        optional_data_check=None,
        composite_check=l2[35],
    )


def extract_td3(lines: list[str], reference_date: date | None = None) -> MRZFields:
    """Parse TD3 (2 x 44) passport fields."""
    l1, l2 = lines
    surname, given_names = parse_names(l1[5:44])
    birth_raw = l2[13:19]
    expiry_raw = l2[21:27]
    birth_dt = parse_birth_date(birth_raw, reference_date=reference_date)
    expiry_dt = parse_expiry_date(expiry_raw, reference_date=reference_date)

    return MRZFields(
        document_type=_clean_field(l1[0:2]),
        issuing_country=_clean_field(l1[2:5]),
        surname=surname,
        given_names=given_names,
        document_number=_clean_field(l2[0:9]),
        document_number_check=l2[9],
        nationality=_clean_field(l2[10:13]),
        birth_date_raw=birth_raw,
        birth_date=birth_dt.isoformat() if birth_dt else None,
        birth_date_check=l2[19],
        sex=l2[20],
        expiry_date_raw=expiry_raw,
        expiry_date=expiry_dt.isoformat() if expiry_dt else None,
        expiry_date_check=l2[27],
        optional_data_1=_clean_field(l2[28:42]),
        optional_data_2="",
        optional_data_check=l2[42],
        composite_check=l2[43],
    )


def extract_fields(
    lines: list[str],
    mrz_format: MRZFormat,
    reference_date: date | None = None,
) -> MRZFields | None:
    """Dispatch field extraction for a detected MRZ format."""
    if mrz_format == MRZFormat.TD1:
        return extract_td1(lines, reference_date=reference_date)
    if mrz_format == MRZFormat.TD2:
        return extract_td2(lines, reference_date=reference_date)
    if mrz_format == MRZFormat.TD3:
        return extract_td3(lines, reference_date=reference_date)
    return None
