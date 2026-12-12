"""Unit tests for date parsing, logical date validation, and traceable OCR correction."""

from __future__ import annotations

from datetime import date

from small_mrz.parser import MRZFormat, parse_mrz
from small_mrz.validation.dates import (
    is_valid_calendar_yymmdd,
    parse_birth_date,
    parse_expiry_date,
    validate_date_logic,
)

REF_DATE = date(2026, 12, 6)

# Official ICAO 9303 Part 4 TD3 specimen
ICAO_TD3 = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
]


def test_date_century_resolution_and_leap_years() -> None:
    assert parse_birth_date("740812", reference_date=REF_DATE) == date(1974, 8, 12)
    assert parse_birth_date("050228", reference_date=REF_DATE) == date(2005, 2, 28)
    assert parse_birth_date("270101", reference_date=REF_DATE) == date(1927, 1, 1)

    assert parse_expiry_date("301231", reference_date=REF_DATE) == date(2030, 12, 31)
    assert parse_expiry_date("120415", reference_date=REF_DATE) == date(2012, 4, 15)

    assert is_valid_calendar_yymmdd("240229") is True  # 2024 leap year
    assert is_valid_calendar_yymmdd("230229") is False  # 2023 non-leap year
    assert is_valid_calendar_yymmdd("991332") is False


def test_validate_date_logic_catches_expiry_before_birth() -> None:
    errs = validate_date_logic(date(2000, 5, 1), date(1999, 5, 1), reference_date=REF_DATE)
    assert any("after birth date" in e for e in errs)


def test_typed_ocr_correction_preserves_raw_and_records_history() -> None:
    # Corrupt country code ('UT0' -> 'UTO'), name ('ER1KSS0N'), and birth date ('74O8I2').
    corrupted = [
        "P<UT0ER1KSS0N<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
        "L898902C36UT074O8I22F12O4159ZE184226B<<<<<1O",
    ]
    res = parse_mrz(corrupted, apply_corrections=True, reference_date=REF_DATE)

    assert res.valid is True
    assert res.raw_lines == corrupted  # Raw output is never mutated
    assert res.corrected_lines == ICAO_TD3
    assert len(res.corrections) == 8
    assert {c.field for c in res.corrections} >= {
        "issuing_country",
        "names",
        "nationality",
        "birth_date",
        "expiry_date",
        "composite_check",
    }

    # With corrections disabled, validation must fail on the same corrupted input.
    res_raw = parse_mrz(corrupted, apply_corrections=False, reference_date=REF_DATE)
    assert res_raw.valid is False
    assert res_raw.corrections == []


def test_unique_checksum_guided_repair_on_document_number() -> None:
    # Corrupt '0' -> 'O' inside alphanumeric document number ('L8989O2C3' vs 'L898902C3').
    # Typed normalization does NOT touch alphanumeric doc_num, so checksum-guided repair handles it.
    corrupted = [
        ICAO_TD3[0],
        "L8989O2C36UTO7408122F1204159ZE184226B<<<<<10",
    ]
    res = parse_mrz(corrupted, apply_corrections=True, reference_date=REF_DATE)

    assert res.valid is True
    assert res.fields is not None
    assert res.fields.document_number == "L898902C3"
    assert len(res.corrections) == 1
    assert res.corrections[0].reason == "unique_checksum_guided_ocr_repair"
    assert res.corrections[0].raw_char == "O"
    assert res.corrections[0].corrected_char == "0"


def test_checksum_guided_repair_refuses_ambiguous_or_non_ocr_corruption() -> None:
    # Corrupt '9' -> '4' (not in OCR confusion table for '9'): should NOT fabricate a fix.
    corrupted = [
        ICAO_TD3[0],
        "L848902C36UTO7408122F1204159ZE184226B<<<<<10",
    ]
    res = parse_mrz(corrupted, apply_corrections=True, reference_date=REF_DATE)
    assert res.mrz_format == MRZFormat.TD3
    assert res.valid is False
    assert res.validation.checksums["document_number"] is False
    assert res.corrections == []
