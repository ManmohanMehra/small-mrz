"""Unit tests for ICAO 9303 check-digit calculation and verification."""

from __future__ import annotations

import pytest

from small_mrz.validation.checksum import char_value, compute_check_digit, verify_check_digit


@pytest.mark.parametrize(
    ("ch", "expected"),
    [
        ("<", 0),
        ("0", 0),
        ("9", 9),
        ("A", 10),
        ("Z", 35),
    ],
)
def test_char_value_mappings(ch: str, expected: int) -> None:
    assert char_value(ch) == expected


def test_char_value_rejects_invalid_character() -> None:
    with pytest.raises(ValueError):
        char_value("-")


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        # Official ICAO 9303 examples
        ("520727", "3"),
        ("AB2134<<<", "5"),
        ("L898902C3", "6"),
        ("740812", "2"),
        ("120415", "9"),
        ("ZE184226B<<<<<", "1"),
        ("<<<<<<<<<<<<<<", "0"),
    ],
)
def test_compute_check_digit_icao_vectors(data: str, expected: str) -> None:
    assert compute_check_digit(data) == expected
    assert verify_check_digit(data, expected) is True


def test_verify_check_digit_optional_filler_rule() -> None:
    empty_opt = "<" * 14
    assert verify_check_digit(empty_opt, "<", allow_filler_when_empty=True) is True
    assert verify_check_digit(empty_opt, "0", allow_filler_when_empty=True) is True
    assert verify_check_digit(empty_opt, "<", allow_filler_when_empty=False) is False
    assert verify_check_digit("A" + "<" * 13, "<", allow_filler_when_empty=True) is False
