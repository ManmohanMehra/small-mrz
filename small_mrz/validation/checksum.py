"""ICAO 9303 check-digit calculation and verification."""

from __future__ import annotations

WEIGHTS = (7, 3, 1)


def char_value(ch: str) -> int:
    """Return ICAO 9303 numeric weight value for a single MRZ character.

    Mapping: '0'-'9' -> 0-9, 'A'-'Z' -> 10-35, '<' -> 0.
    """
    if ch == "<":
        return 0
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    if "A" <= ch <= "Z":
        return ord(ch) - ord("A") + 10
    raise ValueError(f"Invalid MRZ character for checksum: {ch!r}")


def compute_check_digit(data: str) -> str:
    """Compute the single-digit ICAO 9303 check digit ('0'-'9') for `data`."""
    total = 0
    for idx, ch in enumerate(data):
        total += char_value(ch) * WEIGHTS[idx % 3]
    return str(total % 10)


def verify_check_digit(
    data: str,
    check_char: str,
    *,
    allow_filler_when_empty: bool = False,
) -> bool:
    """Verify an ICAO 9303 check digit against `data`.

    For TD3 optional data (line 2, pos 28-42), ICAO 9303 allows '<' as the
    check digit when the optional field consists solely of '<' fillers.
    """
    if allow_filler_when_empty and set(data) <= {"<"} and check_char in ("<", "0"):
        return True
    if len(check_char) != 1 or not ("0" <= check_char <= "9"):
        return False
    try:
        return compute_check_digit(data) == check_char
    except ValueError:
        return False
