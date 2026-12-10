"""MRZ YYMMDD date parsing, century disambiguation, and logical date checks."""

from __future__ import annotations

from datetime import date


def _parse_yymmdd_with_century(raw: str, century: int) -> date | None:
    """Parse a 6-digit YYMMDD string using the given century (e.g. 1900 or 2000)."""
    if len(raw) != 6 or not raw.isdigit():
        return None
    yy = int(raw[0:2])
    mm = int(raw[2:4])
    dd = int(raw[4:6])
    try:
        return date(century + yy, mm, dd)
    except ValueError:
        return None


def parse_birth_date(raw: str, reference_date: date | None = None) -> date | None:
    """Parse an MRZ birth date (YYMMDD), resolving century so DOB is not in the future.

    Any 2-digit year <= reference_date.year % 100 maps to the 2000s (provided
    the resulting date is <= reference_date); otherwise it maps to the 1900s.
    """
    ref = reference_date or date.today()
    candidate_2000 = _parse_yymmdd_with_century(raw, 2000)
    if candidate_2000 is not None and candidate_2000 <= ref:
        return candidate_2000
    return _parse_yymmdd_with_century(raw, 1900)


def parse_expiry_date(raw: str, reference_date: date | None = None) -> date | None:
    """Parse an MRZ expiry date (YYMMDD) with a +/- 50-year sliding window.

    Uses the 2000s by default; shifts to 1900s only if > 50 years in the future
    (historical expired docs) or 2100s if > 50 years in the past.
    """
    ref = reference_date or date.today()
    base_century = (ref.year // 100) * 100
    candidates = [
        _parse_yymmdd_with_century(raw, base_century - 100),
        _parse_yymmdd_with_century(raw, base_century),
        _parse_yymmdd_with_century(raw, base_century + 100),
    ]
    valid = [c for c in candidates if c is not None]
    if not valid:
        return None
    return min(valid, key=lambda d: abs((d - ref).days))


def is_valid_calendar_yymmdd(raw: str) -> bool:
    """Check whether a 6-char YYMMDD string is a valid calendar date in 1900-2099."""
    return (
        _parse_yymmdd_with_century(raw, 2000) is not None
        or _parse_yymmdd_with_century(raw, 1900) is not None
    )


def validate_date_logic(
    birth: date | None,
    expiry: date | None,
    reference_date: date | None = None,
) -> list[str]:
    """Return logical date validation error messages (empty list when valid)."""
    ref = reference_date or date.today()
    errors: list[str] = []
    if birth is None:
        errors.append("Invalid birth date.")
    elif birth > ref:
        errors.append(f"Birth date {birth.isoformat()} is in the future.")

    if expiry is None:
        errors.append("Invalid expiry date.")

    if birth is not None and expiry is not None and expiry <= birth:
        errors.append(
            f"Expiry date {expiry.isoformat()} must be after birth date {birth.isoformat()}."
        )
    return errors
