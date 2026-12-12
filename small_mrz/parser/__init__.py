"""Standalone deterministic ICAO 9303 MRZ parser package."""

from small_mrz.parser.formats import FORMAT_SPECS, detect_format, extract_fields, parse_names
from small_mrz.parser.models import (
    CorrectionRecord,
    MRZFields,
    MRZFormat,
    MRZParseResult,
    ValidationReport,
)
from small_mrz.parser.mrz_parser import parse_mrz

__all__ = [
    "CorrectionRecord",
    "FORMAT_SPECS",
    "MRZFields",
    "MRZFormat",
    "MRZParseResult",
    "ValidationReport",
    "detect_format",
    "extract_fields",
    "parse_mrz",
    "parse_names",
]
