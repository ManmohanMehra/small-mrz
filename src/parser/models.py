"""Structured data models for MRZ parsing, validation, and correction history."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class MRZFormat(str, Enum):
    """Supported ICAO 9303 MRZ formats."""

    TD1 = "TD1"  # 3 lines x 30 chars
    TD2 = "TD2"  # 2 lines x 36 chars
    TD3 = "TD3"  # 2 lines x 44 chars
    UNKNOWN = "UNKNOWN"


# Expected (line_count, line_length) per ICAO 9303 format.
FORMAT_SPECS: dict[MRZFormat, tuple[int, int]] = {
    MRZFormat.TD1: (3, 30),
    MRZFormat.TD2: (2, 36),
    MRZFormat.TD3: (2, 44),
}


@dataclass(frozen=True)
class CorrectionRecord:
    """Single traceable character correction applied during normalization/repair."""

    line_index: int
    char_index: int
    field: str
    raw_char: str
    corrected_char: str
    reason: str


@dataclass(frozen=True)
class MRZFields:
    """Parsed semantic fields extracted from an MRZ block."""

    document_type: str
    issuing_country: str
    surname: str
    given_names: str
    document_number: str
    document_number_check: str
    nationality: str
    birth_date_raw: str
    birth_date: str | None  # ISO YYYY-MM-DD when valid
    birth_date_check: str
    sex: str
    expiry_date_raw: str
    expiry_date: str | None  # ISO YYYY-MM-DD when valid
    expiry_date_check: str
    optional_data_1: str = ""
    optional_data_2: str = ""
    optional_data_check: str | None = None
    composite_check: str = ""


@dataclass
class ValidationReport:
    """Deterministic structural, checksum, and logical validation results."""

    structure_valid: bool = False
    checksums: dict[str, bool] = field(default_factory=dict)
    all_checksums_valid: bool = False
    logical_valid: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return self.structure_valid and self.all_checksums_valid and self.logical_valid


@dataclass
class MRZParseResult:
    """Complete MRZ parse result keeping raw and corrected outputs strictly separate."""

    mrz_format: MRZFormat
    raw_lines: list[str]
    corrected_lines: list[str]
    corrections: list[CorrectionRecord]
    fields: MRZFields | None
    validation: ValidationReport

    @property
    def valid(self) -> bool:
        return self.validation.is_valid

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean JSON-compatible dictionary."""
        return {
            "valid": self.valid,
            "mrz_format": self.mrz_format.value,
            "raw_lines": list(self.raw_lines),
            "corrected_lines": list(self.corrected_lines),
            "corrections": [asdict(c) for c in self.corrections],
            "fields": asdict(self.fields) if self.fields is not None else None,
            "validation": {
                "is_valid": self.validation.is_valid,
                "structure_valid": self.validation.structure_valid,
                "all_checksums_valid": self.validation.all_checksums_valid,
                "logical_valid": self.validation.logical_valid,
                "checksums": dict(self.validation.checksums),
                "errors": list(self.validation.errors),
                "warnings": list(self.validation.warnings),
            },
        }
