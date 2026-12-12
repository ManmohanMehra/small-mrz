"""Unit tests for standalone TD1, TD2, and TD3 MRZ parsing and validation."""

from __future__ import annotations

import json
from datetime import date

from small_mrz.parser import MRZFormat, parse_mrz
from small_mrz.validation.checksum import compute_check_digit

REF_DATE = date(2026, 12, 6)

# Official ICAO 9303 specimens (Parts 4, 5, 6)
ICAO_TD1 = [
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
]

ICAO_TD2 = [
    "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<",
    "D231458907UTO7408122F1204159<<<<<<<6",
]

ICAO_TD3 = [
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
]


def test_parse_td1_official_specimen() -> None:
    res = parse_mrz(ICAO_TD1, reference_date=REF_DATE)
    assert res.valid is True
    assert res.mrz_format == MRZFormat.TD1
    assert res.fields is not None
    assert res.fields.document_type == "I"
    assert res.fields.issuing_country == "UTO"
    assert res.fields.document_number == "D23145890"
    assert res.fields.birth_date == "1974-08-12"
    assert res.fields.expiry_date == "2012-04-15"
    assert res.fields.sex == "F"
    assert res.fields.nationality == "UTO"
    assert res.fields.surname == "ERIKSSON"
    assert res.fields.given_names == "ANNA MARIA"
    assert res.validation.all_checksums_valid is True


def test_parse_td1_extended_document_number() -> None:
    # Build a valid TD1 with 12-char document number (9 chars + 3 extended + check digit).
    doc_full = "AB1234567890"
    doc_chk = compute_check_digit(doc_full)
    l1 = f"IDUTO{doc_full[:9]}<{doc_full[9:]}{doc_chk}<<" + "<" * 9
    assert len(l1) == 30
    birth_chk = compute_check_digit("900101")
    expiry_chk = compute_check_digit("300101")
    l2_body = f"900101{birth_chk}M300101{expiry_chk}UTO<<<<<<<<<<<"
    comp = compute_check_digit(l1[5:30] + l2_body[0:7] + l2_body[8:15] + l2_body[18:29])
    l2 = l2_body + comp
    l3 = "DOE<<JANE<<<<<<<<<<<<<<<<<<<<<"

    res = parse_mrz([l1, l2, l3], reference_date=REF_DATE)
    assert res.valid is True
    assert res.fields is not None
    assert res.fields.document_number == doc_full
    assert res.fields.document_number_check == doc_chk
    assert res.validation.checksums["document_number"] is True
    assert res.validation.checksums["composite"] is True


def test_parse_td2_official_specimen() -> None:
    res = parse_mrz(ICAO_TD2, reference_date=REF_DATE)
    assert res.valid is True
    assert res.mrz_format == MRZFormat.TD2
    assert res.fields is not None
    assert res.fields.document_type == "I"
    assert res.fields.issuing_country == "UTO"
    assert res.fields.document_number == "D23145890"
    assert res.fields.surname == "ERIKSSON"
    assert res.fields.given_names == "ANNA MARIA"
    assert res.fields.birth_date == "1974-08-12"
    assert res.fields.expiry_date == "2012-04-15"
    assert res.validation.all_checksums_valid is True


def test_parse_td3_official_specimen_and_json_output() -> None:
    raw_block = "\n".join(ICAO_TD3)
    res = parse_mrz(raw_block, reference_date=REF_DATE)

    assert res.valid is True
    assert res.mrz_format == MRZFormat.TD3
    assert res.fields is not None
    assert res.fields.document_type == "P"
    assert res.fields.document_number == "L898902C3"
    assert res.fields.optional_data_1 == "ZE184226B"
    assert res.validation.all_checksums_valid is True

    # Ensure structured JSON serialization succeeds cleanly.
    payload = res.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["valid"] is True
    assert decoded["mrz_format"] == "TD3"
    assert decoded["raw_lines"] == ICAO_TD3
    assert decoded["fields"]["surname"] == "ERIKSSON"


def test_parse_td3_empty_optional_data_with_filler_check_digit() -> None:
    l1 = "P<INDDOE<<JANE<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
    doc_raw = "Z1234567<"
    doc_chk = compute_check_digit(doc_raw)
    birth_chk = compute_check_digit("900101")
    expiry_chk = compute_check_digit("300101")
    l2_prefix = f"{doc_raw}{doc_chk}IND900101{birth_chk}F300101{expiry_chk}<<<<<<<<<<<<<<<"
    comp = compute_check_digit(l2_prefix[0:10] + l2_prefix[13:20] + l2_prefix[21:43])
    l2 = l2_prefix + comp

    res = parse_mrz([l1, l2], reference_date=REF_DATE)
    assert res.valid is True
    assert res.fields is not None
    assert res.fields.optional_data_1 == ""
    assert res.fields.optional_data_check == "<"
    assert res.validation.checksums["optional_data"] is True
    assert res.validation.checksums["composite"] is True


def test_parse_rejects_malformed_geometry_and_invalid_chars() -> None:
    bad_len = parse_mrz(["P<UTOSHORT", "L898902C36"], reference_date=REF_DATE)
    assert bad_len.valid is False
    assert bad_len.mrz_format == MRZFormat.UNKNOWN
    assert bad_len.fields is None
    assert bad_len.validation.structure_valid is False

    bad_char = parse_mrz(
        [
            "P<UTOERIKSSON<<ANNA$MARIA<<<<<<<<<<<<<<<<<<<",
            ICAO_TD3[1],
        ],
        reference_date=REF_DATE,
    )
    assert bad_char.valid is False
    assert bad_char.validation.structure_valid is False
    assert any("invalid MRZ characters" in e for e in bad_char.validation.errors)
