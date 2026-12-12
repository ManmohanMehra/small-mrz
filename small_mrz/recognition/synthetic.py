"""Synthetic ICAO 9303 MRZ string and degraded line-strip generator for recognizer training.

Used strictly for training augmentation/pretraining alongside real `train` crops;
never used in `val` or `test` evaluation (Engineering Principle #3).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from small_mrz.preprocessing.rectification import (
    DEFAULT_LINE_HEIGHT,
    DEFAULT_LINE_WIDTH,
    normalize_line_image,
)
from small_mrz.validation.checksum import compute_check_digit

_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_DIGITS = "0123456789"
_SAMPLE_COUNTRIES = (
    "IND", "USA", "GBR", "ARE", "DEU", "FRA", "CAN", "AUS", "SGP", "JPN",
    "KOR", "CHN", "PAK", "BGD", "NPL", "LKA", "PHL", "QAT", "SAU", "KWT",
    "OMN", "IRQ", "IRN", "EGY", "NGA", "ZAF", "KEN", "UGA", "BRA", "UTO",
)

# Candidate monospaced system fonts on macOS & Linux.
_FONT_CANDIDATES = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/Courier.ttc",
    "/Library/Fonts/Courier New Bold.ttf",
    "/Library/Fonts/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)
_AVAILABLE_FONTS = [p for p in _FONT_CANDIDATES if os.path.exists(p)]


def _rand_str(rng: random.Random, alphabet: str, length: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(length))


def _rand_yymmdd(rng: random.Random, year_lo: int = 0, year_hi: int = 99) -> str:
    yy = rng.randint(year_lo, year_hi)
    mm = rng.randint(1, 12)
    max_dd = 28 if mm == 2 else (30 if mm in (4, 6, 9, 11) else 31)
    dd = rng.randint(1, max_dd)
    return f"{yy:02d}{mm:02d}{dd:02d}"


def _rand_name_field(rng: random.Random, width: int) -> str:
    surname_parts = [_rand_str(rng, _ALPHA, rng.randint(3, 10))]
    if rng.random() < 0.2:
        surname_parts.append(_rand_str(rng, _ALPHA, rng.randint(3, 7)))
    given_parts = [_rand_str(rng, _ALPHA, rng.randint(3, 9)) for _ in range(rng.randint(1, 2))]
    raw = f"{'<'.join(surname_parts)}<<{'<'.join(given_parts)}"
    return raw[:width].ljust(width, "<")


def generate_valid_mrz_lines(rng: random.Random, fmt: str | None = None) -> list[str]:
    """Synthesize a checksum-valid TD1 (3x30), TD2 (2x36), or TD3 (2x44) MRZ line list."""
    chosen = fmt or rng.choices(["TD3", "TD1", "TD2"], weights=[0.65, 0.25, 0.10], k=1)[0]
    country = rng.choice(_SAMPLE_COUNTRIES)
    nat = country if rng.random() < 0.8 else rng.choice(_SAMPLE_COUNTRIES)
    dob = _rand_yymmdd(rng, 50, 99) if rng.random() < 0.6 else _rand_yymmdd(rng, 0, 22)
    exp = _rand_yymmdd(rng, 24, 38)
    dob_c = compute_check_digit(dob)
    exp_c = compute_check_digit(exp)
    sex = rng.choice(["M", "F", "<"])
    doc_num = (_rand_str(rng, _ALNUM, rng.randint(7, 9))).ljust(9, "<")
    doc_c = compute_check_digit(doc_num)

    if chosen == "TD1":
        dtype = rng.choice(["I<", "ID", "IL", "AC", "IR"])
        opt1 = (_rand_str(rng, _DIGITS, 15) if rng.random() < 0.4 else _rand_str(rng, _ALNUM, rng.randint(0, 12))).ljust(15, "<")
        opt2 = (_rand_str(rng, _ALNUM, rng.randint(0, 8))).ljust(11, "<")
        l1 = f"{dtype}{country}{doc_num}{doc_c}{opt1}"
        l2_body = f"{dob}{dob_c}{sex}{exp}{exp_c}{nat}{opt2}"
        comp = compute_check_digit(l1[5:30] + l2_body[0:7] + l2_body[8:15] + l2_body[18:29])
        l2 = l2_body + comp
        l3 = _rand_name_field(rng, 30)
        return [l1, l2, l3]

    if chosen == "TD2":
        dtype = rng.choice(["I<", "ID", "V<"])
        l1 = f"{dtype}{country}{_rand_name_field(rng, 31)}"
        opt = (_rand_str(rng, _ALNUM, rng.randint(0, 5))).ljust(7, "<")
        l2_body = f"{doc_num}{doc_c}{nat}{dob}{dob_c}{sex}{exp}{exp_c}{opt}"
        comp = compute_check_digit(l2_body[0:10] + l2_body[13:20] + l2_body[21:35])
        return [l1, l2_body + comp]

    # Default TD3 (2 x 44)
    dtype = rng.choice(["P<", "PO", "PA", "PM", "PD"])
    l1 = f"{dtype}{country}{_rand_name_field(rng, 39)}"
    if rng.random() < 0.55:
        opt = "<" * 14
        opt_c = rng.choice(["<", "0"])
    else:
        opt = (_rand_str(rng, _ALNUM, rng.randint(6, 14))).ljust(14, "<")
        opt_c = compute_check_digit(opt)
    l2_body = f"{doc_num}{doc_c}{nat}{dob}{dob_c}{sex}{exp}{exp_c}{opt}{opt_c}"
    comp = compute_check_digit(l2_body[0:10] + l2_body[13:20] + l2_body[21:43])
    return [l1, l2_body + comp]


def render_synthetic_line(text: str, rng: random.Random) -> np.ndarray:
    """Render a single MRZ line with realistic font, background, blur, glare, and JPEG noise."""
    font_size = rng.randint(24, 34)
    tracking = rng.uniform(0.0, 3.2)
    bg_val = rng.randint(185, 248)
    fg_val = rng.randint(10, 75)

    # Estimate canvas size generously around tracked monospaced glyphs.
    char_step = int(round(font_size * 0.62 + tracking))
    pad_x = rng.randint(6, 22)
    pad_y = rng.randint(4, 12)
    canvas_w = max(160, char_step * len(text) + pad_x * 2)
    canvas_h = font_size + pad_y * 2 + 8

    pil_img = Image.new("L", (canvas_w, canvas_h), color=bg_val)
    draw = ImageDraw.Draw(pil_img)

    if _AVAILABLE_FONTS:
        font_path = rng.choice(_AVAILABLE_FONTS)
        try:
            font = ImageFont.truetype(font_path, font_size)
        except OSError:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()

    # Draw character by character so horizontal tracking matches OCR-B monospaced pitch.
    x = float(pad_x)
    for ch in text:
        jx = x + rng.uniform(-0.3, 0.3)
        jy = float(pad_y) + rng.uniform(-0.5, 0.5)
        draw.text((jx, jy), ch, fill=fg_val, font=font)
        x += font_size * 0.60 + tracking

    arr = np.asarray(pil_img, dtype=np.float32)

    # 1. Subtle guilloche/security pattern + illumination gradient.
    if rng.random() < 0.7:
        xs = np.linspace(0.0, rng.uniform(3.0, 12.0), canvas_w, dtype=np.float32)
        wave = np.sin(xs)[None, :] * rng.uniform(3.0, 12.0)
        grad = np.linspace(rng.uniform(-18, 18), rng.uniform(-18, 18), canvas_w, dtype=np.float32)[None, :]
        arr = arr + wave + grad

    # 2. Localized specular glare spot.
    if rng.random() < 0.25:
        gx = rng.uniform(0.1, 0.9) * canvas_w
        gw = rng.uniform(0.06, 0.20) * canvas_w
        xs = np.arange(canvas_w, dtype=np.float32)[None, :]
        glare = np.exp(-0.5 * ((xs - gx) / max(1.0, gw)) ** 2) * rng.uniform(25.0, 65.0)
        arr = arr + glare

    # 3. Sensor Gaussian noise.
    noise_std = rng.uniform(1.5, 9.0)
    arr = arr + np.asarray([rng.gauss(0.0, 1.0) for _ in range(1)], dtype=np.float32)
    rng_np = np.random.default_rng(rng.getrandbits(32))
    arr = arr + rng_np.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
    img_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    # 4. Slight tilt / shear.
    if rng.random() < 0.5:
        ang = rng.uniform(-1.6, 1.6)
        mat = cv2.getRotationMatrix2D((canvas_w / 2.0, canvas_h / 2.0), ang, 1.0)
        img_u8 = cv2.warpAffine(
            img_u8, mat, (canvas_w, canvas_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    # 5. Defocus / low-res downscale blur + JPEG artifacts.
    if rng.random() < 0.45:
        k = rng.choice([3, 5])
        img_u8 = cv2.GaussianBlur(img_u8, (k, k), rng.uniform(0.5, 1.3))
    if rng.random() < 0.40:
        ok, enc = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 85)])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
            if dec is not None:
                img_u8 = dec

    return normalize_line_image(
        img_u8, target_height=DEFAULT_LINE_HEIGHT, target_width=DEFAULT_LINE_WIDTH
    )
