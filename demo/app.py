#!/usr/bin/env python3
"""Interactive Streamlit demo for small-mrz (standalone ONNX or FastAPI mode).

Run standalone (no FastAPI server needed — works directly on Hugging Face Spaces):
  uv run streamlit run demo/app.py

Or connect to a running FastAPI server (`uv run uvicorn small_mrz.api.app:app --port 8000`)
by switching Inference Mode to "FastAPI Server (HTTP)" in the sidebar.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
import sys
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SPLITS_DIR = ROOT_DIR / "data/splits"
CANONICAL_DIR = ROOT_DIR / "data/processed/canonical"
SPECIMEN_DIR = ROOT_DIR / "docs/samples"

BUILTIN_SPECIMENS = [
    ("Dutch Passport Specimen (Valid TD3)", "specimen_td3_valid.jpg"),
    ("German ID Card Specimen (Valid TD1)", "specimen_td1_valid.jpg"),
    ("Hungarian ID Specimen (Invalid Composite Checksum)", "specimen_td1_invalid.jpg"),
    ("UK Driving Licence Specimen (Non-MRZ)", "specimen_non_mrz.jpg"),
]


@st.cache_resource(show_spinner="Loading ONNX models...")
def load_local_pipeline() -> Any:
    """Load standalone CPU ONNX MRZPipeline for zero-ops local & HF Spaces inference."""
    from small_mrz.detector.detector import MRZDetector
    from small_mrz.pipeline.engine import MRZPipeline
    from small_mrz.recognition.recognizer import MRZRecognizer

    detector = MRZDetector(ROOT_DIR / "models/detector/mrz_yolo11n.onnx")
    recognizer = MRZRecognizer(ROOT_DIR / "models/recognizer/mrz_crnn.onnx")
    return MRZPipeline(detector=detector, recognizer=recognizer)


@st.cache_data(show_spinner=False)
def load_sample_catalog(splits_dir: Path = SPLITS_DIR) -> list[dict[str, str]]:
    """Load available test/val image metadata for quick one-click testing."""
    catalog: list[dict[str, str]] = []
    for split_name in ("test", "val"):
        csv_path = splits_dir / f"{split_name}.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                img_path = CANONICAL_DIR / row["canonical_rel_path"]
                if img_path.exists():
                    catalog.append(
                        {
                            "label": f"[{split_name}] {row['image_id']} — {row['folder']} ({row['expected_mrz_prior']})",
                            "path": str(img_path),
                            "split": split_name,
                            "folder": row["folder"],
                        }
                    )
    return catalog


def check_api_health(base_url: str) -> tuple[bool, dict[str, Any] | str]:
    """Query `GET /health` and return `(is_healthy, payload_or_error)`."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=3.0)
        if resp.status_code == 200:
            return True, resp.json()
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except Exception as exc:
        return False, str(exc)


def call_mrz_api(base_url: str, filename: str, payload: bytes) -> tuple[int, dict[str, Any]]:
    """Send image bytes to `POST /v1/mrz` and return `(status_code, json_body)`."""
    resp = httpx.post(
        f"{base_url.rstrip('/')}/v1/mrz",
        files={"file": (filename, payload, "image/jpeg")},
        timeout=30.0,
    )
    try:
        return resp.status_code, resp.json()
    except Exception:
        return resp.status_code, {"detail": resp.text}


def draw_detections(image_bytes: bytes, regions: list[dict[str, Any]]) -> tuple[Image.Image, list[Image.Image]]:
    """Draw detected MRZ bounding boxes on an EXIF-oriented image and extract crop previews."""
    with Image.open(io.BytesIO(image_bytes)) as pil_img:
        base = ImageOps.exif_transpose(pil_img).convert("RGB")

    annotated = base.copy()
    draw = ImageDraw.Draw(annotated)
    crops: list[Image.Image] = []

    for idx, reg in enumerate(regions, start=1):
        det = reg.get("detection", {})
        bbox = det.get("bbox_xyxy")
        conf = det.get("confidence", 0.0)
        if not bbox or len(bbox) != 4:
            continue

        x1, y1, x2, y2 = [float(v) for v in bbox]
        color = "#00C853" if reg.get("valid") else "#FF9100"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        draw.text((x1 + 4, max(0.0, y1 - 18)), f"MRZ #{idx} ({conf:.2f})", fill=color)

        cx1, cy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        cx2, cy2 = min(base.width, int(round(x2))), min(base.height, int(round(y2)))
        if cx2 > cx1 and cy2 > cy1:
            crops.append(base.crop((cx1, cy1, cx2, cy2)))

    return annotated, crops


def render_region_details(region: dict[str, Any], idx: int) -> None:
    """Render parsed fields, ICAO checksums, raw/corrected lines, and correction history."""
    fmt = region.get("mrz_format", "UNKNOWN")
    is_valid = region.get("valid", False)
    conf = region.get("recognition", {}).get("mean_confidence", 0.0)

    if is_valid:
        st.success(f"Region #{idx} — Valid **{fmt}** MRZ (rec conf: `{conf:.2%}`)")
    else:
        st.warning(f"Region #{idx} — Detected **{fmt}** MRZ, validation failed (rec conf: `{conf:.2%}`)")

    fields = region.get("fields")
    if fields:
        st.markdown("**Parsed Fields**")
        display_keys = [
            "document_type",
            "issuing_country",
            "surname",
            "given_names",
            "document_number",
            "nationality",
            "birth_date",
            "sex",
            "expiry_date",
            "optional_data_1",
        ]
        rows = [{"Field": k, "Value": fields.get(k) or ""} for k in display_keys]
        st.dataframe(rows, width="stretch", hide_index=True)

    validation = region.get("validation", {})
    checksums = validation.get("checksums", {})
    if checksums:
        st.markdown("**ICAO 9303 Checksums**")
        cols = st.columns(len(checksums))
        for col, (chk_name, passed) in zip(cols, checksums.items()):
            col.metric(chk_name, "PASS" if passed else "FAIL")

    for err in validation.get("errors", []):
        st.error(err)
    for warn in validation.get("warnings", []):
        st.info(warn)

    raw_lines = region.get("recognition", {}).get("raw_lines", [])
    corr_lines = region.get("corrected_lines", [])
    corrections = region.get("corrections", [])

    st.markdown("**Raw Recognition vs. Validated Output**")
    st.code("\n".join(raw_lines) if raw_lines else "(empty)", language="text")
    if corr_lines and corr_lines != raw_lines:
        st.caption("Corrected MRZ lines:")
        st.code("\n".join(corr_lines), language="text")

    if corrections:
        with st.expander(f"Traceable Corrections ({len(corrections)})"):
            st.dataframe(corrections, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="small-mrz API Tester", layout="wide")
    st.title("small-mrz — CPU-First ONNX MRZ Extractor")

    with st.sidebar:
        st.header("Inference Engine")
        backend = st.radio("Mode", ["Local ONNX (Standalone)", "FastAPI Server (HTTP)"])

        healthy = True
        api_url = "http://127.0.0.1:8000"
        if backend == "Local ONNX (Standalone)":
            st.success("Standalone ONNX (`mrz_yolo11n.onnx` + `mrz_crnn.onnx`)")
        else:
            api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000")
            healthy, health_info = check_api_health(api_url)
            if healthy and isinstance(health_info, dict):
                st.success(f"Connected (`{health_info.get('detector')}` + `{health_info.get('recognizer')}`)")
            else:
                st.error("API offline")
                st.caption("Start server:\n`uv run uvicorn small_mrz.api.app:app --port 8000`")
                st.caption(f"Detail: {health_info}")

        st.divider()
        st.header("Input Source")
        catalog = load_sample_catalog()
        source_options = ["Synthetic Specimens (Built-in)", "Upload image"]
        if catalog:
            source_options.append("Local dataset sample (val/test)")
        mode = st.radio("Choose image source", source_options)

        image_bytes: bytes | None = None
        image_name = "upload.jpg"

        if mode == "Synthetic Specimens (Built-in)":
            available = [
                (label, SPECIMEN_DIR / fname)
                for label, fname in BUILTIN_SPECIMENS
                if (SPECIMEN_DIR / fname).is_file()
            ]
            if available:
                chosen = st.selectbox("Select specimen card", options=[lbl for lbl, _ in available])
                sample_path = next(p for lbl, p in available if lbl == chosen)
                image_bytes = sample_path.read_bytes()
                image_name = sample_path.name
            else:
                st.warning("No built-in specimen images found under docs/samples/.")
        elif mode == "Upload image":
            uploaded = st.file_uploader(
                "Upload passport or ID image", type=["jpg", "jpeg", "png", "webp"]
            )
            if uploaded is not None:
                image_bytes = uploaded.getvalue()
                image_name = uploaded.name
        else:
            search = st.text_input("Filter samples (e.g. IND_PASSPORT, ARE_ID, img_00702)", value="")
            filtered = (
                [c for c in catalog if search.lower() in c["label"].lower()]
                if search.strip()
                else catalog
            )
            if filtered:
                selected_label = st.selectbox(
                    f"Select sample ({len(filtered)} matching)",
                    options=[c["label"] for c in filtered[:250]],
                )
                match = next(c for c in filtered if c["label"] == selected_label)
                sample_path = Path(match["path"])
                image_bytes = sample_path.read_bytes()
                image_name = sample_path.name
            else:
                st.info("No matching samples.")

    if image_bytes is None:
        st.info("Upload an image or pick a specimen card from the sidebar.")
        return

    if backend == "FastAPI Server (HTTP)":
        if not healthy:
            st.warning("Start the FastAPI server first (`uv run uvicorn small_mrz.api.app:app --port 8000`).")
            st.image(image_bytes, caption=image_name, width="stretch")
            return
        with st.spinner("Calling POST /v1/mrz..."):
            status_code, result = call_mrz_api(api_url, image_name, image_bytes)
        if status_code != 200:
            st.error(f"API returned HTTP {status_code}: {result.get('detail', result)}")
            return
    else:
        with st.spinner("Running ONNX MRZ pipeline..."):
            pipeline = load_local_pipeline()
            result = pipeline.process(image_bytes).to_dict()

    regions = result.get("regions", [])
    annotated_img, crop_imgs = draw_detections(image_bytes, regions)
    timings = result.get("timings_ms", {})
    img_info = result.get("image_info", {})

    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.subheader("Detection & Rectification Preview")
        st.image(annotated_img, caption=f"{image_name} ({img_info.get('width')}x{img_info.get('height')})", width="stretch")

        for idx, crop in enumerate(crop_imgs, start=1):
            st.image(crop, caption=f"Detected MRZ Crop #{idx}", width="stretch")

        st.caption(
            f"Blur score: `{img_info.get('blur_score')}` | Blurry: `{img_info.get('is_blurry')}` | "
            f"EXIF transposed: `{img_info.get('exif_transposed')}`"
        )

    with col_right:
        st.subheader("Extraction & Validation")
        m1, m2, m3 = st.columns(3)
        m1.metric("MRZ Detected", "Yes" if result.get("mrz_detected") else "No")
        m2.metric("ICAO Valid", "Yes" if result.get("valid") else "No")
        m3.metric("Total Latency", f"{timings.get('total_ms', 0.0):.1f} ms")

        if not regions:
            st.info("No MRZ region detected in this document.")
        else:
            for idx, reg in enumerate(regions, start=1):
                render_region_details(reg, idx)

        if timings:
            with st.expander("Stage Latency Breakdown (ms)"):
                st.json(timings)

        with st.expander("Raw JSON Response"):
            st.json(result)


if __name__ == "__main__":
    main()
