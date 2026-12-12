"""Standalone Gradio demo for small-mrz (ready for Hugging Face Spaces Gradio SDK).

Deploy to a free CPU Gradio Hugging Face Space:
  1. Upload this file as `app.py`
  2. Upload `demo/requirements-gradio.txt` as `requirements.txt`
  3. Optionally upload `docs/samples/*.jpg` into a `samples/` folder for clickable examples
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, ImageDraw, ImageOps

try:
    import spaces

    _maybe_gpu = spaces.GPU
except ImportError:  # Local runs outside Hugging Face ZeroGPU

    def _maybe_gpu(fn):  # type: ignore[misc]
        return fn


from small_mrz import create_pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
_SAMPLE_DIRS = (Path("samples"), Path("docs/samples"), ROOT_DIR / "docs/samples")
_SAMPLE_FILES = (
    "specimen_td3_valid.jpg",
    "specimen_td1_valid.jpg",
    "specimen_td1_invalid.jpg",
    "specimen_non_mrz.jpg",
)

_PIPELINE = create_pipeline()


def _find_examples() -> list[list[str]]:
    for base in _SAMPLE_DIRS:
        found = [str(base / name) for name in _SAMPLE_FILES if (base / name).is_file()]
        if found:
            return [[p] for p in found]
    return []


def _draw_boxes(image: Image.Image, regions: list[dict[str, Any]]) -> Image.Image:
    annotated = ImageOps.exif_transpose(image).convert("RGB")
    draw = ImageDraw.Draw(annotated)
    for idx, reg in enumerate(regions, start=1):
        bbox = reg.get("detection", {}).get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = bbox
        color = (22, 163, 74) if reg.get("valid") else (220, 38, 38)
        lw = max(3, int(round(annotated.width / 250)))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        conf = reg.get("detection", {}).get("confidence", 0.0)
        label = f"MRZ #{idx} ({conf:.2f})"
        draw.rectangle([x1, max(0, y1 - 24), x1 + len(label) * 9 + 12, y1], fill=color)
        draw.text((x1 + 6, max(2, y1 - 20)), label, fill=(255, 255, 255))
    return annotated


def _format_summary(result: dict[str, Any]) -> str:
    ms = result.get("timings_ms", {}).get("total_ms", 0.0)
    if not result.get("mrz_detected"):
        return f"### No MRZ Detected\n- **CPU Latency:** `{ms:.1f} ms`\n- Document appears to be a non-MRZ card."

    reg = result.get("primary_mrz") or {}
    valid = bool(reg.get("valid"))
    fmt = reg.get("mrz_format", "UNKNOWN")
    badge = "VALID ICAO 9303" if valid else "INVALID / CHECKSUM FAILED"
    lines = [
        f"### {badge} (`{fmt}`)",
        f"- **CPU Latency:** `{ms:.1f} ms`",
        f"- **Raw OCR Lines:**",
        "```text",
        *reg.get("recognition", {}).get("raw_lines", []),
        "```",
    ]
    fields = reg.get("fields") or {}
    if fields:
        lines.append("#### Extracted Fields")
        lines.append("| Field | Value |")
        lines.append("|---|---|")
        for key in (
            "document_type",
            "issuing_country",
            "surname",
            "given_names",
            "document_number",
            "nationality",
            "birth_date",
            "sex",
            "expiry_date",
        ):
            if fields.get(key):
                lines.append(f"| `{key}` | `{fields[key]}` |")

    checksums = reg.get("validation", {}).get("checksums") or {}
    if checksums:
        cs_str = ", ".join(f"`{k}`: {'PASS' if ok else 'FAIL'}" for k, ok in checksums.items())
        lines.append(f"\n**Checksums:** {cs_str}")

    errors = reg.get("validation", {}).get("errors") or []
    if errors:
        lines.append("\n**Validation Errors:**")
        for err in errors:
            lines.append(f"- {err}")

    return "\n".join(lines)


@_maybe_gpu
def run_mrz(image: Image.Image | None, conf_threshold: float) -> tuple[Image.Image | None, str, dict[str, Any]]:
    if image is None:
        return None, "Upload a passport/ID image or click a specimen example below.", {}

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=95)
    result = _PIPELINE.process(buf.getvalue(), conf_threshold=conf_threshold).to_dict()
    annotated = _draw_boxes(image, result.get("regions", []))
    return annotated, _format_summary(result), result


with gr.Blocks(title="small-mrz — CPU ONNX MRZ Extractor") as demo:
    gr.Markdown(
        "# small-mrz — Lightweight CPU-First MRZ Extractor\n"
        "YOLO11n ONNX detector (`10.0 MB`) + CRNN+BiLSTM+CTC ONNX recognizer (`5.9 MB`) + deterministic **ICAO 9303** validation (~40 ms on CPU, zero PyTorch at runtime).\n\n"
        "[GitHub](https://github.com/ManmohanMehra/small-mrz) · [PyPI (`pip install small-mrz`)](https://pypi.org/project/small-mrz/)"
    )

    with gr.Row():
        with gr.Column(scale=1):
            inp_img = gr.Image(type="pil", label="Upload Passport / ID Image")
            conf_slider = gr.Slider(0.10, 0.90, value=0.25, step=0.05, label="Detector Confidence Threshold")
            run_btn = gr.Button("Extract MRZ", variant="primary")
        with gr.Column(scale=1):
            out_img = gr.Image(type="pil", label="Detected MRZ Region")
            out_md = gr.Markdown(label="Validation Summary")

    with gr.Accordion("Full JSON Output", open=False):
        out_json = gr.JSON(label="Structured Pipeline Response")

    examples = _find_examples()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=[inp_img],
            label="Public Official Specimen Documents (Wikimedia Commons)",
        )

    run_btn.click(fn=run_mrz, inputs=[inp_img, conf_slider], outputs=[out_img, out_md, out_json])
    inp_img.change(fn=run_mrz, inputs=[inp_img, conf_slider], outputs=[out_img, out_md, out_json])


if __name__ == "__main__":
    demo.launch()
