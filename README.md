# small-mrz

[![PyPI](https://img.shields.io/pypi/v/small-mrz?color=blue)](https://pypi.org/project/small-mrz/)
[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-yellow)](https://huggingface.co/spaces/manuxe/small-mrz)
[![Rust Server](https://img.shields.io/badge/Rust%20Server-small--mrz--rs-orange)](https://github.com/ManmohanMehra/small-mrz-rs)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/ManmohanMehra/small-mrz/blob/main/LICENSE)

**Lightweight, CPU-first MRZ (Machine Readable Zone) detection, recognition, and deterministic ICAO 9303 validation in ~40 ms using ONNX Runtime.**

`small-mrz` replaces heavy multi-framework OCR stacks with two compact, independent ONNX models (`15.9 MB` total) and a deterministic Python parser/validator supporting **TD1** (ID cards, 3×30), **TD2** (travel documents, 2×36), and **TD3** (passports, 2×44). No PyTorch or Ultralytics is imported at runtime.

![small-mrz ONNX Runtime CPU Demo](https://raw.githubusercontent.com/ManmohanMehra/small-mrz/main/docs/assets/demo_preview.png)

---

## What is an MRZ?

The **Machine Readable Zone (MRZ)** is the 2–3 line monospaced text block at the bottom of passports, ID cards, and travel documents (e.g., `P<UTOERIKSSON<<ANNA<MARIA<<<...`). Defined by **ICAO Doc 9303** (printed in OCR-B), it lets border-control and check-in systems read structured identity fields without manual entry.

| Format | Typical Application | Layout |
|---|---|---|
| **TD1** | National ID cards, residence permits | 3 lines × 30 characters |
| **TD2** | Certain official travel documents | 2 lines × 36 characters |
| **TD3** | Passports | 2 lines × 44 characters |

Each line encodes fixed-position fields (document type, issuing country, name, document number, nationality, date of birth, sex, and expiry date), using `<` as a filler and field separator (`SURNAME<<GIVEN<NAMES`).

### How ICAO 9303 Check-Digit Validation Works
Specific fields (**document number**, **date of birth**, **expiry date**, and optional data on TD3) carry individual check digits, plus a **composite check digit** spanning multiple fields (fields like surname/given names and nationality do not have individual check digits):

1. Map characters to values: `0–9` → `0–9`, `A–Z` → `10–35`, `<` → `0`
2. Multiply by repeating weights **`7, 3, 1, 7, 3, 1, ...`**
3. Take **sum mod 10** — e.g., `520727`: `5×7 + 2×3 + 0×1 + 7×7 + 2×3 + 7×1 = 103` → check digit **`3`**

> Check-digit validation is an error-detection mechanism, not a guarantee of OCR accuracy or document authenticity — a passing check means the extracted characters satisfy ICAO 9303 checksum rules.

Real-world captures are often tilted, blurred, unevenly lit, or overlaid with security patterns, causing OCR confusions (`0`/`O`, `1`/`I`, `5`/`S`, `8`/`B`). `small-mrz` handles detection, deskew/segmentation, OCR, and deterministic ICAO 9303 validation on CPU in ~40 ms.

---

## Highlights

- **Fast CPU-only inference:** `~40–49 ms` mean end-to-end latency on CPU (`~20–24 FPS`).
- **Compact runtime footprint:** `10.0 MB` YOLO11n detector (`mrz_yolo11n.onnx`) + `5.9 MB` CRNN+BiLSTM+CTC recognizer (`mrz_crnn.onnx`), bundled in the PyPI wheel.
- **Zero false positives on non-MRZ documents:** `100.0%` negative specificity on non-MRZ inputs.
- **Deterministic ICAO 9303 validation:** Strict `7-3-1` check-digit verification, date/century validation, and traceable constrained OCR repairs that preserve `recognition.raw_lines` untouched alongside `corrected_lines`.
- **Ready to deploy:** Ships with CLI (`small-mrz`), Python API (`extract_mrz` / `MRZPipeline`), FastAPI server (`small_mrz.api.app`), Streamlit UI (`demo/app.py`), and `Dockerfile`. Need ~3.8× higher concurrent throughput (`~79 RPS`, `~20.7 ms` latency, `38%` less RAM)? See the companion Rust server: **[small-mrz-rs](https://github.com/ManmohanMehra/small-mrz-rs)** ([crates.io](https://crates.io/crates/small-mrz-rs)).

---

## Architecture

```mermaid
flowchart LR
    A[Input Image] --> B[Validate & EXIF Orient]
    B --> C[YOLO11n ONNX Detector<br/>10.0 MB]
    C --> D[Deskew & 2/3-Line<br/>Segmentation]
    D --> E[CRNN + BiLSTM + CTC<br/>ONNX Recognizer · 5.9 MB]
    E --> F[Deterministic ICAO 9303<br/>Parser & Checksum Validator]
    F --> G[Structured JSON<br/>Raw + Validated Fields]
```

---

## Performance (CPU · ONNX Runtime)

| Component | Metric | Result |
|---|---|---:|
| **Detector** (`mrz_yolo11n.onnx`, 10.0 MB) | Recall / Precision / AP@50 | `97.8%` / `98.3%` / `98.5%` |
| **Detector** (`mrz_yolo11n.onnx`) | Non-MRZ False-Positive Rate | `0.75%` |
| **Recognizer** (`mrz_crnn.onnx`, 5.9 MB) | CER / Exact-Line / Exact-MRZ | `0.34%` / `90.8%` / `88.0%` |
| **End-to-End Pipeline** (`CPUExecutionProvider`) | Non-MRZ Specificity / Mean Latency | `100.0%` / `~41–49 ms` (`~20–24 FPS`) |

---

## Quickstart

### Install from PyPI (CPU-only, bundled ONNX models)
```bash
pip install small-mrz          # or: uv add small-mrz
# Optional extras:
pip install "small-mrz[api]"   # FastAPI + Uvicorn server
pip install "small-mrz[demo]"  # Streamlit interactive UI
```

### Local Development
```bash
git clone https://github.com/ManmohanMehra/small-mrz.git
cd small-mrz
uv sync
```

### 1. CLI (Single Image → JSON)
```bash
small-mrz docs/samples/specimen_td3_valid.jpg
# Or via uv in a cloned repo:
uv run small-mrz docs/samples/specimen_td3_valid.jpg
```

### 2. Python API
```python
from small_mrz import extract_mrz

result = extract_mrz("docs/samples/specimen_td3_valid.jpg")
print(result["valid"], result["primary_mrz"]["fields"])
```

### 3. FastAPI REST Server
```bash
uv run uvicorn small_mrz.api.app:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — liveness & loaded model check
- `POST /v1/mrz` — multipart file upload (`file=@passport.jpg`) returning structured JSON

```bash
curl -X POST "http://127.0.0.1:8000/v1/mrz" \
  -F "file=@docs/samples/specimen_td3_valid.jpg"
```

### 4. Interactive Streamlit Demo
Runs standalone in-process on CPU (includes sample specimen documents under `docs/samples/`):
```bash
uv run streamlit run demo/app.py
```

### 5. Docker
```bash
docker build -t small-mrz .
docker run -p 8000:8000 small-mrz
```

---

## Project Structure

```text
small-mrz/
├── main.py                      # Single-image CLI entrypoint
├── models/
│   ├── detector/mrz_yolo11n.onnx
│   └── recognizer/mrz_crnn.onnx
├── small_mrz/                   # Installable Python package (ONNX models bundled in wheel)
│   ├── __init__.py              # Public API: extract_mrz(), create_pipeline(), MRZPipeline
│   ├── cli.py                   # `small-mrz` console script
│   ├── api/app.py               # FastAPI service (/health, /v1/mrz)
│   ├── detector/                # YOLO11n ONNX detector & post-processing
│   ├── preprocessing/           # Rectification, deskew, and 2/3-line segmentation
│   ├── recognition/             # CRNN+BiLSTM+CTC ONNX recognizer & synthetic data generator
│   ├── parser/                  # TD1 / TD2 / TD3 deterministic parser
│   ├── validation/              # ICAO 9303 check digits, date logic, traceable OCR repair
│   └── pipeline/                # End-to-end MRZPipeline & image validation
├── demo/                        # Standalone & HF Spaces-ready Streamlit UI
├── docs/                        # Specimen samples & demo preview
├── scripts/                     # Training, evaluation, and API benchmarking scripts
├── tests/                       # Unit & API integration tests
├── Dockerfile
└── pyproject.toml
```

---

## Testing

```bash
uv run pytest -v
```

---

## License

MIT License — see [LICENSE](https://github.com/ManmohanMehra/small-mrz/blob/main/LICENSE).
