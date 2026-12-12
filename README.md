# small-mrz

[![PyPI](https://img.shields.io/pypi/v/small-mrz?color=blue)](https://pypi.org/project/small-mrz/)
[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-yellow)](https://huggingface.co/spaces/manuxe/small-mrz)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Lightweight, CPU-first MRZ (Machine Readable Zone) detection, recognition, and deterministic ICAO 9303 validation in ~40 ms using ONNX Runtime.**

`small-mrz` replaces heavy multi-framework OCR stacks (e.g., PaddleOCR) with two compact, independent ONNX models (`15.9 MB` total) and a deterministic Python parser/validator supporting **TD1** (ID cards, 3x30), **TD2** (travel documents, 2x36), and **TD3** (passports, 2x44). No PyTorch or Ultralytics is imported at runtime.

![small-mrz ONNX Runtime CPU Demo](docs/assets/demo_preview.png)

---

## Highlights

- **Fast CPU-only inference:** `~40.5 ms` mean end-to-end latency on CPU (`~24–25 FPS`, `21–24 RPS` over FastAPI HTTP).
- **Compact runtime footprint:** `10.0 MB` YOLO11n detector (`mrz_yolo11n.onnx`) + `5.9 MB` CRNN+BiLSTM+CTC recognizer (`mrz_crnn.onnx`).
- **Zero false positives on non-MRZ documents:** `100.00%` negative specificity on internal validation/test splits and `0` false positives across 330+ unseen non-MRZ cards (Aadhaar, PAN, Voter IDs, driver's licenses).
- **Deterministic ICAO 9303 validation:** Strict check-digit verification (`7-3-1` weighting), date/century validation, and traceable constrained OCR repairs that always preserve raw model predictions separately from corrected output.
- **Ready to run out of the box:** Includes CLI (`small-mrz`), Python API (`extract_mrz` / `MRZPipeline`), FastAPI REST server (`small_mrz.api.app`), interactive Streamlit UI (`demo/app.py`), and `Dockerfile`.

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

### Engineering Design Principles
- **Independent components:** Detector (`small_mrz/detector`), rectification (`small_mrz/preprocessing/rectification.py`), recognizer (`small_mrz/recognition`), and ICAO 9303 parser/validator (`small_mrz/parser`, `small_mrz/validation`) are decoupled and independently testable.
- **Leakage-free evaluation:** Training, validation, and test splits (`70/15/15`) are grouped by document identity with SHA-256 deduplication.
- **Raw vs. corrected separation:** Every response preserves `recognition.raw_lines` untouched alongside `corrected_lines` and an explicit `corrections` audit log.

---

## Benchmarks (CPU · ONNX Runtime)

### 1. Component Metrics
| Component | Split | Metric | Result |
|---|---|---|---:|
| **Detector** (`mrz_yolo11n.onnx`) | `val` / `test` | Recall / Precision / AP@50 | `97.78%` / `96.70%` / `98.00%` (`val`) · `97.77%` / `98.31%` / `98.53%` (`test`) |
| **Detector** (`mrz_yolo11n.onnx`) | `test` | Negative False-Positive Rate | `0.75%` |
| **Recognizer** (`mrz_crnn.onnx`) | `val` / `test` | CER / Exact-Line / Exact-MRZ | `0.14%` / `96.37%` / `93.62%` (`val`) · `0.34%` / `90.78%` / `88.03%` (`test`) |

### 2. End-to-End Pipeline (`MRZPipeline`)
| Split | Images | Det Recall | Exact-MRZ (All) | Exact-MRZ (ICAO-Verified GT) | Neg Specificity | Mean CPU Latency |
|---|---:|---:|---:|---:|---:|---:|
| Internal `val` | 313 | **98.33%** | 69.44% | **82.27%** (`n=141`) | **100.00%** | **40.48 ms** (24.7 FPS) |
| Internal `test` | 312 | **98.88%** | 68.16% | **81.69%** (`n=142`) | **100.00%** | **41.87 ms** (23.9 FPS) |

### 3. Unseen External Dataset (Live FastAPI `POST /v1/mrz`)
Tested on **675 completely unseen images** across **68 document folders** (`0` SHA-256 overlap with training/val/test):
- **HTTP Status:** `675 / 675` `200 OK` (`0` errors)
- **Valid ICAO 9303 (all check digits passed):** `185 / 263` detected MRZ documents (`70.34%`)
- **Non-MRZ cards:** `0` false positives across 330+ non-MRZ IDs, driver's licenses, PAN, and Aadhaar cards
- **Live HTTP Latency:** `47.54 ms` mean (`p50: 35.66 ms`, `p95: 120.08 ms`, `21.02 RPS` sequential)

---

## Quickstart

### Install from PyPI (CPU-only, ~14 MB wheel with bundled ONNX models)
```bash
pip install small-mrz        # or: uv add small-mrz
# Optional extras:
pip install "small-mrz[api]"  # FastAPI + Uvicorn server
pip install "small-mrz[demo]" # Streamlit interactive UI
```

### Or Clone for Local Development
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
- `POST /v1/mrz` — multipart file upload (`file=@passport.jpg`), optional query params `conf_threshold` and `apply_corrections`

```bash
curl -X POST "http://127.0.0.1:8000/v1/mrz" \
  -F "file=@path/to/passport.jpg"
```

### 4. Interactive Streamlit Demo (Standalone or FastAPI)
Runs standalone in-process on CPU (no FastAPI server needed — includes 4 public official government specimen documents under `docs/samples/` and `demo/requirements.txt` for one-click Hugging Face Spaces deployment):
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
├── small_mrz/                   # Installable Python package (bundled with ONNX models in wheel)
│   ├── __init__.py              # Public API: extract_mrz(), create_pipeline(), MRZPipeline
│   ├── cli.py                   # `small-mrz` console script
│   ├── api/app.py               # FastAPI service (/health, /v1/mrz)
│   ├── detector/                # YOLO11n ONNX detector & post-processing
│   ├── preprocessing/           # Rectification, deskew, and 2/3-line segmentation
│   ├── recognition/             # CRNN+BiLSTM+CTC ONNX recognizer & synthetic data generator
│   ├── parser/                  # TD1 / TD2 / TD3 deterministic parser
│   ├── validation/              # ICAO 9303 check digits, date logic, traceable OCR repair
│   └── pipeline/                # End-to-end MRZPipeline & image validation
├── demo/                        # Standalone & HF Spaces-ready Streamlit UI (app.py + requirements.txt)
├── docs/                        # Public official specimen samples & README demo preview
├── scripts/                     # Model training, evaluation, and API benchmarking
├── tests/                       # 42 unit & API integration tests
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

MIT License — see [LICENSE](LICENSE).
