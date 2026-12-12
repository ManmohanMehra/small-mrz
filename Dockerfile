# CPU-only runtime image: inference needs only onnxruntime/opencv/numpy (no torch/ultralytics).
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install only the lightweight runtime dependency group (see pyproject.toml [dependency-groups]).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --only-group runtime

COPY small_mrz ./small_mrz
COPY models ./models

ENV MRZ_DETECTOR_MODEL=/app/models/detector/mrz_yolo11n.onnx \
    MRZ_RECOGNIZER_MODEL=/app/models/recognizer/mrz_crnn.onnx \
    MRZ_ORT_THREADS=2 PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "small_mrz.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
