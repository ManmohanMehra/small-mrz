"""FastAPI REST service exposing the end-to-end MRZ recognition pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from small_mrz import default_model_paths
from small_mrz.detector import MRZDetector
from small_mrz.pipeline import ImageValidationError, MRZPipeline
from small_mrz.recognition import MRZRecognizer

_DEFAULT_DET, _DEFAULT_REC = default_model_paths()
DETECTOR_PATH = Path(os.getenv("MRZ_DETECTOR_MODEL", str(_DEFAULT_DET)))
RECOGNIZER_PATH = Path(os.getenv("MRZ_RECOGNIZER_MODEL", str(_DEFAULT_REC)))
NUM_THREADS = int(os.getenv("MRZ_ORT_THREADS", "2"))
DET_CONF = float(os.getenv("MRZ_DET_CONF", "0.25"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ONNX sessions once at startup so requests only pay inference cost."""
    detector = MRZDetector(DETECTOR_PATH, conf_threshold=DET_CONF, num_threads=NUM_THREADS)
    recognizer = MRZRecognizer(RECOGNIZER_PATH, num_threads=NUM_THREADS)
    app.state.pipeline = MRZPipeline(detector=detector, recognizer=recognizer)
    yield


app = FastAPI(title="small-mrz", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "detector": DETECTOR_PATH.name, "recognizer": RECOGNIZER_PATH.name}


@app.post("/v1/mrz")
async def extract_mrz(file: UploadFile = File(...)) -> dict[str, Any]:
    """Extract, validate, and return structured MRZ JSON from an uploaded document image."""
    payload = await file.read()
    try:
        # Inference is CPU-bound; FastAPI runs this sync-in-async briefly per request.
        return app.state.pipeline.process(payload).to_dict()
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
