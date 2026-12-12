"""Unit and integration tests for Phase 6 FastAPI REST endpoints."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from small_mrz.api.app import app

SAMPLE_POS = Path("data/processed/canonical/IND_PASSPORT/img_00702.jpg")
SAMPLE_NEG = Path("data/processed/canonical/IND_AADHAAR/img_00512.jpg")


def test_health_and_mrz_extraction_endpoints() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 1. Corrupt upload -> 422
        bad = client.post("/v1/mrz", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
        assert bad.status_code == 422

        # 2. Synthetic blank image -> 200 with mrz_detected=False
        blank = np.full((300, 500, 3), 235, dtype=np.uint8)
        blank_bytes = cv2.imencode(".jpg", blank)[1].tobytes()
        neg = client.post("/v1/mrz", files={"file": ("blank.jpg", blank_bytes, "image/jpeg")})
        assert neg.status_code == 200
        assert neg.json()["mrz_detected"] is False
        assert neg.json()["valid"] is False

        # 3. Real passport image (when local canonical dataset exists)
        if SAMPLE_POS.exists():
            pos = client.post(
                "/v1/mrz",
                files={"file": (SAMPLE_POS.name, SAMPLE_POS.read_bytes(), "image/jpeg")},
            )
            assert pos.status_code == 200
            body = pos.json()
            assert body["mrz_detected"] is True
            assert body["valid"] is True
            assert body["primary_mrz"]["fields"]["issuing_country"] == "IND"
