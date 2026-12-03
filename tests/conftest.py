from __future__ import annotations

import io
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.main import build_app
from src.anomaly_detection.predict import AnomalyResult
from src.pipeline.inspection_pipeline import InspectionPipeline
from src.reporting.schemas import DefectType, Severity, VLMDefectAnalysis
from src.storage.api_keys import APIKeyStore
from src.storage.database import InspectionRepository
from src.storage.image_store import ImageStore
from src.utils.config import AppConfig


class FakeDetector:
    name = "fake-detector"

    def __init__(self, score: float = 0.8) -> None:
        self.score = score

    def predict(self, image: Image.Image) -> AnomalyResult:
        w, h = image.size
        amap = np.zeros((h, w), dtype=np.float32)
        if self.score >= 0.5:
            amap[: h // 3, 2 * w // 3:] = self.score  # upper-right blob
        return AnomalyResult(score=self.score, model_label=self.score >= 0.5, anomaly_map=amap)


class FakeAnalyzer:
    name = "fake-vlm"

    def __init__(self, result: VLMDefectAnalysis | None = None, raise_error: bool = False) -> None:
        self.result = result or VLMDefectAnalysis(
            defect_type=DefectType.surface_scratch, severity=Severity.medium,
            description="Sağ üst bölgede yüzey çizilmesi görülüyor.",
        )
        self.raise_error = raise_error
        self.calls = 0

    def analyze(self, original, overlay, ctx):
        self.calls += 1
        if self.raise_error:
            raise RuntimeError("boom")
        return self.result


def make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (128, 128)) -> bytes:
    rng = np.random.default_rng(0)
    arr = rng.integers(60, 200, size=(size[1], size[0], 3), dtype=np.uint8)  # textured, not blurry
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def config(tmp_path: Path) -> AppConfig:
    return AppConfig.model_validate({
        "environment": "production",
        "paths": {"storage_dir": str(tmp_path / "store"), "models_dir": str(tmp_path / "models")},
        "image_limits": {"max_upload_bytes": 2 * 1024 * 1024, "max_pixels": 4_000_000, "max_side": 4096},
        "api": {"rate_limit_per_minute": 5, "auth_failures_per_minute": 3,
                "allowed_hosts": ["testserver", "localhost"]},
    })


@pytest.fixture
def db_url(tmp_path: Path) -> str:
    return f"sqlite:///{(tmp_path / 'test.db').as_posix()}"


@pytest.fixture
def key_store(db_url: str) -> APIKeyStore:
    return APIKeyStore(db_url)


@pytest.fixture
def api_key(key_store: APIKeyStore) -> str:
    key, _ = key_store.create("test-machine", ["inspect", "read"], timedelta(days=1))
    return key


@pytest.fixture
def make_client(config: AppConfig, api_key: str, key_store: APIKeyStore, db_url: str):
    def _make(detector=None, analyzer=None, cfg: AppConfig | None = None) -> TestClient:
        cfg = cfg or config
        pipeline = InspectionPipeline(cfg, detector or FakeDetector(), analyzer or FakeAnalyzer())
        app = build_app(
            cfg,
            key_store,
            InspectionRepository(db_url),
            ImageStore(cfg.storage_dir),
            lambda: pipeline,
        )
        return TestClient(app)

    return _make
