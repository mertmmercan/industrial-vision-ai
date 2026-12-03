"""Anomaly detection inference (PatchCore exported by Anomalib).

Default backend is OpenVINO IR (.xml/.bin): a graph + weights format with no code execution on load.
The Torch backend (pickle) is only allowed with ``allow_pickle_model: true`` AND a verified manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image

from src.security.integrity import IntegrityError, verified_file, verify_manifest
from src.utils.config import AppConfig, ConfigError

logger = logging.getLogger(__name__)

_MODEL_FILES = {
    "openvino": "weights/openvino/model.xml",
    "torch": "weights/torch/model.pt",
}


@dataclass(frozen=True)
class AnomalyResult:
    score: float                 # normalised image-level anomaly score, 0..1 (0.5 = model threshold)
    model_label: bool            # model's own binary decision
    anomaly_map: np.ndarray      # float32 HxW in 0..1, at the original image resolution


class AnomalyDetector(Protocol):
    name: str

    def predict(self, image: Image.Image) -> AnomalyResult: ...


def _uncached_openvino_inferencer(model_path, device: str):
    """OpenVINOInferencer that compiles the verified .xml/.bin directly, without a model cache.

    Anomalib's own ``load_model`` turns on OpenVINO's CACHE_DIR at ``./openvino_cache``. That has two
    problems: (1) on a later start OpenVINO loads the compiled blob from that directory instead of the
    files the manifest just verified, so a replaced blob would bypass the integrity check; (2) it writes
    to the working directory, which fails on a read-only container filesystem.
    """
    import openvino as ov
    from anomalib.deploy import OpenVINOInferencer

    class _Uncached(OpenVINOInferencer):
        def load_model(self, path):
            core = ov.Core()  # no CACHE_DIR: always compile from the verified files
            model = core.read_model(str(path), str(path.with_suffix(".bin")))
            compiled = core.compile_model(model=model, device_name=self.device, config=self.config)
            return compiled.input(0), compiled.output(0), compiled

    return _Uncached(path=model_path, device=device)


def _to_numpy(value: Any) -> np.ndarray:
    if value is None:
        raise ValueError("missing prediction field")
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


class AnomalibDetector:
    """Wraps an Anomalib OpenVINO / Torch inferencer after integrity verification."""

    def __init__(self, config: AppConfig) -> None:
        ad = config.anomaly_detection
        self.name = ad.name
        model_dir = config.anomaly_model_dir

        if ad.manifest_sha256 is None:
            if config.is_production:
                raise ConfigError("anomaly_detection.manifest_sha256 must be set in production")
            logger.warning("manifest_sha256 not pinned: model integrity is only checked against "
                           "manifest.json itself (development mode)")
        if ad.backend == "torch":
            if not ad.allow_pickle_model:
                raise ConfigError("torch backend loads pickle files; set allow_pickle_model: true "
                                  "only if you understand the risk (prefer backend: openvino)")
            if ad.manifest_sha256 is None:
                raise ConfigError("torch backend requires a pinned manifest_sha256")

        manifest = verify_manifest(model_dir, ad.manifest_sha256)
        model_path = verified_file(model_dir, manifest, _MODEL_FILES[ad.backend])
        if ad.backend == "openvino":
            # The weights (.bin) must be covered by the manifest too.
            verified_file(model_dir, manifest, "weights/openvino/model.bin")
            self._inferencer = _uncached_openvino_inferencer(model_path, ad.device)
        else:
            from anomalib.deploy import TorchInferencer

            self._inferencer = TorchInferencer(path=model_path, device=ad.device.lower())
        self._lock = threading.Lock()  # inferencers are not guaranteed to be thread-safe
        logger.info("anomaly detector loaded: %s (%s)", self.name, ad.backend)

    def predict(self, image: Image.Image) -> AnomalyResult:
        with self._lock:
            pred = self._inferencer.predict(image=image)

        score = float(_to_numpy(pred.pred_score).reshape(-1)[0])
        label_raw = getattr(pred, "pred_label", None)
        label = bool(_to_numpy(label_raw).reshape(-1)[0]) if label_raw is not None else score >= 0.5

        amap = _to_numpy(pred.anomaly_map).astype(np.float32)
        amap = np.squeeze(amap)
        if amap.ndim != 2:
            raise ValueError(f"unexpected anomaly map shape: {amap.shape}")
        w, h = image.size
        amap = cv2.resize(amap, (w, h), interpolation=cv2.INTER_LINEAR)
        amap = np.nan_to_num(np.clip(amap, 0.0, 1.0), nan=0.0)
        if not np.isfinite(score):
            raise ValueError("non-finite anomaly score")
        return AnomalyResult(score=float(np.clip(score, 0.0, 1.0)), model_label=label, anomaly_map=amap)


def main() -> None:
    from pathlib import Path

    from src.preprocessing.image_processor import load_and_validate
    from src.utils.config import Secrets, load_config

    parser = argparse.ArgumentParser(description="Run anomaly detection on a single image.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config, Secrets().environment)
    img = load_and_validate(args.image.read_bytes(), config.image_limits)
    try:
        detector = AnomalibDetector(config)
    except IntegrityError as exc:
        raise SystemExit(f"Model integrity check failed: {exc}") from exc
    result = detector.predict(img)
    print(json.dumps({"anomaly_score": round(result.score, 4), "model_label": result.model_label}))


if __name__ == "__main__":
    main()
