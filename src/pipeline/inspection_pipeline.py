"""End-to-end inspection: validate -> quality -> anomaly detection -> localisation -> VLM -> report.

    python -m src.pipeline.inspection_pipeline --image path/to/img.png --product-id PROD_001
"""

from __future__ import annotations

import argparse
import logging
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from src.anomaly_detection.predict import AnomalyDetector
from src.anomaly_detection.visualization import (
    crop_region,
    heatmap_overlay,
    locate_defect,
    outline_region,
    peak_location,
)
from src.preprocessing.image_processor import load_and_validate, quality_check, to_png_bytes
from src.reporting.report_generator import build_report
from src.reporting.schemas import PRODUCT_ID_PATTERN, InspectionReport, VLMDefectAnalysis, VLMStatus
from src.utils.config import AppConfig
from src.vlm.defect_analyzer import DefectAnalyzer, DefectContext

logger = logging.getLogger(__name__)
_PRODUCT_ID = re.compile(PRODUCT_ID_PATTERN)


class PipelineError(RuntimeError):
    """Internal failure. Details are logged, never returned to clients."""


@dataclass(frozen=True)
class InspectionOutcome:
    report: InspectionReport
    original_png: bytes
    overlay_png: bytes


class InspectionPipeline:
    def __init__(self, config: AppConfig, detector: AnomalyDetector, analyzer: DefectAnalyzer | None) -> None:
        self.config = config
        self.detector = detector
        self.analyzer = analyzer
        self.product_category = config.anomaly_detection.model_dir.name

    def inspect(self, image_bytes: bytes, product_id: str) -> InspectionOutcome:
        """Raises ImageValidationError for bad input and PipelineError for internal failures."""
        if not _PRODUCT_ID.match(product_id or ""):
            raise ValueError("invalid product_id")
        timings: dict[str, int] = {}
        t0 = time.perf_counter()

        image = load_and_validate(image_bytes, self.config.image_limits)  # raises ImageValidationError
        quality = quality_check(image, self.config.quality)
        timings["preprocess"] = _ms(t0)

        t1 = time.perf_counter()
        try:
            result = self.detector.predict(image)
        except Exception as exc:
            logger.exception("anomaly detection failed")
            raise PipelineError("anomaly detection failed") from exc
        timings["anomaly_detection"] = _ms(t1)

        dcfg = self.config.decision
        region = locate_defect(result.anomaly_map, dcfg.region_threshold)
        location = region.location if region else peak_location(result.anomaly_map)
        overlay = heatmap_overlay(image, result.anomaly_map, region=region)
        anomalous = result.score >= dcfg.pass_below

        analysis: VLMDefectAnalysis | None = None
        vlm_status: VLMStatus
        if self.analyzer is None:
            vlm_status = "disabled"
        elif not anomalous and self.config.vlm.only_when_anomalous:
            vlm_status = "skipped"
        else:
            t2 = time.perf_counter()
            try:
                vlm_region = region if anomalous else None
                analysis = self.analyzer.analyze(
                    outline_region(image, vlm_region), crop_region(image, vlm_region),
                    DefectContext(self.product_category, result.score, location if anomalous else None),
                )
                vlm_status = "ok" if analysis is not None else "invalid_output"
            except Exception:
                # VLM is advisory: its failure must not block the inspection decision.
                logger.exception("VLM analysis failed")
                vlm_status = "error"
            timings["vlm"] = _ms(t2)

        report = build_report(
            inspection_id=str(uuid.uuid4()),
            product_id=product_id,
            score=result.score,
            quality=quality,
            region=region if anomalous else None,
            location=location if anomalous else None,
            analysis=analysis,
            vlm_status=vlm_status,
            image_size=image.size,
            detector_name=self.detector.name,
            vlm_name=self.analyzer.name if self.analyzer else None,
            processing_ms={**timings, "total": _ms(t0)},
            cfg=dcfg,
        )
        return InspectionOutcome(report=report, original_png=to_png_bytes(image), overlay_png=to_png_bytes(overlay))


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def build_pipeline(config: AppConfig) -> InspectionPipeline:
    """Load the real models. Fails closed: integrity or config problems abort start-up."""
    from src.anomaly_detection.predict import AnomalibDetector

    detector = AnomalibDetector(config)
    analyzer = None
    if config.vlm.enabled:
        from src.vlm.defect_analyzer import QwenDefectAnalyzer

        analyzer = QwenDefectAnalyzer(config.vlm, production=config.is_production)
    return InspectionPipeline(config, detector, analyzer)


def main() -> None:
    from src.utils.config import load_config
    from src.utils.logging_setup import configure_logging

    configure_logging()
    parser = argparse.ArgumentParser(description="Inspect a single image end-to-end.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--product-id", default="PROD_001")
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--save-overlay", type=Path, default=None)
    parser.add_argument("--no-vlm", action="store_true", help="anomaly detection only (fast test)")
    args = parser.parse_args()

    from src.utils.config import Secrets

    config = load_config(args.config, Secrets().environment)
    if args.no_vlm:
        config = config.model_copy(update={"vlm": config.vlm.model_copy(update={"enabled": False})})
    pipeline = build_pipeline(config)
    outcome = pipeline.inspect(args.image.read_bytes(), args.product_id)
    print(outcome.report.model_dump_json(indent=2))
    if args.save_overlay:
        args.save_overlay.write_bytes(outcome.overlay_png)


if __name__ == "__main__":
    main()
