"""Deterministic decision logic and report assembly.

The inspection status depends only on the anomaly score and image quality — never on the VLM.
"""

from __future__ import annotations

from datetime import UTC, datetime

from src.anomaly_detection.visualization import DefectRegion
from src.preprocessing.image_processor import QualityReport
from src.reporting.schemas import (
    DefectInfo,
    DefectType,
    ImageQuality,
    InspectionReport,
    InspectionStatus,
    ModelInfo,
    Severity,
    VLMDefectAnalysis,
    VLMStatus,
)
from src.utils.config import DecisionConfig

RECOMMENDATIONS = {
    InspectionStatus.PASS: "Anomali tespit edilmedi. Rastgele örnekleme kontrolleri sürdürülmelidir.",
    InspectionStatus.REVIEW_REQUIRED: "Uzman kalite kontrol incelemesi gerekli.",
    InspectionStatus.REJECT: "Yüksek anomali skoru. Ürünü hattan ayırın; nihai karar uzman onayıyla verilmelidir.",
}
QUALITY_RECOMMENDATION = "Görüntü kalitesi yetersiz; ürünü yeniden görüntüleyin veya manuel inceleyin."
DISCLAIMER = ("Kusur açıklaması yapay zekâ tarafından üretilmiştir ve yardımcı niteliktedir. "
              "Karar eşikleri etiketli test verisiyle kalibre edilmeli, kritik kararlar uzman onayıyla verilmelidir.")


def decide_status(score: float, quality: QualityReport, cfg: DecisionConfig) -> InspectionStatus:
    if score >= cfg.reject_at_or_above:
        return InspectionStatus.REJECT
    if score >= cfg.pass_below:
        return InspectionStatus.REVIEW_REQUIRED
    if cfg.quality_gate and not quality.acceptable:
        return InspectionStatus.REVIEW_REQUIRED  # fail safe: never PASS a bad capture
    return InspectionStatus.PASS


def build_report(
    *,
    inspection_id: str,
    product_id: str,
    score: float,
    quality: QualityReport,
    region: DefectRegion | None,
    location: str | None,
    analysis: VLMDefectAnalysis | None,
    vlm_status: VLMStatus,
    image_size: tuple[int, int],
    detector_name: str,
    vlm_name: str | None,
    processing_ms: dict[str, int],
    cfg: DecisionConfig,
) -> InspectionReport:
    status = decide_status(score, quality, cfg)
    anomaly_detected = score >= cfg.pass_below

    defect: DefectInfo | None = None
    if anomaly_detected:
        defect = DefectInfo(
            type=analysis.defect_type if analysis else DefectType.unknown,
            location=location,
            bbox=region.bbox if region else None,
            area_ratio=region.area_ratio if region else None,
            description=analysis.description if analysis else None,
            severity=analysis.severity if analysis else Severity.unknown,
        )

    recommendation = RECOMMENDATIONS[status]
    if status is InspectionStatus.REVIEW_REQUIRED and not anomaly_detected:
        recommendation = QUALITY_RECOMMENDATION

    return InspectionReport(
        inspection_id=inspection_id,
        product_id=product_id,
        created_at=datetime.now(UTC),
        inspection_status=status,
        anomaly_detected=anomaly_detected,
        anomaly_score=round(float(score), 4),
        defect=defect,
        recommendation=recommendation,
        vlm_status=vlm_status,
        image_quality=ImageQuality(
            acceptable=quality.acceptable,
            blur_variance=quality.blur_variance,
            brightness=quality.brightness,
            warnings=list(quality.warnings),
        ),
        image_size=image_size,
        models=ModelInfo(anomaly_detector=detector_name, vlm=vlm_name),
        processing_ms=processing_ms,
        disclaimer=DISCLAIMER,
    )
