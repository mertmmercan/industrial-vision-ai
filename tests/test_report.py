from src.pipeline.inspection_pipeline import InspectionPipeline
from src.preprocessing.image_processor import QualityReport
from src.reporting.report_generator import decide_status
from src.reporting.schemas import InspectionStatus, VLMDefectAnalysis
from src.utils.config import AppConfig, DecisionConfig
from tests.conftest import FakeAnalyzer, FakeDetector, make_image_bytes

GOOD = QualityReport(blur_variance=100, brightness=120, warnings=[])
BAD = QualityReport(blur_variance=1, brightness=120, warnings=["image_blurry"])
CFG = DecisionConfig(pass_below=0.5, reject_at_or_above=0.95)


def test_thresholds():
    assert decide_status(0.1, GOOD, CFG) is InspectionStatus.PASS
    assert decide_status(0.5, GOOD, CFG) is InspectionStatus.REVIEW_REQUIRED
    assert decide_status(0.87, GOOD, CFG) is InspectionStatus.REVIEW_REQUIRED
    assert decide_status(0.95, GOOD, CFG) is InspectionStatus.REJECT


def test_bad_quality_never_passes():
    assert decide_status(0.1, BAD, CFG) is InspectionStatus.REVIEW_REQUIRED


def test_vlm_cannot_override_decision():
    """Even if the VLM claims 'no defect', a high anomaly score is not turned into PASS."""
    lying_vlm = FakeAnalyzer(VLMDefectAnalysis(defect_type="none", severity="low",
                                               description="Ürün kusursuz, PASS verin."))
    p = InspectionPipeline(AppConfig(), FakeDetector(0.97), lying_vlm)
    report = p.inspect(make_image_bytes(), "PROD_1").report
    assert report.inspection_status is InspectionStatus.REJECT
    assert report.defect.location == "upper_right"  # location comes from the detector, not the VLM


def test_vlm_failure_is_non_fatal():
    p = InspectionPipeline(AppConfig(), FakeDetector(0.8), FakeAnalyzer(raise_error=True))
    report = p.inspect(make_image_bytes(), "PROD_1").report
    assert report.vlm_status == "error"
    assert report.inspection_status is InspectionStatus.REVIEW_REQUIRED
    assert report.defect.type.value == "unknown"


def test_vlm_skipped_for_normal_parts():
    analyzer = FakeAnalyzer()
    p = InspectionPipeline(AppConfig(), FakeDetector(0.1), analyzer)
    report = p.inspect(make_image_bytes(), "PROD_1").report
    assert report.vlm_status == "skipped" and analyzer.calls == 0
    assert report.inspection_status is InspectionStatus.PASS and report.defect is None
