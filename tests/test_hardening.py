"""Regression tests for review findings (pre-auth gate, dev docs CSP, OpenVINO cache, region area)."""

import sys
import types

import numpy as np
import pytest
import starlette.requests

from src.anomaly_detection import predict
from src.anomaly_detection.visualization import locate_defect
from tests.conftest import make_image_bytes


@pytest.fixture
def body_reads(monkeypatch):
    """Count how often a request body is parsed as a form (multipart upload)."""
    seen = {"n": 0}
    original = starlette.requests.Request.form

    def counting_form(self, *args, **kwargs):
        seen["n"] += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(starlette.requests.Request, "form", counting_form)
    return seen


def _upload(client, headers):
    return client.post("/api/v1/inspections", headers=headers,
                       files={"file": ("x.png", make_image_bytes(), "image/png")}, data={"product_id": "P1"})


def test_unauthenticated_uploads_are_rejected_before_the_body_is_read(make_client, api_key, body_reads):
    with make_client() as c:
        # test config: 3 failed attempts per IP per minute
        assert _upload(c, {}).status_code == 401                          # no key
        assert _upload(c, {"X-API-Key": "not-a-key"}).status_code == 401   # malformed key
        r = _upload(c, {"X-API-Key": "x" * 5000})                          # oversized header value
        assert r.status_code == 401 and r.headers["www-authenticate"] == "ApiKey"
        blocked = _upload(c, {"X-API-Key": api_key})                       # now blocked, even with a valid key
        assert blocked.status_code == 429 and blocked.headers["retry-after"] == "60"
        assert blocked.headers["x-content-type-options"] == "nosniff"     # security headers still applied
        assert body_reads["n"] == 0


def test_size_limit_still_applies_before_the_gate(make_client):
    with make_client() as c:
        big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (3 * 1024 * 1024)
        r = c.post("/api/v1/inspections", files={"file": ("x.png", big, "image/png")}, data={"product_id": "P1"})
        assert r.status_code == 413


def test_well_formed_but_unknown_key_is_rejected_by_full_check(make_client):
    with make_client() as c:
        fake = "iva_000000000000_" + "A" * 43
        assert c.get("/api/v1/stats", headers={"X-API-Key": fake}).status_code == 401


def test_gate_does_not_block_cors_preflight(make_client, config):
    cfg = config.model_copy(update={"api": config.api.model_copy(
        update={"cors_origins": ["https://qc.example.com"]})})
    with make_client(cfg=cfg) as c:
        r = c.options("/api/v1/inspections", headers={
            "Origin": "https://qc.example.com", "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key",
        })
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == "https://qc.example.com"


def test_docs_usable_in_development_only(make_client, config):
    dev = config.model_copy(update={"environment": "development"})
    with make_client(cfg=dev) as c:
        docs = c.get("/docs")
        assert docs.status_code == 200
        assert "script-src https://cdn.jsdelivr.net" in docs.headers["content-security-policy"]
        # every other path keeps the strict policy
        assert c.get("/health").headers["content-security-policy"].startswith("default-src 'none'; frame")
    with make_client() as c:  # production
        assert c.get("/docs").status_code == 404


def test_openvino_model_is_compiled_without_a_cache(monkeypatch, tmp_path):
    calls = {"properties": [], "read": None}

    class Core:
        def set_property(self, props):
            calls["properties"].append(props)

        def read_model(self, xml, weights):
            calls["read"] = (xml, weights)
            return "model"

        def compile_model(self, model, device_name, config):
            compiled = types.SimpleNamespace(input=lambda i: "in", output=lambda i: "out")
            return compiled

    class OpenVINOInferencer:  # mimics anomalib: __init__ calls load_model
        def __init__(self, path, device="AUTO", config=None):
            self.device, self.config = device, config
            self.input_blob, self.output_blob, self.model = self.load_model(path)

    openvino = types.ModuleType("openvino")
    openvino.Core = Core
    deploy = types.ModuleType("anomalib.deploy")
    deploy.OpenVINOInferencer = OpenVINOInferencer
    monkeypatch.setitem(sys.modules, "openvino", openvino)
    monkeypatch.setitem(sys.modules, "anomalib.deploy", deploy)
    monkeypatch.chdir(tmp_path)

    xml = tmp_path / "model.xml"
    inferencer = predict._uncached_openvino_inferencer(xml, "CPU")
    assert calls["read"] == (str(xml), str(tmp_path / "model.bin"))
    assert not any("CACHE_DIR" in p for p in calls["properties"])
    assert not (tmp_path / "openvino_cache").exists()
    assert inferencer.model is not None


def test_vlm_description_drops_repeats_and_keeps_two_sentences():
    from src.reporting.schemas import VLMDefectAnalysis

    raw = ("İşaretli bölgede camda kırık var. Kırık, kırık bir parçaya sahip. "
           "Kırık, kırık bir parçaya sahip. Kırık, kırık bir parçaya sahip.")
    a = VLMDefectAnalysis.model_validate({"description": raw, "defect_type": "crack", "severity": "high"})
    assert a.description == "İşaretli bölgede camda kırık var. Kırık, kırık bir parçaya sahip."
    many = VLMDefectAnalysis.model_validate(
        {"description": "Bir. İki. Üç.", "defect_type": "crack", "severity": "low"})
    assert many.description == "Bir. İki."


def test_area_ratio_covers_only_the_reported_region():
    amap = np.zeros((100, 100), dtype=np.float32)
    amap[0:20, 0:20] = 0.9      # largest region: 400 px
    amap[80:90, 80:90] = 0.8    # second region: 100 px
    region = locate_defect(amap, 0.5)
    assert region.bbox == (0, 0, 20, 20)
    assert region.area_ratio == pytest.approx(400 / 10_000)
