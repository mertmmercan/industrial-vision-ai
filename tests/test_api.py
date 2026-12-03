import uuid

from tests.conftest import make_image_bytes


def _post(client, key, data=None, product_id="PROD_001", filename="x.png", content_type="image/png"):
    headers = {"X-API-Key": key} if key else {}
    return client.post(
        "/api/v1/inspections",
        headers=headers,
        files={"file": (filename, data if data is not None else make_image_bytes(), content_type)},
        data={"product_id": product_id},
    )


def test_requires_api_key(make_client, api_key):
    with make_client() as c:
        # test config allows 3 failed attempts per IP per minute
        assert _post(c, "wrong-key").status_code == 401
        assert c.get("/api/v1/inspections").status_code == 401
        assert c.get("/api/v1/stats").status_code == 401


def test_auth_failures_are_throttled(make_client, api_key):
    with make_client() as c:
        codes = [c.get("/api/v1/inspections", headers={"X-API-Key": "nope"}).status_code for _ in range(5)]
        assert codes[:3] == [401, 401, 401] and codes[-1] == 429
        # even a valid key is blocked from that client while throttled
        assert c.get("/api/v1/inspections", headers={"X-API-Key": api_key}).status_code == 429


def test_full_flow(make_client, api_key):
    with make_client() as c:
        r = _post(c, api_key)
        assert r.status_code == 201, r.text
        report = r.json()
        assert report["inspection_status"] == "REVIEW_REQUIRED"
        assert report["defect"]["location"] == "upper_right"
        assert report["defect"]["type"] == "surface_scratch"

        h = {"X-API-Key": api_key}
        iid = report["inspection_id"]
        assert c.get(f"/api/v1/inspections/{iid}", headers=h).json()["inspection_id"] == iid
        img = c.get(f"/api/v1/inspections/{iid}/images/overlay", headers=h)
        assert img.status_code == 200 and img.headers["content-type"] == "image/png"
        assert img.content.startswith(b"\x89PNG")
        listing = c.get("/api/v1/inspections", headers=h).json()
        assert listing[0]["inspection_id"] == iid
        stats = c.get("/api/v1/stats", headers=h).json()
        assert stats[0]["product_id"] == "PROD_001" and stats[0]["review_required"] == 1


def test_security_headers_and_no_docs_in_production(make_client):
    with make_client() as c:
        r = c.get("/health")
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert "default-src 'none'" in r.headers["content-security-policy"]
        assert "server" not in {k.lower() for k in r.headers}
        assert len(r.headers["x-request-id"]) == 32
        assert c.get("/docs").status_code == 404
        assert c.get("/openapi.json").status_code == 404


def test_untrusted_host_rejected(make_client):
    with make_client() as c:
        assert c.get("/health", headers={"Host": "evil.example.com"}).status_code == 400


def test_rejects_non_image_disguised_as_png(make_client, api_key):
    with make_client() as c:
        r = _post(c, api_key, data=b"<script>alert(1)</script>", filename="a.png")
        assert r.status_code == 422
        assert "<script>" not in r.text


def test_rejects_oversized_body(make_client, api_key):
    with make_client() as c:
        big = b"\x89PNG\r\n\x1a\n" + b"\x00" * (3 * 1024 * 1024)
        assert _post(c, api_key, data=big).status_code == 413


def test_product_id_validation(make_client, api_key):
    with make_client() as c:
        for bad in ["../../etc", "a" * 65, "x'; DROP TABLE inspections;--", "<img src=x>", ""]:
            assert _post(c, api_key, product_id=bad).status_code == 422, bad


def test_filename_is_ignored(make_client, api_key, config):
    with make_client() as c:
        r = _post(c, api_key, filename="../../../../evil.png")
        assert r.status_code == 201
        stored = sorted(p.name for p in config.storage_dir.iterdir())
        assert all(len(n.split("_")[0]) == 32 for n in stored)


def test_invalid_ids_and_kinds(make_client, api_key):
    h = {"X-API-Key": api_key}
    with make_client() as c:
        assert c.get("/api/v1/inspections/not-a-uuid", headers=h).status_code == 422
        assert c.get(f"/api/v1/inspections/{uuid.uuid4()}", headers=h).status_code == 404
        assert c.get(f"/api/v1/inspections/{uuid.uuid4()}/images/..%2F..%2Fsecret", headers=h).status_code in (404, 422)
        assert c.get("/api/v1/inspections?limit=100000", headers=h).status_code == 422
        assert c.get("/api/v1/inspections?product_id=a'%20OR%201=1--", headers=h).status_code == 422


def test_inference_rate_limit(make_client, api_key):
    with make_client() as c:
        codes = [_post(c, api_key).status_code for _ in range(6)]
        assert codes[:5] == [201] * 5 and codes[5] == 429


def test_internal_errors_do_not_leak(make_client, api_key):
    class BrokenDetector:
        name = "broken"

        def predict(self, image):
            raise RuntimeError("secret internal path C:/models/xyz")

    with make_client(detector=BrokenDetector()) as c:
        r = _post(c, api_key)
        assert r.status_code == 500
        assert "secret" not in r.text and "Traceback" not in r.text
