"""Quality-control dashboard (Streamlit).

    streamlit run dashboard/app.py

Security notes:
* Talks only to the API with its own API key; never loads models or the database directly.
* The API URL comes from the environment only (no user-controlled URLs -> no SSRF).
* Password gate with constant-time comparison, process-wide brute-force lockout and session expiry.
* Model-generated text is rendered with st.text / st.json only: no Markdown/HTML rendering, so a
  prompt-injected description cannot inject links, images or scripts. unsafe_allow_html is never used.
* Uploaded file names are never forwarded; images are checked by magic bytes before display.
"""

import hashlib
import hmac
import os
import re
import threading
import time
from collections import deque
from urllib.parse import urlparse

import httpx
import pandas as pd
import streamlit as st

PRODUCT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
STATUSES = ["PASS", "REVIEW_REQUIRED", "REJECT"]
SESSION_MAX_AGE_S = 8 * 3600
MAX_LOGIN_FAILURES = 10
LOCKOUT_WINDOW_S = 300
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

st.set_page_config(page_title="Industrial Vision AI", layout="wide")


# ---------------------------------------------------------------- configuration

def _config() -> tuple[str, str, str]:
    api_url = os.environ.get("IVA_API_URL", "http://localhost:8000").rstrip("/")
    api_key = os.environ.get("IVA_DASHBOARD_API_KEY", "")
    password = os.environ.get("IVA_DASHBOARD_PASSWORD", "")
    parsed = urlparse(api_url)
    problems = []
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        problems.append("IVA_API_URL geçerli bir http(s) adresi olmalı (kullanıcı bilgisi içermemeli).")
    if len(api_key) < 32:
        problems.append("IVA_DASHBOARD_API_KEY ayarlanmamış veya çok kısa.")
    if len(password) < 12:
        problems.append("IVA_DASHBOARD_PASSWORD ayarlanmamış veya 12 karakterden kısa.")
    if problems:
        st.error("Panel yapılandırması eksik:\n\n" + "\n".join(f"- {p}" for p in problems))
        st.stop()
    return api_url, api_key, password


API_URL, API_KEY, PASSWORD = _config()


# ---------------------------------------------------------------- authentication

class _LoginGuard:
    """Process-wide failure counter: opening a new browser session does not reset it."""

    def __init__(self) -> None:
        self._failures: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._failures and now - self._failures[0] > LOCKOUT_WINDOW_S:
            self._failures.popleft()

    def locked(self) -> bool:
        with self._lock:
            self._prune(time.monotonic())
            return len(self._failures) >= MAX_LOGIN_FAILURES

    def fail(self) -> None:
        with self._lock:
            self._failures.append(time.monotonic())


@st.cache_resource
def _login_guard() -> _LoginGuard:
    return _LoginGuard()


def _password_ok(candidate: str) -> bool:
    a = hashlib.sha256(candidate.encode("utf-8")).digest()
    b = hashlib.sha256(PASSWORD.encode("utf-8")).digest()
    return hmac.compare_digest(a, b)


def require_login() -> None:
    auth_at = st.session_state.get("auth_at")
    if auth_at and time.time() - auth_at < SESSION_MAX_AGE_S:
        return
    st.session_state.pop("auth_at", None)

    st.title("Industrial Vision AI")
    guard = _login_guard()
    if guard.locked():
        st.error("Çok fazla hatalı giriş denemesi. Lütfen birkaç dakika sonra tekrar deneyin.")
        st.stop()
    with st.form("login"):
        pw = st.text_input("Parola", type="password", max_chars=256)
        submitted = st.form_submit_button("Giriş")
    if submitted:
        if _password_ok(pw):
            st.session_state["auth_at"] = time.time()
            st.rerun()
        guard.fail()
        time.sleep(1.0)  # slow down online guessing
        st.error("Hatalı parola.")
    st.stop()


# ---------------------------------------------------------------- API client

@st.cache_resource
def _client() -> httpx.Client:
    return httpx.Client(
        base_url=API_URL,
        headers={"X-API-Key": API_KEY},
        timeout=httpx.Timeout(180.0, connect=5.0),
        follow_redirects=False,  # never forward the API key to another host
    )


class APIError(Exception):
    pass


def _api(method: str, path: str, **kwargs) -> httpx.Response:
    try:
        resp = _client().request(method, path, **kwargs)
    except httpx.HTTPError:
        raise APIError("API'ye ulaşılamadı.") from None
    if resp.status_code >= 400:
        messages = {401: "API anahtarı reddedildi (geçersiz, süresi dolmuş veya iptal edilmiş).",
                    403: "Panelin API anahtarının bu işlem için yetkisi yok (inspect ve read gerekli).",
                    413: "Dosya çok büyük.",
                    422: "Görüntü veya parametreler geçersiz.", 429: "İstek limiti aşıldı, biraz bekleyin.",
                    503: "Sunucu meşgul, tekrar deneyin."}
        detail = messages.get(resp.status_code, f"Sunucu hatası ({resp.status_code}).")
        if resp.status_code == 422:
            try:
                d = resp.json().get("detail")
                if isinstance(d, str):
                    detail = f"Geçersiz giriş: {d[:200]}"
            except ValueError:
                pass
        raise APIError(detail)
    return resp


def _fetch_png(inspection_id: str, kind: str) -> bytes | None:
    if not UUID_RE.match(inspection_id) or kind not in ("original", "overlay"):
        return None
    try:
        data = _api("GET", f"/api/v1/inspections/{inspection_id}/images/{kind}").content
    except APIError:
        return None
    return data if data.startswith(PNG_MAGIC) else None


# ---------------------------------------------------------------- views

STATUS_LABELS = dict(zip(STATUSES, ["GEÇTİ", "UZMAN İNCELEMESİ GEREKLİ", "RED"], strict=True))
STATUS_WIDGETS = dict(zip(STATUSES, [st.success, st.warning, st.error], strict=True))


def show_report(report: dict) -> None:
    status = report.get("inspection_status")
    text = STATUS_LABELS.get(status, "?")
    STATUS_WIDGETS.get(status, st.info)(
        f"Durum: {text} — anomali skoru {float(report.get('anomaly_score', 0)):.3f}"
    )

    iid = str(report.get("inspection_id", ""))
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Orijinal görüntü")
        img = _fetch_png(iid, "original")
        if img:
            st.image(img, width="stretch")
    with c2:
        st.caption("Anomali ısı haritası")
        img = _fetch_png(iid, "overlay")
        if img:
            st.image(img, width="stretch")

    defect = report.get("defect")
    if defect:
        st.subheader("Kusur")
        st.text(f"Tür: {defect.get('type')}   Konum: {defect.get('location')}   "
                f"Önem: {defect.get('severity')}   Alan oranı: {defect.get('area_ratio')}")
        st.caption(f"VLM açıklaması (yardımcı nitelikte, durum: {report.get('vlm_status')})")
        st.text(defect.get("description") or "—")
    st.subheader("Öneri")
    st.text(report.get("recommendation", ""))
    quality = report.get("image_quality") or {}
    if quality.get("warnings"):
        st.text("Görüntü kalitesi uyarıları: " + ", ".join(map(str, quality["warnings"])))
    st.caption(report.get("disclaimer", ""))
    with st.expander("JSON rapor"):
        st.json(report)


def page_new_inspection() -> None:
    st.header("Yeni analiz")
    with st.form("inspect", clear_on_submit=False):
        product_id = st.text_input("Ürün ID", value="PROD_001", max_chars=64)
        upload = st.file_uploader("Ürün görüntüsü", type=["png", "jpg", "jpeg"], accept_multiple_files=False)
        submitted = st.form_submit_button("Analiz et")
    if not submitted:
        return
    if not PRODUCT_ID_RE.match(product_id):
        st.error("Ürün ID yalnızca harf, rakam, '_' ve '-' içerebilir (en fazla 64 karakter).")
        return
    if upload is None:
        st.error("Lütfen bir görüntü seçin.")
        return
    data = upload.getvalue()
    mime = "image/png" if data.startswith(PNG_MAGIC) else "image/jpeg"
    with st.spinner("Analiz ediliyor..."):
        try:
            resp = _api("POST", "/api/v1/inspections",
                        files={"file": ("upload", data, mime)}, data={"product_id": product_id})
        except APIError as exc:
            st.error(str(exc))
            return
    show_report(resp.json())


def page_history() -> None:
    st.header("Analiz geçmişi")
    c1, c2, c3 = st.columns(3)
    product_id = c1.text_input("Ürün ID filtresi", max_chars=64)
    status = c2.selectbox("Durum", ["(tümü)", *STATUSES])
    limit = c3.number_input("Kayıt sayısı", min_value=1, max_value=100, value=50)

    params: dict = {"limit": int(limit)}
    if product_id:
        if not PRODUCT_ID_RE.match(product_id):
            st.error("Geçersiz ürün ID.")
            return
        params["product_id"] = product_id
    if status in STATUSES:
        params["status"] = status
    try:
        rows = _api("GET", "/api/v1/inspections", params=params).json()
    except APIError as exc:
        st.error(str(exc))
        return
    if not rows:
        st.info("Kayıt yok.")
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    ids = [r["inspection_id"] for r in rows if UUID_RE.match(str(r.get("inspection_id", "")))]
    selected = st.selectbox("Detayını görmek istediğiniz analiz", ids)
    if selected:
        try:
            show_report(_api("GET", f"/api/v1/inspections/{selected}").json())
        except APIError as exc:
            st.error(str(exc))


def page_stats() -> None:
    st.header("Ürün bazında istatistikler")
    try:
        rows = _api("GET", "/api/v1/stats", params={"limit": 100}).json()
    except APIError as exc:
        st.error(str(exc))
        return
    if not rows:
        st.info("Henüz analiz yok.")
        return
    df = pd.DataFrame(rows).rename(columns={
        "product_id": "Ürün", "total": "Toplam", "passed": "Geçti", "review_required": "İnceleme",
        "rejected": "Red", "mean_anomaly_score": "Ort. skor",
    })
    df["Kusur oranı %"] = ((df["İnceleme"] + df["Red"]) / df["Toplam"] * 100).round(1)
    st.dataframe(df, width="stretch", hide_index=True)


def main() -> None:
    require_login()
    st.sidebar.title("Industrial Vision AI")
    page = st.sidebar.radio("Sayfa", ["Yeni analiz", "Geçmiş", "İstatistikler"])
    if st.sidebar.button("Çıkış"):
        st.session_state.clear()
        st.rerun()
    {"Yeni analiz": page_new_inspection, "Geçmiş": page_history, "İstatistikler": page_stats}[page]()


main()
