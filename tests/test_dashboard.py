from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
GOOD_ENV = {
    "IVA_API_URL": "http://localhost:8000",
    "IVA_DASHBOARD_API_KEY": "k" * 20 + "Abcdefghij0123456789",
    "IVA_DASHBOARD_PASSWORD": "correct-horse-battery",
}


def _set_env(monkeypatch, env):
    for k in ("IVA_API_URL", "IVA_DASHBOARD_API_KEY", "IVA_DASHBOARD_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_refuses_to_run_without_config(monkeypatch):
    _set_env(monkeypatch, {})
    at = AppTest.from_file(APP).run()
    assert at.error and "yapılandırması eksik" in at.error[0].value


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://user:pw@host", "gopher://x"])
def test_rejects_unsafe_api_url(monkeypatch, url):
    _set_env(monkeypatch, {**GOOD_ENV, "IVA_API_URL": url})
    at = AppTest.from_file(APP).run()
    assert at.error


def test_login_gate(monkeypatch):
    _set_env(monkeypatch, GOOD_ENV)
    at = AppTest.from_file(APP).run()
    assert len(at.text_input) == 1 and at.text_input[0].label == "Parola"
    assert not at.sidebar.radio  # nothing behind the gate is rendered

    # form widgets commit only on submit, so set the value and submit in one run
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert at.error and "Hatalı parola" in at.error[0].value

    at.text_input[0].input(GOOD_ENV["IVA_DASHBOARD_PASSWORD"])
    at.button[0].click().run()
    assert at.sidebar.radio[0].options == ["Yeni analiz", "Geçmiş", "İstatistikler"]
