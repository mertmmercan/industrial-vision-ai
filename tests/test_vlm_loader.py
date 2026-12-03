"""The VLM loader must never enable remote code or Hub kernels. Uses fake modules: no model is loaded."""

import sys
import types

import pytest

from src.utils.config import ConfigError, VLMConfig
from src.vlm import model_loader

PINNED = "89644892e4d85e24eaac8bacfd4f463576704203"


@pytest.fixture
def fake_libs(monkeypatch):
    calls = {}

    class _Model:
        def eval(self):
            return self

    class AutoModelForImageTextToText:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["model"] = kwargs
            return _Model()

    class AutoProcessor:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["processor"] = kwargs
            return object()

    transformers = types.ModuleType("transformers")
    transformers.AutoModelForImageTextToText = AutoModelForImageTextToText
    transformers.AutoProcessor = AutoProcessor
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.float32 = "float32"
    torch.bfloat16 = "bfloat16"
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    return calls


def test_loader_disables_remote_code_and_hub_kernels(fake_libs):
    cfg = VLMConfig(revision=PINNED, load_in_4bit=False)
    model_loader.load_vlm(cfg, production=True)
    m, p = fake_libs["model"], fake_libs["processor"]
    assert m["trust_remote_code"] is False and p["trust_remote_code"] is False
    assert m["use_kernels"] is False
    assert m["use_safetensors"] is True
    assert m["revision"] == PINNED and p["revision"] == PINNED
    import os

    assert os.environ["USE_HUB_KERNELS"] == "NO"


def test_production_requires_pinned_revision(fake_libs):
    with pytest.raises(ConfigError):
        model_loader.load_vlm(VLMConfig(revision="main", load_in_4bit=False), production=True)
    # allowed when the model is only read from the local cache
    model_loader.load_vlm(VLMConfig(revision="main", local_files_only=True, load_in_4bit=False), production=True)
