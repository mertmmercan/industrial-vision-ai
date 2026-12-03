import hashlib
import json

import pytest

from src.security.integrity import IntegrityError, verify_manifest, write_manifest
from src.storage.image_store import ImageStore
from src.utils.config import AppConfig, ConfigError, load_config, safe_join


def _model_dir(tmp_path):
    d = tmp_path / "model"
    (d / "weights" / "openvino").mkdir(parents=True)
    (d / "weights" / "openvino" / "model.xml").write_text("<xml/>")
    (d / "weights" / "openvino" / "model.bin").write_bytes(b"\x00" * 32)
    files = list((d / "weights").rglob("*.*"))
    _, digest = write_manifest(d, files)
    return d, digest


def test_manifest_roundtrip(tmp_path):
    d, digest = _model_dir(tmp_path)
    assert "weights/openvino/model.bin" in verify_manifest(d, digest)["files"]


def test_tampered_weights_rejected(tmp_path):
    d, digest = _model_dir(tmp_path)
    (d / "weights" / "openvino" / "model.bin").write_bytes(b"\x01" * 32)
    with pytest.raises(IntegrityError):
        verify_manifest(d, digest)


def test_tampered_manifest_rejected(tmp_path):
    d, digest = _model_dir(tmp_path)
    m = json.loads((d / "manifest.json").read_text())
    m["note"] = "x"
    (d / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(IntegrityError):
        verify_manifest(d, digest)


@pytest.mark.parametrize("evil", ["../outside.txt", "/etc/passwd", "C:/Windows/win.ini", "..\\x"])
def test_manifest_path_traversal_rejected(tmp_path, evil):
    d = tmp_path / "model"
    d.mkdir()
    (tmp_path / "outside.txt").write_text("x")
    raw = json.dumps({"version": 1, "files": {evil: "0" * 64}}).encode()
    (d / "manifest.json").write_bytes(raw)
    with pytest.raises(IntegrityError):
        verify_manifest(d, hashlib.sha256(raw).hexdigest())


def test_safe_join_blocks_escape(tmp_path):
    with pytest.raises(ConfigError):
        safe_join(tmp_path, "../x")
    assert safe_join(tmp_path, "a/b").is_relative_to(tmp_path.resolve())


def test_config_rejects_unknown_and_unsafe_values(tmp_path):
    with pytest.raises(ValueError):
        AppConfig.model_validate({"api": {"cors_origins": ["*"]}})
    with pytest.raises(ValueError):
        AppConfig.model_validate({"anomaly_detection": {"model_dir": "../../etc"}})
    with pytest.raises(ValueError):
        AppConfig.model_validate({"vlm": {"model_id": "../evil"}})
    with pytest.raises(ValueError):
        AppConfig.model_validate({"unexpected_key": 1})


def test_yaml_is_loaded_safely(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("environment: !!python/object/apply:os.system ['echo pwned']\n")
    with pytest.raises(Exception) as exc_info:
        load_config(p)
    assert "ConstructorError" in type(exc_info.value).__name__


def test_default_config_file_is_valid():
    cfg = load_config()
    assert cfg.anomaly_detection.backend == "openvino"
    assert cfg.anomaly_detection.allow_pickle_model is False


def test_image_store_paths(tmp_path):
    import uuid

    store = ImageStore(tmp_path)
    uid = uuid.uuid4()
    assert store.path_for(uid, "overlay").parent == tmp_path.resolve()
    with pytest.raises(ValueError):
        store.path_for(uid, "../../x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd", "original")  # type: ignore[arg-type]
    store.save(uid, "original", b"png")
    with pytest.raises(FileExistsError):
        store.save(uid, "original", b"overwrite")
