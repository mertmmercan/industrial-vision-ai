"""Configuration loading.

Two sources, kept deliberately separate:

* ``configs/config.yaml``  -> non-secret, versioned settings (validated, unknown keys rejected).
* environment / ``.env``   -> secrets only (API keys, DB URL, dashboard password). Never in YAML,
  never in the image, never in git.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HF_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9:._-]{1,64}$")
_HOSTNAME = re.compile(r"^(\*|\*\.[A-Za-z0-9.-]+|[A-Za-z0-9.-]+|\[[0-9a-fA-F:]+\])$")


class ConfigError(RuntimeError):
    """Raised when configuration is missing or unsafe. The app must not start."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Strict):
    storage_dir: Path = Path("data/inspections")
    models_dir: Path = Path("models")


class ImageLimitsConfig(_Strict):
    max_upload_bytes: int = Field(10 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    max_pixels: int = Field(40_000_000, ge=4096, le=100_000_000)
    max_side: int = Field(8192, ge=64, le=20_000)
    min_side: int = Field(32, ge=8, le=1024)


class QualityConfig(_Strict):
    enabled: bool = True
    min_blur_variance: float = Field(15.0, ge=0)
    min_brightness: float = Field(20.0, ge=0, le=255)
    max_brightness: float = Field(235.0, ge=0, le=255)


class AnomalyDetectionConfig(_Strict):
    name: str = Field("patchcore-mvtec-bottle", pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    backend: Literal["openvino", "torch"] = "openvino"
    # Directory produced by src.anomaly_detection.train, relative to paths.models_dir.
    model_dir: Path = Path("anomaly_detection/bottle")
    # Pins manifest.json. Required in production; printed by the training script.
    manifest_sha256: str | None = None
    # TorchInferencer uses pickle (torch.load(weights_only=False)) -> arbitrary code execution
    # if the file is ever replaced. Must be opted into explicitly.
    allow_pickle_model: bool = False
    device: str = "CPU"

    @field_validator("manifest_sha256")
    @classmethod
    def _hex(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip().lower()
        if not _HEX64.match(v):
            raise ValueError("manifest_sha256 must be 64 lowercase hex characters")
        return v

    @field_validator("device")
    @classmethod
    def _device(cls, v: str) -> str:
        if not _SAFE_TOKEN.match(v):
            raise ValueError("invalid device string")
        return v

    @field_validator("model_dir")
    @classmethod
    def _relative(cls, v: Path) -> Path:
        if v.is_absolute() or ".." in v.parts:
            raise ValueError("model_dir must be a relative path inside models_dir")
        return v


class DecisionConfig(_Strict):
    """Decision thresholds on the normalised anomaly score (0..1).

    These are defaults only. Calibrate them on a labelled validation set before relying on them.
    """

    pass_below: float = Field(0.5, ge=0.0, le=1.0)
    reject_at_or_above: float = Field(0.95, ge=0.0, le=1.0)
    # Poor image quality never yields PASS: the part goes to human review instead.
    quality_gate: bool = True
    # Pixels of the normalised anomaly map at/above this value form the defect region.
    region_threshold: float = Field(0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _order(self) -> DecisionConfig:
        if self.pass_below > self.reject_at_or_above:
            raise ValueError("pass_below must be <= reject_at_or_above")
        return self


class VLMConfig(_Strict):
    enabled: bool = True
    model_id: str = "Qwen/Qwen3-VL-2B-Instruct"
    # Pin to a commit hash for reproducible and tamper-evident downloads.
    revision: str = "main"
    local_files_only: bool = False
    load_in_4bit: bool = True
    device_map: str = "auto"
    max_new_tokens: int = Field(384, ge=32, le=1024)
    max_image_side: int = Field(768, ge=224, le=2048)
    only_when_anomalous: bool = True
    report_language: Literal["tr", "en"] = "tr"

    @field_validator("model_id")
    @classmethod
    def _model_id(cls, v: str) -> str:
        if not _HF_MODEL_ID.match(v) or ".." in v:
            raise ValueError("model_id must look like 'organisation/model-name'")
        return v

    @field_validator("revision", "device_map")
    @classmethod
    def _token(cls, v: str) -> str:
        if not _SAFE_TOKEN.match(v):
            raise ValueError("invalid value")
        return v


class APIConfig(_Strict):
    rate_limit_per_minute: int = Field(30, ge=1, le=10_000)
    auth_failures_per_minute: int = Field(20, ge=1, le=1000)
    max_concurrent_inferences: int = Field(1, ge=1, le=16)
    queue_timeout_seconds: float = Field(30.0, gt=0, le=600)
    allowed_hosts: list[str] = Field(default_factory=lambda: ["localhost", "127.0.0.1"])
    cors_origins: list[str] = Field(default_factory=list)
    enable_hsts: bool = False
    store_images: bool = True
    max_list_limit: int = Field(100, ge=1, le=1000)

    @field_validator("allowed_hosts")
    @classmethod
    def _hosts(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("allowed_hosts must not be empty")
        for h in v:
            if not _HOSTNAME.match(h):
                raise ValueError(f"invalid host pattern: {h!r}")
        return v

    @field_validator("cors_origins")
    @classmethod
    def _origins(cls, v: list[str]) -> list[str]:
        for o in v:
            if o == "*" or not re.match(r"^https?://[A-Za-z0-9.-]+(:\d{1,5})?$", o):
                raise ValueError(f"CORS origin must be an explicit http(s) origin, got {o!r}")
        return v


class AppConfig(_Strict):
    environment: Literal["development", "production"] = "production"
    paths: PathsConfig = PathsConfig()
    image_limits: ImageLimitsConfig = ImageLimitsConfig()
    quality: QualityConfig = QualityConfig()
    anomaly_detection: AnomalyDetectionConfig = AnomalyDetectionConfig()
    decision: DecisionConfig = DecisionConfig()
    vlm: VLMConfig = VLMConfig()
    api: APIConfig = APIConfig()

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    def resolve(self, p: Path) -> Path:
        """Resolve a configured path relative to the project root."""
        return (p if p.is_absolute() else PROJECT_ROOT / p).resolve()

    @property
    def storage_dir(self) -> Path:
        return self.resolve(self.paths.storage_dir)

    @property
    def models_dir(self) -> Path:
        return self.resolve(self.paths.models_dir)

    @property
    def anomaly_model_dir(self) -> Path:
        return safe_join(self.models_dir, self.anomaly_detection.model_dir)


class Secrets(BaseSettings):
    """Secrets come only from the environment (or a local, git-ignored .env file).

    API keys are NOT configured here: they live (hashed) in the database, see src/storage/api_keys.py.
    """

    model_config = SettingsConfigDict(env_prefix="IVA_", env_file=".env", extra="ignore")

    database_url: SecretStr | None = None
    config_path: Path = Path("configs/config.yaml")
    environment: Literal["development", "production"] | None = None


def safe_join(base: Path, *parts: str | Path) -> Path:
    """Join paths and guarantee the result stays inside ``base`` (blocks ``..`` / absolute escapes)."""
    base_resolved = base.resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise ConfigError("path escapes its base directory")
    return candidate


def load_config(path: Path | None = None, environment_override: str | None = None) -> AppConfig:
    path = path or Path("configs/config.yaml")
    path = path if path.is_absolute() else PROJECT_ROOT / path
    try:
        with path.open("r", encoding="utf-8") as fh:
            # safe_load: never instantiate arbitrary Python objects from YAML.
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    if not isinstance(data, dict):
        raise ConfigError("config root must be a mapping")
    if environment_override:
        data["environment"] = environment_override
    return AppConfig.model_validate(data)


def resolve_database_url(config: AppConfig, secrets: Secrets) -> str:
    if secrets.database_url is not None:
        url = secrets.database_url.get_secret_value().strip()
        if not url:
            raise ConfigError("IVA_DATABASE_URL is empty")
        return url
    if config.is_production:
        raise ConfigError("IVA_DATABASE_URL must be set in production")
    db_path = PROJECT_ROOT / "data" / "inspections.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.as_posix()}"
