"""Strict schemas for VLM output and inspection reports."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

PRODUCT_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
MAX_DESCRIPTION_CHARS = 400
MAX_DESCRIPTION_SENTENCES = 2   # the prompt asks for at most two; small models tend to repeat themselves
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class InspectionStatus(StrEnum):
    PASS = "PASS"  # noqa: S105  # nosec B105 - status label, not a password
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    REJECT = "REJECT"


class DefectType(StrEnum):
    surface_scratch = "surface_scratch"
    crack = "crack"
    deformation = "deformation"
    contamination = "contamination"
    hole = "hole"
    missing_part = "missing_part"
    discoloration = "discoloration"
    misprint = "misprint"
    other = "other"
    none = "none"
    unknown = "unknown"  # set by the system only (VLM disabled / failed)


class Severity(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"
    unknown = "unknown"


VLMStatus = Literal["ok", "invalid_output", "error", "skipped", "disabled"]

# Control chars, zero-width chars and bidi overrides ("Trojan Source" style text). Built with chr() so the
# source file itself contains no invisible characters.
_INVISIBLE_RANGES = ((0x00, 0x08), (0x0B, 0x1F), (0x7F, 0x9F), (0x200B, 0x200F), (0x202A, 0x202E),
                     (0x2060, 0x2069), (0xFEFF, 0xFEFF))
_CONTROL_OR_FORMAT = re.compile(
    "[" + "".join(f"{re.escape(chr(a))}-{re.escape(chr(b))}" for a, b in _INVISIBLE_RANGES) + "]"
)


def sanitize_text(value: object, max_chars: int = MAX_DESCRIPTION_CHARS) -> str:
    """Normalise untrusted model text: drop control / bidi-override chars, collapse whitespace, cap length."""
    text = unicodedata.normalize("NFKC", str(value))
    text = _CONTROL_OR_FORMAT.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return text


def limit_sentences(text: str, max_sentences: int = MAX_DESCRIPTION_SENTENCES) -> str:
    """Drop repeated sentences and keep at most ``max_sentences``."""
    kept: list[str] = []
    seen: set[str] = set()
    for sentence in _SENTENCE_SPLIT.split(text):
        key = sentence.casefold().strip(" .!?")
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(sentence)
        if len(kept) == max_sentences:
            break
    return " ".join(kept)


class VLMDefectAnalysis(BaseModel):
    """What we accept from the VLM. Anything else in its output is ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    defect_type: DefectType
    severity: Severity
    description: str = Field(min_length=1)

    @field_validator("defect_type", "severity", mode="before")
    @classmethod
    def _lower(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("defect_type")
    @classmethod
    def _not_unknown(cls, v: DefectType) -> DefectType:
        if v is DefectType.unknown:
            raise ValueError("'unknown' is reserved")
        return v

    @field_validator("description", mode="before")
    @classmethod
    def _clean(cls, v: object) -> str:
        if not isinstance(v, str):
            raise ValueError("description must be a string")
        return limit_sentences(sanitize_text(v))


class DefectInfo(BaseModel):
    type: DefectType
    location: str | None
    bbox: tuple[int, int, int, int] | None = Field(None, description="x, y, width, height (pixels)")
    area_ratio: float | None = None
    description: str | None
    severity: Severity


class ImageQuality(BaseModel):
    acceptable: bool
    blur_variance: float
    brightness: float
    warnings: list[str]


class ModelInfo(BaseModel):
    anomaly_detector: str
    vlm: str | None


class InspectionReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    inspection_id: str
    product_id: str = Field(pattern=PRODUCT_ID_PATTERN)
    created_at: datetime
    inspection_status: InspectionStatus
    anomaly_detected: bool
    anomaly_score: float = Field(ge=0.0, le=1.0)
    defect: DefectInfo | None
    recommendation: str
    vlm_status: VLMStatus
    image_quality: ImageQuality
    image_size: tuple[int, int]
    models: ModelInfo
    processing_ms: dict[str, int]
    disclaimer: str


class InspectionSummary(BaseModel):
    inspection_id: str
    product_id: str
    created_at: datetime
    inspection_status: InspectionStatus
    anomaly_score: float
    defect_type: DefectType


class ProductStats(BaseModel):
    product_id: str
    total: int
    passed: int
    review_required: int
    rejected: int
    mean_anomaly_score: float
