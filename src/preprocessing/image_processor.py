"""Image validation and pre-processing.

Every image entering the system (API upload, CLI, dashboard) goes through
:func:`load_and_validate`. It treats input as hostile:

* size limit on the raw bytes,
* magic-byte check (the client's filename / Content-Type are never trusted),
* decoder allow-list (only JPEG and PNG decoders are ever invoked),
* dimension limits *before* decoding pixels (decompression-bomb protection),
* full decode inside a try-block, truncated files rejected,
* the image is rebuilt from raw pixels, which drops EXIF/ICC/text chunks and any trailing payload.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFile, ImageOps

from src.utils.config import ImageLimitsConfig, QualityConfig

# Global hardening of Pillow.
ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 100_000_000  # hard ceiling; per-call limits below are stricter

_MAGIC = (
    (b"\xff\xd8\xff", "JPEG"),
    (b"\x89PNG\r\n\x1a\n", "PNG"),
)
_ALLOWED_DECODERS = ["JPEG", "PNG"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ImageValidationError(ValueError):
    """The input is not an acceptable image. The message is safe to show to clients."""


@dataclass(frozen=True)
class QualityReport:
    blur_variance: float
    brightness: float
    warnings: list[str] = field(default_factory=list)

    @property
    def acceptable(self) -> bool:
        return not self.warnings


def sniff_format(data: bytes) -> str | None:
    for magic, fmt in _MAGIC:
        if data.startswith(magic):
            return fmt
    return None


def load_and_validate(data: bytes, limits: ImageLimitsConfig) -> Image.Image:
    """Decode untrusted bytes into a clean RGB image or raise ImageValidationError."""
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise ImageValidationError("Empty file.")
    if len(data) > limits.max_upload_bytes:
        raise ImageValidationError("File is too large.")

    fmt = sniff_format(bytes(data[:16]))
    if fmt is None:
        raise ImageValidationError("Unsupported file type. Only JPEG and PNG are accepted.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            # 1) Header only: check format and dimensions before any pixel decoding.
            with Image.open(io.BytesIO(data), formats=[fmt]) as probe:
                if probe.format != fmt:
                    raise ImageValidationError("File content does not match its type.")
                _check_dimensions(probe.size, limits)
                if getattr(probe, "n_frames", 1) != 1:
                    raise ImageValidationError("Animated / multi-frame images are not accepted.")
                probe.verify()

            # 2) Full decode (verify() leaves the object unusable, so reopen).
            with Image.open(io.BytesIO(data), formats=[fmt]) as img:
                img.load()
                img = ImageOps.exif_transpose(img)  # honour orientation, then metadata is dropped
                _check_dimensions(img.size, limits)
                rgb = img.convert("RGB")
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("Image dimensions are too large.") from exc
    except (OSError, SyntaxError, ValueError, EOFError, Image.UnidentifiedImageError) as exc:
        raise ImageValidationError("Image could not be decoded (corrupt or truncated).") from exc
    except Exception as exc:  # decoder bugs must not leak details or crash the worker
        raise ImageValidationError("Image could not be processed.") from exc

    # 3) Rebuild from raw pixels: no metadata, no trailing data, no palette tricks.
    clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    return clean


def _check_dimensions(size: tuple[int, int], limits: ImageLimitsConfig) -> None:
    w, h = size
    if w < limits.min_side or h < limits.min_side:
        raise ImageValidationError("Image is too small.")
    if w > limits.max_side or h > limits.max_side or w * h > limits.max_pixels:
        raise ImageValidationError("Image dimensions are too large.")


def quality_check(img: Image.Image, cfg: QualityConfig) -> QualityReport:
    """Cheap capture-quality checks (focus and exposure)."""
    import cv2

    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    # Downscale large images so the check stays fast and comparable across resolutions.
    if max(gray.shape) > 1024:
        scale = 1024 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    issues: list[str] = []
    if cfg.enabled:
        if blur < cfg.min_blur_variance:
            issues.append("image_blurry")
        if brightness < cfg.min_brightness:
            issues.append("image_too_dark")
        if brightness > cfg.max_brightness:
            issues.append("image_too_bright")
    return QualityReport(blur_variance=round(blur, 2), brightness=round(brightness, 2), warnings=issues)


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)


def center_crop(img: Image.Image, ratio: float) -> Image.Image:
    """Crop the central ``ratio`` (0-1] of the image, e.g. to remove conveyor background."""
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1]")
    w, h = img.size
    cw, ch = round(w * ratio), round(h * ratio)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def to_model_tensor(img: Image.Image, size: int = 256) -> np.ndarray:
    """Resize + ImageNet-normalise to a float32 CHW array (for custom models / experiments).

    Anomalib exports already embed their own pre-processing; do not apply this before them.
    """
    resized = img.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1).copy()


def to_png_bytes(img: Image.Image) -> bytes:
    """Re-encode as PNG (metadata-free). Used for storage and for responses."""
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()
