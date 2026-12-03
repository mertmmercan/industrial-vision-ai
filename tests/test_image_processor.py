import io
import struct
import zlib

import pytest
from PIL import Image

from src.preprocessing.image_processor import ImageValidationError, load_and_validate
from src.utils.config import ImageLimitsConfig
from tests.conftest import make_image_bytes

LIMITS = ImageLimitsConfig(max_upload_bytes=2 * 1024 * 1024, max_pixels=4_000_000, max_side=4096)


def _png_header_only(width: int, height: int) -> bytes:
    """A PNG whose header claims huge dimensions (decompression-bomb style)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * 64)
    sig = b"\x89PNG\r\n\x1a\n"
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_accepts_valid_images(fmt):
    img = load_and_validate(make_image_bytes(fmt), LIMITS)
    assert img.mode == "RGB" and img.size == (128, 128)


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF", "WEBP"])
def test_rejects_other_formats(fmt):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format=fmt)
    with pytest.raises(ImageValidationError):
        load_and_validate(buf.getvalue(), LIMITS)


@pytest.mark.parametrize("payload", [
    b"",
    b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>",
    b"<?php system($_GET['c']); ?>",
    b"MZ\x90\x00" + b"\x00" * 100,
])
def test_rejects_non_images(payload):
    with pytest.raises(ImageValidationError):
        load_and_validate(payload, LIMITS)


def test_rejects_decompression_bomb_header():
    with pytest.raises(ImageValidationError, match="too large"):
        load_and_validate(_png_header_only(50_000, 50_000), LIMITS)


def test_rejects_too_small_and_oversized_side():
    with pytest.raises(ImageValidationError):
        load_and_validate(make_image_bytes(size=(16, 16)), LIMITS)
    with pytest.raises(ImageValidationError):
        load_and_validate(make_image_bytes(size=(5000, 40)), LIMITS)


def test_rejects_truncated_file():
    data = make_image_bytes("PNG", (256, 256))
    with pytest.raises(ImageValidationError):
        load_and_validate(data[: len(data) // 2], LIMITS)


def test_rejects_oversized_bytes():
    small = ImageLimitsConfig(max_upload_bytes=1024)
    with pytest.raises(ImageValidationError, match="too large"):
        load_and_validate(make_image_bytes(size=(256, 256)), small)


def test_strips_metadata_and_trailing_payload():
    img = Image.new("RGB", (64, 64), (120, 130, 140))
    exif = Image.Exif()
    exif[0x010E] = "secret description"  # ImageDescription
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    data = buf.getvalue() + b"<script>polyglot</script>"
    clean = load_and_validate(data, LIMITS)
    assert not clean.info
    assert not clean.getexif()


def test_rejects_animated_png():
    frames = [Image.new("RGB", (64, 64), c) for c in ((255, 0, 0), (0, 255, 0))]
    buf = io.BytesIO()
    frames[0].save(buf, format="PNG", save_all=True, append_images=frames[1:])
    with pytest.raises(ImageValidationError):
        load_and_validate(buf.getvalue(), LIMITS)
