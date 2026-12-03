"""Model artifact integrity: SHA-256 manifest with a pinned root hash.

Chain of trust:
    config.yaml (manifest_sha256, under code review)  ->  manifest.json  ->  every model file

A model that does not match is never loaded. This matters most for pickle-based formats,
where loading a substituted file means arbitrary code execution.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path, PurePosixPath

MANIFEST_NAME = "manifest.json"
_CHUNK = 1024 * 1024
_MAX_MANIFEST_BYTES = 1024 * 1024


class IntegrityError(RuntimeError):
    """A model artifact is missing, unexpected or has been modified."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _checked_relpath(base: Path, rel: str) -> Path:
    pure = PurePosixPath(rel)
    if pure.is_absolute() or ".." in pure.parts or rel.startswith(("\\", "/")) or ":" in rel:
        raise IntegrityError(f"unsafe path in manifest: {rel!r}")
    full = base / Path(*pure.parts)
    if full.is_symlink():
        raise IntegrityError(f"symlinks are not allowed in model directories: {rel!r}")
    resolved = full.resolve()
    if not resolved.is_relative_to(base.resolve()):
        raise IntegrityError(f"path escapes model directory: {rel!r}")
    return resolved


def write_manifest(model_dir: Path, files: list[Path], extra: dict | None = None) -> tuple[Path, str]:
    """Hash ``files`` (inside ``model_dir``) and write manifest.json. Returns (path, manifest sha256)."""
    model_dir = model_dir.resolve()
    entries = {}
    for f in sorted(files):
        f = f.resolve()
        if not f.is_relative_to(model_dir) or not f.is_file():
            raise IntegrityError(f"cannot add {f} to manifest")
        entries[f.relative_to(model_dir).as_posix()] = sha256_file(f)
    manifest = {"version": 1, "files": entries, **(extra or {})}
    path = model_dir / MANIFEST_NAME
    payload = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


def verify_manifest(model_dir: Path, expected_manifest_sha256: str | None) -> dict:
    """Verify the manifest (against the pinned hash, if given) and every file it lists.

    Returns the parsed manifest. Raises IntegrityError on any mismatch.
    """
    model_dir = model_dir.resolve()
    manifest_path = _checked_relpath(model_dir, MANIFEST_NAME)
    if not manifest_path.is_file():
        raise IntegrityError("manifest.json not found in model directory")
    raw = manifest_path.read_bytes()
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise IntegrityError("manifest.json is too large")

    if expected_manifest_sha256 is not None:
        actual = hashlib.sha256(raw).hexdigest()
        if not hmac.compare_digest(actual, expected_manifest_sha256):
            raise IntegrityError("manifest.json hash does not match configured manifest_sha256")

    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IntegrityError("manifest.json is not valid JSON") from exc
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, dict) or not files:
        raise IntegrityError("manifest.json has no file entries")

    for rel, digest in files.items():
        if not isinstance(rel, str) or not isinstance(digest, str):
            raise IntegrityError("malformed manifest entry")
        path = _checked_relpath(model_dir, rel)
        if not path.is_file():
            raise IntegrityError(f"model file missing: {rel}")
        if not hmac.compare_digest(sha256_file(path), digest.lower()):
            raise IntegrityError(f"hash mismatch for model file: {rel}")
    return manifest


def verified_file(model_dir: Path, manifest: dict, rel: str) -> Path:
    """Return the path of ``rel`` only if the (already verified) manifest covers it."""
    if rel not in manifest.get("files", {}):
        raise IntegrityError(f"{rel} is not covered by the manifest")
    return _checked_relpath(model_dir.resolve(), rel)
