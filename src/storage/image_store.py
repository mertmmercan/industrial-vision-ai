"""Image storage on disk.

File names are derived only from a server-generated UUID and a fixed kind, never from user input.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Literal

ImageKind = Literal["original", "overlay"]
_KINDS: tuple[str, ...] = ("original", "overlay")


class ImageStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, inspection_id: uuid.UUID, kind: ImageKind) -> Path:
        if not isinstance(inspection_id, uuid.UUID) or kind not in _KINDS:
            raise ValueError("invalid image reference")
        path = (self.root / f"{inspection_id.hex}_{kind}.png").resolve()
        if path.parent != self.root:
            raise ValueError("invalid image path")
        return path

    def save(self, inspection_id: uuid.UUID, kind: ImageKind, png_bytes: bytes) -> None:
        path = self.path_for(inspection_id, kind)
        # O_EXCL: never overwrite; 0o600: readable by the service user only (POSIX).
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(png_bytes)

    def get(self, inspection_id: uuid.UUID, kind: ImageKind) -> Path | None:
        path = self.path_for(inspection_id, kind)
        # path_for() returns a resolved path, so check the link itself on the unresolved name.
        if (self.root / path.name).is_symlink():
            return None
        return path if path.is_file() else None
