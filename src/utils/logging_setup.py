"""Logging setup. Never log secrets, raw image bytes or full VLM output."""

from __future__ import annotations

import logging
import re

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def safe_for_log(value: object, max_len: int = 200) -> str:
    """Neutralise CR/LF and control characters to prevent log injection."""
    text = _CONTROL.sub("?", str(value))
    return text[:max_len]


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Third-party libraries can be very chatty (and sometimes echo request data).
    for noisy in ("httpx", "urllib3", "PIL", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
