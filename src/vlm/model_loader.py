"""Load a Qwen-VL family model from Hugging Face with safe defaults.

* ``trust_remote_code=False``: never execute Python shipped inside a model repository.
* ``use_kernels=False`` + ``USE_HUB_KERNELS=NO``: never download/execute compiled "hub kernels".
* ``use_safetensors=True``: refuse pickle (.bin) weights.
* ``revision``: pin a commit hash in config for reproducible, tamper-evident downloads.
* ``local_files_only``: set true in production after the first download to avoid network access.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from src.utils.config import ConfigError, VLMConfig

logger = logging.getLogger(__name__)


@dataclass
class LoadedVLM:
    model: Any
    processor: Any
    model_id: str


_COMMIT_HASH = re.compile(r"^[0-9a-f]{40}$")


def check_revision_policy(cfg: VLMConfig, production: bool) -> None:
    """Production must not pull a moving branch ("main") from the Hub."""
    pinned = bool(_COMMIT_HASH.match(cfg.revision))
    if production and not (pinned or cfg.local_files_only):
        raise ConfigError(
            "vlm.revision must be a 40-char commit hash in production (or set vlm.local_files_only: true). "
            "Get it with: python -c \"from huggingface_hub import HfApi; "
            f"print(HfApi().model_info('{cfg.model_id}').sha)\""
        )
    if not pinned:
        logger.warning("VLM revision is not pinned to a commit hash (revision=%s)", cfg.revision)


def disable_hub_kernels() -> None:
    """Block transformers' "hub kernels": compiled native code downloaded from the Hub and executed.

    In transformers 5.x ``use_kernels`` defaults to on whenever the ``kernels`` package is installed
    (it is a hard dependency), which bypasses ``trust_remote_code=False``. Must run before transformers
    is imported; ``use_kernels=False`` below is the second layer.
    """
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def load_vlm(cfg: VLMConfig, production: bool) -> LoadedVLM:
    disable_hub_kernels()
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    check_revision_policy(cfg, production)

    common = {
        "revision": cfg.revision,
        "trust_remote_code": False,
        "local_files_only": cfg.local_files_only,
    }
    model_kwargs: dict[str, Any] = {
        **common,
        "use_safetensors": True,
        "use_kernels": False,
        "device_map": cfg.device_map,
    }

    if cfg.load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("load_in_4bit requires a CUDA GPU; set vlm.load_in_4bit: false for CPU")
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        model_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    logger.info("loading VLM %s@%s (4bit=%s)", cfg.model_id, cfg.revision, cfg.load_in_4bit)
    # revision is passed via **kwargs and enforced by check_revision_policy() above.
    model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, **model_kwargs).eval()  # nosec B615
    processor = AutoProcessor.from_pretrained(cfg.model_id, **common)  # nosec B615
    return LoadedVLM(model=model, processor=processor, model_id=cfg.model_id)
