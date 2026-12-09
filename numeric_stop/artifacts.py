"""Verify the two release adapters against the study's training receipts."""
from __future__ import annotations

import json
from pathlib import Path

from . import BASE_MODEL, BASE_REVISION
from .data import sha256

ARMS = ("native", "digit")
ROOT = Path(__file__).resolve().parents[1]


def verified_adapters(directory: Path) -> dict[str, Path]:
    receipts = json.loads((ROOT / "evidence/zero-loop.json").read_text(encoding="utf-8"))["models"]
    adapters = {}
    for arm in ARMS:
        folder = directory / arm
        training = receipts[arm]["training"]
        config = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        if sha256(folder / "adapter_model.safetensors") != training["adapter_sha256"]:
            raise ValueError(f"The {arm} weights differ from the paper's seed-42 adapter.")
        if (config["base_model_name_or_path"] != BASE_MODEL
                or config.get("revision") not in (None, BASE_REVISION)
                or config["peft_type"] != "LORA" or config["task_type"] != "CAUSAL_LM"
                or config["r"] != 8 or config["lora_alpha"] != 16
                or config["lora_dropout"] != 0 or config["bias"] != "none"
                or set(config["target_modules"]) != {"q_proj", "v_proj"}):
            raise ValueError(f"The {arm} configuration differs from the paper's LoRA setup.")
        adapters[arm] = folder
    return adapters
