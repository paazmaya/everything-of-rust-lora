"""IBM Granite variants and hardware profiles."""

import re
from typing import Any

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "rtx4070": {
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_seq_length": 2048,
        "load_in_4bit": True,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 4070 (12GB VRAM) - 4-bit QLoRA",
    },
    "rtx3090_4090": {
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_seq_length": 4096,
        "load_in_4bit": True,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 3090/4090 (24GB VRAM) - 4-bit QLoRA default",
    },
    "rtx6000": {
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 6000 Ada (48GB VRAM) - 16-bit bf16 LoRA",
    },
    "a100": {
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA A100 40GB/80GB - 16-bit bf16 LoRA",
    },
    "dev": {
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_seq_length": 512,
        "load_in_4bit": True,
        "save_steps": 5,
        "save_total_limit": 2,
        "description": "Development profile - fast iteration and minimal VRAM",
    },
}


def detect_model_variant(model_path: str) -> str:
    """Detect the model variant (8B or 3B) from the model ID or path."""
    if re.search(r"3b", model_path, re.IGNORECASE):
        return "3B"
    elif re.search(r"8b", model_path, re.IGNORECASE):
        return "8B"
    return "8B"
