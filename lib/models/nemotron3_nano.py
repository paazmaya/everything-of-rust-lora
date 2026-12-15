"""NVIDIA Nemotron profiles and variant detection."""

from typing import Any

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "rtx4070": {
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 1024,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 4070 (12GB VRAM) - recommended default",
    },
    "rtx6000": {
        "batch_size": 2,
        "gradient_accumulation_steps": 2,
        "max_seq_length": 2048,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 6000 (24GB VRAM) - larger batches",
    },
    "a100": {
        "batch_size": 4,
        "gradient_accumulation_steps": 1,
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA A100 (40GB VRAM) - high-end",
    },
    "a100_80gb": {
        "batch_size": 8,
        "gradient_accumulation_steps": 1,
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA A100 80GB - flagship",
    },
    "dev": {
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_seq_length": 512,
        "load_in_4bit": True,
        "save_steps": 5,
        "save_total_limit": 2,
        "description": "Development profile - minimal VRAM, fast iteration",
    },
}


def detect_model_variant(model_path: str) -> str:
    """Detect Nemotron model variant from path or HuggingFace ID."""
    model_lower = model_path.lower()
    if "3.5" in model_path or "lightning" in model_lower:
        return "3.5-Lightning"
    elif "nano" in model_lower or "3-nano" in model_path:
        return "3-Nano"
    return "unknown"
