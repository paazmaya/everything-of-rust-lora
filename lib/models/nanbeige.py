"""Nanbeige profiles, target modules, and prompt formatting."""

from typing import Any

from ..dataset import DEFAULT_RUST_SYSTEM_PROMPT

NANBEIGE_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "mac_48gb": {
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_seq_length": 1024,
        "load_in_4bit": False,
        "gradient_checkpointing": True,
        "offload_folder": None,
        "save_steps": 25,
        "save_total_limit": 3,
        "description": "Apple Silicon Mac (32GB-48GB Unified RAM) - bf16 LoRA",
    },
    "mac_fast": {
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 512,
        "load_in_4bit": False,
        "gradient_checkpointing": True,
        "offload_folder": None,
        "save_steps": 5,
        "save_total_limit": 2,
        "description": "Apple Silicon Mac fast iteration profile (512 tokens)",
    },
    "rtx4070": {
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 2048,
        "load_in_4bit": True,
        "gradient_checkpointing": True,
        "offload_folder": None,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 4070 / 3060 (12GB VRAM) - 4-bit QLoRA",
    },
    "rtx3090_4090": {
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_seq_length": 4096,
        "load_in_4bit": True,
        "gradient_checkpointing": True,
        "offload_folder": None,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 3090 / 4090 (24GB VRAM) - 4-bit QLoRA",
    },
    "rtx6000": {
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "gradient_checkpointing": True,
        "offload_folder": None,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 6000 Ada (48GB VRAM) - bf16 LoRA",
    },
    "a100": {
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 8192,
        "load_in_4bit": False,
        "gradient_checkpointing": False,
        "offload_folder": None,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA A100 / H100 (40GB-80GB VRAM) - bf16 LoRA",
    },
    "dev": {
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_seq_length": 256,
        "load_in_4bit": True,
        "gradient_checkpointing": True,
        "offload_folder": None,
        "save_steps": 5,
        "save_total_limit": 2,
        "description": "Development profile - minimal memory and fast iteration",
    },
}

NANBEIGE_PROMPT_TEMPLATE = (
    "<|im_start|>system\n"
    "{system_prompt}<|im_end|>\n"
    "<|im_start|>user\n"
    "{user_message}<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
    "{assistant_message}<|im_end|>"
)


def format_nanbeige_prompts(
    examples: dict[str, list[str]],
    system_prompt: str = DEFAULT_RUST_SYSTEM_PROMPT,
) -> dict[str, list[str]]:
    """Format instruction examples with Nanbeige's non-thinking ChatML layout."""
    texts: list[str] = []
    for instruction, input_text, output in zip(
        examples["instruction"], examples["input"], examples["output"], strict=False
    ):
        user_message = f"{instruction}\n{input_text}" if input_text else instruction
        texts.append(
            NANBEIGE_PROMPT_TEMPLATE.format(
                system_prompt=system_prompt,
                user_message=user_message,
                assistant_message=output,
            )
        )
    return {"text": texts}
