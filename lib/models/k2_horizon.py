"""IFM K2-Horizon profiles and prompt formatting."""

from typing import Any

from ..dataset import DEFAULT_RUST_SYSTEM_PROMPT

HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "rtx4070": {
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 1024,
        "load_in_4bit": True,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 4070 (12GB VRAM) - 4-bit QLoRA default",
    },
    "rtx3090_4090": {
        "batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_seq_length": 2048,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 3090/4090 (24GB VRAM) - 16-bit bf16 LoRA",
    },
    "rtx6000": {
        "batch_size": 2,
        "gradient_accumulation_steps": 2,
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA RTX 6000 Ada (48GB VRAM) - larger context and batches",
    },
    "a100": {
        "batch_size": 2,
        "gradient_accumulation_steps": 2,
        "max_seq_length": 4096,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA A100 40GB - data center",
    },
    "a100_80gb": {
        "batch_size": 4,
        "gradient_accumulation_steps": 2,
        "max_seq_length": 8192,
        "load_in_4bit": False,
        "save_steps": 50,
        "save_total_limit": 3,
        "description": "NVIDIA A100/H100 80GB - long context training",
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
IM_START = "<|ifm|im_start|>"
IM_END = "<|ifm|im_end|>"

K2_PROMPT_TEMPLATE = (
    f"{IM_START}system\n"
    f"{DEFAULT_RUST_SYSTEM_PROMPT}{IM_END}\n"
    f"{IM_START}user\n"
    "{user_message}"
    f"{IM_END}\n"
    f"{IM_START}assistant\n"
    "<ifm|think>\n"
    f"</ifm|think>{{output_message}}{IM_END}"
)


def format_k2_prompts(examples: dict[str, list[str]]) -> dict[str, list[str]]:
    """Format instruction examples into K2-Horizon ChatML format."""
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts: list[str] = []
    for instruction, input_text, output in zip(instructions, inputs, outputs, strict=False):
        user_msg = f"{instruction}\n{input_text}" if input_text else instruction
        text = K2_PROMPT_TEMPLATE.format(
            user_message=user_msg,
            output_message=output,
        )
        texts.append(text)
    return {"text": texts}
