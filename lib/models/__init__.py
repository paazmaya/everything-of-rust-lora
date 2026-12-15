"""Model-specific training defaults and shared dispatch."""

import argparse
import sys
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Any

from ..cli import apply_args_to_config, build_arg_parser, build_resume_epilog, run_training_cli
from ..config import TrainingConfig
from ..dataset import format_alpaca_prompts, format_chatml_prompts
from ..engine import execute_training_pipeline, setup_logging
from . import alodlm, granite, k2_horizon, nanbeige, nemotron3_nano, qwen

MAC = sys.platform == "darwin"
CUDA_PROFILE = "rtx4070" if sys.platform == "win32" else "rtx3090_4090"


@dataclass(frozen=True)
class Model:
    """Registered model defaults, prompt format, and hardware constraints."""

    defaults: TrainingConfig
    profiles: dict[str, dict[str, Any]]
    profile: str
    formatter: Callable[[dict[str, list[str]]], dict[str, list[str]]] = format_chatml_prompts
    memory: float = 12
    allow_mps: bool = False
    detect_variant: Callable[[str], str] | None = None

    def configure(self, args: argparse.Namespace) -> TrainingConfig:
        """Apply CLI overrides and profile-specific model detection."""
        config = apply_args_to_config(deepcopy(self.defaults), args, self.profiles)
        if self.detect_variant:
            config.variant = self.detect_variant(config.model_path)
        return config


MODELS = {
    "qwen3.5-4B": Model(
        TrainingConfig("Qwen/Qwen3.5-4B", "Qwen", output_dir="models/qwen3_5_4b_rust_lora"),
        qwen.QWEN_PROFILES,
        "rtx4070",
    ),
    "qwen3.8-4B": Model(
        TrainingConfig(
            "empero-ai/Qwen3.8-4B-Distill",
            "Qwen3.8-4B",
            output_dir="models/qwen3_8_4b_rust_lora",
            target_modules=qwen.QWEN3_8_TARGET_MODULES,
            gradient_checkpointing=True,
            save_steps=25 if MAC else 50,
        ),
        qwen.QWEN3_8_4B_PROFILES,
        "mac_native" if MAC else "rtx4070",
        memory=8 if MAC else 12,
        allow_mps=True,
    ),
    "qwen3.8-27B": Model(
        TrainingConfig(
            "Qwen/Qwen3.8-27B",
            "Qwen3.8-27B",
            output_dir="models/qwen3_8_27b_rust_lora",
            target_modules=qwen.QWEN3_8_TARGET_MODULES,
            gradient_checkpointing=MAC,
            offload_folder=qwen.DEFAULT_OFFLOAD_FOLDER if MAC else None,
            save_steps=25 if MAC else 50,
        ),
        qwen.QWEN3_8_PROFILES,
        "mac_48gb" if MAC else "rtx3090_4090",
        memory=32 if MAC else 24,
        allow_mps=True,
    ),
    **{
        f"granite4.2-{size}": Model(
            TrainingConfig(
                f"ibm-granite/granite-4.2-{size.lower()}",
                "Granite",
                size,
                output_dir=f"models/granite_4.2_{size.lower()}_rust_lora",
                lora_r=64,
                lora_alpha=128,
                lora_dropout=0.05,
            ),
            granite.HARDWARE_PROFILES,
            CUDA_PROFILE,
            format_alpaca_prompts,
        )
        for size in ("8B", "3B")
    },
    "nemotron3-nano-4B": Model(
        TrainingConfig(
            "NVIDIA/Nemotron-3-Nano-4B", "Nemotron", output_dir="models/nemotron3_nano_rust_lora"
        ),
        nemotron3_nano.HARDWARE_PROFILES,
        "rtx4070",
        detect_variant=nemotron3_nano.detect_model_variant,
    ),
    "k2-horizon-3.7B": Model(
        TrainingConfig(
            "IFM/K2-Horizon-3.7B",
            "K2-Horizon",
            output_dir="models/k2_horizon_rust_lora",
            trust_remote_code=True,
        ),
        k2_horizon.HARDWARE_PROFILES,
        CUDA_PROFILE,
        k2_horizon.format_k2_prompts,
    ),
    "nanbeige4.3-3B": Model(
        TrainingConfig(
            "Nanbeige/Nanbeige4.3-3B",
            "Nanbeige",
            "3B",
            output_dir="models/nanbeige4_3_3b_rust_lora",
            target_modules=nanbeige.NANBEIGE_TARGET_MODULES,
            trust_remote_code=True,
            gradient_checkpointing=True,
            save_steps=25 if MAC else 50,
        ),
        nanbeige.HARDWARE_PROFILES,
        "mac_48gb" if MAC else "rtx4070",
        memory=8 if MAC else 12,
        allow_mps=True,
        formatter=nanbeige.format_nanbeige_prompts,
    ),
    "alodlm-8B": Model(
        TrainingConfig(
            "amazon/ALoDLM-8B",
            "ALoDLM",
            "8B",
            output_dir="models/alodlm_8b_rust_lora",
            gradient_checkpointing=True,
            save_steps=25 if MAC else 50,
        ),
        alodlm.HARDWARE_PROFILES,
        "mac_48gb" if MAC else CUDA_PROFILE,
        memory=16 if MAC else 12,
        allow_mps=True,
    ),
}


def main(argv: list[str] | None = None) -> None:
    """Dispatch the selected model name to the shared training CLI."""
    argv = sys.argv[1:] if argv is None else argv
    selector = argparse.ArgumentParser(
        description="Train a Rust LoRA. Use MODEL --help for options."
    )
    selector.add_argument("model", choices=MODELS)
    name = selector.parse_args(argv[:1]).model
    model = MODELS[name]
    defaults = model.defaults
    profile = model.profiles[model.profile]
    parser = build_arg_parser(
        description=f"Train {name} for Rust development",
        default_model=defaults.model_path,
        default_output_dir=defaults.output_dir,
        hardware_profiles=model.profiles,
        default_profile=model.profile,
        default_max_seq_length=profile["max_seq_length"],
        default_batch_size=profile["batch_size"],
        default_grad_accum=profile["gradient_accumulation_steps"],
        epilog=build_resume_epilog(f"train.py {name}"),
    )
    parser.prog = f"{selector.prog} {name}"
    args = parser.parse_args(argv[1:])
    if name.startswith("granite") and granite.detect_model_variant(args.model_path) == "3B":
        model = MODELS["granite4.2-3B"]
        if args.output_dir == defaults.output_dir:
            args.output_dir = model.defaults.output_dir
    config = model.configure(args)
    logger = setup_logging(name=f"rust_lora.{name}")
    train = partial(
        execute_training_pipeline,
        prompt_formatter_fn=model.formatter,
        min_vram_gb=model.memory,
        allow_mps=model.allow_mps,
        logger=logger,
    )
    run_training_cli(
        config, args, train, min_vram_gb=model.memory, allow_mps=model.allow_mps, logger=logger
    )
