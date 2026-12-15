"""
Execution engine for dual-backend model loading and SFT training.
"""

import inspect
import json
import logging
import math
import os
import sys
import warnings
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import torch
from transformers import TrainingArguments
from transformers.trainer_utils import TrainOutput
from trl.trainer.sft_trainer import SFTTrainer

from .checkpoint_benchmark import CheckpointBenchmarkCallback, PromptFormatter
from .config import TrainingConfig
from .corpus import verify_artifacts
from .dataset import check_training_lengths, format_chatml_prompts, load_and_prepare_dataset
from .validation import run_preflight_checks

# Suppress known upstream third-party deprecation warnings
warnings.filterwarnings("ignore", category=FutureWarning, module=r"trl(\..*)?")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"huggingface_hub(\..*)?")
warnings.filterwarnings("ignore", message=r".*BestOfNSampler.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=r".*HF_HUB_ENABLE_HF_TRANSFER.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=r".*torch_dtype.*is deprecated.*", category=UserWarning)

DEFAULT_ENGINE_LOGGER = "rust_lora.engine"


class _PretrainedFactory[T](Protocol):
    def from_pretrained(self, path: str, /, **kwargs: Any) -> T:
        """Load an object from a model identifier or path."""
        ...


class _Trainable(Protocol):
    def train(self, *, resume_from_checkpoint: str | None = None) -> TrainOutput:
        """Train from scratch or resume at a checkpoint."""
        ...


def _peft_bias(value: str) -> Literal["none", "all", "lora_only"]:
    if value not in ("none", "all", "lora_only"):
        raise ValueError(f"Invalid LoRA bias: {value}")
    return value


def _trainer_parameters() -> set[str]:
    try:
        return set(inspect.signature(SFTTrainer).parameters)
    except (ValueError, TypeError):  # pragma: no cover
        return {"processing_class", "tokenizer"}


_SFT_INIT_PARAMS = _trainer_parameters()


def setup_logging(name: str = "rust_lora", verbose: bool = False) -> logging.Logger:
    """Configure standard logging with timestamps and levels."""
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)-8s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(name)


def get_optimal_dtype() -> torch.dtype:
    """Determine the optimal floating point precision for current hardware (CUDA, MPS, CPU)."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Apple Silicon MPS supports bfloat16 in PyTorch 2.x
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def patch_caching_allocator_warmup() -> None:
    """Patch transformers caching_allocator_warmup to safely handle buffer size limits on MPS and other accelerators."""
    try:
        import transformers.modeling_utils as mu

        orig_warmup = getattr(mu, "caching_allocator_warmup", None)
        if orig_warmup is not None:
            if not getattr(orig_warmup, "_is_safe_patched", False):

                def safe_caching_allocator_warmup(
                    model: Any, expanded_device_map: Any, hf_quantizer: Any
                ) -> None:
                    """Run warmup while tolerating unsupported accelerator paths."""
                    try:
                        orig_warmup(model, expanded_device_map, hf_quantizer)
                    except (RuntimeError, ValueError) as exc:
                        log = logging.getLogger(DEFAULT_ENGINE_LOGGER)
                        log.debug(f"Suppressed accelerator warmup exception: {exc}")

                safe_caching_allocator_warmup._is_safe_patched = True  # type: ignore[attr-defined]
                mu.caching_allocator_warmup = safe_caching_allocator_warmup
    except ImportError:
        pass


patch_caching_allocator_warmup()


def cleanup_unsloth_patches() -> None:
    """Revert any monkey-patches introduced by unsloth on non-CUDA / Darwin platforms."""
    tensor_to = getattr(torch.Tensor, "to", None)
    if getattr(tensor_to, "_unsloth_mlx_cuda_noop", False):
        torch.Tensor.to = getattr(tensor_to, "_unsloth_original_to", torch.Tensor.to)

    tensor_cuda = getattr(torch.Tensor, "cuda", None)
    if getattr(tensor_cuda, "_unsloth_mlx_cuda_noop", False):
        orig_cuda = getattr(tensor_cuda, "_unsloth_original_cuda", None)
        if orig_cuda is not None:
            torch.Tensor.cuda = orig_cuda

    cuda = getattr(torch, "cuda", None)
    if cuda is not None and getattr(cuda, "_unsloth_mlx_cuda_compat_api", False):
        cuda._unsloth_mlx_cuda_compat_api = False
        cuda.device_count = lambda: 0
        if hasattr(cuda, "current_device"):
            delattr(cuda, "current_device")


def get_default_target_device() -> str:
    """Determine the default target device for rematerializing adapters."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _rematerialize_module_adapter(
    module: Any,
    adapter_name: str,
    target_device: str | torch.device,
    dtype: torch.dtype,
) -> bool:
    """Rematerialize a single adapter if its weights are on meta device."""
    import torch.nn as nn

    layer_a = module.lora_A[adapter_name]
    layer_b = module.lora_B[adapter_name]
    weight = getattr(layer_a, "weight", None)
    if weight is None or getattr(weight, "device", None) is None or weight.device.type != "meta":
        return False

    new_a = nn.Linear(
        layer_a.in_features,
        layer_a.out_features,
        bias=False,
        device=target_device,
        dtype=dtype,
    )
    nn.init.kaiming_uniform_(new_a.weight, a=math.sqrt(5))
    module.lora_A[adapter_name] = new_a

    new_b = nn.Linear(
        layer_b.in_features,
        layer_b.out_features,
        bias=False,
        device=target_device,
        dtype=dtype,
    )
    nn.init.zeros_(new_b.weight)
    module.lora_B[adapter_name] = new_b
    return True


def _rematerialize_module_if_needed(
    module: Any,
    target_device: str | torch.device,
    dtype: torch.dtype,
) -> int:
    """Rematerialize all adapters of a module if on meta device, returning count."""
    if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
        return 0

    count = 0
    for adapter_name in module.lora_A:
        if _rematerialize_module_adapter(module, adapter_name, target_device, dtype):
            count += 1
    return count


def rematerialize_meta_adapters(
    model: Any,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Ensure any LoRA adapter parameters residing on the 'meta' device (due to base model disk offload)
    are re-materialized with initialized storage on the active compute device.
    """
    target_device = device if device is not None else get_default_target_device()

    fixed_count = 0
    for _, module in model.named_modules():
        fixed_count += _rematerialize_module_if_needed(module, target_device, dtype)

    return fixed_count


def extract_checkpoint_step(entry: os.DirEntry[str], require_valid: bool) -> int | None:
    """Extract step number if entry is a valid checkpoint directory."""
    if not (entry.is_dir() and entry.name.startswith("checkpoint-")):
        return None
    try:
        step = int(entry.name.split("-")[1])
    except (IndexError, ValueError):
        return None
    if require_valid and not os.path.isfile(os.path.join(entry.path, "trainer_state.json")):
        return None
    return step


def get_latest_checkpoint(checkpoint_dir: str, require_valid: bool = True) -> str | None:
    """Find the latest checkpoint directory matching checkpoint-<step> in checkpoint_dir.

    If require_valid is True, only checkpoints containing trainer_state.json are considered.
    """
    if not os.path.isdir(checkpoint_dir):
        return None
    checkpoints: list[tuple[int, str]] = []
    for entry in os.scandir(checkpoint_dir):
        step = extract_checkpoint_step(entry, require_valid)
        if step is not None:
            checkpoints.append((step, entry.path))
    if not checkpoints:
        return None
    checkpoints.sort(key=lambda x: x[0])
    return checkpoints[-1][1]


def create_output_directories(
    output_dir: str, checkpoint_dir: str, logger: logging.Logger | None = None
) -> None:
    """Create output and checkpoint directories if they do not exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    if logger:
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"Checkpoint directory: {checkpoint_dir}")


def save_training_metadata(
    output_dir: str,
    config: TrainingConfig,
    extra_metadata: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> str:
    """Save training metadata manifest for artifact tracking."""
    manifest: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "model_path": config.model_path,
        "model_family": config.model_family,
        "variant": config.variant,
        "max_seq_length": config.max_seq_length,
        "batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "num_epochs": config.num_epochs,
        "checkpoint_benchmark": config.checkpoint_benchmark,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "load_in_4bit": config.load_in_4bit,
        "target_modules": config.target_modules,
    }
    if extra_metadata:
        manifest.update(extra_metadata)

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    if logger:
        logger.info(f"Saved training metadata to {manifest_path}")
    return manifest_path


def resolve_device_map(config: TrainingConfig) -> str | dict[str, Any]:
    """Resolve optimal device mapping strategy for AutoModelForCausalLM.

    On Apple Silicon MPS without disk offload or 4-bit quantization, directs layers
    straight to MPS memory to prevent Accelerate from spilling layers to disk/meta.
    """
    if config.device and config.device != "auto":
        return {"": config.device}

    if (
        sys.platform == "darwin"
        and torch.backends.mps.is_available()
        and not config.offload_folder
        and not config.load_in_4bit
    ):
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        return {"": "mps"}

    return "auto"


def load_model_and_tokenizer(
    config: TrainingConfig,
    logger: logging.Logger | None = None,
) -> tuple[Any, Any]:
    """
    Load base model and configure LoRA adapter.

    Attempts loading with Unsloth FastLanguageModel first for optimized kernels.
    If FastLanguageModel fails (e.g. unsupported architecture, remote code differences),
    it seamlessly falls back to Hugging Face AutoModelForCausalLM + PEFT.
    """
    log = logger or logging.getLogger(DEFAULT_ENGINE_LOGGER)
    dtype = get_optimal_dtype()
    log.info(f"Target precision: {dtype} (4-bit: {config.load_in_4bit})")

    # Attempt 1: Unsloth FastLanguageModel
    # Note: On macOS (darwin), Unsloth is MLX-based and incompatible with PyTorch SFTTrainer,
    # and its import hooks register a dummy CUDA device that disrupts accelerate memory mapping.
    # Therefore, real Unsloth is only used on CUDA/Linux platforms (or when mocked in unit tests).
    is_mock_unsloth = (
        "unsloth" in sys.modules and getattr(sys.modules["unsloth"], "__file__", None) is None
    )
    can_try_unsloth = torch.cuda.is_available() or sys.platform != "darwin" or is_mock_unsloth

    if can_try_unsloth:
        try:
            FastLanguageModel = import_module("unsloth").FastLanguageModel

            log.info(f"Loading model via Unsloth FastLanguageModel: {config.model_path}")
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=config.model_path,
                max_seq_length=config.max_seq_length,
                dtype=dtype,
                load_in_4bit=config.load_in_4bit,
                load_in_16bit=config.load_in_16bit and not config.load_in_4bit,
                full_finetuning=False,
                trust_remote_code=config.trust_remote_code,
            )

            model = FastLanguageModel.get_peft_model(
                model,
                r=config.lora_r,
                target_modules=config.target_modules,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                bias=config.lora_bias,
                use_gradient_checkpointing="unsloth",
                random_state=config.seed,
            )
            log.info(
                f"Successfully loaded and configured LoRA via Unsloth (r={config.lora_r}, alpha={config.lora_alpha})"
            )
            return model, tokenizer

        except Exception as exc:
            cleanup_unsloth_patches()
            log.info(
                f"Unsloth loading deferred ({exc}). Falling back to Transformers + PEFT pipeline..."
            )

    # Attempt 2: Standard Transformers + PEFT fallback
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        PreTrainedModel,
        PreTrainedTokenizerBase,
    )

    log.info(
        f"Loading tokenizer from {config.model_path} (trust_remote_code={config.trust_remote_code})..."
    )
    tokenizer_kwargs: dict[str, Any] = {
        "trust_remote_code": config.trust_remote_code,
        "fix_mistral_regex": False,
    }
    load_tokenizer = cast(
        _PretrainedFactory[PreTrainedTokenizerBase], AutoTokenizer
    ).from_pretrained
    try:
        tokenizer = load_tokenizer(config.model_path, **tokenizer_kwargs)
    except TypeError:
        tokenizer_kwargs.pop("fix_mistral_regex", None)
        tokenizer = load_tokenizer(config.model_path, **tokenizer_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": config.trust_remote_code,
        "dtype": dtype,
        "device_map": resolve_device_map(config),
    }

    if config.offload_folder:
        model_kwargs["offload_folder"] = config.offload_folder
        Path(config.offload_folder).mkdir(parents=True, exist_ok=True)
        log.info(f"Enabled model disk/CPU offloading to: {config.offload_folder}")

    if config.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    patch_caching_allocator_warmup()
    log.info(f"Loading base model via AutoModelForCausalLM from {config.model_path}...")
    load_model = cast(_PretrainedFactory[PreTrainedModel], AutoModelForCausalLM).from_pretrained
    model = load_model(config.model_path, **model_kwargs)

    if getattr(config, "gradient_checkpointing", False):
        enable_checkpointing = getattr(model, "gradient_checkpointing_enable", None)
        if enable_checkpointing is not None:
            enable_checkpointing()
            log.info("Enabled gradient checkpointing for memory optimization.")

    peft_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias=_peft_bias(config.lora_bias),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    rematerialized = rematerialize_meta_adapters(model, dtype=dtype)
    if rematerialized:
        log.info(
            f"Rematerialized {rematerialized} LoRA adapter modules offloaded to disk on compute device."
        )
    model.print_trainable_parameters()
    log.info("Successfully configured LoRA with PEFT")
    return model, tokenizer


def build_training_arguments(
    config: TrainingConfig,
    checkpoint_dir: str,
    report_to: list[str],
) -> TrainingArguments:
    """Construct TrainingArguments with dynamic platform optimization."""
    is_cuda = torch.cuda.is_available()
    is_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    use_bf16 = (is_cuda and torch.cuda.is_bf16_supported()) or is_mps
    use_fp16 = is_cuda and not use_bf16
    optimizer_name = "adamw_8bit" if is_cuda else "adamw_torch"

    args_kwargs: dict[str, Any] = {
        "per_device_train_batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "warmup_steps": config.warmup_steps,
        "num_train_epochs": config.num_epochs,
        "learning_rate": config.learning_rate,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "logging_steps": config.logging_steps,
        "output_dir": checkpoint_dir,
        "save_strategy": config.save_strategy,
        "save_steps": config.save_steps if config.save_strategy == "steps" else 500,
        "save_total_limit": config.save_total_limit,
        "optim": optimizer_name,
        "weight_decay": config.weight_decay,
        "lr_scheduler_type": config.lr_scheduler_type,
        "gradient_checkpointing": getattr(config, "gradient_checkpointing", False),
        "seed": config.seed,
        "report_to": report_to,
        "dataloader_pin_memory": False if is_mps else True,
    }

    try:
        from trl.trainer.sft_config import SFTConfig

        return SFTConfig(
            dataset_text_field="text",
            max_length=config.max_seq_length,
            dataset_num_proc=config.dataset_num_proc,
            **args_kwargs,
        )
    except (ImportError, TypeError):
        return TrainingArguments(**args_kwargs)


def find_latest_checkpoint(checkpoint_dir: str, fallback_dir: str | None = None) -> str | None:
    """Search for the latest valid checkpoint in checkpoint_dir or fallback_dir."""
    target = get_latest_checkpoint(checkpoint_dir)
    if (
        not target
        and fallback_dir
        and os.path.isdir(fallback_dir)
        and fallback_dir != checkpoint_dir
    ):
        target = get_latest_checkpoint(fallback_dir)
    return target


def resolve_checkpoint_resumption(
    config: TrainingConfig,
    checkpoint_dir: str,
    logger: logging.Logger,
) -> str | None:
    """Determine the checkpoint path to resume from, if requested."""
    target_path = config.resume_from_checkpoint
    auto_resume = getattr(config, "resume", False)

    if not target_path and not auto_resume:
        return None

    if target_path and target_path.lower() != "latest":
        if not os.path.isdir(target_path):
            logger.warning(
                f"Specified checkpoint directory does not exist: {target_path}. Starting from scratch."
            )
            return None
        if not os.path.isfile(os.path.join(target_path, "trainer_state.json")):
            logger.warning(
                f"Specified checkpoint directory '{target_path}' does not contain trainer_state.json; checkpoint may be incomplete."
            )
        return target_path

    latest = find_latest_checkpoint(checkpoint_dir, config.output_dir)
    if not latest:
        logger.warning(
            f"No existing checkpoints found in {checkpoint_dir} or {config.output_dir} to resume from. Starting from scratch."
        )
    return latest


def execute_training_pipeline(
    config: TrainingConfig,
    prompt_formatter_fn: Any,
    min_vram_gb: float = 12.0,
    allow_mps: bool = False,
    logger: logging.Logger | None = None,
) -> None:
    """Execute the standardized 4-step LoRA fine-tuning workflow with resumability."""
    family_slug = (
        getattr(config, "model_family", "model").lower().replace(" ", "_").replace("-", "_")
    )
    log = logger or logging.getLogger(f"rust_lora.{family_slug}")

    # 1. Preflight validation
    verify_artifacts(Path(config.data_file))
    if not run_preflight_checks(config, min_vram_gb=min_vram_gb, logger=log, allow_mps=allow_mps):
        log.warning("Preflight checks reported issues; proceeding with caution.")

    # 2. Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config, logger=log)

    # 3. Load and format dataset
    dataset = load_and_prepare_dataset(
        data_file=config.data_file,
        prompt_formatter_fn=prompt_formatter_fn,
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
        logger=log,
    )

    # 4. Train and save model (with resumption support)
    run_sft_training(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        config=config,
        logger=log,
        prompt_formatter_fn=prompt_formatter_fn,
    )


def run_sft_training(
    model: Any,
    tokenizer: Any,
    dataset: Any,
    config: TrainingConfig,
    logger: logging.Logger | None = None,
    prompt_formatter_fn: PromptFormatter = format_chatml_prompts,
) -> None:
    """Run supervised fine-tuning using SFTTrainer and save trained weights."""
    log = logger or logging.getLogger(DEFAULT_ENGINE_LOGGER)
    dataset = check_training_lengths(
        dataset, tokenizer, config.max_seq_length, config.data_file, prompt_formatter_fn
    )
    create_output_directories(
        config.output_dir, config.checkpoint_dir or f"{config.output_dir}/checkpoints", logger=log
    )

    if config.wandb_project:
        os.environ["WANDB_PROJECT"] = config.wandb_project
        if config.wandb_entity:
            os.environ["WANDB_ENTITY"] = config.wandb_entity

    report_to = ["wandb"] if config.wandb_project else []
    active_checkpoint_dir = config.checkpoint_dir or f"{config.output_dir}/checkpoints"

    training_args = build_training_arguments(
        config=config,
        checkpoint_dir=active_checkpoint_dir,
        report_to=report_to,
    )

    log.info("Initializing SFTTrainer...")
    sft_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": dataset,
        "args": training_args,
    }

    if "processing_class" in _SFT_INIT_PARAMS:
        sft_kwargs["processing_class"] = tokenizer
    else:  # pragma: no cover
        sft_kwargs["tokenizer"] = tokenizer

    if "dataset_text_field" in _SFT_INIT_PARAMS:
        sft_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in _SFT_INIT_PARAMS:
        sft_kwargs["max_seq_length"] = config.max_seq_length
    if "dataset_num_proc" in _SFT_INIT_PARAMS:
        sft_kwargs["dataset_num_proc"] = config.dataset_num_proc

    trainer = SFTTrainer(**sft_kwargs)
    if config.checkpoint_benchmark:
        trainer.add_callback(
            CheckpointBenchmarkCallback(
                config,
                tokenizer,
                prompt_formatter_fn,
                trainer.accelerator,
                log,
            )
        )

    log.info("=" * 80)
    log.info(f"STARTING {config.model_family.upper()} LORA TRAINING")
    log.info("=" * 80)
    log.info(f"  Model: {config.model_path}")
    log.info(f"  Epochs: {config.num_epochs}")
    log.info(f"  Batch size: {config.batch_size} (per device)")
    log.info(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    log.info(f"  Learning rate: {config.learning_rate}")
    log.info(f"  Max sequence length: {config.max_seq_length}")
    log.info(f"  4-bit quantization: {config.load_in_4bit}")

    resume_target = resolve_checkpoint_resumption(
        config=config,
        checkpoint_dir=active_checkpoint_dir,
        logger=log,
    )

    start_time = datetime.now()
    train = cast(_Trainable, trainer).train
    if resume_target:
        log.info(f"Resuming from checkpoint: {resume_target}")
        trainer_stats = train(resume_from_checkpoint=resume_target)
    else:
        trainer_stats = train()
    duration = datetime.now() - start_time

    log.info("=" * 80)
    log.info(f"TRAINING COMPLETE - Duration: {duration}")
    if hasattr(trainer_stats, "training_loss"):
        log.info(f"Final training loss: {trainer_stats.training_loss:.4f}")
    log.info("=" * 80)

    log.info(f"Saving final adapter and tokenizer to: {config.output_dir}")
    model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    save_training_metadata(
        output_dir=config.output_dir,
        config=config,
        extra_metadata={"training_duration_seconds": duration.total_seconds()},
        logger=log,
    )
    log.info(f"Training workflow finished successfully! Saved to {config.output_dir}")
