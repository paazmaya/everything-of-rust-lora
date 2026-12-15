"""Tests for lib.engine module."""

import json
import logging
import os
import sys
from types import ModuleType
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import torch

from lib.config import TrainingConfig
from lib.engine import (
    build_training_arguments,
    cleanup_unsloth_patches,
    create_output_directories,
    execute_training_pipeline,
    extract_checkpoint_step,
    find_latest_checkpoint,
    get_default_target_device,
    get_latest_checkpoint,
    get_optimal_dtype,
    load_model_and_tokenizer,
    patch_caching_allocator_warmup,
    rematerialize_meta_adapters,
    resolve_checkpoint_resumption,
    resolve_device_map,
    run_sft_training,
    save_training_metadata,
    setup_logging,
)


def identity_prompt(value: dict[str, list[str]]) -> dict[str, list[str]]:
    return value


def test_setup_logging() -> None:
    """Verify setup_logging sets log level based on verbose flag."""
    logger_info = setup_logging(name="test_engine_info", verbose=False)
    assert logger_info.name == "test_engine_info"

    logger_debug = setup_logging(name="test_engine_debug", verbose=True)
    assert logger_debug.name == "test_engine_debug"


def test_get_optimal_dtype() -> None:
    """Verify optimal dtype resolution across CUDA bf16, MPS, CUDA fp16, and CPU."""
    # 1. CUDA bf16
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            assert get_optimal_dtype() == torch.bfloat16

    # 2. MPS available
    with patch("torch.cuda.is_available", return_value=False):
        mock_mps = MagicMock()
        mock_mps.is_available.return_value = True
        with patch.object(torch.backends, "mps", mock_mps, create=True):
            assert get_optimal_dtype() == torch.bfloat16

    # 3. CUDA without bf16 (fp16)
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.is_bf16_supported", return_value=False):
            mock_mps = MagicMock()
            mock_mps.is_available.return_value = False
            with patch.object(torch.backends, "mps", mock_mps, create=True):
                assert get_optimal_dtype() == torch.float16

    # 4. CPU (fp32)
    with patch("torch.cuda.is_available", return_value=False):
        mock_mps = MagicMock()
        mock_mps.is_available.return_value = False
        with patch.object(torch.backends, "mps", mock_mps, create=True):
            assert get_optimal_dtype() == torch.float32


def test_extract_checkpoint_step(tmp_path: Any) -> None:
    """Verify checkpoint step extraction and validation criteria."""
    # Directory without checkpoint- prefix
    sub_other = tmp_path / "other-dir"
    sub_other.mkdir()
    entry_other = next(os.scandir(str(tmp_path)))
    assert extract_checkpoint_step(entry_other, require_valid=True) is None

    # Directory with checkpoint- prefix but not a number
    sub_bad = tmp_path / "checkpoint-abc"
    sub_bad.mkdir()
    for entry in os.scandir(str(tmp_path)):
        if entry.name == "checkpoint-abc":
            assert extract_checkpoint_step(entry, require_valid=False) is None

    # File starting with checkpoint-
    file_entry = tmp_path / "checkpoint-50"
    file_entry.write_text("data")
    for entry in os.scandir(str(tmp_path)):
        if entry.name == "checkpoint-50" and not entry.is_dir():
            assert extract_checkpoint_step(entry, require_valid=False) is None

    # Directory with checkpoint-100 without trainer_state.json (require_valid=True)
    sub_100 = tmp_path / "checkpoint-100"
    sub_100.mkdir()
    for entry in os.scandir(str(tmp_path)):
        if entry.name == "checkpoint-100":
            assert extract_checkpoint_step(entry, require_valid=True) is None
            assert extract_checkpoint_step(entry, require_valid=False) == 100

    # Directory with checkpoint-100 with trainer_state.json
    (sub_100 / "trainer_state.json").write_text("{}")
    for entry in os.scandir(str(tmp_path)):
        if entry.name == "checkpoint-100":
            assert extract_checkpoint_step(entry, require_valid=True) == 100


def test_get_latest_checkpoint(tmp_path: Any) -> None:
    """Verify finding latest checkpoint in directory."""
    # Non-existent directory
    assert get_latest_checkpoint(str(tmp_path / "missing")) is None

    # Empty directory
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    assert get_latest_checkpoint(str(ckpt_dir)) is None

    # Multiple valid checkpoints
    c50 = ckpt_dir / "checkpoint-50"
    c50.mkdir()
    (c50 / "trainer_state.json").write_text("{}")

    c150 = ckpt_dir / "checkpoint-150"
    c150.mkdir()
    (c150 / "trainer_state.json").write_text("{}")

    c100 = ckpt_dir / "checkpoint-100"
    c100.mkdir()
    (c100 / "trainer_state.json").write_text("{}")

    latest = get_latest_checkpoint(str(ckpt_dir))
    assert latest == str(c150)


def test_find_latest_checkpoint(tmp_path: Any) -> None:
    """Verify fallback directory searching when primary directory is empty."""
    primary = tmp_path / "primary"
    primary.mkdir()
    fallback = tmp_path / "fallback"
    fallback.mkdir()

    # None anywhere
    assert find_latest_checkpoint(str(primary), str(fallback)) is None

    # Found in fallback
    fb_ckpt = fallback / "checkpoint-200"
    fb_ckpt.mkdir()
    (fb_ckpt / "trainer_state.json").write_text("{}")
    assert find_latest_checkpoint(str(primary), str(fallback)) == str(fb_ckpt)


def test_create_output_directories(tmp_path: Any) -> None:
    """Verify create_output_directories creates directories idempotently."""
    out_dir = str(tmp_path / "out")
    ckpt_dir = str(tmp_path / "out" / "checkpoints")
    logger = logging.getLogger("test_engine")

    create_output_directories(out_dir, ckpt_dir, logger=logger)
    assert os.path.isdir(out_dir)
    assert os.path.isdir(ckpt_dir)

    # Calling again without logger
    create_output_directories(out_dir, ckpt_dir, logger=None)
    assert os.path.isdir(out_dir)


def test_save_training_metadata(tmp_path: Any) -> None:
    """Verify save_training_metadata writes proper JSON manifest."""
    out_dir = str(tmp_path / "out")
    os.makedirs(out_dir, exist_ok=True)
    cfg = TrainingConfig(model_path="test/model", model_family="Nemotron", variant="nano")
    logger = logging.getLogger("test_engine")

    manifest_path = save_training_metadata(
        out_dir, cfg, extra_metadata={"custom_metric": 42}, logger=logger
    )
    assert os.path.isfile(manifest_path)

    with open(manifest_path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["model_path"] == "test/model"
    assert data["model_family"] == "Nemotron"
    assert data["variant"] == "nano"
    assert data["custom_metric"] == 42


def test_resolve_checkpoint_resumption(tmp_path: Any) -> None:
    """Verify resolve_checkpoint_resumption handles explicit path, latest, and missing."""
    logger = logging.getLogger("test_engine")
    ckpt_dir = str(tmp_path / "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Neither resume nor resume_from_checkpoint
    cfg_none = TrainingConfig(model_path="test/model", resume=False, resume_from_checkpoint=None)
    assert resolve_checkpoint_resumption(cfg_none, ckpt_dir, logger) is None

    # Explicit nonexistent directory
    cfg_missing = TrainingConfig(
        model_path="test/model", resume_from_checkpoint=str(tmp_path / "nonexistent")
    )
    assert resolve_checkpoint_resumption(cfg_missing, ckpt_dir, logger) is None

    # Explicit directory without trainer_state.json
    spec_dir = tmp_path / "specific_ckpt"
    spec_dir.mkdir()
    cfg_invalid_spec = TrainingConfig(model_path="test/model", resume_from_checkpoint=str(spec_dir))
    assert resolve_checkpoint_resumption(cfg_invalid_spec, ckpt_dir, logger) == str(spec_dir)

    # Auto-resume ("latest" or resume=True) with checkpoint found
    c25 = tmp_path / "ckpts" / "checkpoint-25"
    c25.mkdir()
    (c25 / "trainer_state.json").write_text("{}")
    cfg_auto = TrainingConfig(model_path="test/model", resume=True)
    assert resolve_checkpoint_resumption(cfg_auto, ckpt_dir, logger) == str(c25)

    # Auto-resume ("latest") when no checkpoint found
    empty_dir = str(tmp_path / "empty_ckpts")
    os.makedirs(empty_dir, exist_ok=True)
    cfg_latest_empty = TrainingConfig(model_path="test/model", resume_from_checkpoint="latest")
    assert resolve_checkpoint_resumption(cfg_latest_empty, empty_dir, logger) is None


def test_build_training_arguments() -> None:
    """Verify build_training_arguments dynamically selects optimizers and precision."""
    cfg = TrainingConfig(
        model_path="test/model",
        save_strategy="epoch",
        gradient_checkpointing=True,
    )

    # CUDA available with bf16
    with patch("torch.cuda.is_available", return_value=True):
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            args = build_training_arguments(cfg, checkpoint_dir="test_ckpt", report_to=["wandb"])
            assert args.bf16 is True
            assert args.fp16 is False
            assert args.optim == "adamw_8bit"
            assert args.save_strategy == "epoch"
            assert args.save_steps == 500
            assert args.gradient_checkpointing is True
            assert args.report_to == ["wandb"]

    # CPU environment
    with patch("torch.cuda.is_available", return_value=False):
        mock_mps = MagicMock()
        mock_mps.is_available.return_value = False
        with patch.object(torch.backends, "mps", mock_mps, create=True):
            cfg_steps = TrainingConfig(
                model_path="test/model", save_strategy="steps", save_steps=75
            )
            args_cpu = build_training_arguments(cfg_steps, checkpoint_dir="test_ckpt", report_to=[])
            assert args_cpu.bf16 is False
            assert args_cpu.fp16 is False
            assert args_cpu.optim == "adamw_torch"
            assert args_cpu.save_steps == 75


def test_load_model_and_tokenizer_unsloth_success() -> None:
    """Verify load_model_and_tokenizer success with Unsloth."""
    cfg = TrainingConfig(model_path="test/model", lora_r=32, lora_alpha=64)
    logger = logging.getLogger("test_engine")

    mock_model = MagicMock()
    mock_peft_model = MagicMock()
    mock_tokenizer = MagicMock()

    mock_flm = MagicMock()
    mock_flm.from_pretrained.return_value = (mock_model, mock_tokenizer)
    mock_flm.get_peft_model.return_value = mock_peft_model

    mock_unsloth = ModuleType("unsloth")
    mock_unsloth.FastLanguageModel = mock_flm  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"unsloth": mock_unsloth}):
        model, tokenizer = load_model_and_tokenizer(cfg, logger=logger)
        assert model is mock_peft_model
        assert tokenizer is mock_tokenizer
        mock_flm.from_pretrained.assert_called_once()
        mock_flm.get_peft_model.assert_called_once()


def test_load_model_and_tokenizer_fallback_transformers_peft(tmp_path: Any) -> None:
    """Verify fallback to AutoModelForCausalLM + PEFT when Unsloth fails or is absent."""
    offload_dir = str(tmp_path / "offload")
    cfg = TrainingConfig(
        model_path="test/model",
        load_in_4bit=True,
        offload_folder=offload_dir,
        gradient_checkpointing=True,
    )
    logger = logging.getLogger("test_engine")

    mock_tokenizer = MagicMock()
    mock_tokenizer.pad_token = None
    mock_tokenizer.eos_token = "<eos>"

    mock_base_model = MagicMock()
    mock_peft_model = MagicMock()

    mock_unsloth = ModuleType("unsloth")
    mock_flm = MagicMock()
    mock_flm.from_pretrained.side_effect = RuntimeError("Unsloth unsupported arch")
    mock_unsloth.FastLanguageModel = mock_flm  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"unsloth": mock_unsloth}):
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tokenizer):
            with patch(
                "transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_base_model
            ) as mock_causal:
                with patch("peft.get_peft_model", return_value=mock_peft_model):
                    with patch("lib.engine.rematerialize_meta_adapters", return_value=2):
                        model, tokenizer = load_model_and_tokenizer(cfg, logger=logger)
                        assert model is mock_peft_model
                        assert tokenizer is mock_tokenizer
                        assert tokenizer.pad_token == "<eos>"
                        assert os.path.isdir(offload_dir)
                        mock_base_model.gradient_checkpointing_enable.assert_called_once()
                        mock_causal.assert_called_once()


def test_load_model_and_tokenizer_explicit_device() -> None:
    """Verify load_model_and_tokenizer maps explicitly specified device."""
    cfg = TrainingConfig(model_path="test/model", device="cpu")
    mock_tokenizer = MagicMock()
    mock_tokenizer.pad_token = "<eos>"
    mock_base_model = MagicMock()
    mock_peft_model = MagicMock()

    with patch.dict(sys.modules, {"unsloth": None}):
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tokenizer):
            with patch(
                "transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_base_model
            ) as mock_causal:
                with patch("peft.get_peft_model", return_value=mock_peft_model):
                    load_model_and_tokenizer(cfg)
                    assert mock_causal.call_args[1]["device_map"] == {"": "cpu"}


def test_run_sft_training(tmp_path: Any) -> None:
    """Verify run_sft_training manages output dirs, wandb env, trainer loop, and model saving."""
    out_dir = str(tmp_path / "out")
    cfg = TrainingConfig(
        model_path="test/model",
        output_dir=out_dir,
        wandb_project="test_proj",
        wandb_entity="test_ent",
        resume=True,
        checkpoint_benchmark=False,
    )
    logger = logging.getLogger("test_engine")

    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_dataset = [{"text": "Sample text"}]

    mock_trainer = MagicMock()
    stats = MagicMock()
    stats.training_loss = 0.42
    mock_trainer.train.return_value = stats

    with patch("lib.engine.resolve_checkpoint_resumption", return_value="test/ckpt-10"):
        with patch("lib.engine.SFTTrainer", return_value=mock_trainer):
            run_sft_training(mock_model, mock_tokenizer, mock_dataset, cfg, logger=logger)

            assert os.environ.get("WANDB_PROJECT") == "test_proj"
            assert os.environ.get("WANDB_ENTITY") == "test_ent"
            mock_trainer.train.assert_called_once_with(resume_from_checkpoint="test/ckpt-10")
            mock_model.save_pretrained.assert_called_once_with(out_dir)
            mock_tokenizer.save_pretrained.assert_called_once_with(out_dir)
            assert os.path.isfile(os.path.join(out_dir, "manifest.json"))


def test_run_sft_training_no_resume(tmp_path: Any) -> None:
    """Verify run_sft_training without resumption."""
    out_dir = str(tmp_path / "out_clean")
    cfg = TrainingConfig(model_path="test/model", output_dir=out_dir, checkpoint_benchmark=False)
    logger = logging.getLogger("test_engine")

    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_dataset = [{"text": "Sample text"}]

    mock_trainer = MagicMock()
    mock_trainer.train.return_value = MagicMock(spec=[])

    with patch("lib.engine.resolve_checkpoint_resumption", return_value=None):
        with patch("lib.engine.SFTTrainer", return_value=mock_trainer):
            run_sft_training(mock_model, mock_tokenizer, mock_dataset, cfg, logger=logger)
            mock_trainer.train.assert_called_once_with()


def test_execute_training_pipeline() -> None:
    """Verify execute_training_pipeline runs all 4 steps in sequence."""
    cfg = TrainingConfig(model_path="test/model", model_family="Granite")
    logger = logging.getLogger("test_engine")

    with patch("lib.engine.run_preflight_checks", return_value=False) as mock_preflight:
        with patch(
            "lib.engine.load_model_and_tokenizer", return_value=("mock_model", "mock_tok")
        ) as mock_load:
            with patch(
                "lib.engine.load_and_prepare_dataset", return_value="mock_dataset"
            ) as mock_prep:
                with patch("lib.engine.run_sft_training") as mock_train:
                    execute_training_pipeline(
                        config=cfg,
                        prompt_formatter_fn=identity_prompt,
                        logger=logger,
                    )
                    mock_preflight.assert_called_once()
                    mock_load.assert_called_once()
                    mock_prep.assert_called_once()
                    mock_train.assert_called_once_with(
                        model="mock_model",
                        tokenizer="mock_tok",
                        dataset="mock_dataset",
                        config=cfg,
                        logger=logger,
                        prompt_formatter_fn=mock_prep.call_args.kwargs["prompt_formatter_fn"],
                    )


def test_patch_caching_allocator_warmup_handles_exceptions() -> None:
    """Verify patch_caching_allocator_warmup suppresses RuntimeError and ValueError."""
    import transformers.modeling_utils as mu

    from lib.engine import patch_caching_allocator_warmup

    mock_warmup = MagicMock(side_effect=RuntimeError("Invalid buffer size: 31.43 GiB"))
    mock_warmup._is_safe_patched = False

    with patch.object(mu, "caching_allocator_warmup", mock_warmup):
        patch_caching_allocator_warmup()
        # Calling the patched warmup should catch the RuntimeError without raising
        modeling_utils = cast(Any, mu)
        modeling_utils.caching_allocator_warmup(cast(Any, "dummy_model"), {}, None)
        mock_warmup.assert_called_once()

        # Calling again when ValueError occurs
        mock_warmup.side_effect = ValueError("Invalid dimension")
        modeling_utils.caching_allocator_warmup(cast(Any, "dummy_model"), {}, None)


def test_patch_caching_allocator_warmup_idempotent() -> None:
    """Verify patch_caching_allocator_warmup is idempotent and handles missing module."""
    import transformers.modeling_utils as mu

    from lib.engine import patch_caching_allocator_warmup

    mock_warmup = MagicMock()
    mock_warmup._is_safe_patched = True

    with patch.object(mu, "caching_allocator_warmup", mock_warmup):
        patch_caching_allocator_warmup()
        assert cast(Any, mu).caching_allocator_warmup is mock_warmup

    with patch.dict(sys.modules, {"transformers.modeling_utils": None}):
        # Should cleanly handle ImportError without crashing
        patch_caching_allocator_warmup()


def test_cleanup_unsloth_patches() -> None:
    """Verify cleanup_unsloth_patches reverts monkey patches on Tensor and cuda."""
    # Test Tensor.to restoration
    orig_to = MagicMock()
    mock_to = MagicMock()
    mock_to._unsloth_mlx_cuda_noop = True
    mock_to._unsloth_original_to = orig_to
    with patch.object(torch.Tensor, "to", mock_to):
        cleanup_unsloth_patches()
        assert torch.Tensor.to is orig_to

    # Test Tensor.cuda restoration
    orig_cuda = MagicMock()
    mock_cuda = MagicMock()
    mock_cuda._unsloth_mlx_cuda_noop = True
    mock_cuda._unsloth_original_cuda = orig_cuda
    with patch.object(torch.Tensor, "cuda", mock_cuda, create=True):
        cleanup_unsloth_patches()
        assert torch.Tensor.cuda is orig_cuda

    # Test torch.cuda restoration
    mock_cuda_mod = MagicMock()
    mock_cuda_mod._unsloth_mlx_cuda_compat_api = True
    mock_cuda_mod.current_device = MagicMock()
    with patch.object(torch, "cuda", mock_cuda_mod):
        cleanup_unsloth_patches()
        assert mock_cuda_mod._unsloth_mlx_cuda_compat_api is False
        assert mock_cuda_mod.device_count() == 0
        assert not hasattr(mock_cuda_mod, "current_device")


def test_rematerialize_meta_adapters() -> None:
    """Verify rematerialize_meta_adapters replaces meta LoRA weights with real tensors."""
    import torch.nn as nn

    class DummyLayer(nn.Module):
        def __init__(self, on_meta: bool = True):
            super().__init__()
            dev = "meta" if on_meta else "cpu"
            self.lora_A = nn.ModuleDict(
                {"default": nn.Linear(16, 4, bias=False, device=dev, dtype=torch.bfloat16)}
            )
            self.lora_B = nn.ModuleDict(
                {"default": nn.Linear(4, 16, bias=False, device=dev, dtype=torch.bfloat16)}
            )

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = DummyLayer(on_meta=True)
            self.layer2 = DummyLayer(on_meta=False)
            self.plain_linear = nn.Linear(10, 10)

    model = DummyModel()
    count = rematerialize_meta_adapters(model, device="cpu", dtype=torch.bfloat16)
    assert count == 1
    assert model.layer1.lora_A["default"].weight.device.type == "cpu"
    assert model.layer1.lora_B["default"].weight.device.type == "cpu"
    assert model.layer2.lora_A["default"].weight.device.type == "cpu"

    # Test default device resolution branches (mps and cpu)
    model_default = DummyModel()
    with patch.object(torch.backends, "mps", MagicMock(is_available=lambda: True)):
        rematerialize_meta_adapters(model_default, device=None)
        assert model_default.layer1.lora_A["default"].weight.device.type == "mps"

    model_cpu = DummyModel()
    with patch.object(torch.backends, "mps", MagicMock(is_available=lambda: False)):
        with patch("torch.cuda.is_available", return_value=False):
            rematerialize_meta_adapters(model_cpu, device=None)
            assert model_cpu.layer1.lora_A["default"].weight.device.type == "cpu"


def test_load_model_and_tokenizer_fix_mistral_regex_fallback(tmp_path: Any) -> None:
    """Verify AutoTokenizer fallback when fix_mistral_regex is not supported."""
    del tmp_path
    cfg = TrainingConfig(model_path="test/model")
    logger = logging.getLogger("test_engine")

    mock_tok = MagicMock()
    mock_tok.pad_token = "<pad>"

    call_count = [0]

    def mock_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        del args
        call_count[0] += 1
        if "fix_mistral_regex" in kwargs:
            raise TypeError("unexpected keyword argument fix_mistral_regex")
        return mock_tok

    with patch("transformers.AutoTokenizer.from_pretrained", side_effect=mock_from_pretrained):
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=MagicMock()):
            with patch("peft.get_peft_model", return_value=MagicMock()):
                _, tokenizer = load_model_and_tokenizer(cfg, logger=logger)
                assert tokenizer is mock_tok
                assert call_count[0] == 2


def test_build_training_arguments_fallback() -> None:
    """Verify build_training_arguments falls back to TrainingArguments if SFTConfig fails."""
    cfg = TrainingConfig(model_path="test/model")
    with patch.dict(sys.modules, {"trl.trainer.sft_config": None}):
        args = build_training_arguments(cfg, checkpoint_dir="test_ckpt", report_to=[])
        assert args.per_device_train_batch_size == cfg.batch_size


def test_invalid_lora_bias_fails_before_training() -> None:
    cfg = TrainingConfig(model_path="test/model", lora_bias="invalid")
    tokenizer = MagicMock(pad_token="<pad>")
    model = MagicMock()
    with (
        patch("torch.cuda.is_available", return_value=False),
        patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer),
        patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=model),
        pytest.raises(ValueError, match="Invalid LoRA bias"),
    ):
        load_model_and_tokenizer(cfg)


def test_resolve_device_map_handles_mps_without_cache_api() -> None:
    cfg = TrainingConfig(model_path="test/model")
    mps_backend = MagicMock()
    mps_backend.is_available.return_value = True
    with (
        patch("lib.engine.sys.platform", "darwin"),
        patch.object(torch.backends, "mps", mps_backend),
        patch.object(torch, "mps", object()),
    ):
        assert resolve_device_map(cfg) == {"": "mps"}


def test_run_sft_training_callable_trainer(tmp_path: Any) -> None:
    """Verify run_sft_training handles callable non-type SFTTrainer with processing_class."""
    out_dir = str(tmp_path / "out_callable")
    cfg = TrainingConfig(model_path="test/model", output_dir=out_dir, checkpoint_benchmark=False)
    logger = logging.getLogger("test_engine")

    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_dataset = [{"text": "Sample text"}]

    mock_trainer_instance = MagicMock()
    mock_trainer_instance.train.return_value = MagicMock(spec=[])

    def mock_trainer_factory(*args: Any, **kwargs: Any) -> Any:
        del args
        assert "processing_class" in kwargs or "tokenizer" in kwargs
        return mock_trainer_instance

    with patch("lib.engine.resolve_checkpoint_resumption", return_value=None):
        with patch("lib.engine.SFTTrainer", mock_trainer_factory):
            run_sft_training(mock_model, mock_tokenizer, mock_dataset, cfg, logger=logger)
            mock_trainer_instance.train.assert_called_once()


def test_get_default_target_device() -> None:
    """Verify default target device selection across MPS, CUDA, and CPU."""
    # 1. MPS available
    mock_mps = MagicMock()
    mock_mps.is_available.return_value = True
    with patch.object(torch.backends, "mps", mock_mps, create=True):
        assert get_default_target_device() == "mps"

    # 2. CUDA available (when MPS is not available)
    mock_mps.is_available.return_value = False
    with patch.object(torch.backends, "mps", mock_mps, create=True):
        with patch("torch.cuda.is_available", return_value=True):
            assert get_default_target_device() == "cuda"

    # 3. CPU fallback (neither MPS nor CUDA available)
    with patch.object(torch.backends, "mps", mock_mps, create=True):
        with patch("torch.cuda.is_available", return_value=False):
            assert get_default_target_device() == "cpu"


def test_cleanup_unsloth_patches_edge_cases() -> None:
    """Verify cleanup_unsloth_patches branches when orig_cuda is None and when current_device is absent."""
    # 1. orig_cuda is None
    mock_cuda_prop = MagicMock()
    mock_cuda_prop._unsloth_mlx_cuda_noop = True
    mock_cuda_prop._unsloth_original_cuda = None
    with patch.object(torch.Tensor, "cuda", mock_cuda_prop, create=True):
        cleanup_unsloth_patches()

    # 2. torch.cuda is None
    with patch.object(torch, "cuda", None):
        cleanup_unsloth_patches()

    # 3. torch.cuda._unsloth_mlx_cuda_compat_api is False
    mock_cuda_mod = MagicMock()
    mock_cuda_mod._unsloth_mlx_cuda_compat_api = False
    with patch.object(torch, "cuda", mock_cuda_mod):
        cleanup_unsloth_patches()

    # 4. torch.cuda without current_device attribute
    class DummyCuda:
        _unsloth_mlx_cuda_compat_api = True

        def device_count(self) -> int:
            return 0

    dummy_cuda = DummyCuda()
    with patch.object(torch, "cuda", dummy_cuda):
        cleanup_unsloth_patches()
        assert cast(Any, dummy_cuda)._unsloth_mlx_cuda_compat_api is False
        assert dummy_cuda.device_count() == 0


def test_patch_caching_allocator_warmup_no_attr() -> None:
    """Verify patch_caching_allocator_warmup behaves when modeling_utils has no warmup function."""
    import transformers.modeling_utils as mu

    orig = getattr(mu, "caching_allocator_warmup", None)
    try:
        if hasattr(mu, "caching_allocator_warmup"):
            delattr(mu, "caching_allocator_warmup")
        patch_caching_allocator_warmup()
    finally:
        if orig is not None:
            mu.caching_allocator_warmup = orig


def test_run_sft_training_legacy_init_params(tmp_path: Any) -> None:
    """Verify run_sft_training passes legacy parameters when supported by SFTTrainer."""
    out_dir = str(tmp_path / "out_legacy")
    cfg = TrainingConfig(
        model_path="test/model",
        output_dir=out_dir,
        wandb_project="test_proj",
        wandb_entity=None,
        max_seq_length=512,
        dataset_num_proc=2,
        checkpoint_benchmark=False,
    )
    logger = logging.getLogger("test_engine")

    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_dataset = [{"text": "Sample text"}]

    mock_trainer = MagicMock()
    mock_trainer.train.return_value = MagicMock(spec=[])

    captured_kwargs: dict[str, Any] = {}

    def mock_trainer_init(*args: Any, **kwargs: Any) -> Any:
        del args
        captured_kwargs.update(kwargs)
        return mock_trainer

    legacy_params = {"processing_class", "dataset_text_field", "max_seq_length", "dataset_num_proc"}
    with patch("lib.engine._SFT_INIT_PARAMS", legacy_params):
        with patch("lib.engine.resolve_checkpoint_resumption", return_value=None):
            with patch("lib.engine.SFTTrainer", mock_trainer_init):
                run_sft_training(mock_model, mock_tokenizer, mock_dataset, cfg, logger=logger)
                assert captured_kwargs.get("dataset_text_field") == "text"
                assert captured_kwargs.get("max_seq_length") == 512
                assert captured_kwargs.get("dataset_num_proc") == 2
                assert os.environ.get("WANDB_PROJECT") == "test_proj"


def test_create_output_directories_no_logger(tmp_path: Any) -> None:
    """Verify create_output_directories succeeds when logger is None."""
    out_dir = str(tmp_path / "out_no_log")
    ckpt_dir = str(tmp_path / "ckpt_no_log")
    create_output_directories(out_dir, ckpt_dir, logger=None)
    assert os.path.isdir(out_dir)
    assert os.path.isdir(ckpt_dir)


def test_save_training_metadata_no_extra_no_logger(tmp_path: Any) -> None:
    """Verify save_training_metadata succeeds without extra metadata and without logger."""
    cfg = TrainingConfig(model_path="test/model")
    out_dir = str(tmp_path / "meta_out")
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = save_training_metadata(out_dir, cfg, extra_metadata=None, logger=None)
    assert os.path.isfile(manifest_path)


def test_load_model_and_tokenizer_gradient_checkpointing_no_enable() -> None:
    """Verify load_model_and_tokenizer succeeds when gradient_checkpointing is set but enable method is missing."""
    cfg = TrainingConfig(model_path="test/model", gradient_checkpointing=True)
    mock_model = MagicMock()
    del mock_model.gradient_checkpointing_enable
    mock_model.named_modules.return_value = []
    mock_tok = MagicMock()
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok):
        with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model):
            with patch("peft.get_peft_model", return_value=mock_model):
                model, tokenizer = load_model_and_tokenizer(cfg)
                assert model is mock_model
                assert tokenizer is mock_tok


def test_resolve_checkpoint_resumption_valid_dir(tmp_path: Any) -> None:
    """Verify resolve_checkpoint_resumption returns target directory when trainer_state.json exists."""
    ckpt_dir = tmp_path / "checkpoint-200"
    ckpt_dir.mkdir()
    (ckpt_dir / "trainer_state.json").write_text("{}")
    cfg = TrainingConfig(model_path="test/model", resume_from_checkpoint=str(ckpt_dir))
    logger = logging.getLogger("test_engine")
    resolved = resolve_checkpoint_resumption(cfg, checkpoint_dir=str(tmp_path), logger=logger)
    assert resolved == str(ckpt_dir)


def test_find_latest_checkpoint_ignores_invalid_entries(tmp_path: Any) -> None:
    """Verify _find_latest_checkpoint ignores non-checkpoint files and directories."""
    (tmp_path / "notes.txt").write_text("info")
    (tmp_path / "random_folder").mkdir()
    valid_ckpt = tmp_path / "checkpoint-50"
    valid_ckpt.mkdir()
    (valid_ckpt / "trainer_state.json").write_text("{}")

    latest = find_latest_checkpoint(str(tmp_path))
    assert latest == str(valid_ckpt)


def test_execute_training_pipeline_preflight_success() -> None:
    """Verify execute_training_pipeline runs cleanly when preflight checks pass."""
    cfg = TrainingConfig(model_path="test/model")
    with patch("lib.engine.run_preflight_checks", return_value=True):
        with patch("lib.engine.load_model_and_tokenizer", return_value=("m", "t")):
            with patch("lib.engine.load_and_prepare_dataset", return_value="d"):
                with patch("lib.engine.run_sft_training") as mock_train:
                    execute_training_pipeline(cfg, prompt_formatter_fn=identity_prompt)
                    mock_train.assert_called_once()
