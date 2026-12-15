import argparse

from lib.config import DEFAULT_TARGET_MODULES
from lib.models import MODELS
from lib.models.alodlm import HARDWARE_PROFILES


def test_alodlm_hardware_profiles_present() -> None:
    """Verify standard hardware profiles are defined with required attributes."""
    expected_profiles = [
        "mac_48gb",
        "mac_fast",
        "rtx4070",
        "rtx3090_4090",
        "rtx6000",
        "a100",
        "dev",
    ]
    for profile in expected_profiles:
        assert profile in HARDWARE_PROFILES
        spec = HARDWARE_PROFILES[profile]
        assert "batch_size" in spec
        assert "gradient_accumulation_steps" in spec
        assert "max_seq_length" in spec
        assert "load_in_4bit" in spec
        assert "description" in spec


def test_create_alodlm_config_defaults() -> None:
    """Verify create_alodlm_config initializes with appropriate model attributes."""
    args = argparse.Namespace(
        model_path=None,
        output_dir=None,
        data_file=None,
        hardware_profile=None,
        batch_size=None,
        gradient_accumulation_steps=None,
        max_seq_length=None,
        num_epochs=3,
        learning_rate=2e-4,
        load_in_4bit=False,
        checkpoint_dir=None,
        save_steps=50,
        save_total_limit=3,
        save_strategy="steps",
        resume=False,
        resume_from_checkpoint=None,
        offload_folder=None,
        trust_remote_code=False,
        wandb_project=None,
        wandb_entity=None,
    )
    cfg = MODELS["alodlm-8B"].configure(args)
    assert cfg.model_path == "amazon/ALoDLM-8B"
    assert cfg.model_family == "ALoDLM"
    assert cfg.variant == "8B"
    assert cfg.output_dir == "models/alodlm_8b_rust_lora"
    assert cfg.target_modules == DEFAULT_TARGET_MODULES
    assert cfg.checkpoint_dir == "models/alodlm_8b_rust_lora/checkpoints"


def test_create_alodlm_config_with_hardware_profile() -> None:
    """Verify hardware profile parameter application."""
    args = argparse.Namespace(
        model_path=None,
        output_dir=None,
        data_file=None,
        hardware_profile="rtx6000",
        batch_size=None,
        gradient_accumulation_steps=None,
        max_seq_length=None,
        num_epochs=3,
        learning_rate=2e-4,
        load_in_4bit=False,
        checkpoint_dir=None,
        save_steps=50,
        save_total_limit=3,
        save_strategy="steps",
        resume=False,
        resume_from_checkpoint=None,
        offload_folder=None,
        trust_remote_code=False,
        wandb_project=None,
        wandb_entity=None,
    )
    cfg = MODELS["alodlm-8B"].configure(args)
    assert cfg.batch_size == 2
    assert cfg.gradient_accumulation_steps == 4
    assert cfg.max_seq_length == 4096
    assert cfg.load_in_4bit is False


def test_create_alodlm_config_cli_overrides() -> None:
    """Verify CLI arguments take precedence over defaults and profiles."""
    args = argparse.Namespace(
        model_path="custom/local-alodlm",
        output_dir="models/custom_alodlm",
        data_file="data/custom.jsonl",
        hardware_profile="dev",
        batch_size=4,
        gradient_accumulation_steps=2,
        max_seq_length=1024,
        num_epochs=5,
        learning_rate=1e-4,
        load_in_4bit=True,
        checkpoint_dir="models/custom_alodlm/ckpts",
        save_steps=10,
        save_total_limit=2,
        save_strategy="epoch",
        resume=True,
        resume_from_checkpoint="models/custom_alodlm/ckpts/checkpoint-10",
        offload_folder="/tmp/offload",
        trust_remote_code=True,
        wandb_project="alodlm-eval",
        wandb_entity="rust-team",
    )
    cfg = MODELS["alodlm-8B"].configure(args)
    assert cfg.model_path == "custom/local-alodlm"
    assert cfg.output_dir == "models/custom_alodlm"
    assert cfg.data_file == "data/custom.jsonl"
    assert cfg.batch_size == 4
    assert cfg.gradient_accumulation_steps == 2
    assert cfg.max_seq_length == 1024
    assert cfg.num_epochs == 5
    assert cfg.learning_rate == 1e-4
    assert cfg.load_in_4bit is True
    assert cfg.checkpoint_dir == "models/custom_alodlm/ckpts"
    assert cfg.save_steps == 10
    assert cfg.save_total_limit == 2
    assert cfg.save_strategy == "epoch"
    assert cfg.resume is True
    assert cfg.resume_from_checkpoint == "models/custom_alodlm/ckpts/checkpoint-10"
    assert cfg.offload_folder == "/tmp/offload"
    assert cfg.trust_remote_code is True
    assert cfg.wandb_project == "alodlm-eval"
    assert cfg.wandb_entity == "rust-team"
