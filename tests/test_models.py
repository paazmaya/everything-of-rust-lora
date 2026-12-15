from unittest.mock import patch

import pytest

from lib.models import main


@pytest.mark.parametrize(
    "name,folder,formatter",
    [
        ("qwen3.5-4B", "qwen3_5_4b", "chatml"),
        ("qwen3.8-4B", "qwen3_8_4b", "chatml"),
        ("qwen3.8-27B", "qwen3_8_27b", "chatml"),
        ("alodlm-8B", "alodlm_8b", "chatml"),
        ("granite4.2-8B", "granite_4.2_8b", "alpaca"),
        ("granite4.2-3B", "granite_4.2_3b", "alpaca"),
        ("nemotron3-nano-4B", "nemotron3_nano", "chatml"),
        ("k2-horizon-3.7B", "k2_horizon", "k2"),
        ("nanbeige4.3-3B", "nanbeige4_3_3b", "nanbeige"),
    ],
)
def test_dispatch(name: str, folder: str, formatter: str) -> None:
    with patch("lib.models.execute_training_pipeline") as pipeline:
        main([name, "--resume", "--batch-size", "7"])
    config = pipeline.call_args.args[0]
    options = pipeline.call_args.kwargs
    assert config.resume and config.batch_size == 7
    assert config.checkpoint_dir == f"models/{folder}_rust_lora/checkpoints"
    assert options["prompt_formatter_fn"].__name__ == f"format_{formatter}_prompts"
    assert options["allow_mps"] == name.startswith(("qwen3.8", "alodlm", "nanbeige"))
    if name.startswith("qwen3.8"):
        assert len(config.target_modules) == 12 and "in_proj_a" in config.target_modules
    if name == "qwen3.8-4B":
        assert config.model_path == "empero-ai/Qwen3.8-4B-Distill"
        assert config.offload_folder is None
        assert options["min_vram_gb"] in (8, 12)
    if name == "nanbeige4.3-3B":
        assert config.model_path == "Nanbeige/Nanbeige4.3-3B"
        assert config.trust_remote_code
        assert config.target_modules == [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]


def test_preflight() -> None:
    with (
        patch("lib.cli.run_preflight_checks", return_value=True) as check,
        pytest.raises(SystemExit) as exit,
    ):
        main(["qwen3.8-27B", "--hardware-profile", "mac_48gb", "--dry-run"])
    assert exit.value.code == 0
    config = check.call_args.args[0]
    assert config.offload_folder == "models/qwen3_8_offload"
    assert config.gradient_checkpointing and not config.load_in_4bit


@pytest.mark.parametrize("argv", [[], ["qwen"], ["alodlm-8B", "--hardware-profile", "bad"]])
def test_bad_selection(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit:
        main(argv)
    assert exit.value.code == 2
