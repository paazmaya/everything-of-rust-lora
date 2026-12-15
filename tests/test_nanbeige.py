from lib.models import MODELS
from lib.models.nanbeige import (
    NANBEIGE_PROMPT_TEMPLATE,
    format_nanbeige_prompts,
)


def test_format_nanbeige_prompts() -> None:
    examples = {
        "instruction": ["Explain ownership"],
        "input": ["Use a small example"],
        "output": ["A value has one owner."],
    }

    result = format_nanbeige_prompts(examples, system_prompt="Rust expert")

    assert result == {
        "text": [
            NANBEIGE_PROMPT_TEMPLATE.format(
                system_prompt="Rust expert",
                user_message="Explain ownership\nUse a small example",
                assistant_message="A value has one owner.",
            )
        ]
    }
    assert "<think>\n\n</think>\n\nA value has one owner." in result["text"][0]


def test_nanbeige_defaults_require_remote_code() -> None:
    model = MODELS["nanbeige4.3-3B"]

    assert model.defaults.trust_remote_code is True
    assert model.defaults.variant == "3B"
    assert model.defaults.output_dir == "models/nanbeige4_3_3b_rust_lora"
    assert model.formatter is format_nanbeige_prompts
    assert model.profiles[model.profile]["load_in_4bit"] is True or model.allow_mps
