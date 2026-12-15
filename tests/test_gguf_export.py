import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from gguf import LlamaFileType

from scripts.gguf_export import (
    PINNED_LLAMA_CPP_REVISION,
    build_conversion_metadata,
    export_gguf,
    resolve_llama_cpp_tools,
    validate_gguf,
)


def _load_script(filename: str):
    path = Path(__file__).parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_merged_source(directory: Path) -> None:
    config: dict[str, object] = {
        "architectures": ["NanbeigeForCausalLM"],
        "model_type": "nanbeige",
        "num_hidden_layers": 22,
        "hidden_size": 3072,
        "vocab_size": 166144,
        "num_loops": 2,
        "skip_loop_final_norm": False,
    }
    tokenizer: dict[str, object] = {
        "chat_template": "nanbeige-template",
        "added_tokens_decoder": {
            "166100": {"content": "<|im_start|>"},
            "166101": {"content": "<|im_end|>"},
            "166106": {"content": "</tool_call>"},
        },
    }
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer), encoding="utf-8")


def _nanbeige_metadata() -> dict[str, object]:
    return {
        "general.architecture": "nanbeige",
        "general.file_type": LlamaFileType.MOSTLY_Q4_K_M.value,
        "general.quantization_version": 2,
        "general.name": "rust-nanbeige",
        "general.source.url": "https://huggingface.co/Nanbeige/Nanbeige4.3-3B",
        "general.quantized_by": "everything-of-rust-lora",
        "general.base_model.count": 1,
        "nanbeige.block_count": 22,
        "nanbeige.embedding_length": 3072,
        "nanbeige.vocab_size": 166144,
        "nanbeige.num_loops": 2,
        "nanbeige.skip_loop_final_norm": False,
        "tokenizer.ggml.tokens": ["<|im_start|>", "<|im_end|>", "</tool_call>", "Rust"],
        "tokenizer.chat_template": "nanbeige-template",
    }


def test_build_conversion_metadata_is_model_agnostic(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()

    metadata = build_conversion_metadata(
        model_name="custom-rust",
        base_model="vendor/custom-7b",
        adapter_dir=adapter,
        quant="q4_k_m",
    )

    assert metadata["general.name"] == "custom-rust"
    assert metadata["general.source.url"] == "https://huggingface.co/vendor/custom-7b"
    assert metadata["general.base_models"][0]["name"] == "vendor/custom-7b"
    assert metadata["general.finetune"] == "adapter"
    assert "quantized:Q4_K_M" in metadata["general.tags"]


def test_validate_nanbeige_gguf(tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    _write_merged_source(merged)

    with patch("scripts.gguf_export.inspect_gguf", return_value=_nanbeige_metadata()):
        result = validate_gguf(
            tmp_path / "model.gguf",
            merged,
            model_name="rust-nanbeige",
            quant="q4_k_m",
        )

    assert result["nanbeige.num_loops"] == 2
    assert result["nanbeige.skip_loop_final_norm"] is False


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("nanbeige.num_loops", 1, "loop metadata mismatch"),
        ("tokenizer.chat_template", "wrong-template", "chat template"),
        ("tokenizer.ggml.tokens", ["Rust"], "special tokens"),
        ("general.file_type", LlamaFileType.MOSTLY_F16.value, "does not match Q4_K_M"),
    ],
)
def test_validate_nanbeige_rejects_invalid_artifacts(
    tmp_path: Path,
    key: str,
    value: object,
    message: str,
) -> None:
    merged = tmp_path / "merged"
    _write_merged_source(merged)
    metadata = _nanbeige_metadata()
    metadata[key] = value

    with (
        patch("scripts.gguf_export.inspect_gguf", return_value=metadata),
        pytest.raises(ValueError, match=message),
    ):
        validate_gguf(
            tmp_path / "model.gguf",
            merged,
            model_name="rust-nanbeige",
            quant="q4_k_m",
        )


def test_validate_custom_architecture_uses_source_dimensions(tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    _write_merged_source(merged)
    config = json.loads((merged / "config.json").read_text(encoding="utf-8"))
    config["architectures"] = ["VendorForCausalLM"]
    config.pop("num_loops")
    config.pop("skip_loop_final_norm")
    (merged / "config.json").write_text(json.dumps(config), encoding="utf-8")
    metadata = _nanbeige_metadata()
    metadata = {
        key.replace("nanbeige", "vendor"): value
        for key, value in metadata.items()
        if key not in {"nanbeige.num_loops", "nanbeige.skip_loop_final_norm"}
    }
    metadata["general.architecture"] = "vendor"

    with patch("scripts.gguf_export.inspect_gguf", return_value=metadata):
        result = validate_gguf(
            tmp_path / "model.gguf",
            merged,
            model_name="rust-nanbeige",
            quant="q4_k_m",
        )

    assert result["general.architecture"] == "vendor"


def test_resolve_tools_uses_only_pinned_llama_cpp_checkout(tmp_path: Path) -> None:
    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    converter = llama_cpp / "convert_hf_to_gguf.py"
    converter.write_text("", encoding="utf-8")
    quantizer = tmp_path / "llama-quantize"
    quantizer.write_text("", encoding="utf-8")

    with patch("scripts.gguf_export._git_revision", return_value=PINNED_LLAMA_CPP_REVISION):
        resolved_converter, resolved_quantizer = resolve_llama_cpp_tools(
            llama_cpp,
            needs_quantizer=True,
            quantizer_path=quantizer,
        )

    assert resolved_converter == converter
    assert resolved_quantizer == quantizer

    with (
        patch("scripts.gguf_export._git_revision", return_value="old"),
        pytest.raises(RuntimeError, match="not the tested revision"),
    ):
        resolve_llama_cpp_tools(llama_cpp, needs_quantizer=False)


def test_export_gguf_orchestrates_merge_convert_and_quantize(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    output = tmp_path / "dist" / "model.gguf"
    converter = tmp_path / "convert_hf_to_gguf.py"
    quantizer = tmp_path / "llama-quantize"

    with (
        patch(
            "scripts.gguf_export.resolve_llama_cpp_tools",
            return_value=(converter, quantizer),
        ) as resolve,
        patch("scripts.gguf_export.merge_lora_to_hf") as merge,
        patch("scripts.gguf_export.run_command") as run,
        patch("scripts.gguf_export.validate_gguf", return_value={"general.architecture": "x"}),
    ):
        result = export_gguf(
            adapter_dir=adapter,
            base_model="vendor/custom-7b",
            output_file=output,
        )

    resolve.assert_called_once()
    merge.assert_called_once()
    assert run.call_count == 2
    commands = [call.args[0] for call in run.call_args_list]
    assert any(Path(item).name == "convert_hf_to_gguf.py" for item in commands[0])
    assert commands[-1] == [
        str(quantizer),
        str(Path(commands[-1][1])),
        str(output.resolve()),
        "Q4_K_M",
    ]
    assert result == {"general.architecture": "x"}


def test_export_scripts_detect_unknown_models_without_qwen_fallback(tmp_path: Path) -> None:
    unsloth_export = _load_script("11_export_unsloth.py")
    ollama_export = _load_script("10_export_ollama.py")

    assert unsloth_export.detect_family("vendor/custom") == "generic"
    assert ollama_export.detect_family("vendor/custom") == "generic"
    assert unsloth_export.detect_family("Nanbeige/Nanbeige4.3-3B") == "nanbeige"

    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"chat_template": "preserved-template"}), encoding="utf-8")
    unsloth_export.ensure_chat_template(tmp_path, "custom")

    assert (tmp_path / "chat_template.jinja").read_text(encoding="utf-8") == "preserved-template"


@pytest.mark.parametrize("filename", ["10_export_ollama.py", "11_export_unsloth.py"])
def test_export_cutoff_configuration_fails_explicitly(tmp_path: Path, filename: str) -> None:
    export_module = _load_script(filename)
    script_dir = tmp_path / "scripts"
    script_dir.mkdir()
    export_module.__file__ = str(script_dir / filename)

    with pytest.raises(FileNotFoundError, match="Missing required configuration"):
        export_module.get_cutoff_date()

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = config_dir / "cybersec.yaml"
    config.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping at the root"):
        export_module.get_cutoff_date()

    config.write_text("metadata:\n  cutoff_date: '2026-10-11'\n", encoding="utf-8")
    assert export_module.get_cutoff_date() == "2026-10-11"


def test_ollama_validates_cutoff_before_export(tmp_path: Path) -> None:
    export_module = _load_script("10_export_ollama.py")
    export_module.__file__ = str(tmp_path / "scripts" / "10_export_ollama.py")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "vendor/model"})
    )
    with (
        patch.object(export_module, "export_gguf") as canonical,
        pytest.raises(FileNotFoundError, match="Missing required configuration"),
    ):
        export_module.export_to_ollama(str(adapter), "model", "")
    canonical.assert_not_called()


def test_unsloth_validates_cutoff_before_export(tmp_path: Path) -> None:
    export_module = _load_script("11_export_unsloth.py")
    export_module.__file__ = str(tmp_path / "scripts" / "11_export_unsloth.py")
    with (
        patch.object(export_module, "export_gguf") as canonical,
        pytest.raises(FileNotFoundError, match="Missing required configuration"),
    ):
        export_module.export_gguf_unsloth(
            "adapter",
            "vendor/model",
            tmp_path / "output",
            "generic",
        )
    canonical.assert_not_called()


def test_ollama_export_delegates_to_canonical_pipeline(tmp_path: Path) -> None:
    ollama_export = _load_script("10_export_ollama.py")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Nanbeige/Nanbeige4.3-3B"}),
        encoding="utf-8",
    )
    output_dir = tmp_path / "dist"

    with patch.object(ollama_export, "export_gguf") as canonical:
        ollama_export.export_to_ollama(
            str(adapter),
            "rust-nanbeige",
            "",
            output_dir=str(output_dir),
            output_file="rust-nanbeige-Q4_K_M.gguf",
        )

    canonical.assert_called_once()
    assert canonical.call_args.kwargs["base_model"] == "Nanbeige/Nanbeige4.3-3B"
    modelfile = (output_dir / "Modelfile").read_text(encoding="utf-8")
    assert "FROM rust-nanbeige-Q4_K_M.gguf" in modelfile
    assert "<|im_end|>" in modelfile


def test_unsloth_gguf_export_writes_portable_runtime_metadata(tmp_path: Path) -> None:
    unsloth_export = _load_script("11_export_unsloth.py")
    output_dir = tmp_path / "dist"
    output_file = "custom-Q4_K_M.gguf"

    with patch.object(unsloth_export, "export_gguf") as canonical:
        unsloth_export.export_gguf_unsloth(
            model_path=str(tmp_path / "adapter"),
            base_model="vendor/custom-7b",
            output_dir=output_dir,
            family="generic",
            output_file=output_file,
        )

    canonical.assert_called_once()
    assert canonical.call_args.kwargs["output_file"] == output_dir / output_file
    modelfile = (output_dir / "Modelfile").read_text(encoding="utf-8")
    assert f"FROM {output_file}" in modelfile
    readme = (output_dir / "README.md").read_text(encoding="utf-8")
    assert "base_model: vendor/custom-7b" in readme
    assert "Merged Model (q4_k_m)" in readme
