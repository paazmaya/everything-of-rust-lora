import importlib.util
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from gguf import GGUFWriter, LlamaFileType
from safetensors.numpy import save_file

from scripts.gguf_export import (
    PINNED_LLAMA_CPP_REVISION,
    build_conversion_metadata,
    export_gguf,
    export_runtime_adapter,
    inspect_gguf,
    resolve_llama_cpp_tools,
    validate_gguf,
    validate_peft,
    validate_runtime_model,
)


def _load_script(filename: str):
    path = Path(__file__).parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_gguf(path: Path, fields: dict[str, object], shapes: dict[str, tuple[int, ...]]) -> None:
    writer = GGUFWriter(path, "qwen35")
    for key, value in fields.items():
        if isinstance(value, str):
            writer.add_string(key, value)
        elif isinstance(value, int):
            writer.add_uint32(key, value)
        elif isinstance(value, float):
            writer.add_float32(key, value)
        elif isinstance(value, list):
            writer.add_array(key, value)
        else:
            raise TypeError(key)
    for name, shape in shapes.items():
        writer.add_tensor(name, np.ones(shape, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture(params=["split", "fused"])
def qwen_base(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    base = tmp_path / "base.gguf"
    fields: dict[str, object] = {
        "qwen35.block_count": 2,
        "qwen35.embedding_length": 4,
        "qwen35.context_length": 16,
        "qwen35.attention.head_count": 2,
        "qwen35.attention.head_count_kv": 1,
        "qwen35.full_attention_interval": 2,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.ssm.state_size": 2,
        "qwen35.ssm.group_count": 1,
        "qwen35.ssm.time_step_rank": 2,
        "qwen35.ssm.inner_size": 2,
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.tokens": ["<|im_start|>", "<|im_end|>", "ab"],
        "tokenizer.ggml.token_type": [3, 3, 1],
        "tokenizer.ggml.merges": ["a b"],
        "tokenizer.ggml.eos_token_id": 1,
        "tokenizer.chat_template": "template",
    }
    shapes: dict[str, tuple[int, ...]] = {"token_embd.weight": (3, 4)}
    for name in ("ffn_gate", "ffn_down", "ffn_up"):
        shapes[f"blk.0.{name}.weight"] = (4, 4)
        shapes[f"blk.1.{name}.weight"] = (4, 4)
    shapes["blk.1.attn_q.weight"] = (8, 4)
    shapes["blk.1.attn_k.weight"] = (2, 4)
    shapes["blk.1.attn_v.weight"] = (2, 4)
    shapes["blk.1.attn_output.weight"] = (4, 4)
    shapes["blk.0.ssm_out.weight"] = (4, 2)
    if request.param == "split":
        shapes["blk.0.attn_qkv.weight"] = (6, 4)
        shapes["blk.0.attn_gate.weight"] = (2, 4)
        shapes["blk.0.ssm_alpha.weight"] = (2, 4)
        shapes["blk.0.ssm_beta.weight"] = (2, 4)
    else:
        shapes["blk.0.attn_qkv_gate.weight"] = (8, 4)
        shapes["blk.0.ssm_beta_alpha.weight"] = (4, 4)
    _write_gguf(base, fields, shapes)
    return base


def test_merged_qwen_text_config_and_tokenizer(qwen_base: Path, tmp_path: Path) -> None:
    metadata = inspect_gguf(qwen_base)
    source = tmp_path / "merged"
    source.mkdir()
    text = {
        "num_hidden_layers": 2,
        "hidden_size": 4,
        "vocab_size": 3,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 16,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 2,
        "linear_conv_kernel_dim": 4,
    }
    (source / "config.json").write_text(json.dumps({"text_config": text}), encoding="utf-8")
    (source / "chat_template.jinja").write_text("template", encoding="utf-8")
    tokenizer = {"model": {"vocab": {"ab": 2}, "merges": [["a", "b"]]}}
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    validate_runtime_model(qwen_base, metadata, "rustingstrata", tmp_path, source)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        validate_runtime_model(
            qwen_base,
            {**metadata, "qwen35.attention.head_count_kv": 2},
            "rustingstrata",
            tmp_path,
            source,
        )
    with pytest.raises(ValueError, match="token ID mismatch"):
        validate_runtime_model(
            qwen_base,
            {**metadata, "tokenizer.ggml.tokens": ["<|im_start|>", "<|im_end|>", "ba"]},
            "rustingstrata",
            tmp_path,
            source,
        )


def test_runtime_checks_tokenizer_and_layout(qwen_base: Path, tmp_path: Path) -> None:
    metadata = inspect_gguf(qwen_base)
    with pytest.raises(ValueError, match="27B"):
        validate_runtime_model(qwen_base, metadata, "splash", tmp_path)
    for field in ("tokenizer.ggml.merges", "tokenizer.ggml.token_type", "qwen35.ssm.inner_size"):
        with pytest.raises(ValueError, match=field):
            validate_runtime_model(qwen_base, {**metadata, field: None}, "rustingstrata", tmp_path)
    (tmp_path / "chat_template.jinja").write_text("wrong", encoding="utf-8")
    with pytest.raises(ValueError, match="chat template"):
        validate_runtime_model(qwen_base, metadata, "rustingstrata", tmp_path)


@pytest.fixture
def peft_dir(tmp_path: Path) -> Path:
    adapter = tmp_path / "peft"
    adapter.mkdir()
    config = {
        "peft_type": "LORA",
        "r": 2,
        "lora_alpha": 4,
        "base_model_name_or_path": "vendor/base",
    }
    (adapter / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    prefix = "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv"
    save_file(
        {
            f"{prefix}.lora_A.weight": np.ones((2, 4), dtype=np.float32),
            f"{prefix}.lora_B.weight": np.ones((6, 2), dtype=np.float32),
        },
        adapter / "adapter_model.safetensors",
    )
    return adapter


def test_peft_rejects_mismatched_base_and_missing_pair(peft_dir: Path, qwen_base: Path) -> None:
    with pytest.raises(ValueError, match="Training base"):
        export_runtime_adapter(peft_dir, "other/base", qwen_base, "splash", Path("."))
    config = {"peft_type": "LORA", "r": 2, "lora_alpha": 4}
    tensors = {"blk.0.attn_qkv.weight": (4, 6)}
    assert len(validate_peft(peft_dir, config, tensors, 1, "splash")) == 2
    with pytest.raises(ValueError, match="rsLoRA"):
        validate_peft(peft_dir, {**config, "use_rslora": True}, tensors, 1, "rustingstrata")
    save_file(
        {"layers.0.linear_attn.in_proj_qkv.lora_A.weight": np.ones((2, 4), dtype=np.float32)},
        peft_dir / "adapter_model.safetensors",
    )
    with pytest.raises(ValueError, match="incomplete"):
        validate_peft(peft_dir, config, tensors, 1, "splash")


@pytest.mark.parametrize("failure", ["", "alpha", "projection", "converter"])
def test_adapter_gguf_cli(tmp_path: Path, peft_dir: Path, qwen_base: Path, failure: str) -> None:
    script = _load_script("11_export_unsloth.py")
    for filename in ("convert_hf_to_gguf.py", "convert_lora_to_gguf.py"):
        (tmp_path / filename).touch()
    output = tmp_path / "dist" / "adapter.gguf"

    def convert(command: list[str]) -> None:
        assert Path(command[1]).name == "convert_lora_to_gguf.py"
        assert command[2:4] == ["--base-model-id", "vendor/base"]
        if failure == "converter":
            raise subprocess.CalledProcessError(1, command)
        fields = {
            "general.type": "adapter",
            "adapter.type": "lora",
            "adapter.lora.alpha": 5.0 if failure == "alpha" else 4.0,
        }
        shapes = {"blk.0.attn_qkv.weight.lora_a": (2, 4)}
        if failure != "projection":
            shapes["blk.0.attn_qkv.weight.lora_b"] = (6, 2)
        _write_gguf(Path(command[command.index("--outfile") + 1]), fields, shapes)

    argv = [
        "export",
        "--model",
        str(peft_dir),
        "--mode",
        "adapter-gguf",
        "--base-gguf",
        str(qwen_base),
        "--output-dir",
        str(output.parent),
        "--llama-cpp-dir",
        str(tmp_path),
    ]
    with (
        patch("sys.argv", argv),
        patch("scripts.gguf_export._git_revision", return_value=PINNED_LLAMA_CPP_REVISION),
        patch("scripts.gguf_export.run_command", side_effect=convert),
    ):
        if failure == "converter":
            with pytest.raises(subprocess.CalledProcessError):
                script.main()
        elif failure:
            with pytest.raises(ValueError, match=failure):
                script.main()
        else:
            script.main()
    assert output.exists() == (not failure)


def test_pinned_lora_converter(tmp_path: Path, peft_dir: Path, qwen_base: Path) -> None:
    checkout = Path(os.environ.get("LLAMA_CPP_DIR", "external/llama.cpp"))
    if not (checkout / "convert_lora_to_gguf.py").is_file():
        pytest.skip("Set LLAMA_CPP_DIR to exercise the pinned Python converter")
    base = tmp_path / "hf"
    base.mkdir()
    config = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "num_hidden_layers": 2,
        "hidden_size": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 4,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 1,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "mtp_num_hidden_layers": 1,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 3,
        "max_position_embeddings": 16,
        "layer_types": ["linear_attention", "full_attention"],
        "full_attention_interval": 2,
        "rms_norm_eps": 1e-6,
    }
    (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
    matrices = {}
    for module, (width, height) in {
        "0.linear_attn.in_proj_qkv": (4, 6),
        "0.linear_attn.in_proj_z": (4, 2),
        "0.linear_attn.in_proj_a": (4, 2),
        "0.linear_attn.in_proj_b": (4, 2),
        "0.linear_attn.out_proj": (2, 4),
        "1.self_attn.q_proj": (4, 8),
        "1.self_attn.k_proj": (4, 2),
        "1.self_attn.v_proj": (4, 2),
        "1.self_attn.o_proj": (4, 4),
        "1.mlp.gate_proj": (4, 4),
        "1.mlp.up_proj": (4, 4),
        "1.mlp.down_proj": (4, 4),
    }.items():
        prefix = f"base_model.model.model.language_model.layers.{module}"
        matrices[f"{prefix}.lora_A.weight"] = np.ones((2, width), dtype=np.float32)
        matrices[f"{prefix}.lora_B.weight"] = np.ones((height, 2), dtype=np.float32)
    save_file(matrices, peft_dir / "adapter_model.safetensors")
    adapter = peft_dir / "adapter_config.json"
    peft = json.loads(adapter.read_text(encoding="utf-8"))
    peft["base_model_name_or_path"] = str(base)
    adapter.write_text(json.dumps(peft), encoding="utf-8")
    output = tmp_path / "real.gguf"
    export_runtime_adapter(peft_dir, str(base), qwen_base, "rustingstrata", checkout, output)
    assert inspect_gguf(output)["GGUF.tensor_count"] == 24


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
