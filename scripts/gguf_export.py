#!/usr/bin/env python3
"""Architecture-neutral LoRA merge, GGUF conversion, quantization, and validation."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

PINNED_LLAMA_CPP_REVISION = "fdbe493884ea993bd5caf510827fc8acf5d29b3c"
DEFAULT_LLAMA_CPP_DIR = Path("external/llama.cpp")

logger = logging.getLogger("rust_lora.gguf_export")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object and fail with the path in the message."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing required JSON file: {path}")
    with path.open(encoding="utf-8") as stream:
        data: object = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}, got {type(data).__name__}")
    return cast(dict[str, Any], data)


def merge_lora_to_hf(
    adapter_dir: Path,
    base_model: str,
    output_dir: Path,
    *,
    save_dtype: str = "bfloat16",
    trust_remote_code: bool = True,
) -> None:
    """Merge a PEFT adapter into the full-precision base model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_dir}")
    dtype = torch.bfloat16 if save_dtype == "bfloat16" else torch.float16

    logger.info("Loading tokenizer from %s", base_model)
    tokenizer_factory: Any = AutoTokenizer
    tokenizer: Any = tokenizer_factory.from_pretrained(
        base_model,
        trust_remote_code=trust_remote_code,
    )
    logger.info("Loading full-precision base model from %s", base_model)
    model_factory: Any = AutoModelForCausalLM
    model: Any = model_factory.from_pretrained(
        base_model,
        dtype=dtype,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    logger.info("Applying LoRA adapter from %s", adapter_dir)
    peft_factory: Any = PeftModel
    peft_model: Any = peft_factory.from_pretrained(model, adapter_dir, is_trainable=False)
    merged_model: Any = peft_model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving merged Hugging Face checkpoint to %s", output_dir)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)


def _git_revision(llama_cpp_dir: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(llama_cpp_dir), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"{llama_cpp_dir} is not a Git checkout. Pin it to {PINNED_LLAMA_CPP_REVISION}."
        )
    return result.stdout.strip()


def resolve_llama_cpp_tools(
    llama_cpp_dir: Path,
    *,
    needs_quantizer: bool,
    quantizer_path: Path | None = None,
) -> tuple[Path, Path | None]:
    """Resolve converter and quantizer from the pinned llama.cpp checkout."""
    revision = _git_revision(llama_cpp_dir)
    if revision != PINNED_LLAMA_CPP_REVISION:
        raise RuntimeError(
            f"llama.cpp revision {revision} is not the tested revision "
            f"{PINNED_LLAMA_CPP_REVISION}. Run: git -C {llama_cpp_dir} checkout "
            f"{PINNED_LLAMA_CPP_REVISION}"
        )

    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(f"llama.cpp converter not found: {converter}")

    if not needs_quantizer:
        return converter, None

    candidates: list[Path | None] = [
        quantizer_path,
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "Release" / "llama-quantize",
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return converter, candidate

    discovered = shutil.which("llama-quantize")
    if discovered:
        return converter, Path(discovered)
    raise FileNotFoundError(
        "llama-quantize was not found. Build llama.cpp with: "
        f"cmake -S {llama_cpp_dir} -B {llama_cpp_dir}/build -DLLAMA_CURL=OFF "
        f"&& cmake --build {llama_cpp_dir}/build --config Release --target llama-quantize"
    )


def run_command(command: list[str]) -> None:
    """Run a conversion command without hiding failures."""
    logger.info("Running: %s", " ".join(command))
    subprocess.run(command, check=True)


def build_conversion_metadata(
    *,
    model_name: str,
    base_model: str,
    adapter_dir: Path,
    quant: str,
) -> dict[str, Any]:
    """Build llama.cpp metadata override values for a merged artifact."""
    source_url = (
        f"https://huggingface.co/{base_model}"
        if "/" in base_model and not Path(base_model).exists()
        else f"local://{Path(base_model).name}"
    )
    return {
        "general.name": model_name,
        "general.basename": Path(base_model.rstrip("/")).name,
        "general.finetune": adapter_dir.name,
        "general.description": ("Merged Rust LoRA model produced by everything-of-rust-lora."),
        "general.quantized_by": "everything-of-rust-lora",
        "general.source.url": source_url,
        "general.repo_url": "https://github.com/paazmaya/everything-of-rust-lora",
        "general.base_models": [
            {
                "name": base_model,
                "url": source_url,
                "repo_url": source_url,
            }
        ],
        "general.tags": ["rust", "lora", "gguf", f"quantized:{quant.upper()}"],
    }


def inspect_gguf(gguf_path: Path) -> dict[str, Any]:
    """Read all scalar/array metadata fields from a GGUF."""
    from gguf import GGUFReader

    reader = GGUFReader(gguf_path)
    metadata = {name: field.contents() for name, field in reader.fields.items()}
    metadata["GGUF.tensor_count"] = len(reader.tensors)
    return metadata


def _required_field(metadata: dict[str, Any], key: str) -> Any:
    value = metadata.get(key)
    if value is None or value == "" or value == [] or (key.endswith(".count") and int(value) < 1):
        raise ValueError(f"GGUF is missing required metadata: {key}")
    return value


def _validate_source_dimensions(
    metadata: dict[str, Any],
    config: dict[str, Any],
    architecture: str,
) -> None:
    comparisons = (
        ("block_count", "num_hidden_layers"),
        ("embedding_length", "hidden_size"),
        ("vocab_size", "vocab_size"),
    )
    for gguf_name, config_name in comparisons:
        actual = metadata.get(f"{architecture}.{gguf_name}")
        expected = config.get(config_name)
        if expected is None:
            continue
        if architecture == "qwen35" and gguf_name == "vocab_size" and actual is None:
            actual = len(metadata["tokenizer.ggml.tokens"])
        if architecture == "qwen35" and gguf_name == "block_count" and actual is not None:
            actual -= metadata.get("qwen35.nextn_predict_layers", 0)
        if actual is None:
            raise ValueError(f"GGUF is missing {architecture}.{gguf_name}")
        if actual != expected:
            raise ValueError(
                f"GGUF {gguf_name} {actual!r} does not match source config {expected!r}"
            )


def _validate_tokenizer_assets(
    metadata: dict[str, Any],
    tokenizer_config: dict[str, Any],
) -> None:
    _required_field(metadata, "tokenizer.ggml.tokens")
    source_template = tokenizer_config.get("chat_template")
    if isinstance(source_template, str) and source_template.strip():
        embedded_template = metadata.get("tokenizer.chat_template")
        template_list = metadata.get("tokenizer.chat_templates")
        if embedded_template != source_template and (
            not isinstance(template_list, list) or source_template not in template_list
        ):
            raise ValueError("GGUF does not contain the source tokenizer chat template")

    raw_added_tokens = tokenizer_config.get("added_tokens_decoder")
    added_tokens = (
        cast(dict[object, object], raw_added_tokens) if isinstance(raw_added_tokens, dict) else {}
    )
    source_special_tokens: set[str] = set()
    for raw_item in added_tokens.values():
        if not isinstance(raw_item, dict):
            continue
        item = cast(dict[object, object], raw_item)
        content = item.get("content")
        if isinstance(content, str):
            source_special_tokens.add(content)
    gguf_tokens = set(metadata["tokenizer.ggml.tokens"])
    missing_tokens = sorted(source_special_tokens - gguf_tokens)
    if missing_tokens:
        raise ValueError(f"GGUF tokenizer is missing source special tokens: {missing_tokens}")


def _validate_loop_metadata(
    metadata: dict[str, Any],
    config: dict[str, Any],
    architecture: str,
) -> None:
    for config_key in ("num_loops", "skip_loop_final_norm"):
        if config_key not in config:
            continue
        metadata_key = f"{architecture}.{config_key}"
        if metadata.get(metadata_key) != config[config_key]:
            raise ValueError(
                f"GGUF loop metadata mismatch: {metadata_key}={metadata.get(metadata_key)!r}, "
                f"expected {config[config_key]!r}"
            )


def _validate_quantization(metadata: dict[str, Any], quant: str) -> None:
    from gguf import LlamaFileType

    enum_name = f"MOSTLY_{quant.upper()}"
    expected_file_type = LlamaFileType.__members__.get(enum_name)
    expected_file_type = expected_file_type.value if expected_file_type else None
    if expected_file_type is not None and metadata["general.file_type"] != expected_file_type:
        raise ValueError(
            f"GGUF file type {metadata['general.file_type']!r} does not match {quant.upper()}"
        )


def validate_gguf(
    gguf_path: Path,
    merged_model_dir: Path,
    *,
    model_name: str,
    quant: str,
) -> dict[str, Any]:
    """Validate generic architecture, tokenizer, source config, and quant metadata."""
    config = read_json(merged_model_dir / "config.json")
    tokenizer_config = read_json(merged_model_dir / "tokenizer_config.json")
    metadata = inspect_gguf(gguf_path)

    architecture = str(_required_field(metadata, "general.architecture"))
    _required_field(metadata, "general.file_type")
    _required_field(metadata, "general.quantization_version")
    _required_field(metadata, "general.source.url")
    _required_field(metadata, "general.quantized_by")
    _required_field(metadata, "general.base_model.count")
    _required_field(metadata, "tokenizer.ggml.tokens")

    if architecture == "(unknown)":
        raise ValueError("llama.cpp wrote an unknown GGUF architecture")
    if str(_required_field(metadata, "general.name")) != model_name:
        raise ValueError("GGUF general.name does not match the requested artifact name")

    _validate_source_dimensions(metadata, config, architecture)
    _validate_tokenizer_assets(metadata, tokenizer_config)
    _validate_loop_metadata(metadata, config, architecture)

    expected_architecture = (
        "nanbeige" if "NanbeigeForCausalLM" in config.get("architectures", []) else None
    )
    if expected_architecture and architecture != expected_architecture:
        raise ValueError(
            f"Nanbeige model converted as {architecture!r}, expected {expected_architecture!r}"
        )

    _validate_quantization(metadata, quant)
    return metadata


def check_base_identity(adapter_dir: Path, base_model: str) -> dict[str, Any]:
    """Verify that adapter lineage matches the requested training base."""
    config = read_json(adapter_dir / "adapter_config.json")
    manifest = adapter_dir / "manifest.json"
    sources = [config.get("base_model_name_or_path")]
    if manifest.is_file():
        training = read_json(manifest)
        sources.append(training.get("model_path"))
        revision = training.get("model_revision")
        if revision and config.get("revision") and revision != config["revision"]:
            raise ValueError("Training manifest and adapter disagree on base revision")
    for source in filter(None, sources):
        if Path(source).resolve() != Path(base_model).resolve():
            raise ValueError(f"Training base {source!r} differs from requested base {base_model!r}")
    if not any(sources):
        raise ValueError("No training base recorded in adapter or manifest")
    logger.warning(
        "Base name checked, not weight identity. Verify the training revision (%s) and GGUF source.",
        config.get("revision") or "unknown",
    )
    return config


def _check_base_gguf(
    metadata: dict[str, Any], base_model: str, config: dict[str, Any], adapter_dir: Path
) -> None:
    if (
        metadata.get("general.type", "model") != "model"
        or metadata.get("general.finetune") == adapter_dir.name
    ):
        raise ValueError("Expected an unmerged base GGUF, not an adapter or this merged fine-tune")
    source = metadata.get("general.source.url", "")
    if not Path(base_model).is_dir() and source.startswith("https://huggingface.co/"):
        if source.rstrip("/") != f"https://huggingface.co/{base_model}":
            logger.warning("Verify GGUF source %s is a quantization of %s", source, base_model)
    revision = config.get("revision")
    if revision and metadata.get("general.source.revision") not in (None, revision):
        raise ValueError("GGUF source revision differs from training base")


def _check_qwen_profile(metadata: dict[str, Any], runtime: str) -> int:
    if (
        runtime not in {"splash", "rustingstrata"}
        or metadata.get("general.architecture") != "qwen35"
    ):
        raise ValueError(f"No {runtime} profile for this architecture; expected dense qwen35")
    fields = (
        "block_count",
        "embedding_length",
        "context_length",
        "attention.head_count",
        "attention.head_count_kv",
        "full_attention_interval",
        "ssm.conv_kernel",
        "ssm.state_size",
        "ssm.group_count",
        "ssm.time_step_rank",
        "ssm.inner_size",
    )
    for field in fields:
        value = _required_field(metadata, f"qwen35.{field}")
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"Invalid qwen35.{field}: {value!r}")
    layers = metadata["qwen35.block_count"] - metadata.get("qwen35.nextn_predict_layers", 0)
    hidden = metadata["qwen35.embedding_length"]
    if layers <= 0:
        raise ValueError("Invalid decoder layer count")
    if runtime == "splash":
        if (
            layers,
            hidden,
            metadata["qwen35.attention.head_count"],
            metadata["qwen35.attention.head_count_kv"],
        ) != (64, 5120, 24, 4):
            raise ValueError("Splash profile requires the dense Qwen3.8-27B layout")
        if any(metadata.get(f"tokenizer.ggml.add_{token}_token") for token in ("bos", "eos")):
            raise ValueError("Splash rejects automatic BOS/EOS insertion")
    return layers


def _check_qwen_tokenizer(metadata: dict[str, Any]) -> None:
    if (metadata.get("tokenizer.ggml.model"), metadata.get("tokenizer.ggml.pre")) != (
        "gpt2",
        "qwen35",
    ):
        raise ValueError("Expected tokenizer profile gpt2/qwen35")
    tokens = _required_field(metadata, "tokenizer.ggml.tokens")
    _required_field(metadata, "tokenizer.ggml.merges")
    if len(_required_field(metadata, "tokenizer.ggml.token_type")) != len(tokens):
        raise ValueError("GGUF token_type length differs from vocabulary")
    eos = _required_field(metadata, "tokenizer.ggml.eos_token_id")
    for token_id in [
        eos,
        metadata.get("tokenizer.ggml.bos_token_id", eos),
        *metadata.get("tokenizer.ggml.eog_token_ids", []),
    ]:
        if not isinstance(token_id, int) or not 0 <= token_id < len(tokens):
            raise ValueError(f"Invalid special token ID: {token_id}")
    if "<|im_start|>" not in tokens or "<|im_end|>" not in tokens:
        raise ValueError("Missing Qwen chat delimiters")
    if tokens.index("<|im_end|>") not in [eos, *metadata.get("tokenizer.ggml.eog_token_ids", [])]:
        raise ValueError("Qwen chat end token is not a stop token")
    if not metadata.get("tokenizer.chat_template"):
        logger.warning("No embedded chat template; verify runtime chat formatting")


def _compare_tokenizer(metadata: dict[str, Any], directory: Path) -> None:
    template = directory / "chat_template.jinja"
    config = directory / "tokenizer_config.json"
    if config.is_file():
        _validate_tokenizer_assets(metadata, read_json(config))
    if template.is_file() and template.read_text(encoding="utf-8") != metadata.get(
        "tokenizer.chat_template"
    ):
        raise ValueError(f"GGUF chat template differs from {template}")
    tokenizer = directory / "tokenizer.json"
    if not tokenizer.is_file():
        return
    data = read_json(tokenizer)
    tokens = metadata["tokenizer.ggml.tokens"]
    vocab = data["model"]["vocab"]
    vocab.update({item["content"]: item["id"] for item in data.get("added_tokens", [])})
    for token, index in vocab.items():
        if not 0 <= index < len(tokens) or tokens[index] != token:
            raise ValueError(f"GGUF token ID mismatch at {index} in {tokenizer}")
    merges = [
        " ".join(pair) if isinstance(pair, list) else pair for pair in data["model"]["merges"]
    ]
    if merges != metadata["tokenizer.ggml.merges"]:
        raise ValueError(f"GGUF merges differ from {tokenizer}")


def _check_hybrid_projections(
    tensors: dict[str, tuple[int, ...]],
    metadata: dict[str, Any],
    layer: int,
) -> None:
    hidden = metadata["qwen35.embedding_length"]
    inner = metadata["qwen35.ssm.inner_size"]
    channels = inner + 2 * metadata["qwen35.ssm.group_count"] * metadata["qwen35.ssm.state_size"]
    heads = metadata["qwen35.ssm.time_step_rank"]
    prefix = f"blk.{layer}."
    # Both loaders expose split row views of llama.cpp's fused input matrices.
    for fused, first, second, rows, tail in (
        ("attn_qkv_gate", "attn_qkv", "attn_gate", channels, inner),
        ("ssm_beta_alpha", "ssm_beta", "ssm_alpha", heads, heads),
    ):
        name = f"{prefix}{fused}.weight"
        if name in tensors:
            if tensors[name] != (hidden, rows + tail):
                raise ValueError(f"Invalid fused shape for {name}")
            for part, size in ((first, rows), (second, tail)):
                key = f"{prefix}{part}.weight"
                if key in tensors:
                    raise ValueError(f"Duplicate split and fused projections for {key}")
                tensors[key] = (hidden, size)
        for part, size in ((first, rows), (second, tail)):
            key = f"{prefix}{part}.weight"
            if tensors.get(key) != (hidden, size):
                raise ValueError(f"Missing or invalid {key}")
    if tensors.get(f"{prefix}ssm_out.weight") != (inner, hidden):
        raise ValueError(f"Missing or invalid {prefix}ssm_out.weight")


def validate_runtime_model(
    path: Path,
    metadata: dict[str, Any],
    runtime: str,
    adapter_dir: Path,
    source_dir: Path | None = None,
) -> dict[str, tuple[int, ...]]:
    """Check the dense Qwen text layout. GGUF dimensions are input-first."""

    layers = _check_qwen_profile(metadata, runtime)
    hidden = metadata["qwen35.embedding_length"]
    _check_qwen_tokenizer(metadata)
    _compare_tokenizer(metadata, adapter_dir)
    tokens = metadata["tokenizer.ggml.tokens"]
    if source_dir:
        _compare_tokenizer(metadata, source_dir)
        config = read_json(source_dir / "config.json")
        text = config.get("text_config", config)
        for key, actual in {
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "vocab_size": len(tokens),
            "num_attention_heads": metadata["qwen35.attention.head_count"],
            "num_key_value_heads": metadata["qwen35.attention.head_count_kv"],
            "linear_num_key_heads": metadata["qwen35.ssm.group_count"],
            "linear_num_value_heads": metadata["qwen35.ssm.time_step_rank"],
            "linear_key_head_dim": metadata["qwen35.ssm.state_size"],
            "linear_conv_kernel_dim": metadata["qwen35.ssm.conv_kernel"],
            "max_position_embeddings": metadata["qwen35.context_length"],
        }.items():
            if text.get(key) != actual:
                raise ValueError(f"GGUF differs from source text config: {key}")
    return _check_decoder(path, metadata, layers)


def _check_decoder(path: Path, metadata: dict[str, Any], layers: int) -> dict[str, tuple[int, ...]]:
    from gguf import GGUFReader

    hidden = metadata["qwen35.embedding_length"]
    tokens = metadata["tokenizer.ggml.tokens"]
    tensors: dict[str, tuple[int, ...]] = {}
    for tensor in GGUFReader(path).tensors:
        if tensor.tensor_type.name not in {"F32", "F16", "BF16", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}:
            raise ValueError(f"Unchecked tensor type {tensor.tensor_type.name} for {tensor.name}")
        tensors[tensor.name] = tuple(map(int, tensor.shape))
    if tensors.get("token_embd.weight") != (hidden, len(tokens)):
        raise ValueError("Invalid or missing token_embd.weight")
    recurrent = metadata.get("qwen35.attention.recurrent_layers")
    if recurrent is not None and len(recurrent) != metadata["qwen35.block_count"]:
        raise ValueError("Invalid recurrent layer mask length")
    for i in range(layers):
        linear = (
            recurrent[i]
            if recurrent is not None
            else (i + 1) % metadata["qwen35.full_attention_interval"]
        )
        if linear:
            _check_hybrid_projections(tensors, metadata, i)
        attention = () if linear else ("attn_q", "attn_k", "attn_v", "attn_output")
        for part in ("ffn_gate", "ffn_up", "ffn_down", *attention):
            name = f"blk.{i}.{part}.weight"
            shape = tensors.get(name, ())
            if len(shape) != 2 or hidden not in shape:
                raise ValueError(f"Missing or invalid {name}")
    return tensors


def _check_lora_config(config: dict[str, Any], runtime: str) -> int:
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("Expected bias-free PEFT LoRA")
    for key in (
        "use_dora",
        "fan_in_fan_out",
        "modules_to_save",
        "lora_bias",
        "target_parameters",
        "rank_pattern",
        "alpha_pattern",
        "alora_invocation_tokens",
        "use_qalora",
    ):
        if config.get(key):
            raise ValueError(f"Unsupported LoRA option {key}; use merged GGUF")
    if runtime == "rustingstrata" and config.get("use_rslora"):
        raise ValueError("rsLoRA scaling cannot be preserved; use merged GGUF")
    if config.get("init_lora_weights", True) not in (
        True,
        False,
        "gaussian",
        "eva",
        "orthogonal",
        "mica",
        "nora",
    ):
        raise ValueError("Convert to standard LoRA before export")
    rank, alpha = config["r"], config["lora_alpha"]
    if type(rank) is not int or rank < 1 or (runtime == "splash" and rank > 256):
        raise ValueError(f"Invalid LoRA rank {rank}")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid LoRA alpha")
    return rank


def validate_peft(
    adapter_dir: Path,
    config: dict[str, Any],
    tensors: dict[str, tuple[int, ...]],
    layers: int,
    runtime: str,
) -> dict[str, tuple[int, ...]]:
    """Return the exact GGUF A/B inventory expected from a standard PEFT adapter."""
    from gguf import MODEL_ARCH, get_tensor_name_map
    from safetensors import safe_open

    rank = _check_lora_config(config, runtime)
    names = get_tensor_name_map(MODEL_ARCH.QWEN35, layers)
    expected: dict[str, tuple[int, ...]] = {}
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as weights:
        keys = set(weights.keys())
        if not keys:
            raise ValueError("Empty LoRA adapter")
        for key in keys:
            match = re.fullmatch(
                r"(?:base_model\.model\.)?(?:model\.(?:language_model\.)?)?"
                r"(layers\.\d+\.(?:self_attn\.[qkvo]_proj|linear_attn\.(?:in_proj_(?:qkv|[zab])|out_proj)|mlp\.(?:gate|up|down)_proj))\.lora_([AB])\.weight",
                key,
            )
            if not match:
                raise ValueError(f"Unsupported LoRA tensor {key}")
            module, side = match.groups()
            target = names.get_name(f"model.{module}.weight", try_suffixes=(".weight",))
            if not target or target not in tensors:
                raise ValueError(f"No matching base projection for {key}; use merged GGUF")
            width, height = tensors[target]
            shape = (width, rank) if side == "A" else (rank, height)
            matrix = weights.get_slice(key)
            if (
                matrix.get_dtype() not in {"F32", "BF16", "F16"}
                or tuple(matrix.get_shape()) != shape[::-1]
            ):
                raise ValueError(f"Invalid dtype or shape for {key}; expected {shape[::-1]}")
            dest = f"{target}.lora_{side.lower()}"
            if dest in expected or not all(
                key.replace(f".lora_{side}.", f".lora_{s}.") in keys for s in "AB"
            ):
                raise ValueError(f"Duplicate or incomplete LoRA pair for {key}")
            expected[dest] = shape
    return expected


def export_runtime_adapter(
    adapter_dir: Path,
    base_model: str,
    base_gguf: Path,
    runtime: str,
    llama_cpp_dir: Path,
    output: Path | None = None,
) -> None:
    """Validate or convert a standalone adapter for a supported runtime."""
    from gguf import GGUFReader

    config = check_base_identity(adapter_dir, base_model)
    metadata = inspect_gguf(base_gguf)
    _check_base_gguf(metadata, base_model, config, adapter_dir)
    tensors = validate_runtime_model(base_gguf, metadata, runtime, adapter_dir)
    expected = validate_peft(adapter_dir, config, tensors, metadata["qwen35.block_count"], runtime)
    if runtime == "splash":
        return
    if output is None or output.suffix != ".gguf" or output.resolve() == base_gguf.resolve():
        raise ValueError("Choose a separate .gguf output for the adapter")
    converter, _ = resolve_llama_cpp_tools(llama_cpp_dir, needs_quantizer=False)
    converter = converter.with_name("convert_lora_to_gguf.py")
    if not converter.is_file():
        raise FileNotFoundError(converter)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "adapter.gguf"
        run_command(
            [
                sys.executable,
                str(converter),
                "--base" if Path(base_model).is_dir() else "--base-model-id",
                base_model,
                "--outtype",
                "f16",
                "--outfile",
                str(candidate),
                str(adapter_dir),
            ]
        )
        result = inspect_gguf(candidate)
        if (
            result.get("general.type"),
            result.get("adapter.type"),
            result.get("general.architecture"),
        ) != ("adapter", "lora", "qwen35"):
            raise ValueError("Incorrect GGUF adapter type or architecture")
        if not math.isclose(
            _required_field(result, "adapter.lora.alpha"), config["lora_alpha"], rel_tol=1e-6
        ):
            raise ValueError("GGUF adapter alpha mismatch")
        reader = GGUFReader(candidate)
        actual = {t.name: tuple(map(int, t.shape)) for t in reader.tensors}
        if actual != expected or len(reader.tensors) != len(expected):
            raise ValueError("GGUF adapter projection or shape mismatch; use merged GGUF")
        del reader
        candidate.replace(output)
    logger.info("Validated adapter GGUF: %s", output)


def export_gguf(
    *,
    adapter_dir: Path,
    base_model: str,
    output_file: Path,
    quant: str = "q4_k_m",
    save_dtype: str = "bfloat16",
    max_seq_length: int = 4096,
    trust_remote_code: bool = True,
    llama_cpp_dir: Path = DEFAULT_LLAMA_CPP_DIR,
    quantizer_path: Path | None = None,
    smoke_test: bool = False,
    runtime: str | None = None,
) -> dict[str, Any]:
    """Merge an adapter, convert it with llama.cpp, quantize it, and validate it."""
    del max_seq_length  # Reserved for a shared future command/API contract.
    if runtime:
        check_base_identity(adapter_dir, base_model)
    output_file = output_file.resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    quant_lower = quant.lower()
    needs_quantizer = quant_lower not in {"f16", "bf16"}
    converter, quantizer = resolve_llama_cpp_tools(
        llama_cpp_dir.resolve(),
        needs_quantizer=needs_quantizer,
        quantizer_path=quantizer_path.resolve() if quantizer_path else None,
    )

    with tempfile.TemporaryDirectory(prefix=f"{output_file.stem}-") as temp_root:
        temp_dir = Path(temp_root)
        merged_dir = temp_dir / "merged-hf"
        metadata_path = temp_dir / "metadata.json"
        merge_lora_to_hf(
            adapter_dir,
            base_model,
            merged_dir,
            save_dtype=save_dtype,
            trust_remote_code=trust_remote_code,
        )

        metadata_path.write_text(
            json.dumps(
                build_conversion_metadata(
                    model_name=output_file.stem,
                    base_model=base_model,
                    adapter_dir=adapter_dir,
                    quant=quant_lower,
                ),
                indent=2,
            ),
            encoding="utf-8",
        )

        intermediate = output_file if not needs_quantizer else temp_dir / "model-f16.gguf"
        run_command(
            [
                sys.executable,
                str(converter),
                str(merged_dir),
                "--outfile",
                str(intermediate),
                "--outtype",
                quant_lower if quant_lower in {"f16", "bf16"} else "f16",
                "--metadata",
                str(metadata_path),
                "--model-name",
                output_file.stem,
            ]
        )

        if needs_quantizer:
            if quantizer is None:
                raise RuntimeError("Quantizer was required but could not be resolved")
            run_command(
                [
                    str(quantizer),
                    str(intermediate),
                    str(output_file),
                    quant.upper(),
                ]
            )

        metadata = validate_gguf(
            output_file,
            merged_dir,
            model_name=output_file.stem,
            quant=quant_lower,
        )
        if runtime:
            validate_runtime_model(output_file, metadata, runtime, adapter_dir, merged_dir)

    if smoke_test:
        cli_candidates = [
            llama_cpp_dir / "build" / "bin" / "llama-cli",
            llama_cpp_dir / "build" / "bin" / "Release" / "llama-cli",
        ]
        llama_cli = next((path for path in cli_candidates if path.is_file()), None)
        if llama_cli is None:
            raise FileNotFoundError(
                "llama-cli was not found. Build the llama-cli target before --smoke-test."
            )
        run_command(
            [
                str(llama_cli),
                "--model",
                str(output_file),
                "--prompt",
                "Write one short Rust ownership example.",
                "--n-predict",
                "1",
                "--no-display-prompt",
            ]
        )

    return metadata
