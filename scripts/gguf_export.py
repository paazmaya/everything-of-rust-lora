#!/usr/bin/env python3
"""Architecture-neutral LoRA merge, GGUF conversion, quantization, and validation."""

from __future__ import annotations

import json
import logging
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
        "general.description": (
            "Merged Rust LoRA model produced by everything-of-rust-lora."
        ),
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
    if value is None or value == "" or value == [] or (
        key.endswith(".count") and int(value) < 1
    ):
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
) -> dict[str, Any]:
    """Merge an adapter, convert it with llama.cpp, quantize it, and validate it."""
    del max_seq_length  # Reserved for a shared future command/API contract.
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
