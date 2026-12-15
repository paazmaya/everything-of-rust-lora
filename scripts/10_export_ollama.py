#!/usr/bin/env python3
"""
Merge a trained LoRA and export an Ollama-ready portable GGUF.

The architecture-neutral path is full-precision HF merge, pinned llama.cpp
conversion, Q4_K_M quantization, metadata validation, and Modelfile generation.
Any source architecture supported by that converter can be used.
"""

import os
from pathlib import Path
from typing import Any, cast

import yaml

from scripts.gguf_export import DEFAULT_LLAMA_CPP_DIR, export_gguf


def get_cutoff_date() -> str:
    """Read knowledge cutoff date from config/cybersec.yaml."""
    cfg_file = Path(__file__).parent.parent / "config" / "cybersec.yaml"
    if not cfg_file.exists():
        raise FileNotFoundError(f"Missing required configuration file: {cfg_file}")
    with cfg_file.open(encoding="utf-8") as stream:
        raw_cfg: object = yaml.safe_load(stream) or {}
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Expected a mapping at the root of {cfg_file}")
    cfg = cast(dict[str, Any], raw_cfg)
    raw_metadata = cfg.get("metadata")
    if not isinstance(raw_metadata, dict):
        raise ValueError(f"metadata not found in {cfg_file}")
    metadata = cast(dict[str, Any], raw_metadata)
    cutoff = metadata.get("cutoff_date")
    if not cutoff:
        raise ValueError(f"cutoff_date not found in {cfg_file} under metadata.cutoff_date")
    return str(cutoff)


def detect_family(model_hint: str) -> str:
    """Detect architectural family from model path or identifier."""
    hint = model_hint.lower()
    if "granite" in hint:
        return "granite"
    if "k2" in hint or "horizon" in hint:
        return "k2_horizon"
    if "nemotron" in hint or "nemo" in hint:
        return "nemotron"
    if "nanbeige" in hint:
        return "nanbeige"
    if "3.8" in hint or "qwen3.8" in hint or "27b" in hint:
        return "qwen3_8"
    if "qwen" in hint:
        return "qwen"
    return "generic"


def build_ollama_modelfile_content(
    from_path: str,
    family: str,
    system_prompt: str,
) -> str:
    """Generate family-tailored Ollama Modelfile content with Unsloth-optimized parameters and stop tokens."""
    if family == "k2_horizon":
        return f"""FROM {from_path}
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER min_p 0.01
PARAMETER num_ctx 65536
PARAMETER stop "<|ifm|im_end|>"
PARAMETER stop "<|ifm|endoftext|>"
PARAMETER stop "<|im_end|>"
TEMPLATE \"\"\"{{{{ if .System }}}}<|ifm|im_start|>system
{{{{ .System }}}}<|ifm|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|ifm|im_start|>user
{{{{ .Prompt }}}}<|ifm|im_end|>
{{{{ end }}}}<|ifm|im_start|>assistant
<ifm|think>
</ifm|think>{{{{ .Response }}}}<|ifm|im_end|>\"\"\"
SYSTEM {system_prompt}
"""
    elif family == "granite":
        return f"""FROM {from_path}
PARAMETER temperature 0.0
PARAMETER top_p 1.0
PARAMETER top_k 0
PARAMETER num_ctx 32768
PARAMETER stop "<|end_of_text|>"
PARAMETER stop "<|start_of_role|>"
TEMPLATE \"\"\"{{{{- range .Messages }}}}
{{{{- if eq .Role "system" }}}}<|start_of_role|>system<|end_of_role|>{{{{ .Content }}}}<|end_of_text|>
{{{{- else if eq .Role "user" }}}}<|start_of_role|>user<|end_of_role|>{{{{ .Content }}}}<|end_of_text|>
{{{{- else if eq .Role "assistant" }}}}<|start_of_role|>assistant<|end_of_role|>{{{{ .Content }}}}<|end_of_text|>
{{{{- end }}}}
{{{{- end }}}}
{{{{- if .Prompt }}}}<|start_of_role|>user<|end_of_role|>{{{{ .Prompt }}}}<|end_of_text|><|start_of_role|>assistant<|end_of_role|>{{{{- end }}}}\"\"\"
SYSTEM {system_prompt}
"""
    elif family == "nemotron":
        return f"""FROM {from_path}
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER num_ctx 65536
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<extra_id_1>"
PARAMETER stop "<extra_id_2>"
TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>\"\"\"
SYSTEM {system_prompt}
"""
    elif family == "qwen3_8":
        return f"""FROM {from_path}
PARAMETER temperature 1.0
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0.0
PARAMETER num_ctx 65536
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>\"\"\"
SYSTEM {system_prompt}
"""
    elif family == "nanbeige":
        return f"""FROM {from_path}
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0.0
PARAMETER num_ctx 65536
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
SYSTEM \"\"\"{system_prompt}\"\"\"
"""
    else:  # qwen 3.5 4b
        if family == "generic":
            return f"""FROM {from_path}
PARAMETER num_ctx 32768
SYSTEM \"\"\"{system_prompt}\"\"\"
"""
        return f"""FROM {from_path}
PARAMETER temperature 0.6
PARAMETER top_p 0.95
PARAMETER top_k 20
PARAMETER min_p 0.0
PARAMETER num_ctx 65536
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>\"\"\"
SYSTEM {system_prompt}
"""


def export_to_ollama(
    model_path: str,
    model_name: str,
    base_model: str,
    quant: str = "q4_k_m",
    *,
    output_dir: str = "",
    output_file: str = "",
    llama_cpp_dir: Path = DEFAULT_LLAMA_CPP_DIR,
    quantizer_path: Path | None = None,
    smoke_test: bool = False,
) -> None:
    """
    Export trained LoRA to GGUF format and create Ollama Modelfile.

    Args:
        model_path: Path to trained LoRA weights (e.g., models/granite_rust_lora)
        model_name: Name for the exported model (e.g., rust-granite)
        base_model: Full Hugging Face base model ID or local HF checkpoint directory.
        quant: Quantization method (default: q4_k_m = Q4_K_M, 4-bit K_M)
    """
    effective_base = base_model
    adapter_cfg_path = os.path.join(model_path, "adapter_config.json")
    if not effective_base and os.path.exists(adapter_cfg_path):
        import json

        with open(adapter_cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
            effective_base = cfg.get("base_model_name_or_path", "")
    if not effective_base:
        raise ValueError(
            f"Cannot resolve the base model for {model_path}. Pass --base <hf_id_or_hf_dir>."
        )
    if effective_base.lower().endswith(".gguf"):
        raise ValueError(
            "LoRA merge requires a full-precision Hugging Face base model, not a GGUF file."
        )

    cutoff_date = get_cutoff_date()
    family = detect_family(effective_base or model_path or model_name)
    print(f"Detected model architecture family: {family}")

    gguf_dir = Path(output_dir or f"models/{model_name}_gguf")
    final_file = (
        Path(output_file)
        if Path(output_file).is_absolute()
        else gguf_dir / (output_file or f"{model_name}-{quant}.gguf")
    )
    print(f"Merging, converting, and quantizing to {final_file}...")
    export_gguf(
        adapter_dir=Path(model_path),
        base_model=effective_base,
        output_file=final_file,
        quant=quant,
        llama_cpp_dir=llama_cpp_dir,
        quantizer_path=quantizer_path,
        smoke_test=smoke_test,
        trust_remote_code=True,
    )
    from_path = (
        final_file.name
        if final_file.resolve().parent == gguf_dir.resolve()
        else final_file.resolve().as_posix()
    )

    system_prompt = (
        f"You are an expert Rust programmer and cybersecurity engineer specializing in systems programming, "
        f"async Rust, ESP32 embedded development, RustSec vulnerability analysis, Kali Linux tooling, and "
        f"living-off-the-land (LOTL) security. Your cybersecurity, vulnerability, and tooling knowledge cutoff "
        f"date is {cutoff_date}. For vulnerabilities discovered after this date, advise running cargo-audit."
    )

    modelfile_content = build_ollama_modelfile_content(
        from_path=from_path,
        family=family,
        system_prompt=system_prompt,
    )

    modelfile_path = gguf_dir / "Modelfile"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    with open(modelfile_path, "w") as f:
        f.write(modelfile_content)

    print("\n" + "=" * 50)
    print("GGUF Export Complete!")
    print("=" * 50)
    print("\nTo import into Ollama, run:")
    print(f"  ollama create {model_name} -f {modelfile_path}")
    print("\nThen run it with:")
    print(f"  ollama run {model_name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained LoRA (e.g., models/granite_rust_lora)",
    )
    parser.add_argument(
        "--name", type=str, required=True, help="Name for Ollama model (e.g., rust-expert)"
    )
    parser.add_argument(
        "--base",
        type=str,
        default="",
        help="Full Hugging Face base model ID or local HF directory; defaults to adapter metadata",
    )
    parser.add_argument(
        "--quant",
        type=str,
        default="q4_k_m",
        help="Quantization method (default: q4_k_m = Q4_K_M, 4-bit K_M)",
    )
    parser.add_argument(
        "--output-dir", default="", help="Destination directory for the GGUF bundle"
    )
    parser.add_argument("--output-file", default="", help="Final GGUF filename")
    parser.add_argument(
        "--llama-cpp-dir",
        default=str(DEFAULT_LLAMA_CPP_DIR),
        help="Pinned llama.cpp checkout used for conversion and quantization",
    )
    parser.add_argument("--quantizer-path", default="", help="Optional llama-quantize path")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a one-token llama-cli smoke test after export",
    )
    args = parser.parse_args()
    export_to_ollama(
        args.model,
        args.name,
        args.base,
        args.quant,
        output_dir=args.output_dir,
        output_file=args.output_file,
        llama_cpp_dir=Path(args.llama_cpp_dir),
        quantizer_path=Path(args.quantizer_path) if args.quantizer_path else None,
        smoke_test=args.smoke_test,
    )
