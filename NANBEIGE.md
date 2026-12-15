# Nanbeige 4.3 3B Rust LoRA

This recipe trains
[Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) and
produces a single portable `Q4_K_M` GGUF. The model uses a custom
`NanbeigeForCausalLM` implementation with 22 physical decoder layers evaluated
over two loops, so its export must use llama.cpp's native `nanbeige`
architecture rather than a Llama relabel or loop unrolling.

The export commands below are not Nanbeige-specific. Replace the base model,
adapter directory, output name, and quantization method to use them with any
architecture supported by the pinned llama.cpp checkout.

## 1. Install and pin llama.cpp

```bash
uv sync

git clone https://github.com/ggml-org/llama.cpp.git external/llama.cpp
git -C external/llama.cpp checkout fdbe493884ea993bd5caf510827fc8acf5d29b3c

cmake -S external/llama.cpp -B external/llama.cpp/build -DLLAMA_CURL=OFF
cmake --build external/llama.cpp/build --config Release \
  --target llama-quantize llama-cli -j
```

The exporter rejects a different checkout revision. This prevents a converter
or runtime that predates native Nanbeige support from producing a
success-shaped but incompatible artifact.

## 2. Validate and train

```bash
uv run python train.py nanbeige4.3-3B --dry-run

uv run python train.py nanbeige4.3-3B
```

Useful alternatives:

```bash
# 12 GB NVIDIA card
uv run python train.py nanbeige4.3-3B --hardware-profile rtx4070

# Apple Silicon, 16-bit in-memory LoRA
uv run python train.py nanbeige4.3-3B --hardware-profile mac_48gb

# Resume the newest valid checkpoint
uv run python train.py nanbeige4.3-3B --resume
```

The default target modules are `q_proj`, `k_proj`, `v_proj`, `o_proj`,
`gate_proj`, `up_proj`, and `down_proj`. The adapter directory is
`models/nanbeige4_3_3b_rust_lora`.

Training uses the model's ChatML structure with an empty
`<think>...</think>` block. This matches the upstream non-thinking mode for
ordinary supervised examples while leaving the embedded runtime template in
the exported GGUF capable of enabling thinking later.

## 3. Merge, convert, quantize, and validate one GGUF

```bash
uv run python scripts/11_export_unsloth.py \
  --model models/nanbeige4_3_3b_rust_lora \
  --base Nanbeige/Nanbeige4.3-3B \
  --mode gguf \
  --quant q4_k_m \
  --save-dtype bfloat16 \
  --output-dir dist/nanbeige4.3-3b-rust-Q4_K_M \
  --output-file nanbeige4.3-3b-rust-Q4_K_M.gguf \
  --llama-cpp-dir external/llama.cpp \
  --smoke-test
```

The command:

1. merges the LoRA into full-precision Hugging Face weights;
2. converts with the native Nanbeige converter;
3. quantizes to `Q4_K_M`;
4. validates the final GGUF;
5. runs a one-token `llama-cli` smoke test;
6. writes `README.md` and `Modelfile` beside the GGUF.

The merged Hugging Face checkpoint and intermediate F16 file are temporary and
are removed automatically. The only model payload left in the output directory
is the final GGUF.

The validator requires:

- `general.architecture = nanbeige`;
- `nanbeige.num_loops = 2`;
- `nanbeige.skip_loop_final_norm = false`;
- source dimensions and tokenizer special tokens;
- the upstream tokenizer chat template;
- base-model/source/quantizer metadata; and
- `Q4_K_M` file type.

## 4. Run in llama.cpp, Ollama, or Unsloth Studio

Direct llama.cpp:

```bash
external/llama.cpp/build/bin/llama-cli \
  --model dist/nanbeige4.3-3b-rust-Q4_K_M/nanbeige4.3-3b-rust-Q4_K_M.gguf \
  --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --chat-template-kwargs '{"enable_thinking":true}'
```

For fast non-thinking responses:

```bash
--chat-template-kwargs '{"enable_thinking":false}'
```

Ollama:

```bash
ollama create rust-nanbeige \
  -f dist/nanbeige4.3-3b-rust-Q4_K_M/Modelfile
ollama run rust-nanbeige
```

The installed Ollama version must bundle a llama.cpp backend with native
Nanbeige support. If it reports an unknown `nanbeige` architecture, upgrade
Ollama; changing GGUF metadata cannot add runtime support.

Unsloth Studio:

1. Launch `unsloth studio`.
2. Open the generated output directory as a local GGUF model.
3. Use thinking mode for complex agentic tasks or set
   `enable_thinking=false` for lower latency.

## 5. Publish the single GGUF to Hugging Face

```bash
hf auth login
hf repo create YOUR_NAME/rust-nanbeige4.3-3b-Q4_K_M --repo-type model

hf upload \
  YOUR_NAME/rust-nanbeige4.3-3b-Q4_K_M \
  dist/nanbeige4.3-3b-rust-Q4_K_M/nanbeige4.3-3b-rust-Q4_K_M.gguf \
  nanbeige4.3-3b-rust-Q4_K_M.gguf \
  --repo-type model \
  --commit-message "Add Q4_K_M merged Nanbeige Rust GGUF"

hf upload \
  YOUR_NAME/rust-nanbeige4.3-3b-Q4_K_M \
  dist/nanbeige4.3-3b-rust-Q4_K_M/README.md \
  README.md \
  --repo-type model \
  --commit-message "Add model card and runtime instructions"
```

Only one GGUF is uploaded. The architecture, tokenizer, chat/tool template,
base-model lineage, and `Q4_K_M` type are embedded in that file.

## Generic form for any supported model

```bash
BASE_MODEL="vendor/model-id"
ADAPTER_DIR="models/model_rust_lora"
ARTIFACT_NAME="model-rust-Q4_K_M"
OUTPUT_DIR="dist/${ARTIFACT_NAME}"

uv run python scripts/11_export_unsloth.py \
  --model "${ADAPTER_DIR}" \
  --base "${BASE_MODEL}" \
  --mode gguf \
  --quant q4_k_m \
  --output-dir "${OUTPUT_DIR}" \
  --output-file "${ARTIFACT_NAME}.gguf" \
  --llama-cpp-dir external/llama.cpp \
  --smoke-test
```

If the selected converter does not support the base architecture, the command
stops with the llama.cpp conversion error. It never substitutes a Qwen or Llama
architecture.
