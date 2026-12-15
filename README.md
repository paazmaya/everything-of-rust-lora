# Training a LoRa that knows everything about the Rust language

This project contains the complete pipeline to train a specialized LoRA adapter for Rust programming, covering the language standard, top 100 libraries, best practices, and ESP32/Embedded IoT development.

[![CI](https://github.com/paazmaya/everything-of-rust-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/paazmaya/everything-of-rust-lora/actions/workflows/ci.yml)
[![Code Smells](https://sonarcloud.io/api/project_badges/measure?project=paazmaya_everything-of-rust-lora&metric=code_smells)](https://sonarcloud.io/dashboard?id=paazmaya_everything-of-rust-lora)
[![Maintainability issues](https://sonarcloud.io/api/project_badges/measure?project=paazmaya_everything-of-rust-lora&metric=software_quality_maintainability_issues)](https://sonarcloud.io/summary/new_code?id=paazmaya_everything-of-rust-lora)
[![Coverage](https://sonarcloud.io/api/project_badges/measure?project=paazmaya_everything-of-rust-lora&metric=coverage)](https://sonarcloud.io/summary/new_code?id=paazmaya_everything-of-rust-lora)

## Architecture Overview

1. **Data Collection** (Scripts 01-05): Scrapes Rust Book, docs.rs, GitHub, ESP-RS, and Blogs.
2. **Transformation** (Script 06): Cleans, chunks, and deduplicates the data.
3. **Vector/Graph Storage** (Script 07): Stores data in ChromaDB for easy 6-month incremental updates.
4. **Dataset Creation** (Script 08): Converts chunks into Alpaca instruction-response format.
5. **Training** ([train.py](train.py)): Trains LoRA using Unsloth or Transformers/PEFT.
6. **Agent Serving** (`serve_coding_agent.py`): Serves base model + LoRA over an OpenAI-compatible API for coding agents.
7. **Export metadata** (Script 09): Packages standalone adapter metadata.
8. **Merge + GGUF** (Scripts 10/11): Merges in full precision, converts with
   architecture-native llama.cpp, quantizes, validates, and writes one GGUF.

## Phase 1: Environment Setup

### Local Setup (Linux)

```bash
# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate

# Install project and development dependencies from pyproject.toml
uv sync --group dev

# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pin the llama.cpp converter/runtime used by the portable GGUF export
git clone https://github.com/ggml-org/llama.cpp.git external/llama.cpp
git -C external/llama.cpp checkout fdbe493884ea993bd5caf510827fc8acf5d29b3c
cmake -S external/llama.cpp -B external/llama.cpp/build -DLLAMA_CURL=OFF
cmake --build external/llama.cpp/build --config Release \
  --target llama-quantize llama-cli -j
```

### Unsloth Studio (Google Colab) Setup

Unsloth Studio is highly recommended if you don't have a local GPU with >24GB VRAM.

1. Go to [Unsloth Studio](https://studio.unsloth.ai/).
2. Create a new notebook.
3. Run the Unsloth installation cell provided in the notebook.

## Phase 2: Data Collection & Processing (Local Machine)

_Note: Do this locally or on a cheap CPU VM. You don't need a GPU for data collection._

### GitHub Token Setup (Optional but Recommended)

The GitHub collection script will work with or without a token, but with higher rate limits when authenticated:

- **With `GITHUB_TOKEN` set**: 0.2s delay between API calls (60 requests/min)
- **Without token**: 0.4s delay between API calls (30 requests/min)

To speed up collection on large repositories, set your GitHub token:

```bash
export GITHUB_TOKEN="ghp_your_personal_access_token"
```

Generate a token at: https://github.com/settings/tokens (requires `repo` and `read:user` scopes)

### Running Data Collection

1. **Run Data Collection Pipeline:**

   ```bash
   uv run python scripts/01_collect_rust_book.py
   uv run python scripts/01b_collect_rust_releases.py
   uv run python scripts/02_collect_docs_rs.py
   uv run python scripts/02b_collect_cybersec.py
   uv run python scripts/03_collect_github.py
   uv run python scripts/04_collect_esp_rs.py
   uv run python scripts/05_collect_blogs.py
   ```

   Collection output appears in `data/raw/` organized by source. Each item is saved as JSON with:
   - `source`: Collection origin (rust_book, rustc_releases, docs_rs, cybersec, github, esp_rs, blogs, best_practices)
   - `source_type`: Category (official_docs, official_releases, api_docs, cybersec, github_repo, blogs, best_practices)
   - `url`: Original URL
   - `title`: Page/file title
   - `content`: Markdown-formatted content
   - `cutoff_date`: Knowledge cutoff date (e.g. for vulnerability intelligence & tooling)
   - `metadata`: Additional context (crate name, edition, version, diffs, etc.)
   - `collected_at`: ISO timestamp

   **Refresh and recovery**: The full Bash and PowerShell pipelines assign a fresh
   `RUST_LORA_RUN` ID and refetch pages so cached HTTP validators cannot hide
   changed parsers or missing files. Only records from that run are transformed.
   JSON files are replaced atomically. For manual collection, set the same new
   `RUST_LORA_RUN` value for all selected collectors and transformation. Reuse
   that value to retry interrupted collectors, then unset it after transformation.
   Without a run ID, manual collection can skip unchanged pages and transformation
   includes historical raw files. `RUST_LORA_REFRESH=1` bypasses HTTP validators
   without restricting transformation to a particular run.

   **Version Awareness**: Crate versions, GitHub release tags, changelog sections, and Rust editions are automatically extracted and partitioned under `data/raw/{source}/{version}/`. When new versions are pulled in subsequent runs, previous versions are preserved. See [VERSIONING.md](VERSIONING.md) for full details.

2. **Transform and Chunk Data:**

   ```bash
   uv run python scripts/06_transform_data.py
   ```

   _Outputs to `data/processed/all_chunks.jsonl`_
   **Data Quality**: The transform script applies several validation checks:
   - Short declarations, code and meaningful prose can survive without a fixed page-size minimum.
   - Invalid records, boilerplate and navigation exclusions are counted by source and reason.
   - Deduplication uses source type, library, version, title and content. Matching records keep their source URLs and raw paths.
   - Token counts at this stage are estimates, not training limits.

   Full runs require usable records from `official_docs`, `official_releases`,
   `docs_rs`, `github`, `esp_rs`, `blogs` and `cybersec`. A missing family stops
   publication. For a partial corpus, select the same families in both commands:

   ```bash
   uv run python scripts/06_transform_data.py --families official_docs docs_rs
   uv run python scripts/08_create_dataset.py --families official_docs docs_rs
   ```

   The script outputs a validation summary showing:
   - How many chunks were accepted vs. filtered at each stage
   - Reasons for rejection (too short, boilerplate, nav/footer)
   - Deduplication statistics and unique `(library, version)` pairs tracked

3. **Store in Vector Database (For Updates & Version-Aware RAG):**

   ```bash
   # Index all chunks into ChromaDB using Google DeepMind EmbeddingGemma-2 (~540MB)
   uv run python scripts/07_vector_store.py

   # Reset and re-index from scratch
   uv run python scripts/07_vector_store.py --reset

   # Query with version filtering
   uv run python scripts/07_vector_store.py --library axum --version 0.7.5 --query "routing and state"

   # Query migration guidance between versions
   uv run python scripts/07_vector_store.py --library axum --migrate-from 0.6.20 --migrate-to 0.7.5 --query "handlers"

   # List tracked libraries and versions
   uv run python scripts/07_vector_store.py --list-versions
   ```

4. **Create Training Dataset:**

   ```bash
   uv run python scripts/08_create_dataset.py
   ```

   Outputs `data/datasets/train.jsonl` and `val.jsonl` in Alpaca format. A seeded
   source-document/version split keeps related chunks, micro-QA derivatives, and
   equivalent outputs together **before training-only oversampling**. Validation
   is unreplicated; the approximate 2% target is measured before boosting, so its
   final fraction can be lower. Actual counts, category distributions, checksums,
   and zero-overlap checks are recorded in `data/datasets/split_manifest.json`;
   row-aligned provenance is stored in `*.provenance.jsonl` sidecars.

   Keep the manifest and both sidecars with the generated splits. Training checks
   their checksums before loading the model. If verification fails, restore the
   whole matching snapshot or regenerate it. Before training, every formatted
   example is checked with the selected tokenizer and sequence limit. Oversized
   documentation is split in memory at Markdown boundaries, never inside a fenced
   block. An indivisible block or answer over the limit stops training with the
   source row and token count. Correct that source and regenerate rather than
   truncating it. Standalone examples without `kind: document` are indivisible.

   Existing generated files are preserved under `data/datasets/backups/` before
   replacement. Regeneration uses the current local corpus, not necessarily the
   dataset used by a historical checkpoint.

   ```bash
   uv run python scripts/08_create_dataset.py --seed 3407
   uv run python scripts/08_create_dataset.py --verify-only
   ```

5. **Evaluate Version & Edition Knowledge:**

   ```bash
   # Validate the source-backed benchmark and its reference rubrics:
   uv run python scripts/eval_version_knowledge.py --benchmark-only

   # Evaluate both models using identical settings:
   uv run python scripts/eval_version_knowledge.py --model-path Qwen/Qwen3.5-4B --output-file eval_base.json
   uv run python scripts/eval_version_knowledge.py --model-path Qwen/Qwen3.5-4B --adapter-path models/qwen3_5_4b_rust_lora --output-file eval_adapter.json
   uv run python scripts/eval_version_knowledge.py --compare-files eval_base.json eval_adapter.json --output-file eval_qwen_comparison.json

   # Rescore saved answers without loading weights:
   uv run python scripts/eval_version_knowledge.py --rescore-file eval_checkpoint7500.json --output-file eval_checkpoint7500_rescored.json

   # Check exact benchmark question/reference overlap with local datasets:
   uv run python scripts/eval_version_knowledge.py --audit-dataset-dir data/datasets --output-file benchmark_overlap.json
   ```

   Version 2 reports **rubric pass rate** separately from **partial fact coverage**.
   Reverse lookup requires the requested stabilization version; MSRV checks require
   an explicit yes/no decision and, where needed to explain incompatibility, the
   stabilization version. Correct answers need not repeat context from the question.
   Bounded aliases accept
   `1.80` and `1.80.0` without rewarding echoed API names. Known contradictions,
   ambiguous negations, and token-limit completions prevent automatic passes.
   Deterministic checks cannot verify every extra claim or paraphrase: review the
   saved responses, even when the required facts pass. Historical substring
   keyword recall is not accuracy and is not comparable to the new rubric.

   Changed questions require fresh generation and are excluded from offline
   rescore denominators. The 22-question suite measures **in-domain version,
   edition, and MSRV knowledge**, not general Rust coding ability or unseen-source
   generalization. Exact overlap checks do not rule out paraphrases.
   Pass `--model` with the registered training name to select the matching format
   (required for paired runs). Without it, standalone evaluation uses ChatML.
   Reports record generation settings, stop reasons,
   benchmark hashes, and package versions; mismatched paired runs are rejected.
   Output reports are never overwritten: choose a new output path for each run.

### Paired evaluation on Windows

Use the exact unmerged base used for training. The example uses the ALoDLM paths
from the historical reports. Change the adapter path to select a specific checkpoint.
Run from the repository root in PowerShell. For coding checks, start Docker Desktop
in Linux container mode and pre-pull the official image:

```powershell
docker pull rust:1.85.1-bookworm
uv run python scripts/eval_version_knowledge.py --extended --benchmark-only
uv run python scripts/eval_version_knowledge.py --extended --paired --model alodlm-8B --model-path 'H:\amazon__ALoDLM-8B' --adapter-path '.\models\alodlm_8b_rust_lora' --output-file eval_alodlm_pair_v3.json
```

`--extended` adds four knowledge questions and three Rust coding tasks to the
original 22. Confirm that the three coding references pass. Generated code runs
only in disposable, resource-limited containers with no network or host mounts.
Unavailable checks are **unverified**, excluded from the pass denominator. Coding
results do not contribute to fact coverage. Keep the original suite for v2 rescoring.

The paired JSON includes both reports and per-question changes. PEFT is disabled
then re-enabled on one loaded model. Compare the recorded adapter base against
your weights. The first prompt's last-token logits are checked against repeated
base inference. An inconclusive probe is not evidence of an inactive adapter.
Check gains, regressions, truncations and individual responses, not just pass counts.
The saved ALoDLM runs changed all 22 answers despite both passing 1/22.

If the original training splits are available, also run:

```powershell
uv run python scripts/eval_version_knowledge.py --extended --audit-dataset-dir data/datasets --output-file eval_alodlm_data_v3.json
```

Keep these reports with the checkpoint and dataset manifest. A regenerated corpus
cannot establish what the original checkpoint saw. To test a data change, train a
fresh adapter from the same base with matched settings and step budget, then repeat
the paired comparison with a new filename.

## Versioning & Migration Architecture

For complete architectural details on multi-version retention, changelog section extraction, RAG querying, and Alpaca prompt generation, see [VERSIONING.md](VERSIONING.md).

## Code Formatting

This project uses [Ruff](https://docs.astral.sh/ruff/) for code formatting and linting.

```bash
# Format all Python files
uv run ruff format .

# Check for lint issues
uv run ruff check .

# Fix lint issues automatically
uv run ruff check . --fix
```

## Phase 3: Training with Unsloth Studio

### Option A: Training IBM Granite 4.2 8B

Uses the base HuggingFace model (`ibm-granite/granite-4.2-8b`) or a local model directory. The export script will later merge LoRA and create GGUF.

1. Upload your project folder to Unsloth Studio (or upload `data/datasets/train.jsonl` directly).
2. Open `train.py` with `granite4.2-8B` as the first argument in the studio.
3. Ensure the dataset path matches the uploaded location.
4. Run the script:

   **Option 1: Use HuggingFace model (downloads if not cached)**

   ```bash
   uv run python train.py granite4.2-8B
   ```

   **Option 2: Use local model directory**

   ```bash
   uv run python train.py granite4.2-8B --model-path /path/to/granite-4.2-8b
   ```

   **Advanced: override training sizing**

   ```bash
   uv run python train.py granite4.2-8B --max-seq-length 4096 --batch-size 1 --gradient-accumulation-steps 8
   ```

5. Training parameters:
   - **Default sequence length:** `4096`
   - **Default per-device batch size:** `1`
   - **Default gradient accumulation:** `8`
   - **VRAM Requirement:** ~16GB (fits on RTX 3090/4090 or free Colab tier).
   - **Default epochs:** `1`; increase only if validation and benchmark trends justify it.

### Automatic checkpoint probes

All training recipes default to **one epoch** and run four fixed development
benchmark prompts before training and after every checkpoint save. The probes
cover release features, version lookup, edition changes, and MSRV compatibility.
They use the live model (no second copy or checkpoint reload), the trainer's own
prompt format, greedy decoding, and a 256-token limit per answer, one at a time.

Each event logs its rubric-pass count and appends the full answers, required-fact
scores, token counts, finish reasons, step, epoch, benchmark hash, and prompts to
`<output-dir>/benchmark_history.jsonl`. This history is outside the rotating
checkpoint directories. Resuming appends a new run ID and a `resume_baseline` for
the loaded checkpoint; it does not pretend those weights are an untrained base
model. A normal baseline measures the initialized training model, including its
adapter. Training modes, cache configuration, and Python/NumPy/PyTorch RNG states
are restored after probing, including when generation fails.

```bash
# Default: one epoch, probes enabled
uv run python train.py alodlm-8B

# Explicitly override either default
uv run python train.py alodlm-8B --num-epochs 2 --no-checkpoint-benchmark
```

One epoch is a starting point, not a guarantee that a LoRA has learned enough.
`--num-epochs` is the total training target, not additional epochs on resume; to
continue a checkpoint already at one epoch, explicitly set a higher target.
Use the probe trend to investigate regressions, not to automatically choose a
best checkpoint or stop training. Keep the full benchmark for milestone checks:
these four prompts are a development monitor, not an independent final test.
Probes add generation overhead at each save; increasing `--save-steps` reduces
that frequency. With `--save-strategy no`, only the baseline runs.

CPU, MPS, CUDA, and ordinary DDP are supported; distributed workers wait while
rank zero generates and writes history. Sharded/other distributed strategies
(including FSDP and DeepSpeed) require `--no-checkpoint-benchmark` for now.
Invalid/missing benchmarks and inference/history-write failures stop the run
explicitly rather than silently dropping monitoring.

### Option B: Training Qwen 3.5 4B Instruct

1. Open `train.py` with `qwen3.5-4B` as the first argument.
2. Run the script.
   - **VRAM Requirement:** ~12-16GB.
   - **Note:** This script uses the ChatML prompt format native to Qwen.

### Option C: Training Nanbeige 4.3 3B

```bash
uv run python train.py nanbeige4.3-3B --dry-run
uv run python train.py nanbeige4.3-3B
```

This custom `NanbeigeForCausalLM` recipe requires remote-code loading, targets
the seven attention/MLP projections, and formats examples with Nanbeige's
ChatML plus `<think>` structure. Use `--hardware-profile rtx4070` for 4-bit
QLoRA on 12GB CUDA or `--hardware-profile mac_48gb` for bf16 on Apple Silicon.
See [NANBEIGE.md](NANBEIGE.md) for the complete merge, Q4_K_M, Ollama, Unsloth
Studio, and Hugging Face publication workflow.

### Option D: Training NVIDIA Nemotron 3 Nano 4B

The Nemotron 3 Nano training script provides production-grade features including validation, checkpointing, and hardware-aware configuration.

1. **Review the configuration:**

   ```bash
   cat config/nemotron_training_config.yaml
   ```

2. **Validate configuration before training (recommended):**

   ```bash
   uv run python train.py nemotron3-nano-4B --dry-run
   ```

3. **Run training with default settings (RTX 4070 profile):**

   ```bash
   uv run python train.py nemotron3-nano-4B
   ```

4. **Alternative: Use different hardware profile:**

   ```bash
   # RTX 6000 (24GB VRAM)
   uv run python train.py nemotron3-nano-4B --hardware-profile rtx6000

   # A100 (40GB VRAM)
   uv run python train.py nemotron3-nano-4B --hardware-profile a100

   # Development (minimal resources, fast iteration)
   uv run python train.py nemotron3-nano-4B --hardware-profile dev
   ```

5. **Resume from checkpoint:**

   ```bash
   # Automatically resume from latest checkpoint:
   uv run python train.py nemotron3-nano-4B --resume

   # Or resume from a specific checkpoint:
   uv run python train.py nemotron3-nano-4B --resume-from-checkpoint models/nemotron3_nano_rust_lora/checkpoints/checkpoint-50
   ```

6. **Enable experiment tracking (optional W&B):**
   ```bash
   uv run python train.py nemotron3-nano-4B --wandb-project my-project --wandb-entity my-team
   ```

**Features:**

- **Validation Pipeline**: Checks CUDA availability, GPU memory, dependencies (including mamba-ssm for remote code), data existence, and JSONL schema
- **Hardware Profiles**: Predefined settings for RTX 4070 (12GB), RTX 6000 (24GB), A100 (40GB), A100 80GB, and dev profiles
- **Checkpointing**: Automatically saves checkpoints every 50 steps, resumable training supported
- **Experiment Tracking**: Saves training metadata to `models/nemotron3_nano_rust_lora/manifest.json` for artifact lineage
- **Flexible Configuration**: YAML-based config with CLI overrides for custom settings
- **Dry-Run Mode**: Validate setup without training

**Training Parameters (RTX 4070 default):**

- **Batch Size:** 1 per device
- **Gradient Accumulation:** 4
- **Sequence Length:** 1024
- **Learning Rate:** 2e-4
- **Warmup Steps:** 10
- **Epochs:** 1
- **VRAM:** ~12GB

**Advanced: Custom hyperparameters:**

```bash
uv run python train.py nemotron3-nano-4B \
  --batch-size 2 \
  --max-seq-length 2048 \
  --num-epochs 5 \
  --learning-rate 1e-4 \
  --verbose
```

### Option D: Training IFM K2-Horizon 3.7B (Recommended for Coding Agents)

IFM K2-Horizon-3.7B is a 3.7B dense model purpose-built for agentic execution, reasoning, and coding (512K native context). See [K2_HORIZON.md](K2_HORIZON.md) for complete details.

1. **Validate setup before training:**

   ```bash
   uv run python train.py k2-horizon-3.7B --dry-run
   ```

2. **Run training with default RTX 3090/4090 profile (bfloat16):**

   ```bash
   uv run python train.py k2-horizon-3.7B
   ```

3. **Or run with 12GB GPU profile (RTX 4070 4-bit QLoRA):**

   ```bash
   uv run python train.py k2-horizon-3.7B --hardware-profile rtx4070
   ```

4. **Serve base model + LoRA for AI coding agents:**
   ```bash
   uv run python serve_coding_agent.py --port 8000
   ```

### Training Configuration Details

Use `uv run python train.py --help` to list model names. The first argument selects
the recipe; `--model-path` overrides the weight location. The old launchers have
been removed. Existing output and checkpoint paths still work with `--resume`.

```bash
uv run python train.py qwen3.8-4B --help
uv run python train.py qwen3.8-4B --dry-run
uv run python train.py qwen3.8-4B --resume
```

`qwen3.8-4B` selects [the Distill variant](QWEN3_8_4B.md). Register new sizes in
[the registry](lib/models/__init__.py) using the upstream version when published,
and reuse the architecture's [profiles](lib/models/). Explicit options override
the hardware profile, which overrides recipe defaults. All recipes share the
[training engine](lib/engine.py) and preflight checks.

- [train.py k2-horizon-3.7B](train.py) (IFM K2-Horizon 3.7B) — See [K2_HORIZON.md](K2_HORIZON.md):
  - **Rank (r):** 16
  - **Alpha:** 16
  - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - **Optimizer:** AdamW 8-bit
  - **Scheduler:** Cosine
  - **Batch Size:** 1 per device, gradient accumulation 4 (effective 4, configurable via hardware profiles)
  - **Sequence Length:** 2048 (up to 8192 on A100/H100)
  - **VRAM:** ~12GB (4-bit QLoRA) to 24GB (bfloat16)
  - **Prompt Format:** Native K2-Horizon delimiters (`<|ifm|im_start|>`, `<|ifm|im_end|>`, `<ifm|think>`)
  - **Key Features:** Tailored for coding agents and tool-calling, dual-engine (Unsloth + Transformers/PEFT), dry-run mode, manifest tracking

- [train.py granite4.2-8B](train.py) (Granite 4.2 8B / 3B) — See [GRANITE.md](GRANITE.md):
  - **Rank (r):** 64
  - **Alpha:** 128
  - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - **Optimizer:** AdamW 8-bit
  - **Scheduler:** Cosine
  - **Batch Size:** 1 per device, gradient accumulation 8 (effective 8, configurable via hardware profiles)
  - **Sequence Length:** 4096
  - **VRAM:** ~16GB (4-bit QLoRA default)
  - **Prompt Format:** Alpaca instruction template
  - **Key Features:** Automatic 8B/3B variant detection, GGUF export via [scripts/10_export_ollama.py](scripts/10_export_ollama.py)

- [train.py qwen3.5-4B](train.py) (Qwen 3.5 4B) — See [QWEN.md](QWEN.md):
  - **Rank (r):** 16
  - **Alpha:** 16
  - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - **Optimizer:** AdamW 8-bit
  - **Scheduler:** Cosine
  - **Batch Size:** 1 per device, gradient accumulation 4 (effective 4, configurable via hardware profiles)
  - **Sequence Length:** 1024
  - **VRAM:** ~12GB (16-bit bf16 recommended)
  - **Prompt Format:** ChatML instruction template
  - **Key Features:** Full 16-bit precision training, hardware profiles, preflight checks

- [train.py qwen3.8-27B](train.py) (Qwen 3.8 27B) — See [QWEN3_8.md](QWEN3_8.md):
  - **Rank (r):** 16
  - **Alpha:** 16
  - **Target Modules:** All 12 hybrid attention & MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_a`, `in_proj_b`, `in_proj_qkv`, `in_proj_z`, `out_proj`, `gate_proj`, `up_proj`, `down_proj`)
  - **Optimizer:** Dynamic (`adamw_torch` on macOS/MPS, `adamw_8bit` on CUDA)
  - **Scheduler:** Cosine
  - **Batch Size:** 1 per device, gradient accumulation 16 on Mac (effective 16)
  - **Sequence Length:** 512 (Mac memory-safe default), up to 4096 on workstation/cluster GPUs
  - **VRAM/RAM:** ~32GB-48GB unified RAM (with offloading) or 24-80GB VRAM
  - **Prompt Format:** Native ChatML template with reasoning `<think>` block support
  - **Key Features:** 27B architecture compatibility, macOS Apple Silicon support, resumable training via `--resume`, automatic step checkpointing

- [train.py nemotron3-nano-4B](train.py) (Nemotron 3 Nano 4B) — See [NEMOTRON.md](NEMOTRON.md):
  - **Rank (r):** 16
  - **Alpha:** 16
  - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - **Optimizer:** AdamW 8-bit
  - **Scheduler:** Cosine
  - **Batch Size:** 1 per device, gradient accumulation 4 (effective 4, configurable per hardware profile)
  - **Sequence Length:** 1024 (configurable, up to 4096 on high-end GPUs)
  - **VRAM:** ~12GB (RTX 4070), scales with hardware profile
  - **Prompt Format:** ChatML-compatible with Rust expert persona
  - **Key Features:** Inline hardware profiles, checkpointing, validation pipeline, W&B integration, dry-run mode

- [train.py alodlm-8B](train.py) (Amazon ALoDLM-8B) — See [ALODLM.md](ALODLM.md):
  - **Rank (r):** 16
  - **Alpha:** 16
  - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - **Optimizer:** AdamW 8-bit on CUDA, AdamW torch on MPS/CPU
  - **Scheduler:** Cosine
  - **Batch Size:** 1 per device, gradient accumulation 8 (configurable via hardware profiles)
  - **Sequence Length:** 1024 (macOS) / 2048 (CUDA default)
  - **VRAM/RAM:** ~16GB unified RAM (Mac) or 12GB–24GB VRAM (4-bit QLoRA default on CUDA)
  - **Prompt Format:** Native ChatML instruction format
  - **Key Features:** Qwen3-8B causal backbone alignment for adaptively looped diffusion modeling, dry-run preflight checks, resumable checkpointing

- [train.py nanbeige4.3-3B](train.py) (Nanbeige 4.3 3B) — See [NANBEIGE.md](NANBEIGE.md):
  - **Rank (r):** 16
  - **Alpha:** 16
  - **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  - **Optimizer:** AdamW 8-bit on CUDA, AdamW on Apple Silicon
  - **Architecture:** 22 physical decoder layers executed over two loops
  - **Prompt Format:** Nanbeige ChatML with `<think>`/`</think>` assistant structure
  - **Key Features:** Remote-code support, native llama.cpp GGUF architecture, 4-bit QLoRA profiles

## Phase 4: Serving with AI Coding Agents

Load the trained LoRA adapter directly alongside the base model to use with AI coding agents like Cline, Roo Code, Continue.dev, Aider, and Cursor:

```bash
# Start OpenAI-compatible agent server on port 8000
uv run python serve_coding_agent.py \
  --model-path IFM/K2-Horizon-3.7B \
  --lora-path models/k2_horizon_rust_lora \
  --port 8000
```

In your coding agent settings:

- **Base URL:** `http://localhost:8000/v1`
- **Model ID:** `k2-horizon-3.7b-rust-lora`
- **API Key:** `EMPTY`

See [K2_HORIZON.md](K2_HORIZON.md) for full configuration details and vLLM / SGLang deployment commands.

## Phase 5: Portable merge and Q4_K_M export

Use the same architecture-neutral command for any trained adapter whose base
architecture is supported by the pinned llama.cpp checkout:

```bash
uv run python scripts/11_export_unsloth.py \
  --model models/nanbeige4_3_3b_rust_lora \
  --base Nanbeige/Nanbeige4.3-3B \
  --mode gguf \
  --quant q4_k_m \
  --output-dir dist/nanbeige4.3-3b-rust-Q4_K_M \
  --output-file nanbeige4.3-3b-rust-Q4_K_M.gguf \
  --llama-cpp-dir external/llama.cpp \
  --smoke-test
```

For another model, replace only `--model`, `--base`, output paths, and `--quant`.
The command preserves the source tokenizer chat template and architecture
metadata, removes temporary merged/F16 artifacts, validates the final GGUF, and
writes a Hugging Face model card plus an Ollama `Modelfile`.

Script 10 is the Ollama-oriented wrapper for the same pipeline:

```bash
uv run python scripts/10_export_ollama.py \
  --model models/nanbeige4_3_3b_rust_lora \
  --name rust-nanbeige \
  --base Nanbeige/Nanbeige4.3-3B \
  --quant q4_k_m \
  --llama-cpp-dir external/llama.cpp \
  --smoke-test

ollama create rust-nanbeige -f models/rust-nanbeige_gguf/Modelfile
ollama run rust-nanbeige
```

Do not pass an existing GGUF as `--base`: merging a LoRA first requires the
full-precision Hugging Face base model. To publish the single final GGUF, follow
[NANBEIGE.md](NANBEIGE.md#5-publish-the-single-gguf-to-hugging-face) and replace
the artifact names for the selected model.

## Phase 6: Quantization & Unsloth Studio Export

### Loading a local model in Splash, Strata or RustingStrata

| Runner | Merged model | Separate adapter |
| --- | --- | --- |
| [Splash](https://github.com/incoai/splash/blob/main/docs/models.md#lora-adapters) (Apple silicon) | Qwen3.8-27B GGUF | Original base GGUF plus a PEFT directory |
| [Strata](https://github.com/Niko1221/Strata/blob/main/docs/TERMINAL_LAUNCH.md) | `strata launch --model-path FILE.gguf --no-tui` accepts custom builds of supported models, but no current recipe matches its [model list](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md) | No documented text LoRA option |
| [RustingStrata](https://github.com/RustingStudio/RustingStrata/blob/main/docs/MODELS.md) | Dense `qwen35` candidates: Qwen3.5-4B and Qwen3.8-27B. Verify the 4B Distill layout independently. | Original base GGUF plus a [GGUF adapter](https://github.com/RustingStudio/RustingStrata/blob/main/docs/LORA.md) |

These are **format checks, not inference results**. Qwen3.8-Flash-Next is not the dense
27B or 4B model. Neither 4B recipe is a documented Splash target. Granite, Nanbeige,
Nemotron, K2-Horizon and ALoDLM have no verified route here. Keep using the generic
exports for other runtimes. See [local export and launch commands](QUANTIZIZE.md#local-runner-checks).

For advanced quantization, standalone adapter compression, SVD rank reduction, and Unsloth Studio integration, see [QUANTIZIZE.md](QUANTIZIZE.md).

### Quick Unsloth Studio Export (Script 11)

Use [scripts/11_export_unsloth.py](scripts/11_export_unsloth.py) to export merged Hugging Face weights, standalone adapter bundles, or GGUF files with embedded Jinja chat templates for [Unsloth Studio](https://unsloth.ai/docs/new/studio/chat):

```bash
# 1. Export merged 16-bit model with chat_template.jinja for Unsloth Studio
uv run python scripts/11_export_unsloth.py \
  --model models/granite_rust_lora \
  --base ibm-granite/granite-4.2-8b \
  --mode merged-hf

# 2. Package standalone adapter with tokenizer and studio manifest
uv run python scripts/11_export_unsloth.py \
  --model models/k2_horizon_rust_lora \
  --base IFM/K2-Horizon-3.7B \
  --mode adapter

# 3. Canonical GGUF quantization (Q4_K_M)
uv run python scripts/11_export_unsloth.py \
  --model models/nanbeige4_3_3b_rust_lora \
  --base Nanbeige/Nanbeige4.3-3B \
  --mode gguf \
  --quant q4_k_m \
  --output-dir dist/nanbeige4.3-3b-rust-Q4_K_M \
  --output-file nanbeige4.3-3b-rust-Q4_K_M.gguf \
  --llama-cpp-dir external/llama.cpp \
  --smoke-test
```

For the complete guide on creating an extreme 2-bit **$IQ2\_XS$** merge with **Multi-Token Prediction (MTP)** and an **Importance Matrix (imatrix)** for Qwen 3.8 27B, see [QUANTIZIZE.md](QUANTIZIZE.md#4-showcase-extreme-iq2_xs-merge-with-mtp-for-unsloth-studio).

## Phase 7: Maintenance & 6-Month Updates

Because we stored the raw data in ChromaDB (a local vector database), you do not need to re-scrape everything when Rust updates.

### Incremental Update Workflow:

1. **Collect only new data:**

   ```bash
   uv run python scripts/01_collect_rust_book.py  # Gets updated docs
   uv run python scripts/02_collect_docs_rs.py    # Gets new crate versions
   uv run python scripts/02b_collect_cybersec.py  # Gets updated RustSec advisories & tools
   ```

2. **Re-transform the new raw data:**

   ```bash
   uv run python scripts/06_transform_data.py
   ```

3. **Update the Vector Store:**
   Instead of re-indexing everything, update specific sources:

   ```python
   from scripts.07_vector_store import VectorStore
   vs = VectorStore()
   # Deletes old docs_rs chunks, adds new ones
   vs.update_source("docs_rs", "data/processed/docs_rs_chunks.jsonl")
   ```

4. **Re-generate Dataset & Re-train:**
   ```bash
   uv run python scripts/08_create_dataset.py
   # Re-run train.py granite4.2-8B in Unsloth Studio
   ```

## References: IBM Granite 4.2 8B

- **Unsloth Documentation:** https://unsloth.ai/docs/models/ibm-granite-4.1
- **HuggingFace Model Card (GGUF):** https://huggingface.co/ibm-granite/granite-4.2-8b-GGUF
- **HuggingFace Blog (Granite 4.1):** https://huggingface.co/blog/ibm-granite/granite-4-1
- **IBM Granite Documentation:** https://www.ibm.com/granite/docs/models/granite4-1

## References: Qwen 3.5 4B

- **Unsloth Documentation:** https://unsloth.ai/docs/models/qwen
- **HuggingFace Model Card:** https://huggingface.co/Qwen/Qwen3.5-4B
- **Qwen Documentation:** https://qwenlm.github.io/

## References: NVIDIA Nemotron 3 Nano 4B

- **Unsloth Documentation:** https://unsloth.ai/docs/models/nemotron-3
- **HuggingFace Model Card:** https://huggingface.co/NVIDIA/Nemotron-3-Nano-4B
- **Nemotron 3.5 Lightning Recipe:** https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/nemotron/lightning35/README.md
- **NVIDIA NeMo Documentation:** https://github.com/NVIDIA-NeMo/Nemotron

## References: IFM K2-Horizon 3.7B

- **HuggingFace Model Card:** https://huggingface.co/IFM/K2-Horizon-3.7B
- **Institute of Foundation Models (IFM):** https://ifm.ai/
- **SGLang Cookbook Recipe:** https://docs.sglang.io/cookbook/autoregressive/IFM/K2-Horizon
- **Detailed K2-Horizon Guide:** [K2_HORIZON.md](K2_HORIZON.md)

## License

[MIT](./LICENSE)
