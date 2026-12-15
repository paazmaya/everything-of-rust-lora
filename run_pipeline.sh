#!/usr/bin/env bash
# Master pipeline runner
set -euo pipefail

echo "========================================"
echo " Starting Rust LoRA Data Pipeline"
echo "========================================"

if [ -z "${GITHUB_TOKEN:-}" ]; then
    echo "GITHUB_TOKEN is not set; GitHub collection will use unauthenticated rate limits."
else
    echo "GITHUB_TOKEN found. Proceeding with authenticated GitHub requests."
fi

RUST_LORA_RUN=$(uv run python -c 'import uuid; print(uuid.uuid4())')
export RUST_LORA_RUN

echo "[1/10] Collecting official Rust documentation..."
uv run python scripts/01_collect_rust_book.py

echo "[2/10] Collecting rustc releases, changelogs, and version diffs..."
uv run python scripts/01b_collect_rust_releases.py

echo "[3/10] Collecting docs.rs crate documentation..."
uv run python scripts/02_collect_docs_rs.py

echo "[4/10] Collecting Cybersecurity, RustSec, Kali Linux, and Living-Off-The-Land (LOTL)..."
uv run python scripts/02b_collect_cybersec.py

echo "[5/10] Collecting GitHub READMEs and examples..."
uv run python scripts/03_collect_github.py

echo "[6/10] Collecting ESP-RS and Embedded docs..."
uv run python scripts/04_collect_esp_rs.py

echo "[7/10] Collecting Blogs and Best Practices..."
uv run python scripts/05_collect_blogs.py

echo "[8/10] Transforming and chunking data..."
uv run python scripts/06_transform_data.py

echo "[9/10] Indexing into Vector Database..."
uv run python scripts/07_vector_store.py

echo "[10/10] Creating Training Dataset..."
uv run python scripts/08_create_dataset.py

echo "========================================"
echo " Data Pipeline Complete!"
echo " Next: Train LoRA with:"
echo "   - train.py k2-horizon-3.7B (IFM K2-Horizon 3.7B - recommended for coding agents)"
echo "   - train.py granite4.2-8B (IBM Granite 4.2 8B)"
echo "   - train.py qwen3.5-4B (Qwen 3.5 4B)"
echo "   - train.py qwen3.8-27B (Qwen 3.8 27B)"
echo "   - train.py qwen3.8-4B (Qwen 3.8 4B Distill)"
echo "   - train.py nemotron3-nano-4B (Nemotron 3 Nano 4B)"
echo "   - train.py alodlm-8B (Amazon ALoDLM-8B)"
echo "========================================"
