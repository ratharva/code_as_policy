#!/usr/bin/env bash
# Register "skillforge-qwen" in Ollama: the local Qwen 3.5 GGUF with a context window big enough for agent
# runs (Ollama defaults to 4096) and only part of the model on the GPU, so Isaac Lab still fits beside it.
# Measured on an RTX 5080 (16 GB): num_gpu 30 -> 14.0 GB with Qwen loaded, 14.6 GB peak with a 32-env camera
# rollout running, ~50 tok/s. num_gpu 36 runs out of memory at 64k context.
# Usage: scripts/make_qwen_model.sh [num_ctx=65536] [num_gpu=30] [base model]
set -eu
CTX=${1:-65536}
GPU_LAYERS=${2:-30}
BASE=${3:-hf.co/unsloth/Qwen3.5-35B-A3B-GGUF:Q3_K_S}
F=$(mktemp)
printf 'FROM %s\nPARAMETER num_ctx %s\nPARAMETER num_gpu %s\n' "$BASE" "$CTX" "$GPU_LAYERS" > "$F"
ollama stop skillforge-qwen 2>/dev/null || true
ollama create skillforge-qwen -f "$F"
rm -f "$F"
ollama show skillforge-qwen --parameters
