#!/usr/bin/env bash
# Linux quickstart for NemoChonk-Nano-95B on consumer 12 GB+ GPUs with 16 GB+ RAM (CPU MoE offloading).
# Requires llama-server built from pinned commit c6a808e3c4b9dfd7f1691a891137490d6046c223 with CUDA.
set -euo pipefail

MODEL="${1:-models/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf}"
CPU_MOE="${CPU_MOE:-}"
CONTEXT="${CONTEXT:-2048}"
PORT="${PORT:-8080}"
SERVER="${LLAMA_SERVER:-llama-server}"
THREADS="${THREADS:-$(( $(nproc) / 2 ))}"
(( THREADS < 4 )) && THREADS=4

if [[ -z "$CPU_MOE" ]]; then
  case "$(basename "$MODEL")" in
    *192E*) (( CONTEXT > 2048 )) && CPU_MOE=22 || CPU_MOE=20 ;;
    *224E*) CPU_MOE=26 ;;
    *)      CPU_MOE=16 ;;
  esac
fi

EXTRA_FLAGS=()
if [[ -n "${CACHE_TYPE_K:-}" ]]; then
  EXTRA_FLAGS+=(--cache-type-k "$CACHE_TYPE_K")
elif (( CONTEXT > 2048 )); then
  EXTRA_FLAGS+=(--cache-type-k q8_0)
fi
if [[ -n "${CACHE_TYPE_V:-}" ]]; then
  EXTRA_FLAGS+=(--cache-type-v "$CACHE_TYPE_V")
elif (( CONTEXT > 2048 )); then
  EXTRA_FLAGS+=(--cache-type-v q8_0)
fi
if [[ -n "${REASONING_BUDGET:-}" ]]; then
  EXTRA_FLAGS+=(--reasoning-budget "$REASONING_BUDGET")
fi

exec "$SERVER" \
  -m "$MODEL" \
  -ngl 99 \
  --n-cpu-moe "$CPU_MOE" \
  --fit off \
  -lm none \
  -c "$CONTEXT" \
  -np 1 \
  -fa on \
  -b 256 \
  -ub 128 \
  -t "$THREADS" \
  --jinja \
  --cache-ram 0 \
  --ctx-checkpoints 0 \
  --host 127.0.0.1 \
  --port "$PORT" \
  "${EXTRA_FLAGS[@]}"
