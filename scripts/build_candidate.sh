#!/usr/bin/env bash
# Build a candidate from a complete reference and its measured importance file.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${LLAMA_DIR:?Set LLAMA_DIR to the pinned llama.cpp checkout}"
bin=${LLAMA_BIN:-"$LLAMA_DIR/build/bin"}
export PYTHONPATH="$LLAMA_DIR/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-7}
keep=${1:?Supply an expert count from 10 to 512}
method=${2:-energy}
out="p${keep}-${method}"
test ! -e "$out/subset.gguf"
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -shared -fPIC "$here/quant.cpp" -o "$here/libquant.so"
python "$here/check_quant.py" "$bin/libggml-base.so"
python "$here/prune.py" base.gguf imatrix.gguf "$out" --keep "$keep" --method "$method" --q2
model="$out/NemoChonk-${keep}E-Q2_0-Q4_K_M.gguf"
"$bin/llama-quantize" --allow-requantize --imatrix "$out/imatrix.gguf" \
  --tensor-type ffn_up_exps=q2_0 --tensor-type ffn_down_exps=q2_0 \
  "$out/subset.gguf" "$model" Q4_K_M "$OMP_NUM_THREADS"
sha256sum "$model" > "$out/SHA256SUMS"
