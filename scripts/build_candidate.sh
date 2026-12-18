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
dtype=${3:-q2_0}
case "$dtype" in
    q2_0) flags=(--q2); out="p${keep}-${method}";;
    mxfp4) flags=(); out="p${keep}-${method}-mx";;
    q3_k|iq2_s) flags=(); out="p${keep}-${method}-${dtype}";;
    *) echo 'Expected q2_0, q3_k, iq2_s or mxfp4' >&2; exit 1;;
esac
test ! -e "$out/subset.gguf"
g++ -std=c++17 -O3 -march=native -ffast-math -fopenmp -shared -fPIC "$here/quant.cpp" -o "$here/libquant.so"
python "$here/check_quant.py" "$bin/libggml-base.so"
python "$here/prune.py" base.gguf imatrix.gguf "$out" --keep "$keep" --method "$method" "${flags[@]}"
model="$out/NemoChonk-${keep}E-${dtype^^}-Q4_K_M.gguf"
"$bin/llama-quantize" --allow-requantize --imatrix "$out/imatrix.gguf" \
  --tensor-type ffn_up_exps="$dtype" --tensor-type ffn_down_exps="$dtype" \
  "$out/subset.gguf" "$model" Q4_K_M "$OMP_NUM_THREADS"
sha256sum "$model" > "$out/SHA256SUMS"
