#!/usr/bin/env bash
# Linux. Rebuild both Q3_K derivatives from verified inputs or the original shards.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
: "${LLAMA_DIR:?Set LLAMA_DIR to the pinned llama.cpp checkout}"
bin="${LLAMA_BIN:-$LLAMA_DIR/build/bin}"
export PYTHONPATH="$LLAMA_DIR/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
mode=${1:-fast}
case "$mode" in
    fast|source) ;;
    *) echo "Usage: bash scripts/rebuild.sh [fast|source] [empty-output-directory]" >&2; exit 2 ;;
esac
for tool in llama-quantize llama-imatrix llama-perplexity; do
    [[ -x "$bin/$tool" ]] || { echo "Missing $bin/$tool" >&2; exit 1; }
done
revision=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"])' "$root/configs/source.json")
[[ $(git -C "$LLAMA_DIR" rev-parse HEAD) == "$revision" ]] || { echo "Wrong llama.cpp revision" >&2; exit 1; }
out=${2:-"$root/work/rebuild-$mode"}
mkdir -p "$out"
cd "$out"
if [[ -n $(find . -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "Choose an empty output directory. Existing data will not be overwritten." >&2
    exit 1
fi
manifest="$root/SHA256SUMS"
parent=NemoChonk-224E-MXFP4-Q8_0-v2.gguf
matrix=imatrix_224_v3.gguf
mkdir -p calibration upgrades
if [[ $mode == fast ]]; then
    python "$root/scripts/fetch.py" "$parent" . --manifest "$manifest"
    python "$root/scripts/fetch.py" "calibration/$matrix" calibration --manifest "$manifest"
else
    bash "$root/scripts/prepare.sh"
    python "$root/scripts/heldout.py" --split train
    python "$root/scripts/calibrate_hybrid.py"
    python "$root/scripts/calibrate_v3.py"
    sha256sum -c "$root/configs/calibration.sha256"
    "$bin/llama-imatrix" -m base.gguf -f hybrid.txt -o hybrid.imatrix.gguf \
        -c 512 -b 512 -ub 512 -t 8 --chunks 16 --parse-special --output-frequency 20
    python "$root/scripts/prune.py" base.gguf hybrid.imatrix.gguf p224 --keep 224
    ln p224/subset.gguf "$parent"
    "$bin/llama-imatrix" -dev none -ngl 0 -m "$parent" -f hybrid_v3.txt -o "calibration/$matrix" \
        -c 512 -b 512 -ub 512 -t 8 --chunks 16 --parse-special --output-frequency 4
fi

for n in 160 192; do
    python "$root/scripts/prune.py" "$parent" "calibration/$matrix" "p$n" --source-experts 224 --keep "$n"
    model="NemoChonk-${n}E-Q3_K-Q4_K_M-v3.gguf"
    "$bin/llama-quantize" --allow-requantize --imatrix "p$n/imatrix.gguf" \
        --tensor-type ffn_up_exps=q3_k --tensor-type ffn_down_exps=q3_k \
        "p$n/subset.gguf" "$model" Q4_K_M 8
    python "$root/scripts/inspect_gguf.py" "$model" --keep "$n" --fmt Q3_K > "inventory$n.json"
done
python "$root/scripts/upgrade.py" pack NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
    NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf upgrades/160-to-192-v3.ncd
# Check only the expected five files, including the reconstructed-only 192E.
grep -E '  (NemoChonk-(160E-Q3_K|192E-Q3_K|224E-MXFP4)|calibration/imatrix_224_v3|upgrades/160-to-192-v3)' "$manifest" > expected.sha256
test "$(wc -l < expected.sha256)" -eq 5
sha256sum -c expected.sha256
