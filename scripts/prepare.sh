#!/usr/bin/env bash
# Linux CPU reference build. Start in an empty data directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${LLAMA_DIR:?Set LLAMA_DIR to the pinned llama.cpp checkout}"
bin=${LLAMA_BIN:-"$LLAMA_DIR/build/bin"}
export PYTHONPATH="$LLAMA_DIR/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
python - "$here/../configs/source.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
lock = json.loads(Path(sys.argv[1]).read_text())
root = Path(snapshot_download(lock['repo'], revision=lock['revision'], local_dir='source', max_workers=4))
for name, record in lock['shards'].items():
    with (root / name).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != record['sha256']:
            raise ValueError(f'Invalid shard {name}')
PY
python "$here/audit.py" --local source > audit.json
g++ -std=c++17 -O3 -march=native -fPIC -shared "$here/repack.cpp" -o "$here/repack.so"
python "$here/convert.py" "$LLAMA_DIR" source --mistral-format --outfile base.gguf --outtype q8_0
python "$LLAMA_DIR/convert_hf_to_gguf.py" source --mistral-format --mmproj --outfile vision.gguf --outtype f16
python "$here/convert.py" "$LLAMA_DIR" source --mistral-format --mtp --outfile draft.gguf --outtype q8_0
python "$here/calibration.py" > calibration.txt
"$bin/llama-imatrix" -m base.gguf -f calibration.txt -o imatrix.gguf -c 512 -b 512 -ub 512 \
  -t 8 --chunks 3 --parse-special --output-frequency 10
python "$here/heldout.py"
"$bin/llama-perplexity" -m base.gguf -f heldout.txt -c 512 -b 512 -ub 512 \
  --chunks 2 -t 6 --no-warmup --kl-divergence-base ref.bin
