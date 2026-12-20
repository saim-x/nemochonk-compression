# Reproducing the Compression Pipeline and Benchmarks

## 1. Pinned Runtime and Environment

All conversion, importance-matrix collection, pruning, quantization, evaluation, and local GPU serving use the pinned `llama.cpp` commit [`c6a808e3c4b9dfd7f1691a891137490d6046c223`](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223) recorded in [configs/source.json](../configs/source.json).

### Linux (Build, Calibration, Pruning & Quantization)

```bash
export PROJECT="$PWD"
export LLAMA_DIR="$PWD/../llama-nemochonk"
git clone --no-checkout https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
git -C "$LLAMA_DIR" checkout --detach c6a808e3c4b9dfd7f1691a891137490d6046c223

python -m venv .venv
source .venv/bin/activate
python -m pip install -e "$LLAMA_DIR/gguf-py" requests huggingface-hub pyarrow psutil numpy playwright

# CPU-only build for imatrix, pruning, and quantization (avoids CUDA/CPU imatrix split errors)
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF
cmake --build "$LLAMA_DIR/build" \
  --target llama-imatrix llama-quantize llama-perplexity llama-server llama-bench -j "$(nproc)"

python -m unittest discover -s tests -v
```

> **Note on `llama-imatrix`:** Always run `llama-imatrix` on CPU (`-DGGML_CUDA=OFF` or `CUDA_VISIBLE_DEVICES="" ... -dev none`) to avoid the upstream `collect_imatrix: inconsistent size for CUDA0` error on split MoE tensors.

---

## 2. Fast Path: Reproduce `160E · Q3_K`, `192E · Q3_K`, and `160-to-192-v3.ncd` from `224E · MXFP4`

Because `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` (`26.33 GB`) and `calibration/imatrix_224_v3.gguf` (`0.25 GB`) are hosted on the Hub with verified digests in [SHA256SUMS](../SHA256SUMS), you can reproduce both 12 GB+ GPU builds bit-for-bit on a 50 GiB RAM / 120 GB disk Linux machine without downloading the 63.3 GB 95B source shards:

```bash
mkdir -p ./work/hf
python scripts/fetch.py NemoChonk-224E-MXFP4-Q8_0-v2.gguf ./work/hf --manifest SHA256SUMS
python scripts/fetch.py calibration/imatrix_224_v3.gguf ./work/hf --manifest SHA256SUMS

export PYTHONPATH="$LLAMA_DIR/gguf-py"
BIN="$LLAMA_DIR/build/bin"

# 1. Prune 224E -> 160E and quantize 160E · Q3_K (15.33 GB)
python scripts/prune.py \
  ./work/hf/NemoChonk-224E-MXFP4-Q8_0-v2.gguf \
  ./work/hf/imatrix_224_v3.gguf \
  ./work/p160 --source-experts 224 --keep 160

"$BIN/llama-quantize" --allow-requantize \
  --imatrix ./work/p160/imatrix.gguf \
  --tensor-type ffn_up_exps=q3_k \
  --tensor-type ffn_down_exps=q3_k \
  ./work/p160/subset.gguf \
  ./work/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  Q4_K_M 8

# 2. Prune 224E -> 192E and quantize 192E · Q3_K (17.76 GB)
python scripts/prune.py \
  ./work/hf/NemoChonk-224E-MXFP4-Q8_0-v2.gguf \
  ./work/hf/imatrix_224_v3.gguf \
  ./work/p192 --source-experts 224 --keep 192

"$BIN/llama-quantize" --allow-requantize \
  --imatrix ./work/p192/imatrix.gguf \
  --tensor-type ffn_up_exps=q3_k \
  --tensor-type ffn_down_exps=q3_k \
  ./work/p192/subset.gguf \
  ./work/NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf \
  Q4_K_M 8

# 3. Pack and verify the byte-exact 2.51 GB upgrade delta (160E -> 192E)
python scripts/upgrade.py pack \
  ./work/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  ./work/NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf \
  ./work/160-to-192-v3.ncd

sha256sum \
  ./work/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  ./work/NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf \
  ./work/160-to-192-v3.ncd
```

Expected SHA-256 digests match [SHA256SUMS](../SHA256SUMS):
- `NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf`: `42e3662525355e61b9ce0bc9452165dd2e6ed885021a75898df0b322acc23787`
- `NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf`: `e4e67210326ee1801e38de37a23b827bf0251640deb3e4861acff42bbb1b423f`
- `upgrades/160-to-192-v3.ncd`: `11faf6e415b6d8e97ee3b03bc04f96ac8bee05a59a1b23d095f1c09ee860b750`

---

## 3. Full Path: Rebuilding from the 95B Source Checkpoint

To rebuild from scratch (requires ~200 GB free disk and 64 GiB RAM):

```bash
mkdir -p ./work_full && cd ./work_full
bash "$PROJECT/scripts/prepare.sh"
# Generates base.gguf (53.38 GB), mmproj-F16.gguf, mtp-MXFP4-Q8_0.gguf, heldout.txt, and ref.bin

# Stage 1: Prune 512E -> 224E MXFP4-Q8_0
python "$PROJECT/scripts/calibrate_hybrid.py" --wiki train.txt --out cal_stage1.txt
"$BIN/llama-imatrix" -m base.gguf -f cal_stage1.txt -o imatrix_512.gguf -c 512 -b 512 -t 8 --parse-special
python "$PROJECT/scripts/prune.py" base.gguf imatrix_512.gguf p224 --source-experts 512 --keep 224
# p224/subset.gguf == NemoChonk-224E-MXFP4-Q8_0-v2.gguf (26.33 GB)

# Stage 2: Generate deterministic multi-domain corpus & collect importance matrix on 224E
python "$PROJECT/scripts/calibrate_v3.py" --wiki train.txt --out cal_multidomain.txt
"$BIN/llama-imatrix" -m p224/subset.gguf -f cal_multidomain.txt -o imatrix_224_v3.gguf -c 512 -b 512 -t 8 --parse-special
```

From `p224/subset.gguf` and `imatrix_224_v3.gguf`, continue with Section 2 above.

---

## 4. Distributional Fidelity (`llama-perplexity` & KL Divergence)

Held-out text is the first two 512-token chunks of `Salesforce/wikitext` (`wikitext-2-raw-v1` test, `SHA-256 f709034858f641c6aba21cef949780382adefca62fe9adf0805e2e3693deeb8a`):

```bash
# Generate reference logits on 224E · MXFP4 (or 53.38 GB base.gguf)
"$BIN/llama-perplexity" -m ./work/hf/NemoChonk-224E-MXFP4-Q8_0-v2.gguf \
  -f heldout.txt -c 512 -b 512 -ub 512 -t 8 --no-warmup --kl-divergence-base ref224.bin

# Evaluate any candidate against the saved reference logits
"$BIN/llama-perplexity" -m ./work/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  -c 512 -b 512 -ub 512 -t 8 --no-warmup --kl-divergence-base ref224.bin --kl-divergence
```

---

## 5. Consumer 12 GB+ GPU Serving & Evaluation

### Local Runtime Preparation (Windows x64)

Use [start.ps1](../start.ps1) (`-PrepareOnly`) to download and verify the pinned Windows AVX2 + CUDA 12.4 runtime and verified weights:

```powershell
# Prepare 160E · Q3_K (15.33 GB) — needs ~18 GB free disk
./start.ps1 -WorkDir .\nemochonk -Variant 160E -PrepareOnly

# Prepare 192E · Q3_K (17.76 GB via 2.51 GB delta patch) — needs ~38 GB free during reconstruction
./start.ps1 -WorkDir .\nemochonk -Variant 192E -PrepareOnly
```

### Benchmark Commands (12 GB+ GPU + 16 GB+ RAM)

```powershell
$root   = '.\nemochonk'
$server = "$root\bin-rc1\llama-server.exe"
$bench  = "$root\bin-rc1\llama-bench.exe"
$m160   = "$root\models\NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf"
$m192   = "$root\models\NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf"

# 1. Synthetic llama-bench (pp512 + tg128, 3 repeats)
& $bench -m $m160 -ngl 99 -ncmoe 16 -fa 1 -t 6 -lm none -r 3 -p 512 -n 128 -o json > results/v3/bench160q3v3.json
& $bench -m $m192 -ngl 99 -ncmoe 20 -fa 1 -t 6 -lm none -r 3 -p 512 -n 128 -o json > results/v3/bench192q3v3.json

# 2. Full CUDA server suite (timing, Short-8, ARC-50, Tools-8, Tools-24 unseen, CRUXEval-50 @ 1024t)
python scripts/evaluate.py $server $m160 results/v3/rtx3060-160e-q3k-v3-cpu16-full.json `
  --cpu-moe 16 --load-mode none --suite --max-tokens 512 --arc 50 --tools --tools-unseen --crux 50 --crux-max-tokens 1024 --repeats 3 --wait-memory 0

python scripts/evaluate.py $server $m192 results/v3/rtx3060-192e-q3k-v3.json `
  --cpu-moe 20 --load-mode none --suite --max-tokens 512 --arc 50 --tools --repeats 3 --wait-memory 0

# 3. Longer-context serving checks with Q8_0 KV cache (4K / 8K / 16K)
python scripts/evaluate.py $server $m160 results/v3/rtx3060-160e-ctx16384-q8kv.json `
  --cpu-moe 16 --load-mode none --context 16384 --cache-type-k q8_0 --cache-type-v q8_0 --skip-short --repeats 3 --wait-memory 0

# 4. Regenerate all 4 editorial figures and run all unit & integrity tests
python scripts/make_figures.py
python -m unittest discover -s tests -v
```

### Linux CUDA Serving

After compiling `llama-server` with `-DGGML_CUDA=ON`:

```bash
CONTEXT=8192 bash scripts/serve_12gb.sh ./models/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf
```

### Rebuilding the Windows Runtime from Source

In an x64 Visual Studio Developer PowerShell with CMake and Ninja on `PATH`:

```powershell
./scripts/build_windows.ps1 -WorkDir .\nc-build
python scripts/package_runtime.py ./nc-build nemochonk-win-x64-avx2.zip
```
