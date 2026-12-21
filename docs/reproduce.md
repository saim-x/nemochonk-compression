# Reproducing NemoChonk compression and evaluation

Use Python 3.11 or 3.12. Start in the repository root. For private staging, sign in to GitHub before cloning and run `hf auth login` with read access to the [model repository](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF). Never put tokens in commands or logs. Read [MODEL_LICENSE.md](../MODEL_LICENSE.md) before using the weights.

## Audit the results without a GPU

The [summary](../results/v3/summary_v3.json) contains the three model inventories, scores, matched item changes, and separate timing and extended-run memory measurements. The checks use the stored predictions, including the exact answer labels for the multiple-choice probes. CRUXEval counts use the saved grades and finish reasons. See [methods](methods.md) for the scope of each sample.

```bash
python -m venv .venv
source .venv/bin/activate
export PROJECT="$PWD"
export LLAMA_DIR="$PROJECT/../llama-nemochonk"
rev=$(python -c 'import json; print(json.load(open("configs/source.json"))["runtime"])')
git clone --no-checkout https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
git -C "$LLAMA_DIR" checkout --detach "$rev"
python -m pip install '.[dev]' -e "$LLAMA_DIR/gguf-py"
python scripts/release_summary.py
python -m unittest discover -s tests -v
ruff check scripts tests
ruff format --check scripts tests
```

For an independent check of the answer keys, run `python scripts/check_predictions.py`. It downloads the four pinned datasets and verifies their digests, aligns item IDs, and regrades multiple choice, code tracing, mock tools, short instructions and vision responses. For an offline replay pass `--data-dir` with a directory containing `arc.parquet`, `mmlu.parquet`, `hellaswag.parquet` and `crux.jsonl`. Counts include repeated items across runs.

Use `python scripts/release_summary.py --write` only to refresh the summary after reviewing changes to the underlying records. To render the four cards, install `python -m pip install '.[figures]'`, run `python -m playwright install chromium` and then `python scripts/make_figures.py`. Font availability and browser versions can affect rendering.

## Check available memory

Run [headroom.py](../scripts/headroom.py) before downloading a model. It uses `psutil` for host memory and `nvidia-smi` for single-GPU memory. It needs no credentials or model files.

```bash
python scripts/headroom.py 160E
python scripts/headroom.py 160E --cpu-moe 18
python scripts/headroom.py 192E --context 8192
python scripts/headroom.py 224E
```

The script counts routed layers below the offload cutoff and splits the recorded model buffers between host and device. It adds 1,792 MiB of host allowance with a minimum total of 4,608 MiB, 1,024 MiB of GPU allowance and an f16 estimate for KV capacity above 2,048 tokens. These are planning estimates for one server. Other processes, runtime builds and system memory limits can change the outcome. Increasing the offload cutoff trades VRAM for host RAM.

The standalone check exits with 0 when both estimates fit, 1 for a measured shortfall and 2 for incomplete telemetry or invalid arguments. With multiple visible GPUs or remapped device numbers it leaves VRAM unknown. The launchers show the same figures as an advisory and continue with the requested settings. The Windows benchmark harness waits for available memory by default when using direct CUDA loading.

## Install the models on Linux

Continue in the same shell. Install CMake, Ninja, a C++ compiler, and the CUDA toolkit for GPU serving. Build the server from the [pinned source](../configs/source.json). The Linux launcher verifies the model file. Supply your own trusted server binary.

```bash
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/cuda" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$LLAMA_DIR/cuda" --target llama-server -j 4
export LLAMA_SERVER="$LLAMA_DIR/cuda/bin/llama-server"

m160=NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf
m192=NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf
m224=NemoChonk-224E-MXFP4-Q8_0-v2.gguf
python scripts/fetch.py "$m160" models --manifest SHA256SUMS
bash scripts/serve_12gb.sh "models/$m160"
```

Stop the server before changing models. For 192E, keep the original 160E file and allow about 38 GB total free space before downloading either file. The Hub stores the delta. The reconstructed 192E hash in [SHA256SUMS](../SHA256SUMS) verifies the local output.

```bash
python scripts/fetch.py upgrades/160-to-192-v3.ncd models/upgrades --manifest SHA256SUMS
python scripts/upgrade.py apply "models/$m160" "models/$m192" models/upgrades/160-to-192-v3.ncd
CONTEXT=8192 bash scripts/serve_12gb.sh "models/$m192"
```

Run the final line alone to restart. For the optional 160E MXFP4 comparison, fetch `$m224` into `models` and `upgrades/hi-to-160mx.ncd` into `models/upgrades`, then use `python scripts/upgrade.py apply "models/$m224" models/NemoChonk-160E-MXFP4-Q4_K_M-v2.gguf models/upgrades/hi-to-160mx.ncd`. Both patch commands refuse to replace an existing output. [Offload notes](hybrid.md) explain how to read a placement log.

## Rebuild the Q3_K weights on Linux

Use the CPU build for calibration. Mixed CUDA and CPU expert placement caused inconsistent importance-matrix sizes during the original experiments.

```bash
export BIN="$LLAMA_DIR/build/bin"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$LLAMA_DIR/build" -j 4 \
  --target llama-imatrix llama-quantize llama-perplexity llama-server llama-bench
```

Choose one path in [rebuild.sh](../scripts/rebuild.sh). Each uses an empty output directory, preserves the intermediate models and checks both final model hashes and the patch. A different converter, CPU build, floating-point kernel or calibration run can change the bytes. Keep the logs and compare the selection plans and inventories if a digest differs. Only claim byte identity after a successful checksum check.

### From the hosted 224E file and calibration matrix

Budget roughly 50 GiB RAM and 120 GB free disk. This path skips conversion and calibration.

```bash
export WORK="$PROJECT/work/rebuild-fast"
bash scripts/rebuild.sh fast "$WORK"
```

### From the original four shards

Budget at least 64 GiB RAM and about 300 GB free disk for conversion, intermediate models and caches. Additional dependencies include a compiler with OpenMP support and the Python conversion stack.

```bash
python -m pip install '.[convert]' -e "$LLAMA_DIR/gguf-py"
export WORK="$PROJECT/work/rebuild-source"
bash scripts/rebuild.sh source "$WORK"
```

[prepare.sh](../scripts/prepare.sh) checks all four shards, converts the text reference, writes `vision.gguf` and `draft.gguf`, and produces an initial screening matrix. The two-stage build collects a separate matrix for each stage. The first stage reads `hybrid.txt` and selects 224 of 512 experts. The second reads `hybrid_v3.txt` and selects 160 or 192 from 224. Both set a maximum of 16 chunks of 512 tokens. Stored plans show 76,800 and 81,920 assignments per layer, respectively. That corresponds to 15 and 16 complete chunks at ten routes per token.

To reproduce just the calibration corpora without weights, run the following in the same activated environment. The scripts check the ARC and WikiText splits. [Calibration checksums](../configs/calibration.sha256) cover the resulting text files.

```bash
mkdir -p "$PROJECT/work/corpora"
(
  cd "$PROJECT/work/corpora" || exit 1
  python "$PROJECT/scripts/heldout.py" --split train
  python "$PROJECT/scripts/calibrate_hybrid.py"
  python "$PROJECT/scripts/calibrate_v3.py"
  sha256sum -c "$PROJECT/configs/calibration.sha256"
)
```

## Repeat the CPU probes

Use `WORK` from either rebuild above and the filename variables from the Linux section. The first two WikiText-2 test windows yield 510 scored positions. The comparison reference here is the converted 224E model. The historical 512E comparisons use different reference logits.

```bash
mkdir -p "$WORK/runs"
(
  cd "$WORK" || exit 1
  python "$PROJECT/scripts/heldout.py" --split test
  "$BIN/llama-perplexity" -m "$m224" -f heldout.txt -c 512 -b 512 -ub 512 \
    --chunks 2 -t 8 --no-warmup --kl-divergence-base ref224.bin
  for model in "$m160" "$m192"; do
    "$BIN/llama-perplexity" -m "$model" -c 512 -b 512 -ub 512 -t 8 --no-warmup \
      --kl-divergence-base ref224.bin --kl-divergence > "runs/$model.kld.txt" 2>&1
    python "$PROJECT/scripts/evaluate.py" "$BIN/llama-server" "$model" "runs/$model.arc.json" \
      --cpu --threads 8 --arc-workers 4 --arc 250
    python "$PROJECT/scripts/evaluate.py" "$BIN/llama-server" "$model" "runs/$model.breadth.json" \
      --cpu --threads 8 --arc-workers 4 --breadth
  done
)
```

For the 224E comparison the stored [ARC](../results/hybrid/extended224hi.json) and [breadth](../results/hybrid/breadth224hi.json) runs used a T4 with `--cpu-moe 26 --load-mode none` and a CUDA build. CPU results may differ. MMLU samples two items per subject. HellaSwag samples 200 validation items. All three tasks constrain the completion to an answer label. These are diagnostic slices.

## Windows serving and evaluation

Run PowerShell 7 from the repository root. Install Python, the current NVIDIA driver, and GitHub CLI for private runtime downloads. Sign in with `gh auth login` and `hf auth login`. The launcher checks for a CUDA device even with `-PrepareOnly`. Use a dedicated working folder. The current server and benchmark binaries are in the pinned runtime archive described in [release notes](release.md).

```powershell
python -m pip install '.[dev]'
$root = '.\nemochonk'
./start.ps1 -WorkDir $root -Variant 160E -PrepareOnly
./start.ps1 -WorkDir $root -Variant 192E -PrepareOnly
$server = "$root\bin-rc1\llama-server.exe"
$bench = "$root\bin-rc1\llama-bench.exe"
$m160 = "$root\models\NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf"
$m192 = "$root\models\NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf"
$out = "$root\runs"
New-Item -ItemType Directory -Force -Path $out | Out-Null

& $bench -m $m160 -ngl 99 -ncmoe 16 -fa 1 -t 6 -lm none -r 3 -p 512 -n 128 -o json > "$out\bench160.json"
& $bench -m $m192 -ngl 99 -ncmoe 20 -fa 1 -t 6 -lm none -r 3 -p 512 -n 128 -o json > "$out\bench192.json"
```

Run one server at a time and leave the default memory check enabled. The original extended 192E test nearly exhausted system RAM. Use a host with additional headroom for that run. The synthetic benchmark commands above do not check free memory.

```powershell
python scripts/evaluate.py $server $m160 "$out\160-timing.json" --cpu-moe 16 --max-tokens 512
python scripts/evaluate.py $server $m160 "$out\160-full.json" --cpu-moe 16 --suite --max-tokens 512 --arc 50 --tools --tools-unseen --crux 50 --crux-max-tokens 1024
python scripts/evaluate.py $server $m192 "$out\192-main.json" --cpu-moe 20 --suite --max-tokens 512 --arc 50 --tools
python scripts/evaluate.py $server $m192 "$out\192-extended.json" --cpu-moe 20 --suite --skip-short --repeats 0 --max-tokens 512 --tools-unseen --crux 50 --crux-max-tokens 1024

foreach ($ctx in 4096,8192,16384) {
    python scripts/evaluate.py $server $m160 "$out\160-$ctx.json" --cpu-moe 16 --context $ctx --cache-type-k q8_0 --cache-type-v q8_0 --skip-short
}
python scripts/evaluate.py $server $m192 "$out\192-8192.json" --cpu-moe 22 --context 8192 --cache-type-k q8_0 --cache-type-v q8_0 --skip-short
```

These context checks time 170 input tokens and 32 generated tokens after warm-up. They do not measure a filled prompt, retrieval accuracy, or sustained throughput under a long conversation.

## Additional evaluations

These checks have no published NemoChonk scores. Keep their files separate from the original benchmarks. The PowerShell examples reuse the paths in the Windows section.

### Frozen ARC follow-up

Run `python scripts/arc_eval.py` to verify the pinned train and test splits without a GPU. For offline verification use `--data-dir` with `arc.parquet` and `arc-train.parquet`. The follow-up excludes the original 250 items and takes 250 new ones in a fixed hash order. Run each model with the same backend and worker count.

```powershell
python scripts/evaluate.py $server $m160 "$out\160-arc-followup.json" --cpu-moe 16 --arc 250 --arc-followup
python scripts/evaluate.py $server $m192 "$out\192-arc-followup.json" --cpu-moe 20 --arc 250 --arc-followup
```

For an interrupted standalone ARC run, repeat the command with `--resume-arc`. The checkpoint records a fingerprint of the local model and server file metadata, flags and protocol. The randomly assigned port can change. Older checkpoints without that information require a fresh run. Verify the model separately against the release manifest.

### Retrieval with 95% of the context filled

```powershell
foreach ($ctx in 4096,8192,16384) {
    python scripts/evaluate.py $server $m160 "$out\160-retrieval-$ctx.json" --cpu-moe 16 --context $ctx --cache-type-k q8_0 --cache-type-v q8_0 --context-probe
}
python scripts/evaluate.py $server $m192 "$out\192-retrieval-8192.json" --cpu-moe 22 --context 8192 --cache-type-k q8_0 --cache-type-v q8_0 --context-probe
```

Each run sends three different tokenized shipping registers. The requested record starts near 10%, 50% or 90% of the input. The server must process the full prompt without cache reuse or truncation. A correct answer contains the exact six-digit code and ends at a newline or end-of-sequence within 16 tokens. The JSON includes input digests, actual record offsets, counts, server timings, elapsed time and responses. These are single-request diagnostics. Three lookups do not establish sustained chat performance.

## Rebuild the Windows runtime

In an x64 Visual Studio Developer PowerShell with CMake and Ninja, run `./scripts/build_windows.ps1 -WorkDir .\nc-build`, then `python scripts/package_runtime.py ./nc-build nemochonk-win-x64-avx2.zip`. The launcher pins the distributed binary hashes. A local compiler can produce different binaries.
