# Reproducing the experiments

## Platform and source

The conversion uses a Linux x86-64 CPU with F16C, a C++17 compiler and OpenMP. The experiment used an eight-vCPU high-memory Colab machine. Budget for a 63.3 GB source download, a 53.4 GB text reference and separate candidate files. Allow 200 GB for both released candidates and at least 300 GB if retaining all controls and intermediates. More than 64 GiB RAM helps avoid paging.

Use the [pinned NemoChonk development revision](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223) for conversion, quantization, evaluation and serving. Its Python GGUF package and runtime must agree about Q2_0, MXFP4 and NemoChonk.

```bash
export PROJECT="$PWD"
export LLAMA_DIR="$PWD/../llama-nemochonk"
git clone --no-checkout https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
git -C "$LLAMA_DIR" checkout --detach c6a808e3c4b9dfd7f1691a891137490d6046c223
python -m venv .venv
source .venv/bin/activate
python -m pip install -e "$LLAMA_DIR/gguf-py" ".[convert,dev]"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_DIR/build" --target llama-imatrix llama-quantize llama-completion llama-perplexity llama-server -j 6
python -m unittest discover tests
python scripts/audit.py > /tmp/nemochonk-audit.json
diff -u results/audit.json /tmp/nemochonk-audit.json
mkdir -p ../nemochonk-data
cd ../nemochonk-data
bash "$PROJECT/scripts/prepare.sh"
bash "$PROJECT/scripts/build_candidate.sh" 112
bash "$PROJECT/scripts/build_candidate.sh" 224
```

The preparatory script verifies all four source files by SHA-256. It builds the text reference, vision and MTP files. It collects importance data and saves logits from a disjoint evaluation file. The custom repacker runs a byte comparison against upstream before each text conversion. The encoder checks the reference C decoder before building a candidate.

## Measuring distributional drift

```bash
for n in 112 224; do
  model="p${n}-energy/NemoChonk-${n}E-Q2_0-Q4_K_M.gguf"
  python "$PROJECT/scripts/inspect_gguf.py" "$model" --keep "$n"
  "$LLAMA_DIR/build/bin/llama-perplexity" -m "$model" -c 512 -b 512 -ub 512 -t 8 \
    --no-warmup --kl-divergence-base ref.bin --kl-divergence
done
```

The held-out data comes from the beginning of the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). The input file has SHA-256 `f709034858f641c6aba21cef949780382adefca62fe9adf0805e2e3693deeb8a`. Two chunks of 512 tokens are a screening test. The tool scores next tokens in the second half of each chunk. Do not compare this score to full-corpus perplexity. Evaluation uses a converted reference with original experts and eligible dense weights at Q8_0. This comparison combines pruning, expert quantization and dense requantization effects.

## Windows and CUDA

Build the same commit with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` and the CUDA toolkit. The development PC instead used MSVC 2022 with `-DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON` and the CUDA 12.4 backend from [b13435](https://github.com/ggml-org/llama.cpp/releases/tag/b13435), the parent revision of the model branch. The CUDA archive SHA-256 was `e40bfae9707afcbc0fb2568e51aa475be055bee84f2c80c09da86b1fc11c59a5`. Only the CUDA backend and runtime DLLs were added to the build directory. Check the binary with `llama-server --list-devices`.

Run the benchmark on a local file with `python scripts/evaluate.py path/to/llama-server.exe path/to/model.gguf results/run.json`. Set `--cpu-moe N` to retain expert weights in the first N blocks on the host. A full GPU request sets 99 GPU layers and disables automatic fit. Verify placement from the server log and watch for Windows shared-memory spill. The script samples total device memory every half second plus the server's resident host memory. The device figure includes the desktop and unrelated programs. Timed generations exclude the warm-up and disable prompt reuse. The eight strict prompts are short functional checks. Timeouts and truncated answers count as failures when scoring a finished run. Keep raw output for review.

The test server binds to loopback and exits at the end of the run. Model-generated code is never executed. Reproduce coding benchmarks only with an isolated execution environment and a documented dataset split.

## Controls

Run the following from the same data directory. The 512E comparison keeps all experts at the released precision. The MXFP4 comparison keeps the 112E routing map with the source expert precision. None of these commands calibrate on the test file.

```bash
set -euo pipefail
bin="$LLAMA_DIR/build/bin"
bash "$PROJECT/scripts/build_candidate.sh" 512
bash "$PROJECT/scripts/build_candidate.sh" 112 energy mxfp4
control=p512-energy/NemoChonk-512E-Q2_0-Q4_K_M.gguf
mx=p112-energy-mx/NemoChonk-112E-MXFP4-Q4_K_M.gguf
mkdir -p paired
function measure() {
  python "$PROJECT/scripts/inspect_gguf.py" "$2" --keep "$3" --fmt "$4" > "paired/inventory$1.json"
  "$bin/llama-perplexity" -m "$2" -c 512 -b 512 -ub 512 -t 8 --no-warmup \
    --kl-divergence-base ref.bin --kl-divergence > "paired/kld$1.txt" 2>&1
}
measure 112 p112-energy/NemoChonk-112E-Q2_0-Q4_K_M.gguf 112 Q2_0
measure 224 p224-energy/NemoChonk-224E-Q2_0-Q4_K_M.gguf 224 Q2_0
measure 512 "$control" 512 Q2_0
measure 112mx "$mx" 112 MXFP4
python "$PROJECT/scripts/compare.py" paired 112 224 512 112mx > paired/paired.json
python "$PROJECT/scripts/figure.py" paired/paired.json paired/fidelity.svg
```

An exploratory mixed-profile run reached calibration on WikiText-2 train but did not produce a verified candidate. The experimental [rescore script](../scripts/rescore.py) combines equally sized profiles from the MXFP4 reference and the compressed 512E control. It is excluded from all release scores. The subset writer now handles both padded and unpadded shapes in synthetic round-trip tests.

## Capability and performance commands

The PowerShell examples assume that the launcher has prepared the runtime and downloaded 112E. Stop the interactive server first so that it releases its memory. Install PyArrow for the ARC data reader.

```powershell
$root = 'E:\nemochonk-3060'
$server = "$root\bin-rc1\llama-server.exe"
$m = "$root\models\NemoChonk-112E-Q2_0-Q4_K_M.gguf"
python -m pip install pyarrow psutil
python scripts/evaluate.py $server $m results/rtx3060-112e-2048-cpu0.json
python scripts/evaluate.py $server $m results/arc112.json --arc 250
python scripts/evaluate.py $server $m results/long112.json --max-tokens 512 --repeats 0
python scripts/evaluate.py $server $m results/tools112.json --max-tokens 512 --tools
python scripts/evaluate.py $server $m results/crux112.json --max-tokens 512 --crux 50
& "$root\bin-rc1\llama-bench.exe" -m $m -p 512 -n 128 -r 3 -b 256 -ub 128 -ngl 99 -ncmoe 0 -lm none -fa on -t 6 -o json > results/bench112.json
python scripts/summary.py results/rtx3060-112e-2048-cpu0.json
```

The Linux companion and reference checks use a CPU server. Run each command separately to reduce contention. CPU generation rates from the experiment include concurrent conversion jobs and should be excluded from speed comparisons.

The reference ARC run used four slots and the same label grammar as the one-slot candidate runs. After a disconnect, the reference run resumed from the first 32 saved labels, with the RAM prompt cache and context checkpoints disabled for the remaining 18. The harness now disables both by default. If interrupted, repeat the original command with `--resume-arc` only for the same model and dataset. The partial file contains graded rows and is checked against the expected IDs and labels.

To capture Windows process counters, run `./scripts/watch_memory.ps1 -BinDir E:/nemochonk-3060/bin-rc1 -Output memory.csv` in another PowerShell window. The published CSV contains only the first server trial series. The separate llama-bench JSON identifies the build as unknown because the source was built from an archive. The archived source hash and revision are locked in the Windows build script and source manifest.

```bash
model=p224-energy/NemoChonk-224E-Q2_0-Q4_K_M.gguf
function test_cpu() {
  python "$PROJECT/scripts/evaluate.py" "$bin/llama-server" "$1" "$2.json" \
    --cpu --threads 8 --repeats 1 "${@:3}"
}
test_cpu "$model" vision --mmproj vision.gguf
test_cpu "$model" draft --draft draft.gguf
test_cpu "$model" long224 --max-tokens 512 --repeats 0
test_cpu "$model" arc224 --arc 50 --threads 4
test_cpu base.gguf arcbase --arc 50 --arc-workers 4
```

For a local Windows build, open an x64 Visual Studio Developer PowerShell with Ninja and CMake on PATH. Run `./scripts/build_windows.ps1 -WorkDir E:\nc-build`. To package only the compiled binaries and notices, run `python scripts/package_runtime.py E:/nc-build nemochonk-win-x64-avx2.zip`. The ZIP excludes CUDA DLLs. The launcher fetches those archives separately from the upstream release and verifies their SHA-256 digests. The release archive was packaged from the development machine's MSVC 14.44 build. Compiler and environment differences may change its hash.
