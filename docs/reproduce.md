# Reproducing the experiments

## Platform and source

The conversion uses a Linux x86-64 CPU with F16C, a C++17 compiler and OpenMP. The experiment used an eight-vCPU high-memory Colab machine. Budget for a 63.3 GB source download, a 53.4 GB text reference and separate candidate files. Use a filesystem with at least 200 GB free if retaining both candidates and their intermediates. More than 64 GiB RAM helps avoid paging.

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
