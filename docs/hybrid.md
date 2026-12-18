# CPU offload and precision experiments

## Reusing the smaller download

To install the larger file from scratch, use `./start.ps1 -WorkDir E:\nemochonk-3060 -Variant 224E -PrepareOnly` from PowerShell 7. If you already have the verified 112E file in that folder, use `./start.ps1 -WorkDir E:\nemochonk-3060 -Upgrade -PrepareOnly`. The latter downloads a 5,645,646,092-byte patch instead of another 14,334,764,384 bytes. Allow 21 GB free for the patch, the reconstructed model and working space. The original stays intact. The patch works only with the 112E SHA-256 in the release manifest.

The [upgrade program](../scripts/upgrade.py) indexes tensor spans by digest, splitting expert stacks at expert boundaries. Each patch operation either copies a byte range from the source model or inserts bytes carried in the patch. The destination is published under its final name only after a full digest check. Recreate the patch with the pinned GGUF Python package using `python scripts/upgrade.py pack path/to/112.gguf path/to/224.gguf 112-to-224.ncd`.

## How to measure a split

`-CpuMoe N` places expert tensors in the first N transformer blocks on the CPU. Some blocks have no routed experts. For example, eight blocks contain four routed layers and 19 blocks contain 13. The server can still log 41/41 GPU layers because the individual expert tensors are overridden. Read the GPU and host buffer lines together.

The experiments use the same pinned Windows runtime and one 2,048-token slot. They request direct weight loading with `-lm none` and disable the server's prompt cache and context checkpoints. Prompt reuse is disabled for the three timed generations. The reasoning budget and final output limit are separate controls. A budget of 64 asks the runtime to close the thinking section after 64 tokens. Each chat response has up to 512 tokens in total.

```powershell
$root = 'E:\nemochonk-3060'
$server = "$root\bin-rc1\llama-server.exe"
$small = "$root\models\NemoChonk-112E-Q2_0-Q4_K_M.gguf"
$large = "$root\models\NemoChonk-224E-Q2_0-Q4_K_M.gguf"
python scripts/evaluate.py $server $small results/hybrid/112e-cpu8-budget64.json --cpu-moe 8 --suite --reasoning-budget 64 --max-tokens 512 --tools --crux 50
python scripts/evaluate.py $server $large results/hybrid/224e-cpu19-budget64.json --cpu-moe 19 --suite --reasoning-budget 64 --max-tokens 512 --arc 50 --tools --crux 50
```

[Additional reasoning budgets](../results/hybrid/112e-budgets.json) were tested against the same 112E server with `python scripts/budgets.py PORT results/hybrid/112e-budgets.json --budgets 0 256`. These probes shared the server during code tracing, after the timing trials. Scores measure the final response. They do not include an assessment of hidden reasoning.

The first 112E memory-mapped trial started with 5,691 MiB device memory in use. It reached just 53 MiB of available system RAM and was stopped during warm-up. The later direct-load run started with 2,030 MiB device memory in use and had more host memory available. Background workloads differed, so these runs cannot isolate a causal effect of the load mode.

## Recalibration and precision

Start in the Linux data directory described in [the reproduction guide](reproduce.md). The calibration mixture uses the train splits of ARC-Challenge and WikiText-2 plus the existing instruction generator. The builder checks for ARC ID and question overlap with the 250 evaluation items. Only the fixed initial test questions are used for the exclusion check. No test answers enter the mixture. The output SHA-256 is `02e027b30dc2e7628ae72d7c15616e127d589e578bb2359ff8202bfb74eab5e3`.

```bash
set -euo pipefail
bin="$LLAMA_DIR/build/bin"
python "$PROJECT/scripts/heldout.py" --split train
python "$PROJECT/scripts/calibrate_hybrid.py"
"$bin/llama-imatrix" -m base.gguf -f hybrid.txt -o hybrid.imatrix.gguf \
  -c 512 -b 512 -ub 512 -t 8 --chunks 16 --parse-special --output-frequency 20
for n in 224 160; do
  python "$PROJECT/scripts/prune.py" base.gguf hybrid.imatrix.gguf "p$n" --keep "$n"
done
for pair in 224:iq2_s 160:q3_k; do
  n=${pair%:*}
  kind=${pair#*:}
  "$bin/llama-quantize" --allow-requantize --imatrix "p$n/imatrix.gguf" \
    --tensor-type "ffn_up_exps=$kind" --tensor-type "ffn_down_exps=$kind" \
    "p$n/subset.gguf" "NemoChonk-${n}E-${kind^^}-Q4_K_M-v2.gguf" Q4_K_M 8
done
```

The 224E subset before dense requantization keeps MXFP4 experts and Q8_0 dense projections. It measures how much quality remains at the original expert precision. The 224E IQ2_S experiment changes both expert and dense precision relative to that subset. The 160E Q3_K experiment trades a smaller expert count for more bits per expert. Compare each candidate to the converted reference using the same saved logits and ARC prompts. For the CPU runs, set `--cpu --threads 8 --arc-workers 4 --arc 50`. These measurements use an already explored test slice, so improvements require confirmation on additional examples before broad claims.
