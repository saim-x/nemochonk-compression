# Reading offload measurements and historical controls

For the current 160E to 192E upgrade, see the [reproduction guide](reproduce.md). The earlier 112E and 224E Q2_0 pair is a historical experiment. Its patch and models are no longer part of the distribution. The current 224E MXFP4 model uses different weights.

## How to measure a split

`-CpuMoe N` places expert tensors in the first N transformer blocks on the CPU. Some blocks have no routed experts. For example, eight blocks contain four routed layers and 19 blocks contain 13. The server can still log 41/41 GPU layers because the individual expert tensors are overridden. Read the GPU and host buffer lines together.

## Historical Q2_0 controls

The [112E experiment](../results/hybrid/112e-cpu8-budget64.json) used eight offload blocks and a 64-token thinking budget. The [224E timing run](../results/hybrid/224e-cpu19-timing.json) used 19 offload blocks. Each requested one 2,048-token slot, direct loading and disabled prompt caching. A reasoning budget limits thinking within the total response cap.

[Additional reasoning budgets](../results/hybrid/112e-budgets.json) were tested against the same 112E server during code tracing, after timing. Scores measure the final response.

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
