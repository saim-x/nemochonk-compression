# What fits in 12 GB?

## Architecture and accounting

The four [source shards](../configs/source.json) store 63,283,851,710 bytes of tensor data, including vision and multi-token prediction (MTP). The text-only reference uses the source MXFP4 expert codes and Q8_0 for eligible dense matrices. This is a converted reference. Its predictions may differ from the original framework.

In each of 28 routed layers, 512 experts have two 768 × 4096 projections. Even one bit per weight would take 10.5 GiB for those projections alone. The experiments change the number of available experts. Ten are still active per token at each routed layer. Attention, shared experts and the recurrent parts of the model stay in place.

| File component | Calculation | 112E | 224E |
|---|---|---:|---:|
| Routed expert weights | 28 × E × 2 × 768 × 4096 × 18/64 bytes | 5.55 GB | 11.10 GB |
| Other weights and metadata | File size less routed weights | 3.20 GB | 3.24 GB |
| Whole text file | Decimal GB | 8.75 GB | 14.33 GB |

The Q2_0 data occupies 2.25 bits per routed weight, including the scale. For the model as a whole, divide eight times the file size by the stored parameter count. This gives 2.83 bits per parameter for 112E and 2.58 for 224E. The file sizes exclude runtime buffers, context and the separate vision and MTP files.

## Selection and remapping

The [calibration generator](../scripts/calibration.py) mixes short instructions, code, numbers, translation and structured output. Three 512-token chunks produce 15,360 assignments in each layer. For expert *i*, let *cᵢ* be its routing count and *eᵢ* the sum of squared inputs to its down projection. With *m* equal to the layer's total energy divided by its total count, the ranking score is

```text
score(i) = cᵢ × sqrt((eᵢ + 8m) / (cᵢ + 8))
```

Eight prior observations pull noisy estimates toward the layer average. A stable descending sort selects the budget, then the retained IDs are sorted in source order. The router, bias, two projection stacks and their associated importance data all receive the same permutation. The retained IDs for 224E matched in all 28 layers on two separate calibration runs.

| Selection | Mean route coverage | Mean down-input energy |
|---|---:|---:|
| 112E by frequency | 76.32% | 74.89% |
| 112E by score | 75.72% | 79.69% |
| 224E by frequency | 91.74% | 91.85% |
| 224E by score | 91.51% | 93.28% |

These [statistics](../results/coverage.json) describe the original routes on calibration text. After pruning, routing changes throughout the network. The counts cannot establish accuracy or estimate a percentage of capability retained. The limited calibration sample is particularly sensitive to domain and prompt format.

## Quantization

The [repacker](../scripts/repack.cpp) changes the MXFP4 layout without rounding the source codes. The [encoder](../scripts/quant.cpp) evaluates both signs of a scale for each group of 64 weights. Four initial values (±1 and ±1.7 times the block RMS) each get up to three code assignment and weighted least-squares updates. The final FP16 scale is rounded before the last assignment. The codes use the standard Q2_0 interpretation with values −1, 0, 1 and 2 times the scale.

[Importance weights](../scripts/quant.py) shrink per-expert second moments toward the layer mean with eight prior observations, then mix 90% normalized importance with 10% uniform weight. The final dense pass uses Q4_K_M with an importance matrix and explicit expert type overrides. Each released file has 56 Q2_0, 365 Q4_K, 37 Q6_K, 72 F16 and 518 F32 tensors. The small F16 tensors do not fit the desired block layout.

[Synthetic decoding checks](../results/quantization-synthetic.json) cover both projection shapes and 12,582,912 values. The maximum decode difference against GGML was zero. A separate [CUDA matrix-vector probe](../results/cuda-probe-3060.jsonl) checks the signed-scale path on the RTX 3060. These tests check implementation correctness. Model quality requires held-out evaluation.

## Reading the evaluations

Two runtime overrides tested whether the 112E model benefits from a change to `nemochonk.expert_weights_scale`. The [2.76 run](../results/kld-scale-2.76.txt) gave KL 2.205 and the [3.56 run](../results/kld-scale-3.56.txt) gave 2.204, compared with 2.202 at the original 3.16. The routed branch applies RMS normalization after combining experts, which helps explain the small differences. The launcher preserves the original value. Reproduce with `--override-kv nemochonk.expert_weights_scale=float:2.76` or `float:3.56` appended to the paired command, replacing only the numeric value.

- Paired fidelity uses identical reference logits from the first two 512-token windows of WikiText-2 raw test. Perplexity, forward KL in nats and top-token agreement use 510 scored positions. The paired reader reconstructs logits from the runtime's saved representation. Its base perplexity of 5.577 differs slightly from the reference pass's direct estimate of 5.593. Ratios use the paired value throughout.
- ARC-Challenge uses the first items whose four labels are A through D in order. A greedy raw completion chooses a label under a grammar. Results are comparable only on matched items under that protocol. The [ARC script](../scripts/arc_eval.py) records IDs, labels and predictions.
- Short prompts are graded on the final answer at low reasoning effort, temperature zero and seed 3060. The budget includes reasoning. A length stop counts as failure. Two token budgets distinguish early termination from a wrong final answer.
- Code tracing uses a fixed prefix of [CRUXEval](https://huggingface.co/datasets/cruxeval-org/cruxeval/tree/b96af0450242eb4da433032b90998f25588a5d0f). The model predicts the return value. The grader parses Python literals, checks the outer type and compares values. This custom zero-shot slice does not measure program synthesis.
- The function-call probe offers four mock tools and eight prompts. It requires one correctly named function with the expected structured arguments. No calls are executed. The vision probe uses three generated two-color panels and asks for the color on the left. It does not measure GUI grounding.
- The measurements are exploratory. Adjacent tokens are correlated, and the reported per-token errors omit domain variation. A larger independent evaluation would be needed for a general quality claim.
