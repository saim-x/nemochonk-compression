# Methodology, Ablations, and Evaluation Caveats

## 1. Architecture and Parameter Accounting

The four pinned [source shards](../configs/source.json) of `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (`ebe02149e9b716be26b00563031bbeed35c69ba2`) store **63,283,851,710 bytes** of tensor data (including vision projector and multi-token prediction head). Converting text weights alone preserves original **MXFP4** routed experts and casts eligible dense matrices to **Q8_0**, producing the **53.38 GB** text reference. Because this is a converted GGUF reference, its logits may differ slightly from the upstream PyTorch runtime.

Across **28 routed MoE layers**, NemoChonk stores **512 experts per layer**, each containing two `768 × 4096` projections (`90.19 billion` routed weights total). Even at `1.0` bit per weight, routed projections alone exceed `10.5 GiB` before scales, dense weights, KV cache, or runtime buffers. All pruned derivatives keep **10 active experts per token**, all shared experts, all Mamba/SSM recurrent blocks, and all attention projections intact.

| Variant | Experts / Expert Precision | Dense Precision | Stored Params | File Size (Decimal GB) | Target Hardware |
|---|---|---|---:|---:|---|
| 95B Reference | `512E` MXFP4 | Q8_0 | 95.0B | 53.38 GB | Server / 64 GB+ RAM |
| `224E-MXFP4-Q8_0-v2` *(ceiling)* | `224E` MXFP4 | Q8_0 | 44.43B | 26.33 GB | 32–64 GB RAM / 24 GB GPU |
| `192E-Q3_K-Q4_K_M-v3` | `192E` Q3_K | Q4_K_M | 38.79B | 17.76 GB | RTX 3060 12 GB + 16–32 GB RAM |
| `160E-LAMix-Q4_K_M-v3` *(ablation)* | `160E` Boundary MXFP4 + Q3_K | Q4_K_M | 33.15B | 16.14 GB | RTX 3060 12 GB + 16 GB RAM |
| **`160E-Q3_K-Q4_K_M-v3`** *(recommended)* | `160E` Q3_K | Q4_K_M | 33.15B | **15.33 GB** | **RTX 3060 12 GB + 16 GB RAM** |
| `224E-Q2_0-Q4_K_M` *(legacy v0.1)* | `224E` Q2_0 | Q4_K_M | 44.43B | 14.33 GB | Legacy 2-bit control |
| `112E-Q2_0-Q4_K_M` *(legacy v0.1)* | `112E` Q2_0 | Q4_K_M | 24.69B | 8.75 GB | Legacy 100%-VRAM control |

---

## 2. Controlled Ablations (`v0.1 → v2 → v3`)

### 2.1 Breaking the 2-Bit Collapse Cliff (`Q2_0` / `IQ2_S` → `Q3_K` / `MXFP4`)

Every 2-bit routed-expert build collapsed near random chance on four-option science reasoning and structured tool calling regardless of expert count or quantization scheme:

- `112E-Q2_0-Q4_K_M` (`8.75 GB`): WikiText-2 PPL **45.98**, ARC-50 **12/50 (24%)**, ARC-250 **72/250 (28.8%)**, Tools-8 **0/8 (0%)**.
- `224E-Q2_0-Q4_K_M` (`14.33 GB`): WikiText-2 PPL **26.33**, ARC-50 **19/50 (38%)**.
- `224E-IQ2_S-Q4_K_M-v2` (`15.88 GB`): WikiText-2 PPL **27.69**, ARC-50 **22/50 (44%)**.
- Unpruned `512E-Q2_0-Q4_K_M` control (`28.43 GB`): top-token agreement dropped to **66.3%** even with zero experts pruned.

Moving routed experts from 2-bit to **3-bit (`Q3_K`)** or **lossless `MXFP4`** using CPU offloading broke the cliff immediately: at the same `~15.2 GB` footprint, `160E-Q3_K` (`15.33 GB`, PPL `10.56–10.83`, ARC-50 `42–44/50`) beat both `224E-IQ2_S` (`15.88 GB`, PPL `27.69`, ARC-50 `22/50`) and `128E-MXFP4` (`15.18 GB`, PPL `11.10`).

### 2.2 Dense `Q8_0 → Q4_K_M` Ablation

Direct comparison on identical `160E-MXFP4` experts isolated the cost of quantizing non-expert dense layers from `Q8_0` (`20.30 GB`) to `Q4_K_M` (`18.19 GB`):

- `160E-MXFP4-Q8_0`: PPL **8.72**, KLD vs 95B **0.486 nats**.
- `160E-MXFP4-Q4_K_M`: PPL **9.01**, KLD vs 95B **0.510 nats**.

Dense `Q4_K_M` costs only **`+0.024` nats** while freeing **`2.1 GB`** of memory—which is far better spent retaining additional routed experts at `Q3_K` than keeping dense matrices in `Q8_0`.

### 2.3 Energy-Weighted Multi-Stage Expert Pruning (`512E → 224E → 192E / 160E`)

For each routed layer and expert *i*, `llama-imatrix` records routing count *cᵢ* and squared down-projection input energy *eᵢ*. With layer mean *m* = Σ*e* / Σ*c*, [prune.py](../scripts/prune.py) ranks experts via:

```text
score(i) = cᵢ × sqrt((eᵢ + 8m) / (cᵢ + 8))
```

Eight prior observations shrink noisy low-count experts toward the layer mean. Retained IDs are sorted back into source order and the exact same permutation is applied to `ffn_gate_inp.weight`, `ffn_gate_inp.bias`, `ffn_up_exps.weight`, `ffn_down_exps.weight`, and the corresponding `imatrix` rows. Passing `--source-experts 224` enables deterministic multi-stage subsetting (`224E → 192E` or `160E`) directly from `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` without re-downloading the 53.38 GB base model. Two independent Colab sessions produced identical expert sets (`100%` overlap across all 28 layers) and identical output GGUF SHA-256 hashes.

A separate runtime override test checked `nemochonk.expert_weights_scale` (`2.76` → KL `2.205`, `3.56` → KL `2.204` vs original `3.16` → KL `2.202` in [kld-scale-2.76.txt](../results/kld-scale-2.76.txt) and [kld-scale-3.56.txt](../results/kld-scale-3.56.txt)). Because the routed branch applies RMSNorm after expert combination, rescaling had negligible effect and the original value is preserved.

### 2.4 Multi-Domain `v3` Calibration and Its Trade-Offs

The v0.1 calibration (`1,536` tokens) caused heavy domain drift. `v2` expanded calibration to `7,680` tokens (`calibrate_hybrid.py`), and `v3` ([calibrate_v3.py](../scripts/calibrate_v3.py)) built a deterministic ~16K-token multi-domain corpus interleaving:

- ARC-Challenge **training** split items (explicitly excluding all 250 ARC test IDs and case-folded question stems),
- WikiText-2 **training** prose,
- Synthetic Python execution traces,
- Structured `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` schemas (`get_weather`, `search_flights`, `set_timer`, `create_invoice`),
- Multilingual translation/capital pairs, and short instructions.

**Honest calibration trade-off (`v2 → v3`):** Broadening calibration on `160E-Q3_K` slightly increased WikiText-2 screening PPL (`10.56 → 10.83`) and moved ARC-50 from `44/50` to `42/50` (`201/250 = 80.4%` on ARC-250), while recovering structured tool calling (`8/8`) and Python short instructions (`7/8`).

**Template-format proximity caveat:** While all held-out evaluation items, function names, and ground-truth answers are strictly disjoint from `calibrate_v3.py`, including `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]` formatting and Python trace templates in calibration introduces structural format proximity to `Tools-8` and `CRUXEval`. To verify genuine generalization beyond the original 8 tool prompts, we evaluate an independent 24-prompt unseen-schema suite (`Tools-24` in [capabilities.py](../scripts/capabilities.py)) using completely new function names, boolean/float/integer schemas, and domains: natively on the RTX 3060, `160E-Q3_K-v3` (`--cpu-moe 16`) scored **22/24 (91.7%)** ([rtx3060-160e-q3k-v3-cpu16-full.json](../results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)) and `192E-Q3_K-v3` (`--cpu-moe 20`) scored **24/24 (100.0%)** ([rtx3060-192e-q3k-v3-extended.json](../results/v3/rtx3060-192e-q3k-v3-extended.json)).

**Greedy thinking-loop diagnosis (`translation: 'cat' → 'gato'`):** Across every `v3` `Q3_K` build, the single consistent `Short-8` failure is the Spanish translation prompt (`finish_reason = "length"` at 512 tokens). Inspecting the saved reasoning trace in [rtx3060-160e-q3k-v3-cpu16-full.json](../results/v3/rtx3060-160e-q3k-v3-cpu16-full.json) shows that under greedy `temperature=0` decoding, a degraded bilingual lexical lookup causes `<think>` to enter a self-doubt repetition loop (`"cat" no, "cat" = "cat" no...`) until exhausting all 512 tokens before emitting a final answer. Similarly, raising the `CRUXEval-50` token cap from `512` to `1024` tokens reduced truncations from `34/50` to `21/50` on `160E-Q3_K-v3` and raised accuracy from `10/50 (20.0%)` to **19/50 (38.0%, `65.5%` non-truncated)** natively on RTX 3060 (`18/50 = 36.0%, 62.1%` non-truncated on `192E-Q3_K-v3`).

### 2.5 Layer-Aware Boundary `MXFP4` (`LAMix`) vs Asymmetric Down-Projection

Per-layer routing coverage across the 28 routed layers is sharply U-shaped: early lexical entry blocks (`blk.3–9`) and final output blocks (`blk.36–37`) have high routing entropy (`52.6%–64.5%` route coverage at `160E`), whereas middle semantic blocks (`blk.10–34`) are spiky (`79%–90%` coverage).

Protecting those **8 boundary layers** in lossless `MXFP4` while quantizing the 20 middle layers to `Q3_K` (`160E-LAMix-Q4_K_M-v3`, `16.14 GB`, PPL `10.26`, KLD vs 224E `0.268`) outperformed keeping all 28 `ffn_down_exps` in `MXFP4` (`160E-Asym-Q4_K_M-v3`, `16.76 GB`, PPL `10.30`, KLD `0.283`) while saving `620 MB`. `160E-LAMix-v3` is retained in `results/v3/` as a verified ablation and is currently deferred from Hub hosting to keep the active release lineup concise.

---

## 3. CPU Offloading (`--n-cpu-moe`) and Byte-Exact Delta Patching

In `llama.cpp`, `--n-cpu-moe N` places routed expert tensors (`ffn_up_exps`, `ffn_down_exps`) for routed layers with block index `< N` into pinned `CUDA_Host` RAM while keeping all dense layers, attention, SSM/Mamba state, KV cache, and remaining routed experts in `CUDA0` VRAM. Because NemoChonk is a hybrid Mamba/Attention architecture, its KV cache is unusually compact (`20 MiB` at `c=2048` in F16; even smaller with `--cache-type-k q8_0 --cache-type-v q8_0`).

- **`160E-Q3_K-v3` (`15.33 GB`, `413 MiB`/routed layer):** `--n-cpu-moe 16` places 11 routed layers on CPU (`CUDA_Host = 4,970 MiB`) and 17 on GPU (`CUDA0 = 9,628 MiB`), leaving `~1.05 GiB` VRAM and `~1.2 GiB` host RAM free on a 12 GB / 16 GB desktop.
- **`192E-Q3_K-v3` (`17.76 GB`, `495 MiB`/routed layer):** `--n-cpu-moe 20` places 14 routed layers on CPU (`CUDA_Host = 7,362 MiB`) and 14 on GPU (`CUDA0 = 9,556 MiB`), fitting 12 GB VRAM + 16 GB RAM with `0` post-load server file re-reads (`-lm none --cache-ram 0 --ctx-checkpoints 0`).

Because `160E-Q3_K-v3` and `192E-Q3_K-v3` share identical dense tensors and all 160 common experts (quantized with the exact same `v3` imatrix), [upgrade.py](../scripts/upgrade.py) packs an expert-aligned `NCD1` binary delta (`upgrades/160-to-192-v3.ncd`, **2.51 GB**) that reconstructs `NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf` (**17.76 GB**) bit-for-bit with full SHA-256 verification.

---

## 4. Evaluation Protocols and Explicit Limitations

- **WikiText-2 Screening PPL & KL (`510` tokens):** Uses the first two 512-token windows of `wikitext-2-raw-v1` test (`SHA-256 f7090348...`), scoring 510 next-token positions. Adjacent tokens are correlated; this is a rapid screening metric rather than full-corpus perplexity.
- **Reference Coverage:** The 53.38 GB 95B reference was scored on WikiText-2 (`PPL 5.58`) and matched `ARC-50` (`46/50`). Full downstream suites (`ARC-250`, `MMLU-114`, `HellaSwag-200`, `Tools-8`, `Short-8`, `CRUXEval-50`) use `224E-MXFP4-Q8_0-v2` (`26.33 GB`, `44/50` ARC-50) as the practical high-precision ceiling.
- **Sample Sizes:** `MMLU-114` (2 items per subject), `HellaSwag-200`, `Tools-8`, `Tools-24`, `Short-8`, and `Vision-3` are structured diagnostic slices, not full-leaderboard replacements. None represents an aggregate "% of intelligence retained".
- **CPU vs. CUDA Floating-Point Variance:** Small deterministic tie-breaking differences can occur between CPU and CUDA backends at `temperature=0` (e.g., `192E-Q3_K-v3` scored `44/50` ARC-50 & `6/8` Short on Colab CPU vs `43/50` ARC-50 & `7/8` Short on native RTX 3060 CUDA). All tables report CPU and CUDA measurements separately without mixing runs.
- **Vision & MTP Companion Scope:** `results/vision.json` (`3/3`) and `results/draft.json` (`19/20`) were run on legacy `224E-Q2_0` (not `224E-MXFP4-Q8_0-v2`). On `160E-Q3_K-v3`, `mmproj-F16.gguf` passed `3/3` two-color synthetic vision checks ([vision_160_q3k_v3.json](../results/v3/vision_160_q3k_v3.json)), and `mtp-MXFP4-Q8_0.gguf` passed a CPU load-and-accept compatibility smoke test on a repeated prompt ([mtp_160_q3k_v3.json](../results/v3/mtp_160_q3k_v3.json)); neither constitutes a general multimodal or RTX 3060 speculative speedup benchmark.
- **Static Grading Only:** `CRUXEval` ([capabilities.py](../scripts/capabilities.py)) parses Python literals with `ast.literal_eval` and checks exact type + value equality; tool probes compare parsed JSON arguments against strict schemas. No generated code or tool call is ever executed.
