# Methodology, Ablations, and Evaluation Caveats

## 1. Architecture and Parameter Accounting

The four pinned [source shards](../configs/source.json) of `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (`ebe02149e9b716be26b00563031bbeed35c69ba2`) contain **60,861 tensors** totaling **63,283,851,710 payload bytes** ([audit.json](../results/audit.json)): `47.92 GB` routed experts, `10.15 GB` other text weights, `3.34 GB` vision projector, and `1.88 GB` multi-token prediction (MTP) head.

Converting the text weights alone preserves original **MXFP4** routed experts and casts eligible dense matrices to **Q8_0**, producing the **53.38 GB** text reference (`95,192,439,439` text parameters, matching the text architecture counted in [inventory512.json](../results/inventory512.json); note that `inventory512.json` itself inspects the `28.70 GB` `NemoChonk-512E-Q2_0-Q4_K_M.gguf` control, not the `53.38 GB` MXFP4 reference). Because the `53.38 GB` reference is a converted GGUF model, its logits can differ slightly from the upstream PyTorch runtime.

Across **28 routed MoE blocks** (`blk.3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37` out of 40 transformer blocks; `llama.cpp` reports 41 layers including the output head), NemoChonk stores **512 experts per layer**, each with two `768 × 4096` projections (**90,194,313,216** routed parameters total). Even at `1.0` bit per weight, routed weights alone require `10.50 GiB` (`11,274,289,152` bytes) before scales, dense layers, KV cache, or runtime buffers. Every pruned derivative retains **10 active experts per token**, all shared experts, all Mamba/SSM blocks, and all attention projections.

| Model / Control | Experts / Precision | Dense Precision | Stored Params | File Size (Decimal) | Inventory / Evidence |
|---|---|---|---:|---:|---|
| 95.19B Text Reference | `512E` source MXFP4 | Q8_0 | 95.19B | 53.38 GB | Text arch of [audit.json](../results/audit.json) / [arcbase.json](../results/arcbase.json) |
| `512E · Q2_0` *(control)* | `512E` Q2_0 | Q4_K_M | 95.19B | 28.70 GB | [inventory512.json](../results/inventory512.json), [kld512.txt](../results/kld512.txt) |
| **`224E · MXFP4`** *(Comparison)* | `224E` source MXFP4 | Q8_0 | 44.43B | 26.33 GB | [inventory224hi.json](../results/hybrid/inventory224hi.json) |
| **`192E · Q3_K`** *(Larger Q3_K variant)* | `192E` Q3_K | Q4_K_M | 38.79B | 17.76 GB | [inventory192.json](../results/v3/inventory192.json), [bench192q3v3.json](../results/v3/bench192q3v3.json) |
| `160E · Boundary MXFP4` *(Ablation)* | `160E` Boundary MXFP4 + Q3_K | Q4_K_M | 33.15B | 16.14 GB | [kld_160_lamix_true_v3.txt](../results/v3/kld_160_lamix_true_v3.txt) |
| **`160E · Q3_K`** *(Recommended)* | `160E` Q3_K | Q4_K_M | 33.15B | **15.33 GB** | [inventory160.json](../results/v3/inventory160.json), [bench160q3v3.json](../results/v3/bench160q3v3.json) |
| `128E · MXFP4` *(Ablation)* | `128E` source MXFP4 | Q4_K_M | 27.51B | 15.18 GB | [inventory128mx.json](../results/hybrid/inventory128mx.json) |
| `224E · IQ2_S` *(2-bit baseline)* | `224E` IQ2_S | Q4_K_M | 44.43B | 15.88 GB | [inventory224iq.json](../results/hybrid/inventory224iq.json) |
| `224E · Q2_0` *(2-bit baseline)* | `224E` Q2_0 | Q4_K_M | 44.43B | 14.33 GB | [inventory224.json](../results/inventory224.json) |
| `112E · Q2_0` *(2-bit baseline)* | `112E` Q2_0 | Q4_K_M | 24.69B | 8.75 GB | [inventory112.json](../results/inventory112.json) |

---

## 2. Controlled Ablations

### 2.1 The 2-Bit Collapse Cliff (`Q2_0` / `IQ2_S` vs. `Q3_K` / `MXFP4`)

The two-bit controls had higher perplexity on the 510-token WikiText-2 screen. The pruned two-bit variants also scored lower on the matched 50 ARC-Challenge items.

- `112E · Q2_0` (`24.69B`, `8.75 GB`): WikiText-2 PPL **45.98**, ARC-50 **12/50 (24.0%)**, ARC-250 **72/250 (28.8%)**, mock `Tools-8` **0/8 (0%)**.
- `224E · Q2_0` (`44.43B`, `14.33 GB`): WikiText-2 PPL **26.33**, ARC-50 **19/50 (38.0%)** *(not evaluated on `Tools-8`)*.
- `224E · IQ2_S` (`44.43B`, `15.88 GB`): WikiText-2 PPL **27.69**, ARC-50 **22/50 (44.0%)** *(not evaluated on `Tools-8`)*.
- Unpruned `512E · Q2_0` control (`95.19B`, `28.70 GB`, [kld512.txt](../results/kld512.txt)): WikiText-2 PPL **12.99** and top-token agreement **66.28%** even with zero experts pruned.

The 160E and 192E Q3_K builds scored 42/50 and 43/50 on the first 50 items of their ARC-250 CPU runs. Their perplexities were 10.83 and 9.53. The 128E MXFP4 build (15.18 GB) had a perplexity of 11.10. The builds differ in expert count, expert precision, calibration and sometimes backend, so this comparison cannot isolate the effect of bit width.

The [224E candidate screen](../results/hybrid/kld224hi.txt) against the converted 512E model measured perplexity 7.0882. The [stage-two reference run](../results/v3/ref224.txt) measured 7.0842 for 224E. The figure uses the former, while the [summary](../results/v3/summary_v3.json) preserves both. KL divergence always depends on the reference used in that run.

### 2.2 Energy-Weighted Two-Stage Expert Pruning (`512E → 224E → 192E / 160E`)

For each routed layer and expert *i*, `llama-imatrix` records routing count *cᵢ* and squared down-projection input energy *eᵢ*. With layer mean *m* = Σ*e* / Σ*c*, [prune.py](../scripts/prune.py) ranks experts via:

```text
score(i) = cᵢ × sqrt((eᵢ + 8m) / (cᵢ + 8))
```

Eight prior observations shrink noisy low-count experts toward the layer mean. Retained IDs are sorted back into source order and the exact same index selection is applied to `ffn_gate_inp.weight`, `exp_probs_b.bias`, `ffn_up_exps.weight`, `ffn_down_exps.weight`, and the corresponding `imatrix` rows. Passing `--source-experts 224` performs Stage-2 subsetting (`224E → 192E` or `160E`) directly from `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` without re-downloading the `53.38 GB` text reference. The saved selection plans and an independent replay from the hosted stage-two matrix give nested `160E ⊂ 192E ⊂ 224E` expert sets (`selection-160-v3.json`, `selection-192-v3.json`); cross-environment binary identity still depends on matching the pinned `llama.cpp` revision, compiler/backend determinism, and pinned inputs.

A separate runtime override check varied `nemochonk.expert_weights_scale` (`2.76` → PPL `46.16`, `3.56` → PPL `46.20` vs. original `3.16` → PPL `45.98` in [kld-scale-2.76.txt](../results/kld-scale-2.76.txt) and [kld-scale-3.56.txt](../results/kld-scale-3.56.txt)). The measured differences were small on this slice. We preserved the original scale.

### 2.3 Two-Stage Calibration, Split Scope, and Overlap Disclosure

- **Stage 1 (`512E → 224E`):** [selection-224-hybrid.json](../results/hybrid/selection-224-hybrid.json) collected `15 × 512` tokens (**76,800** top-10 expert assignments per layer) on the `512E` model (mean retained route share across the 28 layers: `85.54%`).
- **Stage 2 (`224E → 160E / 192E`):** [selection-160-v3.json](../results/v3/selection-160-v3.json) and [selection-192-v3.json](../results/v3/selection-192-v3.json) collected `16 × 512` tokens (**81,920** top-10 expert assignments per layer) on `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` using [calibrate_v3.py](../scripts/calibrate_v3.py), which interleaves:
  - `ARC-Challenge` **train** items (explicitly excluding all 250 `ARC-Challenge` test IDs and case-folded question stems),
  - `WikiText-2` **train** prose,
  - Small synthetic Python execution traces,
  - Synthetic `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` schemas (`get_weather`, `search_flights`, `set_timer`, `create_invoice`),
  - Small synthetic multilingual translation/capital pairs and short instructions.

**Overlap & split-scope caveats:**
- While held-out `ARC-250` test IDs/stems and all `Tools-8` / `Tools-24` function names are disjoint from `calibrate_v3.py`, including `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]` formatting and Python trace examples in calibration creates **structural format/template proximity** to `Tools-8` and `CRUXEval`.
- `calibrate_v3.py` was not exhaustively deduplicated against `MMLU` or `HellaSwag` or upstream pretraining corpora.
- Observed differences between earlier `v2` (`160E · Q3_K`: `PPL 10.56`, `ARC-50 44/50` in [kld160q3.txt](../results/hybrid/kld160q3.txt) / [arc160q3.json](../results/hybrid/arc160q3.json)) and `v3` (`160E · Q3_K`: `PPL 10.83`, `ARC-250 201/250`, `Tools-8 8/8`, `Short-8 7/8`) reflect the combined Stage-2 calibration and selection update and are reported as observed measurements rather than isolated causal claims.
- To check mock tool-call formatting beyond `Tools-8`, we ran a 24-prompt synthetic unseen-schema probe (`Tools-24` in [capabilities.py](../scripts/capabilities.py)) using disjoint function names and boolean/float/integer schemas: on reference RTX 3060 CUDA, `160E · Q3_K` (`--n-cpu-moe 16`) scored **22/24 (91.7%)** ([rtx3060-160e-q3k-v3-cpu16-full.json](../results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)) and `192E · Q3_K` (`--n-cpu-moe 20`) scored **24/24 (100.0%)** ([rtx3060-192e-q3k-v3-extended.json](../results/v3/rtx3060-192e-q3k-v3-extended.json)). This tests synthetic single-turn JSON schema adherence, not general multi-turn agentic competence.

**Where greedy decoding fails.** In the two main CUDA runs, both models exhausted 512 tokens when asked to translate “cat” into Spanish. The [160E log](../results/v3/rtx3060-160e-q3k-v3-cpu16-full.json) shows repeated reasoning. On CRUXEval, [160E on CPU](../results/v3/crux50_160_q3k_v3.json) scored 10/50 with 34 truncations at 512 tokens. At 1,024 tokens on CUDA, 160E scored 19/50 and [192E](../results/v3/rtx3060-192e-q3k-v3-extended.json) scored 18/50. Both truncated 21 answers. The backend and token cap changed together. A separate 512-token run for 192E was never recorded.

### 2.4 Layer-Aware Boundary `MXFP4` vs. Asymmetric Down-Projection

Stage-2 calibration route coverage (`224E → 160E`, `81,920` assignments/layer in [selection-160-v3.json](../results/v3/selection-160-v3.json), mean `88.90%`; `192E` mean `95.39%` in [selection-192-v3.json](../results/v3/selection-192-v3.json)) varies across depth:

- **Entry blocks (`blk.3–9`):** `81.6%–85.3%` calibration route share at `160E`.
- **Core blocks (`blk.10–34`):** `87.6%–93.9%` calibration route share at `160E`.
- **Output blocks (`blk.36–37`):** `88.2%–88.3%` calibration route share at `160E`.

Calibration route share measures the fraction of Stage-2 routing assignments covered by retained experts, not Shannon entropy or downstream accuracy. Keeping those **8 boundary blocks** (`blk.3–9, 36–37`) in **source `MXFP4`** while quantizing the 20 core routed layers to `Q3_K` (`NemoChonk-160E-LAMix-Q4_K_M-v3.gguf`, `16.14 GB`, PPL `10.26`, KLD vs. `224E` `0.268`, [kld_160_lamix_true_v3.txt](../results/v3/kld_160_lamix_true_v3.txt)) edged out keeping all 28 `ffn_down_exps` in source `MXFP4` (`16.76 GB`, PPL `10.30`, KLD `0.283`, [kld_160_asym_v3.txt](../results/v3/kld_160_asym_v3.txt)) while saving `620 MB`.

**Filename provenance note (`160E` standalone logs):** Two early `v3` CPU probe logs — [arc50_160_q3k_v3.json](../results/v3/arc50_160_q3k_v3.json) (`42/50`) and [st_160_q3k_v3.json](../results/v3/st_160_q3k_v3.json) (`7/8`, `8/8`) — record `model = "NemoChonk-160E-LAMix-Q3K-Q4_K_M-v3.gguf"`, an early first-match uniform-`Q3_K` build alias distinct from the true boundary-MXFP4 build (`NemoChonk-160E-LAMix-Q4_K_M-v3.gguf`, `16.14 GB`). All canonical `160E · Q3_K` headline tables and figures use [arc250_160_q3k_v3.json](../results/v3/arc250_160_q3k_v3.json) (`201/250`, first-50 prefix `42/50`) and the RTX 3060 CUDA logs (`NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf`).

---

## 3. CPU MoE Offloading (`--n-cpu-moe`) and Expert-Aligned Delta Patching

In `llama.cpp`, `--n-cpu-moe N` places routed expert tensors (`ffn_up_exps`, `ffn_down_exps`) for routed layers with block index `< N` into pinned `CUDA_Host` RAM while keeping dense layers, attention, SSM/Mamba state, KV cache, and remaining routed experts in `CUDA0` VRAM. Verified from logged `llama-server` buffer placements (base host buffer `432.00 MiB`):

- **`160E · Q3_K` (`15.33 GB`, `412.50 MiB`/routed layer):**
  - `--n-cpu-moe 16`: **11** routed layers on CPU (`CUDA_Host = 4,969.50 MiB`), **17** on GPU (`CUDA0 = 9,627.85 MiB`).
  - `--n-cpu-moe 18`: **12** routed layers on CPU (`CUDA_Host = 5,382.00 MiB`), **16** on GPU (`CUDA0 = 9,215.35 MiB`).
- **`192E · Q3_K` (`17.76 GB`, `495.00 MiB`/routed layer):**
  - `--n-cpu-moe 20`: **14** routed layers on CPU (`CUDA_Host = 7,362.00 MiB`), **14** on GPU (`CUDA0 = 9,555.85 MiB`).
  - `--n-cpu-moe 22`: **15** routed layers on CPU (`CUDA_Host = 7,857.00 MiB`), **13** on GPU (`CUDA0 = 9,060.85 MiB`).

Because NemoChonk is a hybrid Mamba/Attention architecture, its KV cache is compact (`20.0 MiB` at `c=2048` in `f16`; `21.3 / 42.5 / 85.0 MiB` at `c=4096 / 8192 / 16384` in `q8_0`). However, **16 GB system RAM is constrained** on a desktop OS under CPU offloading:
- Under identical `160E` `--n-cpu-moe 16` `2K` settings, the short timing run ([rtx3060-160e-q3k-v3-cpu16.json](../results/v3/rtx3060-160e-q3k-v3-cpu16.json)) reached `29.69 tok/s` (`11,230 MiB` peak VRAM, `1,207.2 MiB` min free RAM), whereas the full evaluation suite ([rtx3060-160e-q3k-v3-cpu16-full.json](../results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)) measured `26.73 tok/s`, `11,998 MiB` peak VRAM, and **`123.37 MiB`** (`129,363,968 B`) min free RAM.
- On `192E` `--n-cpu-moe 20` `2K`, the primary run ([rtx3060-192e-q3k-v3.json](../results/v3/rtx3060-192e-q3k-v3.json)) measured `25.50 tok/s` (`11,847 MiB` peak VRAM, `456.7 MiB` min free RAM), and the extended run ([rtx3060-192e-q3k-v3-extended.json](../results/v3/rtx3060-192e-q3k-v3-extended.json), no timing trials) hit `12,010 MiB` peak VRAM and **`0.95 MiB`** (`999,424 B`) min free RAM. We advise **24–32 GB RAM for `192E · Q3_K` as an estimate**.
- `224E · MXFP4` (`26.33 GB`) was evaluated on Colab T4 with `--n-cpu-moe 26` CPU offloading; it has **not** been tested standalone on a 24 GB GPU and has no established standalone memory minimum.

Because `160E · Q3_K` and `192E · Q3_K` share the same dense tensors and all 160 common experts, [upgrade.py](../scripts/upgrade.py) packs an expert-aligned `NCD1` binary delta (`upgrades/160-to-192-v3.ncd`, **2.51 GB**) that reconstructs `NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf` (`17.76 GB`) and verifies the resulting SHA-256 against `SHA256SUMS`.

---

## 4. Evaluation Protocols and Explicit Limitations

### Separating the original results from follow-up tests

The [additional evaluations](reproduce.md#additional-evaluations) use distinct protocols. For the follow-up ARC sample, [arc_eval.py](../scripts/arc_eval.py) removes the first 250 eligible A–D test items. It orders the remainder by the SHA-256 of `nemochonk/arc-followup/` followed by the item ID and selects the first 250. The frozen ordered ID digest is `b3302ee40496d48fbf01b2e1e6cc81f8bfec575ec66638575d45b03dfac4c085` with one LF between IDs and no terminal LF. No ID or case-folded, whitespace-normalized question matches the original sample or the 1,119 ARC training rows. This check cannot detect paraphrases or pretraining overlap.

[context_probe.py](../scripts/context_probe.py) tests exact retrieval with 95% of the token budget occupied. Its output is separate from the original short-prompt timing results. No follow-up ARC or retrieval scores are included in the reported benchmarks.

### Original runs

We examined these small samples repeatedly during model selection. A new, untouched sample would be needed to estimate generalization. The [summary](../results/v3/summary_v3.json) reports paired changes on matched CPU items. Across ARC, MMLU and HellaSwag respectively, 192E corrected 18, 9 and 26 answers that 160E missed and lost 7, 9 and 11 previously correct answers. An equal overall MMLU score hides 18 changes in correctness.

- **Greedy Single-Token `A–D` Grammar Slices (`ARC`, `MMLU-114`, `HellaSwag-200`):**
  - `ARC-Challenge` ([arc_eval.py](../scripts/arc_eval.py)): pinned `allenai/ai2_arc` `test` split; takes the first `N` (`50` or `250`) rows whose choice labels are exactly `["A","B","C","D"]`.
  - `MMLU-114` & `HellaSwag-200` ([breadth.py](../scripts/breadth.py)): sorts items ascending by `SHA-256(f"{name}/{group}/{i}")` and selects 2 items per subject across 57 `MMLU` `test` subjects (`114` total) and `200` items from `Rowan/hellaswag` `validation`.
  - All three use zero-shot raw completions constrained to one token via `root ::= " " [ABCD]` (`temperature=0`, `seed=3060`). Constrained single-letter completion differs from full-option log-likelihood scoring or free-form chain-of-thought, and small sample slices carry noticeable sampling variance; none represents an aggregate percentage of overall intelligence retained.
- **WikiText-2 Screening PPL & KL (`510` tokens):** Uses the first two 512-token windows of `wikitext-2-raw-v1` test (`SHA-256 f7090348...`), scoring 510 next-token positions. Adjacent tokens are correlated; this is a rapid screening metric rather than full-corpus perplexity.
- **Short-Prompt Timing vs. Context Allocation:** All server timing trials use `170` prompt tokens and `32` generated tokens (median of 3 warmed runs). The `4K`, `8K`, and `16K` rows test memory and short-prompt decode with larger allocated `q8_0` KV buffers only; long-context prefill/decode latency and long-context quality were not evaluated.
- **Reference Coverage:** The `53.38 GB` `95.19B` text reference was scored on WikiText-2 (`PPL 5.58`) and matched `ARC-50` (`46/50`). Broader diagnostic suites (`ARC-250`, `MMLU-114`, `HellaSwag-200`, `Tools-8`, `Short-8`, `CRUXEval-50 @ 512t`) use `224E · MXFP4` (`26.33 GB`, `44/50` ARC-50) as a comparison point.
- **CPU vs. CUDA & Offload Variance:** Greedy scores varied between runs. The logs do not establish the cause of each change. `192E · Q3_K` scored `44/50` ARC-50 in its dedicated CPU run ([arc50_192_q3k_v3.json](../results/v3/arc50_192_q3k_v3.json)), `43/50` in the first-50 prefix of CPU `ARC-250` ([arc250_192_q3k_v3.json](../results/v3/arc250_192_q3k_v3.json)), and `43/50` on reference RTX 3060 CUDA ([rtx3060-192e-q3k-v3.json](../results/v3/rtx3060-192e-q3k-v3.json)); `Short-8` was `6/8` on CPU vs. `7/8` on CUDA. On `160E · Q3_K`, `Short-8` was `7/8` at `--n-cpu-moe 16` vs. `6/8` at `--n-cpu-moe 18`. All tables report runs separately without mixing backends.
- **Vision & MTP Companion Scope:** On `160E · Q3_K`, `mmproj-F16.gguf` passed `3/3` two-color synthetic image checks ([vision_160_q3k_v3.json](../results/v3/vision_160_q3k_v3.json)), and `mtp-MXFP4-Q8_0.gguf` passed a CPU load-and-accept compatibility check on a 24× repeated sentence ([mtp_160_q3k_v3.json](../results/v3/mtp_160_q3k_v3.json)); neither is a general multimodal or GPU speculative speedup benchmark. Earlier [vision.json](../results/vision.json) and [draft.json](../results/draft.json) files ran on the `224E · Q2_0` baseline and are not attributed to `224E · MXFP4`.
- **Static Grading Only:** `CRUXEval` ([capabilities.py](../scripts/capabilities.py)) parses Python literals with `ast.literal_eval` and checks exact type + value equality; mock tool probes compare parsed JSON arguments against strict schemas. No generated code or tool call is executed.
