---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
base_model_relation: quantized
pipeline_tag: text-generation
library_name: gguf
tags:
  - gguf
  - llama.cpp
  - moe
  - mixture-of-experts
  - nemochonk
  - mistral
  - expert-pruning
  - quantization
  - q3_k
  - cpu-offloading
  - rtx-3060
  - 12gb-vram
  - local-llm
  - saimcodes
---

# NemoChonk Nano · Pruned GGUF models for local inference

[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--0077--6012-A6CE39.svg)](https://orcid.org/0009-0002-0077-6012) [![Code: GitHub](https://img.shields.io/badge/Code-saim--x%2Fnemochonk--compression-24292e.svg)](https://github.com/saim-x/nemochonk-compression) [![Code License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](https://github.com/saim-x/nemochonk-compression/blob/main/LICENSE)

**Author:** **Muhammad Saim** ([`@saimcodes`](https://huggingface.co/saimcodes) · [`github.com/saim-x`](https://github.com/saim-x)), National University of Computer and Emerging Sciences (FAST NUCES) · ORCID [`0009-0002-0077-6012`](https://orcid.org/0009-0002-0077-6012) · [X (`@saimcodes`)](https://x.com/saimcodes) · [LinkedIn](https://www.linkedin.com/in/contactsaim/) · `k230708@nu.edu.pk`

These models derive from [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2). The parent has 95.19B text parameters and 512 routed experts per layer. Muhammad Saim selected smaller expert sets using calibration data and quantized the routed weights for CPU and GPU inference.

**Start with 160E Q3_K** for a 12 GB NVIDIA GPU. This 15.33 GB file contains 33.15B parameters and uses CPU offloading. A 16 GB desktop had only 123 MiB of host memory available at the low point of the full test run. Leave room for other software.

**192E Q3_K** contains 38.79B parameters. Apply the 2.51 GB patch to the 160E file to reconstruct it locally. In matched CPU tests, 192E answered 11 more ARC questions and 15 more HellaSwag questions correctly overall. It tied on MMLU. Both models exhausted their output budget on 21 of 50 CUDA code-tracing prompts. See the [paired results](https://github.com/saim-x/nemochonk-compression/blob/main/results/v3/summary_v3.json) and [evaluation methods](https://github.com/saim-x/nemochonk-compression/blob/main/docs/methods.md).

[Code, figures & raw results](https://github.com/saim-x/nemochonk-compression) · [Parent weights](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) · [SHA-256 checksums](https://github.com/saim-x/nemochonk-compression/blob/main/SHA256SUMS) · [Model license](https://github.com/saim-x/nemochonk-compression/blob/main/MODEL_LICENSE.md)

![NemoChonk-Nano-95B Pruned-Model Scorecard](figures/card_2_downstream_recovery.png)

## Prepared Artifacts

| Tier / Artifact | File | Stored Params | Size | ARC-250 | Mock `Tools-8` / Unseen `Tools-24` | Hardware & Memory Notes |
|---|---|---:|---:|---:|---:|---|
| **`160E · Q3_K`** *(Recommended)* | `NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf` | **33.15B** | **15.33 GB** | **80.4%** | **8/8** / **22/24 (91.7%)** | **12 GB+ GPU + 16 GB+ RAM** (`--n-cpu-moe 16`; 16 GB host RAM is constrained under long runs) |
| **`192E · Q3_K`** *(Larger model)* | `upgrades/160-to-192-v3.ncd` | **38.79B** *(output)* | **2.51 GB** *(patch)* | **84.8%** | **8/8** / **24/24 (100%)** | Reconstructs `192E · Q3_K` (`17.76 GB`, `--n-cpu-moe 20/22`); **24–32 GB RAM advised as an estimate** (16 GB desktop hit `0.95 MiB` min free RAM) |
| **`224E · MXFP4`** *(Comparison)* | `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` | **44.43B** | **26.33 GB** | **90.0%** | **8/8** / — | Evaluated on **Colab T4 + CPU offload** (`--n-cpu-moe 26`); **not verified to fit a 24 GB GPU standalone** (no standalone memory minimum established) |
| `160E · MXFP4` *(Optional patch)* | `upgrades/hi-to-160mx.ncd` | 33.15B *(output)* | 3.20 GB *(patch)* | — | **8/8** / — | Reconstructs `NemoChonk-160E-MXFP4-Q4_K_M-v2.gguf` (`18.19 GB`) from `224E · MXFP4`. Two CPU ARC-50 runs scored 44 and 45. |
| Vision Projector | `mmproj-F16.gguf` | — | 3.34 GB | — | — | Optional multimodal vision companion (`3/3` color smoke check on `160E · Q3_K`, CPU) |
| MTP Draft Head | `mtp-MXFP4-Q8_0.gguf` | — | 3.53 GB | — | — | Optional speculative draft head (CPU repeated-prompt compatibility smoke check only) |
| Calibration Matrix | `calibration/imatrix_224_v3.gguf` | — | 0.25 GB | — | — | Multi-domain importance matrix used for Stage-2 pruning and quantization |

## Quickstart (`llama.cpp` commit `c6a808e3`)

Before downloading any weights, run `python scripts/headroom.py 160E` from the companion GitHub checkout. The [memory check](https://github.com/saim-x/nemochonk-compression/blob/main/docs/reproduce.md#check-available-memory) uses `psutil` and `nvidia-smi` to compare available RAM and VRAM with the estimated requirements. Both launchers give an advisory at startup.

Use the [Windows quickstart](https://github.com/saim-x/nemochonk-compression#quickstart-consumer-12-gb-gpu) or the [Linux installation and patch guide](https://github.com/saim-x/nemochonk-compression/blob/main/docs/reproduce.md#install-the-models-on-linux). Both launchers verify the model. To launch manually, verify the model against [SHA256SUMS](https://github.com/saim-x/nemochonk-compression/blob/main/SHA256SUMS) and use a trusted CUDA build from [the pinned llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223).

```bash
llama-server \
  -m NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  -ngl 99 --n-cpu-moe 16 --fit off -lm none \
  -c 8192 --cache-type-k q8_0 --cache-type-v q8_0 \
  -np 1 -fa on -b 256 -ub 128 \
  --jinja --cache-ram 0 --ctx-checkpoints 0 \
  --host 127.0.0.1 --port 8080
```

## Reference Consumer Testbed Telemetry (RTX 3060 12 GB + 16 GB RAM)

![Reference Testbed Telemetry](figures/card_4_rtx3060_memory_speed.png)

Measured on Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM (`-np 1 -fa on -lm none --fit off --cache-ram 0 --ctx-checkpoints 0`). **Timing scope:** server speed rows report the median of 3 warmed trials of **170 prompt tokens and 32 generated tokens**. The `4K`, `8K`, and `16K` rows verify allocated `q8_0` KV headroom with that same short prompt only — they do **not** measure long-context speed or long-context quality.

- **`160E · Q3_K` (`33.15B`, `--n-cpu-moe 16`: 11 routed layers CPU / 17 GPU):**
  - `2,048` ctx short timing run (`f16` KV, `20 MiB`): **`29.69 tok/s`** decode (`61.9 tok/s` prompt), `11,230 MiB` peak VRAM, `5,949 MiB` peak RSS, `1,207.2 MiB` min free RAM.
  - `2,048` ctx full evaluation run (same settings): **`26.73 tok/s`** decode (`61.5 tok/s` prompt), **`11,998 MiB`** peak VRAM, `5,609 MiB` peak RSS, **`123.37 MiB`** (`129,363,968 B`) min free RAM.
  - `4,096` / `8,192` / `16,384` ctx allocated (`q8_0` KV, `21.3 / 42.5 / 85.0 MiB`; `170p/32g` timing only): **`28.10` / `27.13` / `27.02 tok/s`** decode, `11,601–11,632 MiB` peak VRAM, `5,914–5,948 MiB` RSS, `2,784.5–3,140.2 MiB` min free RAM.
  - Extra VRAM margin (`--n-cpu-moe 18`, 12 CPU / 16 GPU, `2K` ctx): **`28.35 tok/s`** decode (`58.2 tok/s` prompt), `10,943 MiB` peak VRAM, `6,361 MiB` RSS, `842.9 MiB` min free RAM.
  - Synthetic `llama-bench` (`-ncmoe 16`): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
- **`192E · Q3_K` (`38.79B`, `--n-cpu-moe 20 / 22`: 14–15 routed layers CPU / 14–13 GPU):**
  - `2,048` ctx primary CUDA run (`--n-cpu-moe 20`): **`25.50 tok/s`** decode (`48.1 tok/s` prompt), `11,847 MiB` peak VRAM, `8,343 MiB` RSS, `456.7 MiB` min free RAM.
  - `2,048` ctx extended evaluation run (`--n-cpu-moe 20`, no timing trials): **`12,010 MiB`** peak VRAM, `8,406 MiB` RSS, **`0.95 MiB`** (`999,424 B`) min free RAM.
  - `8,192` ctx allocated (`--n-cpu-moe 22`, `q8_0` KV `42.5 MiB`; `170p/32g` timing only): **`22.95 tok/s`** decode (`44.6 tok/s` prompt), `10,975 MiB` peak VRAM, `8,766 MiB` RSS, `636.0 MiB` min free RAM.
  - Synthetic `llama-bench` (`-ncmoe 20`): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).
- **Memory warning:** **16 GB host RAM is constrained** on desktop systems when running CPU MoE offload (`123.37 MiB` min free RAM on `160E` full eval; `0.95 MiB` min free RAM on `192E` extended eval). For `192E · Q3_K`, we advise **24–32 GB system RAM as an estimate**.

## Consolidated Diagnostic Benchmarks

| Benchmark | `112E · Q2_0` *(24.69B)* | **`160E · Q3_K`** *(33.15B)* | **`192E · Q3_K`** *(38.79B)* | `224E · MXFP4` *(44.43B)* |
|---|---:|---:|---:|---:|
| WikiText-2 PPL (510 tokens; 95.19B ref `5.58`) | 45.98 | **10.83** | **9.53** | 7.09 as candidate / 7.08 as reference |
| Matched ARC-50 (CPU / T4; 95.19B ref `46/50`) | — | **42/50 (84%)** *(ARC-250 prefix, CPU)* | 43/50 *(prefix, CPU)* / **44/50** *(ded. CPU)* | 44/50 (88%) *(T4)* |
| Matched ARC-50 (Reference RTX 3060 CUDA) | 12/50 (24%) | **42/50 (84%)** | **43/50 (86%)** | — |
| ARC-Challenge-250 (first 250 A–D, greedy grammar) | 72/250 (28.8%) *(CUDA)* | **201/250 (80.4%)** *(CPU)* | **212/250 (84.8%)** *(CPU)* | 225/250 (90.0%) *(T4)* |
| MMLU-114 (2/subject × 57, SHA-256 sample) | 34/114 (29.8%) *(CUDA)* | **69/114 (60.5%)** *(CPU)* | **69/114 (60.5%)** *(CPU)* | 82/114 (71.9%) *(T4)* |
| HellaSwag-200 (validation, SHA-256 sample) | 45/200 (22.5%) *(CUDA)* | **87/200 (43.5%)** *(CPU)* | **102/200 (51.0%)** *(CPU)* | 126/200 (63.0%) *(T4)* |
| Mock Tool Calling (`Tools-8`) | 0/8 (0%) *(CUDA)* | **8/8 (100%)** *(CUDA)* | **8/8 (100%)** *(CPU & CUDA)* | 8/8 (100%) *(T4)* |
| Unseen-Schema Mock Tools (`Tools-24`, CUDA) | — | **22/24 (91.7%)** | **24/24 (100.0%)** | — |
| Short Prompts (`Short-8` @ 512t) | 4/8 (50.0%) *(CUDA)* | **7/8** *(CUDA `cpu16`)* / 6/8 *(`cpu18`)* | 6/8 *(CPU)* / **7/8** *(CUDA)* | 7/8 *(T4)* |
| CRUXEval-50 @ 512t cap | 3/50 (6.0%) *(CUDA)* | 10/50 *(62.5% non-trunc, CPU)* | — *(not run at 512t cap)* | 19/50 *(73.1% non-trunc, T4)* |
| CRUXEval-50 @ 1024t cap (Reference CUDA) | — | **19/50 (38.0% / 65.5% non-trunc)** | **18/50 (36.0% / 62.1% non-trunc)** | — |

## Limits of the evidence

The repository includes a [separate ARC sample and a retrieval test with 95% of the context filled](https://github.com/saim-x/nemochonk-compression/blob/main/docs/reproduce.md#additional-evaluations). Neither contributes to the scores or timings above.

ARC, MMLU and HellaSwag used fixed samples and a grammar that forces a single A–D response. We inspected these samples during development. The unpruned reference was tested on ARC-50 and a short perplexity screen. These results cannot establish an overall percentage of model quality retained.

Both Q3_K models repeated reasoning until the token limit on a simple Spanish translation prompt. The 24 mock tool prompts used eight new function names and familiar formatting. No generated calls or code were executed. The vision check covered three synthetic images. The draft head accepted tokens on a repeated prompt, with no measured GPU speedup.

## Why 3-Bit `Q3_K` + CPU Offloading Instead of 2-Bit Full-VRAM?

![Breaking the 2-Bit Collapse Cliff](figures/card_1_pareto_frontier.png)

The upstream `95.19B` text architecture stores `90.19B` routed expert weights across `28 × 512` experts (`10.50 GiB` even at `1.0` bpw). Across our ablations, 2-bit routed-expert builds (`112E · Q2_0`, `224E · Q2_0`, `224E · IQ2_S`) degraded sharply on science reasoning (`24%–44%` ARC-50, `PPL 26.33–45.98`), and the full-VRAM `112E · Q2_0` build scored `0/8` on `Tools-8` (`224E · Q2_0` and `224E · IQ2_S` were not evaluated on `Tools-8`). Shifting pruned experts to **3-bit `Q3_K`** with `Q4_K_M` dense matrices and selective CPU MoE offloading recovers `80.4%–84.8%` ARC-250 and `91.7%–100%` unseen-schema mock `Tools-24` while running on a 12 GB consumer GPU.

## Related MoE Compression Releases

- **[`saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF)** — Loop-Aware Compression (`LA-REAP` & `LA-Quant`) for Inkling 2 Mini on 12 GB GPUs ([Code](https://github.com/saim-x/inkling-prune) · [Zenodo DOI: `10.5281/zenodo.25058774`](https://doi.org/10.5281/zenodo.25058774)).
- **[`saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF`](https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF)** — Running Alibaba's 56.4B Qwen4-35B-A3B MoE offline on a stock 2017 Samsung Galaxy S8 ([Code](https://github.com/saim-x/qwen4-35b-a3b-s8) · [Write-Up](https://saim-x.github.io/qwen4-35b-a3b-s8/blog/)).

## Citation

```bibtex
@software{saim2026nemochonk,
  title   = {nemochonk-compression: Expert Pruning and 3-Bit Compression for NemoChonk-Nano-95B on Consumer GPUs},
  author  = {Saim, Muhammad},
  year    = {2026},
  month   = dec,
  url     = {https://github.com/saim-x/nemochonk-compression},
  note    = {National University of Computer and Emerging Sciences (FAST NUCES). ORCID: 0009-0002-0077-6012. Models: https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF}
}
```

## License, Safety & Attribution

Attribution notice 2026 - Mistral. The [Mistral 5 Ecosystem Open-Weight License](https://github.com/saim-x/nemochonk-compression/blob/main/MODEL_LICENSE.md) (`LICENSE.md`) applies to all model weights and derivatives. These derivatives inherit upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`. Keep endpoints bound locally and review generated code or tool calls before execution.
