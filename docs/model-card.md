---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
base_model_relation: quantized
tags:
  - gguf
  - moe
  - nemochonk
  - layer-aware-quantization
  - expert-pruning
---

# NemoChonk-Nano-95B-A7B-Uncensored · RTX 3060 12 GB + CPU Offload GGUF Suite

Hybrid expert pruning and 3-bit / MXFP4 GGUF derivatives of [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) by Muhammad Saim. Designed to run the 95B-parameter, 512-expert multimodal MoE on consumer **RTX 3060 12 GB + 16 GB RAM** hardware with CPU offloading while preserving **100% `Tools-8` (`8/8`)**, **91.7%–100% unseen-schema `Tools-24` (`22/24–24/24`)**, **80.4%–90.0% ARC-Challenge-250**, **60.5%–71.9% MMLU**, **3/3 vision smoke check (`160E-v3`)**, and **27.0–29.7 tok/s** up to **16K context**.

[Source, figures & benchmarks](https://github.com/saim-x/nemochonk-compression) · [Parent weights](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) · [SHA-256 checksums](https://github.com/saim-x/nemochonk-compression/blob/main/SHA256SUMS) · [Model license](https://github.com/saim-x/nemochonk-compression/blob/main/MODEL_LICENSE.md)

## Choose a File

| File | Size | Experts / Precision | ARC-250 | Tools-8 / Tools-24 | Purpose |
|---|---:|---|---:|---:|---|
| **`NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf`** | **15.33 GB** | `160E` Q3_K + Q4_K_M | **201/250 (80.4%)** | **8/8** / **22/24 (91.7%)** | **Recommended for RTX 3060 12 GB + 16 GB RAM (`--n-cpu-moe 16`, `29.7 tok/s`, `27.0 tok/s` @ 16K)** |
| **`upgrades/160-to-192-v3.ncd`** | **2.51 GB** | Byte-exact delta `160E → 192E-v3` | **212/250 (84.8%)** | **8/8** / **24/24 (100%)** | Reconstructs `NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf` (`17.76 GB`, `--n-cpu-moe 20/22`, `25.5 tok/s`; quiet 16 GB or 24–32 GB RAM) |
| `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` | 26.33 GB | `224E` MXFP4 + Q8_0 | **225/250 (90.0%)** | **8/8** / — | Quality ceiling (`71.9%` MMLU, `63.0%` HellaSwag; 32+ GB RAM) |
| `upgrades/hi-to-160mx.ncd` | 3.20 GB | Delta `224E → 160E MXFP4` | 45/50 *(ARC-50)* | **8/8** / — | Optional patch reconstructing `160E-MXFP4-Q4_K_M-v2` (`18.19 GB`) |
| `mmproj-F16.gguf` | 3.34 GB | F16 vision projector | — | — | Optional multimodal vision companion (`3/3` color smoke test on `160E-Q3_K-v3`) |
| `mtp-MXFP4-Q8_0.gguf` | 3.53 GB | MXFP4/Q8_0 MTP head | — | — | Optional speculative draft head (CPU compatibility smoke check only; not RTX 3060 speedup-benchmarked) |
| `calibration/imatrix_224_v3.gguf` | 0.25 GB | Multi-domain v3 imatrix | — | — | Reproducible calibration statistics for pruning & quantization |

*Note: `NemoChonk-160E-LAMix-Q4_K_M-v3.gguf` (`16.14 GB`) is deferred from Hub upload for now; its full ablation measurements are checked into the GitHub repository. Legacy v0.1 Q2_0 files (`112E-Q2_0`, `224E-Q2_0`) were removed from the Hub and superseded by the `v3` builds above.*

## Run (`llama.cpp` commit `c6a808e3`)

Use the [Windows/Linux quickstart launchers](https://github.com/saim-x/nemochonk-compression#quickstart) or build [this pinned llama.cpp commit](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223) with CUDA:

```bash
llama-server \
  -m NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  -ngl 99 --n-cpu-moe 16 --fit off -lm none \
  -c 8192 --cache-type-k q8_0 --cache-type-v q8_0 \
  -np 1 -fa on -b 256 -ub 128 \
  --jinja --cache-ram 0 --ctx-checkpoints 0 \
  --host 127.0.0.1 --port 8080
```

## Measured Windows RTX 3060 12 GB + 16 GB RAM Telemetry

Measured natively on Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM (`-np 1 -fa on -lm none --fit off --cache-ram 0 --ctx-checkpoints 0`):

- **`160E-Q3_K-v3` (`--n-cpu-moe 16`, `2,048` ctx, recommended):** **`29.69 tok/s`** median decode (`61.9 tok/s` prompt), **`11,230 / 12,288 MiB`** peak VRAM (`1,058 MiB` free), **`5,949 MiB`** peak RSS (`1,207 MiB` RAM free, `0 B` post-load server re-reads). Native CUDA parity: **`42/50` (84.0%) ARC-50**, **`8/8` Tools-8**, **`22/24` (91.7%) unseen Tools-24**, **`7/8` Short-8**, and **`19/50` (38.0% / 65.5% non-trunc) CRUXEval-50 @ 1024t**. `llama-bench` (`-ncmoe 16`): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
- **`160E-Q3_K-v3` (`--n-cpu-moe 16`, longer contexts with `q8_0` KV):**
  - `4,096` ctx (`21.3 MiB` KV): **`28.10 tok/s`**, peak VRAM `11,613 MiB`, RSS `5,946 MiB` (`2,785 MiB` free RAM).
  - `8,192` ctx (`42.5 MiB` KV): **`27.13 tok/s`**, peak VRAM `11,632 MiB`, RSS `5,914 MiB` (`3,139 MiB` free RAM).
  - `16,384` ctx (`85.0 MiB` KV): **`27.02 tok/s`**, peak VRAM `11,601 MiB`, RSS `5,948 MiB` (`3,140 MiB` free RAM).
- **`160E-Q3_K-v3` (`--n-cpu-moe 18`, `2,048` ctx, extra VRAM headroom):** **`28.35 tok/s`** decode, **`10,943 MiB`** peak VRAM (`1,345 MiB` free), **`6,361 MiB`** RSS; native CUDA **`42/50` ARC-50**, **`8/8` Tools-8**, `6/8` Short-8.
- **`192E-Q3_K-v3` (`--n-cpu-moe 20`, `2,048` ctx):** **`25.50 tok/s`** decode (`48.1 tok/s` prompt), **`11,847 MiB`** peak VRAM (`441 MiB` free incl. `1,596 MiB` desktop), **`8,343 MiB`** RSS (`457 MiB` min free RAM, `0 B` server re-reads). Native CUDA: **`43/50` (86.0%) ARC-50**, **`8/8` Tools-8**, **`24/24` (100%) unseen Tools-24**, **`7/8` Short-8**, and **`18/50` (36.0% / 62.1% non-trunc) CRUXEval-50 @ 1024t**. `llama-bench` (`-ncmoe 20`): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).
- **`192E-Q3_K-v3` (`--n-cpu-moe 22`, `8,192` ctx, `q8_0` KV):** **`22.95 tok/s`** decode (`44.6 tok/s` prompt), **`10,975 MiB`** peak VRAM (`1,313 MiB` free), **`8,766 MiB`** RSS (`636 MiB` min free RAM).

## Verified Benchmarks

| Benchmark | `112E-Q2_0` (v0.1) | **`160E-Q3_K-v3` (15.33 GB)** | **`192E-Q3_K-v3` (17.76 GB)** | `224E-MXFP4-Q8_0` (26.33 GB) |
|---|---:|---:|---:|---:|
| WikiText-2 PPL (510 tokens, ref `5.58`) | 45.98 | **10.83** | **9.53** | 7.08 |
| Matched ARC-50 (Colab CPU / T4; ref `46/50`) | 12/50 *(CUDA)* | **42/50 (84%)** *(CPU)* | **44/50 (88%)** *(CPU)* | 44/50 (88%) *(T4)* |
| Matched ARC-50 (Native RTX 3060 CUDA) | 12/50 (24%) | **42/50 (84%)** | **43/50 (86%)** | — |
| Full ARC-Challenge-250 | 72/250 (28.8%) | **201/250 (80.4%)** *(CPU)* | **212/250 (84.8%)** *(CPU)* | 225/250 (90.0%) *(T4)* |
| MMLU-114 (2 per subject) | 34/114 (29.8%) | **69/114 (60.5%)** *(CPU)* | **69/114 (60.5%)** *(CPU)* | 82/114 (71.9%) *(T4)* |
| HellaSwag-200 | 45/200 (22.5%) | **87/200 (43.5%)** *(CPU)* | **102/200 (51.0%)** *(CPU)* | 126/200 (63.0%) *(T4)* |
| Structured Tool Calling (`Tools-8`) | 0/8 (0%) | **8/8 (100%)** *(CPU & CUDA)* | **8/8 (100%)** *(CPU & CUDA)* | 8/8 (100%) *(T4)* |
| Unseen-Schema Tool Calling (`Tools-24`, RTX 3060 CUDA) | — | **22/24 (91.7%)** | **24/24 (100.0%)** | — |
| Short Instructions (`Short-8` @ 512t) | 4/8 (50.0%) | **7/8** *(CPU & CUDA `cpu-moe 16`)* | 6/8 *(CPU)* / **7/8** *(CUDA)* | 7/8 *(T4)* |
| CRUXEval-50 @ 512t | 3/50 (6.0%) | 10/50 *(62.5% non-trunc, CPU)* | 14/50 *(≤512t subset, CUDA)* | 19/50 *(73.1% non-trunc, T4)* |
| CRUXEval-50 @ 1024t (RTX 3060 CUDA) | — | **19/50 (38.0% / 65.5% non-trunc)** | **18/50 (36.0% / 62.1% non-trunc)** | — |
| Vision Smoke Check (`mmproj-F16`, n=3) | — | **3/3 (100%)** *(CPU)* | — | — *(not tested)* |
| MTP Compatibility Smoke Check (`mtp-MXFP4`) | — | Loads & accepts drafts *(CPU smoke test)* | — | — *(not tested)* |

## License, Safety & Attribution

Attribution notice 2026 - Mistral. The Mistral 5 Ecosystem Open-Weight License applies to all model weights and derivatives. This model inherits upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`. Keep endpoints local and verify generated code or tool calls before execution.
