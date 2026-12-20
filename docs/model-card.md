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
  - expert-pruning
  - cpu-offloading
---

# NemoChonk-Nano-95B-A7B-Uncensored · Consumer 12 GB+ GPU GGUF Suite

Compressed GGUF derivatives of [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) by Muhammad Saim. Designed to serve the 95B-parameter, 512-expert multimodal MoE on **consumer 12 GB+ GPUs with 16 GB+ system RAM** via energy-weighted expert pruning, 3-bit `Q3_K` expert quantization, and selective CPU MoE offloading — preserving **`100%` `Tools-8` (`8/8`)**, **`91.7%–100%` unseen-schema `Tools-24` (`22/24–24/24`)**, **`80.4%–90.0%` ARC-Challenge-250**, **`60.5%–71.9%` MMLU**, and **`27–30 tok/s`** up to **`16K` context** on a 12 GB GPU reference testbed.

[Code, figures & benchmarks](https://github.com/saim-x/nemochonk-compression) · [Parent weights](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) · [SHA-256 checksums](https://github.com/saim-x/nemochonk-compression/blob/main/SHA256SUMS) · [Model license](https://github.com/saim-x/nemochonk-compression/blob/main/MODEL_LICENSE.md)

![NemoChonk-Nano-95B Compression Scorecard](figures/card_2_downstream_recovery.png)

## Choose a File

| Tier / Artifact | File | Size | ARC-250 | `Tools-8` / Unseen `Tools-24` | Recommended Hardware |
|---|---|---:|---:|---:|---|
| **`160E · Q3_K`** *(Recommended)* | `NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf` | **15.33 GB** | **80.4%** | **8/8** / **22/24 (91.7%)** | **12 GB+ GPU + 16 GB+ RAM** (`--n-cpu-moe 16`, `27–30 tok/s`) |
| **`192E · Q3_K`** *(High-Accuracy)* | `upgrades/160-to-192-v3.ncd` | **2.51 GB** *(patch)* | **84.8%** | **8/8** / **24/24 (100%)** | Reconstructs `192E · Q3_K` (`17.76 GB`, `--n-cpu-moe 20/22`, quiet 16 GB or 24–32 GB RAM) |
| **`224E · MXFP4`** *(Ceiling)* | `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` | **26.33 GB** | **90.0%** | **8/8** / — | **24 GB GPU or 32 GB+ RAM** (`71.9%` MMLU, `63.0%` HellaSwag) |
| `160E · MXFP4` *(Optional patch)* | `upgrades/hi-to-160mx.ncd` | 3.20 GB *(patch)* | 45/50 *(ARC-50)* | **8/8** / — | Reconstructs `NemoChonk-160E-MXFP4-Q4_K_M-v2.gguf` (`18.19 GB`) from `224E · MXFP4` |
| Vision Projector | `mmproj-F16.gguf` | 3.34 GB | — | — | Optional multimodal vision companion (`3/3` color smoke check on `160E · Q3_K`) |
| MTP Draft Head | `mtp-MXFP4-Q8_0.gguf` | 3.53 GB | — | — | Optional speculative draft head (CPU compatibility smoke check only) |
| Calibration Matrix | `calibration/imatrix_224_v3.gguf` | 0.25 GB | — | — | Reproducible multi-domain importance matrix for pruning & quantization |

## Quickstart (`llama.cpp` commit `c6a808e3`)

Use the [Windows (`start.ps1`) or Linux (`scripts/serve_12gb.sh`) quickstart launchers](https://github.com/saim-x/nemochonk-compression#quickstart-consumer-12-gb-gpu), or run `llama-server` built from [pinned commit `c6a808e3`](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223) with CUDA:

```bash
llama-server \
  -m NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  -ngl 99 --n-cpu-moe 16 --fit off -lm none \
  -c 8192 --cache-type-k q8_0 --cache-type-v q8_0 \
  -np 1 -fa on -b 256 -ub 128 \
  --jinja --cache-ram 0 --ctx-checkpoints 0 \
  --host 127.0.0.1 --port 8080
```

## Reference Consumer Testbed Telemetry (12 GB VRAM / 16 GB RAM Floor)

![Consumer 12 GB GPU + 16 GB RAM Serving Telemetry](figures/card_4_rtx3060_memory_speed.png)

Measured on Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM (`-np 1 -fa on -lm none --fit off --cache-ram 0 --ctx-checkpoints 0`; zero post-load server file re-reads; GPUs with more VRAM or hosts with more RAM can reduce `--n-cpu-moe` for higher speed):

- **`160E · Q3_K` (`--n-cpu-moe 16`, recommended):**
  - `2,048` ctx (`f16` KV, `20 MiB`): **`29.69 tok/s`** median decode (`61.9 tok/s` prompt), `11,230 MiB` peak VRAM (`1,058 MiB` free), `5,949 MiB` peak RSS (`1,207 MiB` free RAM). `llama-bench` (`-ncmoe 16`): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
  - `4,096` / `8,192` / `16,384` ctx (`q8_0` KV, `21–85 MiB`): **`28.10` / `27.13` / `27.02 tok/s`** decode, `11,601–11,632 MiB` peak VRAM, `5,914–5,948 MiB` RSS (`2.8–3.1 GiB` free RAM).
  - Extra VRAM margin (`--n-cpu-moe 18`, `2K` ctx): **`28.35 tok/s`**, `10,943 MiB` peak VRAM (`1,345 MiB` free), `6,361 MiB` RSS.
- **`192E · Q3_K` (`--n-cpu-moe 20 / 22`, higher accuracy):**
  - `2,048` ctx (`--n-cpu-moe 20`): **`25.50 tok/s`** decode (`48.1 tok/s` prompt), `11,847 MiB` peak VRAM (`441 MiB` free), `8,343 MiB` RSS (`457 MiB` min free RAM). `llama-bench` (`-ncmoe 20`): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).
  - `8,192` ctx (`--n-cpu-moe 22`, `q8_0` KV): **`22.95 tok/s`** decode (`44.6 tok/s` prompt), `10,975 MiB` peak VRAM (`1,313 MiB` free), `8,766 MiB` RSS (`636 MiB` min free RAM).

## Consolidated Benchmarks

| Benchmark | `112E · Q2_0` *(2-bit baseline)* | **`160E · Q3_K`** *(15.33 GB)* | **`192E · Q3_K`** *(17.76 GB)* | `224E · MXFP4` *(26.33 GB)* |
|---|---:|---:|---:|---:|
| WikiText-2 PPL (510 tokens, 95B ref `5.58`) | 45.98 | **10.83** | **9.53** | 7.08 |
| Matched ARC-50 (CPU / T4; 95B ref `46/50`) | 12/50 *(CUDA)* | **42/50 (84%)** *(CPU)* | **44/50 (88%)** *(CPU)* | 44/50 (88%) *(T4)* |
| Matched ARC-50 (Reference CUDA) | 12/50 (24%) | **42/50 (84%)** | **43/50 (86%)** | — |
| Full ARC-Challenge-250 | 72/250 (28.8%) | **201/250 (80.4%)** *(CPU)* | **212/250 (84.8%)** *(CPU)* | 225/250 (90.0%) *(T4)* |
| MMLU-114 (2 per subject) | 34/114 (29.8%) | **69/114 (60.5%)** *(CPU)* | **69/114 (60.5%)** *(CPU)* | 82/114 (71.9%) *(T4)* |
| HellaSwag-200 | 45/200 (22.5%) | **87/200 (43.5%)** *(CPU)* | **102/200 (51.0%)** *(CPU)* | 126/200 (63.0%) *(T4)* |
| Structured Tool Calling (`Tools-8`) | 0/8 (0%) | **8/8 (100%)** *(CPU & CUDA)* | **8/8 (100%)** *(CPU & CUDA)* | 8/8 (100%) *(T4)* |
| Unseen-Schema Tool Calling (`Tools-24`, CUDA) | — | **22/24 (91.7%)** | **24/24 (100.0%)** | — |
| Short Instructions (`Short-8` @ 512t) | 4/8 (50.0%) | **7/8** *(CPU & CUDA `cpu-moe 16`)* | 6/8 *(CPU)* / **7/8** *(CUDA)* | 7/8 *(T4)* |
| CRUXEval-50 @ 512t | 3/50 (6.0%) | 10/50 *(62.5% non-trunc, CPU)* | 14/50 *(≤512t subset, CUDA)* | 19/50 *(73.1% non-trunc, T4)* |
| CRUXEval-50 @ 1024t (Reference CUDA) | — | **19/50 (38.0% / 65.5% non-trunc)** | **18/50 (36.0% / 62.1% non-trunc)** | — |

## Why 3-Bit `Q3_K` + CPU Offloading Instead of 2-Bit Full-VRAM?

![Breaking the 2-Bit Collapse Cliff](figures/card_1_pareto_frontier.png)

NemoChonk-Nano-95B stores `90.19B` routed expert weights across `28 × 512` experts (`>10.5 GiB` even at `1.0` bpw). Controlled ablations showed that 2-bit expert builds (`112E · Q2_0`, `224E · Q2_0`, `224E · IQ2_S`) collapse near random chance on science reasoning (`24%–44%` ARC-50) and fail structured tool calling (`0/8`). Quantizing dense layers to `Q4_K_M` (`+0.024` nats KLD for `2.1 GB` saved) and moving routed experts to **3-bit `Q3_K`** with selective CPU MoE offloading recovers `80.4%–84.8%` ARC-250 and `91.7%–100%` unseen-schema tool calling while sustaining `23–30 tok/s` on a consumer 12 GB GPU + 16 GB RAM host.

## License, Safety & Attribution

Attribution notice 2026 - Mistral. The Mistral 5 Ecosystem Open-Weight License applies to all model weights and derivatives. This model inherits upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`. Keep endpoints local and verify generated code or tool calls before execution.
