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

Hybrid expert pruning and layer-aware 3-bit / MXFP4 GGUF derivatives of [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) by Muhammad Saim. Designed to run the 95B-parameter, 512-expert multimodal MoE on consumer **RTX 3060 12 GB + 16 GB RAM** hardware with CPU offloading while preserving **100% tool calling (`8/8`)**, **80.4%–90.0% ARC-Challenge-250**, **60.5%–71.9% MMLU**, **3/3 vision**, and **20/20 (100%) MTP speculative draft acceptance**.

[Source, figures & benchmarks](https://github.com/saim-x/nemochonk-compression) · [Parent weights](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) · [SHA-256 checksums](SHA256SUMS) · [Model license](LICENSE.md)

## Choose a File

| File | Size | Experts / Precision | ARC-250 | Tools-8 | Purpose |
|---|---:|---|---:|---:|---|
| **`NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf`** | **15.33 GB** | `160E` Q3_K + Q4_K_M | **201/250 (80.4%)** | **8/8 (100%)** | **Recommended for RTX 3060 12 GB + 16 GB RAM (`--n-cpu-moe 16`, `29.7 tok/s`)** |
| **`upgrades/160-to-192-v3.ncd`** | **2.51 GB** | Byte-exact delta `160E → 192E-v3` | **212/250 (84.8%)** | **8/8 (100%)** | Reconstructs `NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf` (`17.76 GB`, `--n-cpu-moe 20`, `25.5 tok/s`) |
| `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` | 26.33 GB | `224E` MXFP4 + Q8_0 | **225/250 (90.0%)** | **8/8 (100%)** | Quality ceiling (`71.9%` MMLU, `63.0%` HellaSwag) |
| `upgrades/hi-to-160mx.ncd` | 3.20 GB | Delta `224E → 160E MXFP4` | 45/50 *(matched)* | **8/8 (100%)** | Optional patch reconstructing `160E-MXFP4-Q4_K_M-v2` (18.19 GB) |
| `mmproj-F16.gguf` | 3.34 GB | F16 vision projector | — | — | Optional multimodal vision companion (`3/3` verified on `160E-Q3_K-v3`) |
| `mtp-MXFP4-Q8_0.gguf` | 3.53 GB | MXFP4/Q8_0 MTP head | — | — | Optional speculative decoding draft head (`20/20 = 100%` accepted on `160E-Q3_K-v3`) |
| `calibration/imatrix_224_v3.gguf` | 0.25 GB | Multi-domain v3 imatrix | — | — | Reproducible calibration statistics for pruning & quantization |

*Note: `NemoChonk-160E-LAMix-Q4_K_M-v3.gguf` (`16.14 GB`) is deferred from Hub upload for now while the repository remains private; its full ablation measurements are checked into the GitHub repository. Legacy v0.1 Q2_0 files (`112E-Q2_0`, `224E-Q2_0`) were removed from the Hub and superseded by the `v3` builds above.*

## Run (`llama.cpp` commit `c6a808e3`)

Use the [Windows quickstart launcher](https://github.com/saim-x/nemochonk-compression#quickstart-windows-x64--rtx-3060-12-gb--16-gb-ram) or build [this pinned llama.cpp commit](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223) with CUDA:

```bash
llama-server \
  -m NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf \
  -ngl 99 --n-cpu-moe 16 --fit off -lm none \
  -c 2048 -np 1 -fa on -b 256 -ub 128 \
  --jinja --cache-ram 0 --ctx-checkpoints 0 \
  --host 127.0.0.1 --port 8080
```

## Measured Windows RTX 3060 12 GB + 16 GB RAM Telemetry

Measured natively on Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM (`-c 2048 -np 1 -fa on -lm none --fit off`):

- **`160E-Q3_K-v3` (`--n-cpu-moe 16`, recommended):** **`29.69 tok/s`** median decode (`61.9 tok/s` prompt), **`11,230 / 12,288 MiB`** peak VRAM (`1,058 MiB` headroom), **`5,949 MiB`** peak server RSS (`1,207 MiB` RAM free, zero server re-reads), **`7/8`** short instructions. `llama-bench` (`-ncmoe 16`): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
- **`160E-Q3_K-v3` (`--n-cpu-moe 18`, extra VRAM headroom):** **`28.35 tok/s`** median decode (`58.2 tok/s` prompt), **`10,943 / 12,288 MiB`** peak VRAM (`1,345 MiB` headroom), **`6,361 MiB`** peak server RSS, native CUDA **`42/50` ARC-50** and **`8/8` (100%) Tool Calling**.
- **`192E-Q3_K-v3` (`--n-cpu-moe 20`, higher accuracy):** **`25.50 tok/s`** median decode (`48.1 tok/s` prompt), **`11,847 / 12,288 MiB`** peak VRAM (`441 MiB` headroom incl. `1,596 MiB` desktop), **`8,343 MiB`** peak server RSS (`457 MiB` min free RAM, zero server re-reads; `CUDA0 = 9,555.85 MiB`, `CUDA_Host = 7,362.00 MiB`), native CUDA **`43/50` (86.0%) ARC-50**, **`8/8` (100%) Tool Calling**, and **`7/8`** short instructions. `llama-bench` (`-ncmoe 20`): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).

## Verified Benchmarks

| Benchmark | `112E-Q2_0` (v0.1) | **`160E-Q3_K-v3` (15.33 GB)** | **`192E-Q3_K-v3` (17.76 GB)** | `224E-MXFP4-Q8_0` (26.33 GB) |
|---|---:|---:|---:|---:|
| WikiText-2 PPL (510 tokens, ref `5.58`) | 45.98 | **10.83** | **9.53** | 7.08 |
| Matched ARC-Challenge-50 (ref `46/50`) | 12/50 (24%) | **42/50 (84%)** | **44/50 (88%)** | 44/50 (88%) |
| Full ARC-Challenge-250 | 72/250 (28.8%) | **201/250 (80.4%)** | **212/250 (84.8%)** | 225/250 (90.0%) |
| MMLU-114 (2 per subject) | 34/114 (29.8%) | **69/114 (60.5%)** | **69/114 (60.5%)** | 82/114 (71.9%) |
| HellaSwag-200 | 45/200 (22.5%) | **87/200 (43.5%)** | **102/200 (51.0%)** | 126/200 (63.0%) |
| Structured Tool Calling (8 tasks) | 0/8 (0%) | **8/8 (100%)** | **8/8 (100%)** | 8/8 (100%) |
| Short Instructions (8 tasks @ 512t) | 4/8 (50.0%) | **7/8 (87.5%)** | **7/8 (87.5% CUDA)** | 7/8 (87.5%) |
| CRUXEval Code Tracing (50 @ 512t) | 3/50 (6.0%) | **10/50 (62.5% non-trunc)** | — | 19/50 (73.1% non-trunc) |
| Vision (`mmproj-F16.gguf`) | — | **3/3 (100%)** | — | 3/3 (100%) |
| MTP Draft Acceptance (`mtp-MXFP4`) | — | **20/20 (100%)** | — | 19/20 (95%) |

## License, Safety & Attribution

Attribution notice 2026 - Mistral. The Mistral 5 Ecosystem Open-Weight License applies to all model weights and derivatives. This model inherits upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`. Keep endpoints local and verify generated code or tool calls before execution.
