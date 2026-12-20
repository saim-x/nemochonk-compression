# `nemochonk-compression`

**Compressing and serving the 95B-parameter, 512-expert multimodal MoE (`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`) on consumer 12 GB+ GPUs with 16 GB+ system RAM — combining energy-weighted expert pruning, 3-bit `Q3_K` expert quantization, and selective CPU MoE offloading.**

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](LICENSE)
[![Model License](https://img.shields.io/badge/Model_License-Mistral_5_Ecosystem-10b981.svg)](MODEL_LICENSE.md)
[![HF GGUF Suite](https://img.shields.io/badge/HF_Weights-saimcodes%2FNemoChonk--GGUF-f59e0b.svg)](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF)

[Model weights](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF) · [Checksums](SHA256SUMS) · [Methods](docs/methods.md) · [Reproduce](docs/reproduce.md) · [Model Card](docs/model-card.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Raw results](results)

---

## Released Tiers

| Tier | Release Artifact | Size | Active / Total Experts | ARC-250 | Unseen `Tools-24` | Recommended Hardware |
|---|---|---:|---:|---:|---:|---|
| **`160E · Q3_K`** *(Recommended)* | `NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf` | **15.33 GB** | `10 / 160` | **80.4%** | **91.7%** (`22/24`) | **12 GB+ GPU + 16 GB+ RAM** (`27–30 tok/s` up to `16K` ctx) |
| **`192E · Q3_K`** *(High-Accuracy)* | `upgrades/160-to-192-v3.ncd` *(2.51 GB patch)* | **17.76 GB** | `10 / 192` | **84.8%** | **100.0%** (`24/24`) | **12 GB+ GPU + 16–32 GB RAM** (`23–25.5 tok/s` up to `8K` ctx) |
| **`224E · MXFP4`** *(Ceiling)* | `NemoChonk-224E-MXFP4-Q8_0-v2.gguf` | **26.33 GB** | `10 / 224` | **90.0%** | — | **24 GB GPU or 32 GB+ RAM** (`71.9%` MMLU, `63.0%` HellaSwag) |

All three tiers preserve `100%` (`8/8`) on the core structured tool-calling suite and keep all 10 active experts per token, all shared experts, and all Mamba/SSM layers intact. Optional companions (`mmproj-F16.gguf` vision projector and `mtp-MXFP4-Q8_0.gguf` speculative draft head) are hosted alongside the weights.

---

## Quickstart (Consumer 12 GB+ GPU)

### Windows x64

Requires Windows x64, PowerShell 7, Python 3.11+, an AVX2 CPU, and an NVIDIA driver compatible with CUDA 12.4+. Disk space needed: **~18 GB free** for `160E`, or **~38 GB free** during `192E` byte-exact delta reconstruction (`15.33 GB` base + `2.51 GB` patch + `17.76 GB` reconstructed file + safety margin).

```powershell
git clone https://github.com/saim-x/nemochonk-compression
Set-Location nemochonk-compression
python -m pip install requests huggingface-hub

# Recommended 12 GB+ GPU / 16 GB+ RAM tier (15.33 GB, --n-cpu-moe 16)
./start.ps1 -WorkDir .\nemochonk -Variant 160E

# Long-context 16K serving (auto-enables q8_0 KV cache)
./start.ps1 -WorkDir .\nemochonk -Variant 160E -Context 16384

# Higher-accuracy 192E tier (downloads only the 2.51 GB byte-exact upgrade patch on top of 160E)
./start.ps1 -WorkDir .\nemochonk -Variant 192E
```

### Linux x64

Build `llama-server` from pinned `llama.cpp` commit `c6a808e3c4b9dfd7f1691a891137490d6046c223` with `-DGGML_CUDA=ON` (see [docs/reproduce.md](docs/reproduce.md)), download `NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf` with `scripts/fetch.py`, and launch [scripts/serve_12gb.sh](scripts/serve_12gb.sh):

```bash
python scripts/fetch.py NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf ./models --manifest SHA256SUMS
CONTEXT=8192 bash scripts/serve_12gb.sh ./models/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf
```

The launcher binds strictly to `127.0.0.1:8080`, verifies every binary and GGUF file against [SHA256SUMS](SHA256SUMS), auto-enables `q8_0` KV cache (and bumps `192E` offload to `--n-cpu-moe 22`) above `2048` context, and disables RAM prompt caching and context checkpoints (`--cache-ram 0 --ctx-checkpoints 0`) to prevent host memory growth.

```powershell
$body = @{
    messages = @(@{ role = 'user'; content = 'What is 27 times 14? Reply with only the integer.' })
    temperature = 0
    max_tokens = 512
    chat_template_kwargs = @{ reasoning_effort = 'low' }
} | ConvertTo-Json -Depth 5
$reply = Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType application/json -Body $body
$reply.choices[0].message.content
```

---

## Benchmarks & Visuals

![Breaking the 2-Bit Collapse Cliff](docs/figures/card_1_pareto_frontier.png)

![NemoChonk-Nano-95B Compression Scorecard](docs/figures/card_2_downstream_recovery.png)

### Downstream Evaluation Summary

| Evaluation | `112E · Q2_0` *(2-bit baseline, 8.75 GB)* | **`160E · Q3_K`** *(15.33 GB)* | **`192E · Q3_K`** *(17.76 GB)* | `224E · MXFP4` *(Ceiling, 26.33 GB)* |
|---|---:|---:|---:|---:|
| **ARC-Challenge (n=250)** | [72/250 (28.8%)](results/arc112.json) *(CUDA)* | **[201/250 (80.4%)](results/v3/arc250_160_q3k_v3.json)** *(CPU)* | **[212/250 (84.8%)](results/v3/arc250_192_q3k_v3.json)** *(CPU)* | [225/250 (90.0%)](results/hybrid/extended224hi.json) *(T4)* |
| **Matched ARC-50 (Reference CUDA, ref 92%)** | [12/50 (24.0%)](results/arc112.json) | **[42/50 (84.0%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[43/50 (86.0%)](results/v3/rtx3060-192e-q3k-v3.json)** | — *(T4: 44/50)* |
| **MMLU (n=114, 2/subject)** | [34/114 (29.8%)](results/hybrid/breadth112.json) *(CUDA)* | **[69/114 (60.5%)](results/v3/breadth_160_q3k_v3.json)** *(CPU)* | **[69/114 (60.5%)](results/v3/breadth_192_q3k_v3.json)** *(CPU)* | [82/114 (71.9%)](results/hybrid/breadth224hi.json) *(T4)* |
| **HellaSwag (n=200)** | [45/200 (22.5%)](results/hybrid/breadth112.json) *(CUDA)* | **[87/200 (43.5%)](results/v3/breadth_160_q3k_v3.json)** *(CPU)* | **[102/200 (51.0%)](results/v3/breadth_192_q3k_v3.json)** *(CPU)* | [126/200 (63.0%)](results/hybrid/breadth224hi.json) *(T4)* |
| **Structured Tool Calling (`Tools-8`)** | [0/8 (0%)](results/tools112.json) *(CUDA)* | **[8/8 (100%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** *(CPU & CUDA)* | **[8/8 (100%)](results/v3/rtx3060-192e-q3k-v3.json)** *(CPU & CUDA)* | [8/8 (100%)](results/hybrid/probes224hi.json) *(T4)* |
| **Unseen-Schema Tool Calling (`Tools-24`, CUDA)** | — | **[22/24 (91.7%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[24/24 (100.0%)](results/v3/rtx3060-192e-q3k-v3-extended.json)** | — |
| **Short Instructions (`Short-8` @ 512t)** | [4/8 (50.0%)](results/long112.json) *(CUDA)* | **[7/8](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** *(CPU & CUDA `cpu-moe 16`)* | [6/8](results/v3/st_192_q3k_v3.json) *(CPU)* / **[7/8](results/v3/rtx3060-192e-q3k-v3.json)** *(CUDA)* | [7/8](results/hybrid/probes224hi.json) *(T4)* |
| **CRUXEval Code Tracing (n=50 @ 512t)** | [3/50 (6.0%)](results/crux112.json) *(CUDA)* | [10/50 (20.0% / 62.5% non-trunc)](results/v3/crux50_160_q3k_v3.json) *(CPU)* | 14/50 *(≤512t subset, CUDA)* | [19/50 (38.0% / 73.1% non-trunc)](results/hybrid/probes224hi.json) *(T4)* |
| **CRUXEval Code Tracing (n=50 @ 1024t, CUDA)** | — | **[19/50 (38.0% / 65.5% non-trunc)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[18/50 (36.0% / 62.1% non-trunc)](results/v3/rtx3060-192e-q3k-v3-extended.json)** | — |
| **Vision Smoke Check (`mmproj-F16`, n=3)** | — | **[3/3 (100%)](results/v3/vision_160_q3k_v3.json)** *(CPU)* | — | — |
| **MTP Companion (`mtp-MXFP4`)** | — | [Loads & accepts drafts](results/v3/mtp_160_q3k_v3.json) *(CPU compatibility check)* | — | — |

### Reference Consumer Testbed Telemetry (12 GB VRAM / 16 GB RAM Floor)

![Consumer 12 GB GPU + 16 GB RAM Serving Telemetry](docs/figures/card_4_rtx3060_memory_speed.png)

All serving measurements below were collected on our **12 GB VRAM / 16 GB RAM reference floor** (Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM; `-np 1 -fa on -lm none --fit off --cache-ram 0 --ctx-checkpoints 0`). GPUs with `16 GB+` VRAM or hosts with `24–32 GB` RAM can lower `--n-cpu-moe` for higher throughput. Each row reports the median of 3 warmed trials (`170` prompt tokens, `32` generated tokens):

| Tier & Profile | Context / KV | `--n-cpu-moe` | Prompt tok/s | Decode tok/s | Peak VRAM (incl. desktop) | Peak Server RSS | Min Free RAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **[`160E · Q3_K` (Recommended)](results/v3/rtx3060-160e-q3k-v3-cpu16.json)** | `2,048` / `f16` (`20 MiB`) | `16` | `61.9` | **`29.69`** | `11,230 MiB` *(1,058 MiB free)* | `5,949 MiB` | `1,207 MiB` *(0 B re-read)* |
| [`160E · Q3_K` (Extra VRAM headroom)](results/v3/rtx3060-160e-q3k-v3.json) | `2,048` / `f16` (`20 MiB`) | `18` | `58.2` | `28.35` | `10,943 MiB` *(1,345 MiB free)* | `6,361 MiB` | `843 MiB` *(0 B re-read)* |
| [`160E · Q3_K` (4K ctx)](results/v3/rtx3060-160e-ctx4096-q8kv.json) | `4,096` / `q8_0` (`21 MiB`) | `16` | `60.1` | **`28.10`** | `11,613 MiB` *(675 MiB free)* | `5,946 MiB` | `2,785 MiB` |
| [`160E · Q3_K` (8K ctx)](results/v3/rtx3060-160e-ctx8192-q8kv.json) | `8,192` / `q8_0` (`43 MiB`) | `16` | `60.1` | **`27.13`** | `11,632 MiB` *(656 MiB free)* | `5,914 MiB` | `3,139 MiB` |
| **[`160E · Q3_K` (16K ctx)](results/v3/rtx3060-160e-ctx16384-q8kv.json)** | `16,384` / `q8_0` (`85 MiB`) | `16` | `60.2` | **`27.02`** | `11,601 MiB` *(687 MiB free)* | `5,948 MiB` | `3,140 MiB` |
| **[`192E · Q3_K` (High-Acc 2K)](results/v3/rtx3060-192e-q3k-v3.json)** | `2,048` / `f16` (`20 MiB`) | `20` | `48.1` | **`25.50`** | `11,847 MiB` *(441 MiB free)* | `8,343 MiB` | `457 MiB` *(0 B re-read)* |
| [`192E · Q3_K` (High-Acc 8K)](results/v3/rtx3060-192e-cpu22-ctx8192-q8kv.json) | `8,192` / `q8_0` (`43 MiB`) | `22` | `44.6` | **`22.95`** | `10,975 MiB` *(1,313 MiB free)* | `8,766 MiB` | `636 MiB` |

- **Synthetic `llama-bench` (3 repeats, `-fa 1 -t 6 -lm none`):**
  - `160E · Q3_K` (`-ncmoe 16`, [bench160q3v3.json](results/v3/bench160q3v3.json)): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
  - `192E · Q3_K` (`-ncmoe 20`, [bench192q3v3.json](results/v3/bench192q3v3.json)): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).
- **Memory guidance:** Because NemoChonk is a hybrid Mamba/Attention architecture, `q8_0` KV buffers stay under `85 MiB` even at `16,384` context. `160E · Q3_K` (`5.9 GiB` RSS) runs comfortably alongside desktop apps on 16 GB RAM; `192E · Q3_K` (`8.3–8.8 GiB` RSS) fits a quiet 16 GB system and is effortless on `24–32 GB` RAM.

---

## Design Findings & What Didn't Work

Unlike smaller MoEs such as [Inkling-2-Mini](https://github.com/saim-x/inkling-prune) (`30B`, `128E`), **NemoChonk-Nano-95B** packs **90.19 billion routed expert weights** across **28 routed layers × 512 experts** (`768 × 4096` projections). Even at `1.0` bit per weight, routed experts alone exceed `10.5 GiB` before dense layers or KV cache. Here is what controlled ablations established:

1. **Why 2-bit expert compression (`Q2_0` / `IQ2_S`) breaks down:** Our initial full-VRAM attempt (`112E · Q2_0`, `8.75 GB`) reached `57.25 tok/s` natively on a 12 GB GPU with `41/41` GPU layers, but collapsed to `24%` ARC-50 (`28.8%` ARC-250) and `0/8` tools. Keeping twice as many experts in 2-bit (`224E · Q2_0` at `14.33 GB` and `224E · IQ2_S` at `15.88 GB`) still failed (`38%–44%` ARC-50, `PPL 26.3–27.7`). Even an unpruned `512E · Q2_0` control dropped to `66.3%` top-token agreement. Shifting routed experts to **3-bit `Q3_K`** with selective CPU MoE offloading broke this cliff immediately (`PPL 9.53–10.83`, `80.4%–84.8%` ARC-250, `100%` `Tools-8`).
2. **Dense `Q8_0 → Q4_K_M` is nearly free (`+0.024` nats KLD for `2.1 GB` saved):** Direct ablation on identical `160E · MXFP4` experts (`Q8_0` dense: `PPL 8.72`, `KLD 0.486` vs `Q4_K_M` dense: `PPL 9.01`, `KLD 0.510`) proved dense quantization costs almost nothing, freeing `2.1 GB` to preserve higher-precision routed experts.
3. **Multi-domain calibration & unseen-schema tool generalization:** Calibrating with [calibrate_v3.py](scripts/calibrate_v3.py) across ARC-train (excluding all 250 test IDs/stems), WikiText-train, Python traces, tool schemas, and multilingual pairs traded a tiny WikiText-2 PPL shift (`10.56 → 10.83` on `160E · Q3_K`) to recover `8/8` tool calling and `7/8` short instructions. Testing on an independent 24-prompt suite with completely unseen function names and boolean/float/int schemas (`Tools-24` in [capabilities.py](scripts/capabilities.py)) confirmed real generalization: **`22/24` (`91.7%`)** on `160E · Q3_K` and **`24/24` (`100%`)** on `192E · Q3_K`.
4. **Layer-aware boundary precision beats all-down `MXFP4`:** Early lexical blocks (`L3–L9`) and output blocks (`L36–L37`) exhibit much flatter routing (`52.6%–64.5%` coverage at `160E`) than the spiky semantic core (`L10–L34`, `79%–90%`). Protecting only those 8 boundary layers in lossless `MXFP4` (`16.14 GB`, `PPL 10.26`, `KLD 0.268`) outperformed keeping all 28 `ffn_down_exps` in `MXFP4` (`16.76 GB`, `PPL 10.30`, `KLD 0.283`) while saving `620 MB`.

![Layer-Aware MoE Sparsity Profile](docs/figures/card_3_layer_routing_entropy.png)

### Complete Screening Ablation Table (510-Token WikiText-2 & Matched ARC-50)

| Model / Ablation | Experts / Precision | File Size | Perplexity ↓ | KLD vs 224E ↓ | Matched ARC-50 ↑ | Short-8 ↑ | Tools-8 ↑ | Role |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 95B Reference | `512E` MXFP4 + Q8_0 | 53.38 GB | 5.58 | — | **46/50 (92%)** | — | — | Source reference |
| **`224E · MXFP4`** | `224E` MXFP4 + Q8_0 | **26.33 GB** | **7.08** | 0.000 | **44/50 (88%)** | **7/8** | **8/8** | **Released Ceiling** |
| `224E · Q3_K` | `224E` Q3_K + Q4_K_M | 20.19 GB | 8.46 | 0.120 | 42/50 (84%) | 7/8 | 8/8 | Ablation control |
| `160E · MXFP4` | `160E` MXFP4 + Q4_K_M | 18.19 GB | 9.00 | 0.198 | **45/50 (90%)** | 5/8 | 8/8 | Optional patch (`hi-to-160mx.ncd`) |
| **`192E · Q3_K`** | `192E` Q3_K + Q4_K_M | **17.76 GB** | **9.53** | **0.213** | **44/50** *(CPU)* | 6/8 *(CPU)* | **8/8** | **Released High-Acc (`160-to-192-v3.ncd`)** |
| `160E · Boundary MXFP4` | `160E` Boundary MXFP4 + Q3_K | 16.14 GB | 10.26 | 0.268 | 41/50 (82%) | 7/8 | 8/8 | Layer-aware ablation |
| `160E · Asym Down` | `160E` down=MXFP4, up=Q3_K | 16.76 GB | 10.30 | 0.283 | 41/50 (82%) | 7/8 | 8/8 | Ablation control |
| **`160E · Q3_K`** | `160E` Q3_K + Q4_K_M | **15.33 GB** | **10.83** | **0.304** | **42/50 (84%)** | **7/8** | **8/8** | **Released Recommended** |
| `128E · MXFP4` | `128E` MXFP4 + Q4_K_M | 15.18 GB | 11.10 | — | 44/50 (88%) | — | — | Same-size precision ablation |
| `224E · IQ2_S` | `224E` IQ2_S + Q4_K_M | 15.88 GB | 27.69 | — | 22/50 (44%) | — | — | Collapsed 2-bit baseline |
| `224E · Q2_0` | `224E` Q2_0 + Q4_K_M | 14.33 GB | 26.33 | — | 19/50 (38%) | 8/8 | — | Collapsed 2-bit baseline |
| `112E · Q2_0` | `112E` Q2_0 + Q4_K_M | 8.75 GB | 45.98 | — | 12/50 (24%) | 4/8 | 0/8 | Collapsed 2-bit full-VRAM baseline |

### Known Caveats & Failure Modes

- **Greedy `<think>` repetition loop on `'cat' → 'gato'`:** The single consistent `Short-8` failure across `160E · Q3_K` and `192E · Q3_K` is the Spanish translation prompt at `temperature=0`, where a degraded lexical lookup traps `<think>` in a self-doubt loop (`"cat" no, "cat" = "cat" no...`) until exhausting the 512-token cap ([rtx3060-160e-q3k-v3-cpu16-full.json](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)).
- **CPU vs. CUDA tie-breaking:** Minor deterministic variance exists between CPU and CUDA backends (`192E · Q3_K` scores `44/50` ARC-50 & `6/8` Short on CPU vs. `43/50` & `7/8` on CUDA; `160E · Q3_K` scores `7/8` Short at `--cpu-moe 16` vs. `6/8` at `--cpu-moe 18`). Both are reported explicitly without mixing runs.
- **Scope limits:** `WikiText-2` (`510` tokens), `MMLU-114`, `HellaSwag-200`, `Tools-8/24`, and `Vision-3` are diagnostic slices rather than full-leaderboard replacements. The `mtp-MXFP4-Q8_0.gguf` check confirms CPU load-and-accept compatibility on a repeated prompt and is not a real-world GPU speedup benchmark. See [docs/methods.md](docs/methods.md) for full caveats.

---

## Reproducibility, License & Attribution

1. Pinned source checkpoint and `llama.cpp` revision (`c6a808e3c4b9dfd7f1691a891137490d6046c223`): [configs/source.json](configs/source.json).
2. Bit-exact rebuild instructions (fast path from `224E · MXFP4 + imatrix_224_v3.gguf` or full rebuild from the 95B source shards): [docs/reproduce.md](docs/reproduce.md).
3. Verify all 27 automated unit & repository-integrity tests (`python -m unittest discover -s tests -v`) and regenerate all 4 editorial figures (`python scripts/make_figures.py`).

- **Code license:** [Apache 2.0](LICENSE) for all compression scripts, launchers, and benchmark tooling.
- **Model license:** [Mistral 5 Ecosystem Open-Weight License](MODEL_LICENSE.md) for all model weights and derivatives. **Attribution notice 2026 - Mistral.**
- **Security & Citation:** See [SECURITY.md](SECURITY.md) and [CITATION.cff](CITATION.cff). Derived weights inherit upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`; keep endpoints local and review generated code/tool calls before execution.
