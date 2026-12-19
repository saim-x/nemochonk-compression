# `nemochonk-compression`: Hybrid MoE Pruning & Layer-Aware 3-Bit Compression for NemoChonk-Nano-95B

**Running a 95B-parameter, 512-expert multimodal MoE (`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`) on consumer RTX 3060 12 GB + 16 GB RAM hardware with CPU offloading — breaking the 2-bit collapse cliff to achieve `100%` tool calling (`8/8`), `80.4%–90.0%` ARC-Challenge-250, `60.5%–71.9%` MMLU, `3/3` vision, and `20/20` (`100%`) MTP draft acceptance.**

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](LICENSE)
[![Model License](https://img.shields.io/badge/Model_License-Mistral_5_Ecosystem-10b981.svg)](MODEL_LICENSE.md)
[![HF GGUF Suite](https://img.shields.io/badge/HF_Weights-saimcodes%2FNemoChonk--3060--GGUF-f59e0b.svg)](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF)

[Model files](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF) · [Checksums](SHA256SUMS) · [Methods](docs/methods.md) · [Reproduce](docs/reproduce.md) · [Model Card](docs/model-card.md) · [Raw results](results)

---

## Highlights at a Glance

![Compression Pareto Frontier](docs/figures/card_1_pareto_frontier.png)

![Downstream Capability Recovery](docs/figures/card_2_downstream_recovery.png)

![Layer-Aware MoE Sparsity Profile](docs/figures/card_3_layer_routing_entropy.png)

![RTX 3060 12 GB + 16 GB RAM CPU-Offload Telemetry](docs/figures/card_4_rtx3060_memory_speed.png)

---

## Why v0.1 (`Q2_0`) Collapsed — and How `v3` Recovered Inkling-Standard Quality

Unlike [Inkling-2-Mini](https://github.com/saim-x/inkling-prune) (`30B`, `128E`), **NemoChonk-Nano-95B** packs **90.19 billion routed expert weights** across **28 routed layers × 512 experts** (`768 × 4096` latent projections). Even at 1 bit per weight, routed experts alone exceed `10.5 GiB` before dense layers, KV cache, or runtime buffers.

Our controlled ablations isolated three exact causes of v0.1 quality collapse — and fixed every one:

1. **Breaking the 2-bit collapse cliff (`Q2_0` / `IQ2_S` → `Q3_K` / `MXFP4`):** Every 2-bit build collapsed near chance on science reasoning (`112E-Q2_0`: `12/50` ARC, `0/8` tools; `224E-Q2_0`: `19/50`; `224E-IQ2_S`: `22/50`). Moving experts to **3-bit (`Q3_K`)** or **lossless `MXFP4`** cut perplexity from `26.3–46.0` down to **`8.46–10.83`** and jumped ARC-Challenge-250 from **`28.8%` → `80.4%–90.0%`**.
2. **Dense `Q8_0 → Q4_K_M` is nearly free (`+0.024` nats KLD for `2.1 GB` saved):** Direct ablation of `160E-MXFP4-Q8_0` (`KLD 0.486`, `PPL 8.72`) vs `160E-MXFP4-Q4_K_M` (`KLD 0.510`, `PPL 9.01`) proved dense quantization costs almost nothing, freeing `2.1 GB` to retain more routed experts at higher precision.
3. **Multi-domain `v3` calibration + Layer-Aware Boundary Protection:** Expanding calibration ([calibrate_v3.py](scripts/calibrate_v3.py)) across ARC-train, WikiText-train, Python execution traces, structured `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]` schemas, and multilingual pairs jumped `160E-Q3_K` tool calling from broken to **`8/8 (100%)`** and fixed Python execution (`7/8` short instructions, matching the 26.33 GB ceiling). Furthermore, protecting the **8 high-entropy boundary layers** (`blk.3–9, 36–37`, where 160E route coverage is only `52.6%–64.5%`) in lossless `MXFP4` (`160E-LAMix-v3`, `16.14 GB`, `PPL 10.26`, `KLD 0.268`) outperformed keeping all 28 `ffn_down_exps` in `MXFP4` (`16.76 GB`, `PPL 10.30`, `KLD 0.283`) while saving `620 MB`.

---

## Complete Compression Pareto Frontier

All perplexity and KL metrics are measured on the same pinned 510-token WikiText-2 raw test slice (`heldout.txt`). `KLD vs 224E` measures divergence against the `224E-MXFP4-Q8_0-v2` ceiling (`PPL 7.08`); `KLD vs 95B` (in `results/paired.json`) measures divergence against the 53.38 GB 95B reference (`PPL 5.58`).

| Variant | Experts / Precision | File Size | Perplexity ↓ | KLD vs 224E ↓ | Matched ARC-50 ↑ | Short-8 ↑ | Tools-8 ↑ | Target Hardware |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 95B Reference | `512E` MXFP4 + Q8_0 | 53.38 GB | 5.58 | — | **46/50 (92%)** | — | — | Server / 64 GB+ RAM |
| `224E-MXFP4-Q8_0-v2` *(ceiling)* | `224E` MXFP4 + Q8_0 | 26.33 GB | 7.08 | 0.000 | **44/50 (88%)** | **7/8** | **8/8 (100%)** | 32–64 GB RAM / 24 GB GPU |
| `224E-Q3_K-Q4_K_M-v3` | `224E` Q3_K + Q4_K_M | 20.19 GB | 8.46 | 0.120 | 42/50 (84%) | **7/8** | **8/8 (100%)** | 12 GB GPU + 24–32 GB RAM |
| `160E-MXFP4-Q4_K_M-v2` | `160E` MXFP4 + Q4_K_M | 18.19 GB | 9.00 | 0.198 | **45/50 (90%)** | 5/8 | **8/8 (100%)** | 12 GB GPU + 24–32 GB RAM |
| **`192E-Q3_K-Q4_K_M-v3`** | `192E` Q3_K + Q4_K_M | **17.76 GB** | **9.53** | **0.213** | **44/50 (88%)** | **7/8** *(CUDA)* | **8/8 (100%)** | **RTX 3060 12 GB + 16–32 GB RAM** |
| `160E-LAMix-Q4_K_M-v3` *(deferred)* | `160E` Boundary MXFP4 + Q3_K | 16.14 GB | 10.26 | 0.268 | 41/50 (82%) | **7/8** | **8/8 (100%)** | Deferred from Hub upload |
| `160E-Asym-Q4_K_M-v3` | `160E` down=MXFP4, up=Q3_K | 16.76 GB | 10.30 | 0.283 | 41/50 (82%) | **7/8** | **8/8 (100%)** | Ablation control |
| **`160E-Q3_K-Q4_K_M-v3`** *(recommended)* | `160E` Q3_K + Q4_K_M | **15.33 GB** | **10.83** | **0.304** | **42/50 (84%)** | **7/8** | **8/8 (100%)** | **RTX 3060 12 GB + 16 GB RAM** |
| `128E-MXFP4-Q4_K_M-v2` | `128E` MXFP4 + Q4_K_M | 15.18 GB | 11.10 | — | 44/50 (88%) | — | — | Ablation control |
| `224E-IQ2_S-Q4_K_M-v2` | `224E` IQ2_S + Q4_K_M | 15.88 GB | 27.69 | — | 22/50 (44%) | — | — | Collapsed 2-bit control |
| `224E-Q2_0-Q4_K_M` *(v0.1)* | `224E` Q2_0 + Q4_K_M | 14.33 GB | 26.33 | — | 19/50 (38%) | 8/8 | — | Legacy research build |
| `112E-Q2_0-Q4_K_M` *(v0.1)* | `112E` Q2_0 + Q4_K_M | 8.75 GB | 45.98 | — | 12/50 (24%) | 4/8 | 0/8 (0%) | Legacy 100%-VRAM research |

---

## Downstream Benchmark Suite (Inkling-Standard Lineup)

| Evaluation | `112E-Q2_0` (8.75 GB, v0.1) | **`160E-Q3_K-v3` (15.33 GB)** | **`192E-Q3_K-v3` (17.76 GB)** | `224E-MXFP4-Q8_0` (26.33 GB) |
|---|---:|---:|---:|---:|
| **ARC-Challenge (n=250)** | [72/250 (28.8%)](results/arc112.json) | **[201/250 (80.4%)](results/v3/arc250_160_q3k_v3.json)** | **[212/250 (84.8%)](results/v3/arc250_192_q3k_v3.json)** | [225/250 (90.0%)](results/hybrid/extended224hi.json) |
| **MMLU (n=114, 2/subject)** | [34/114 (29.8%)](results/hybrid/breadth112.json) | **[69/114 (60.5%)](results/v3/breadth_160_q3k_v3.json)** | **[69/114 (60.5%)](results/v3/breadth_192_q3k_v3.json)** | [82/114 (71.9%)](results/hybrid/breadth224hi.json) |
| **HellaSwag (n=200)** | [45/200 (22.5%)](results/hybrid/breadth112.json) | **[87/200 (43.5%)](results/v3/breadth_160_q3k_v3.json)** | **[102/200 (51.0%)](results/v3/breadth_192_q3k_v3.json)** | [126/200 (63.0%)](results/hybrid/breadth224hi.json) |
| **Structured Tool Calling (n=8)** | [0/8 (0%)](results/tools112.json) | **[8/8 (100%)](results/v3/st_160_q3k_v3.json)** | **[8/8 (100%)](results/v3/st_192_q3k_v3.json)** | [8/8 (100%)](results/hybrid/probes224hi.json) |
| **Short Instructions (n=8 @ 512t)** | [4/8 (50.0%)](results/long112.json) | **[7/8 (87.5%)](results/v3/st_160_q3k_v3.json)** | [6/8 (75.0%)](results/v3/st_192_q3k_v3.json) | [7/8 (87.5%)](results/hybrid/probes224hi.json) |
| **CRUXEval Code Tracing (n=50 @ 512t)** | [3/50 (6.0%)](results/crux112.json) | **[10/50 (20.0% / 62.5% non-trunc)](results/v3/crux50_160_q3k_v3.json)** | — | [19/50 (38.0% / 73.1% non-trunc)](results/hybrid/probes224hi.json) |
| **Multimodal Vision (`mmproj-F16`)** | — | **[3/3 (100%)](results/v3/vision_160_q3k_v3.json)** | — | [3/3 (100%)](results/vision.json) |
| **MTP Draft Acceptance (`mtp-MXFP4`)** | — | **[20/20 (100%)](results/v3/mtp_160_q3k_v3.json)** | — | [19/20 (95%)](results/draft.json) |

*Note: `224E-MXFP4-Q8_0` probes/ARC-250/breadth were evaluated on Colab Tesla T4 GPU (`--cpu-moe 26`); `160E-Q3_K-v3` and `192E-Q3_K-v3` quality evaluations ran on Colab High-RAM CPU. CRUXEval-50 uses a strict 512-token cap that includes internal thinking (`34/50` truncated on `160E-Q3_K-v3`, `24/50` on `224E-MXFP4-Q8_0`); accuracy among non-truncated responses is reported explicitly.*

---

## Measured RTX 3060 12 GB + 16 GB RAM Serving Profiles

Measured natively on Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM (`-c 2048 -np 1 -fa on -lm none --fit off --cache-ram 0 --ctx-checkpoints 0`). Each server profile reports the median of 3 warmed trials (170 prompt tokens, 32 generated tokens):

| Local Windows RTX 3060 Profile | File Size | `--n-cpu-moe` | Prompt tok/s | Decode tok/s | Peak VRAM (incl. desktop) | Peak Server RSS | Min Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **[`160E-Q3_K-v3` (recommended)](results/v3/rtx3060-160e-q3k-v3-cpu16.json)** | **15.33 GB** | **16** | **61.9 tok/s** | **29.69 tok/s** | **11,230 MiB** *(1,058 MiB free)* | **5,949 MiB** | **1,207 MiB** *(zero server re-reads)* |
| **[`160E-Q3_K-v3` (extra VRAM headroom)](results/v3/rtx3060-160e-q3k-v3.json)** | **15.33 GB** | **18** | **58.2 tok/s** | **28.35 tok/s** | **10,943 MiB** *(1,345 MiB free)* | **6,361 MiB** | **843 MiB** *(zero server re-reads)* |
| **[`192E-Q3_K-v3` (higher accuracy)](results/v3/rtx3060-192e-q3k-v3.json)** | **17.76 GB** | **20** | **48.1 tok/s** | **25.50 tok/s** | **11,847 MiB** *(441 MiB free)* | **8,343 MiB** | **457 MiB** *(zero server re-reads)* |
| [`224E-Q2_0` (legacy hybrid)](results/hybrid/224e-cpu19-timing.json) | 14.33 GB | 19 | 77.6 tok/s | 30.32 tok/s | 9,790 MiB *(2,498 MiB free)* | 6,324 MiB | 2,058 MiB *(zero server re-reads)* |
| [`112E-Q2_0` (legacy light offload)](results/hybrid/112e-cpu8-budget64.json) | 8.75 GB | 8 | 241.3 tok/s | 45.0 tok/s | 9,868 MiB | 2,187 MiB | ~4,000 MiB |
| [`112E-Q2_0` (legacy full GPU)](results/rtx3060-112e-2048-cpu0.json) | 8.75 GB | 0 | 426.6 tok/s | 57.25 tok/s | 11,387 MiB | 2,029 MiB | — |

- **Native CUDA accuracy parity on RTX 3060:**
  - `160E-Q3_K-v3` (`--n-cpu-moe 16/18`): **ARC-50 `42/50` (`84.0%`)**, **Tool Calling `8/8` (`100%`)**, **Short Instructions `7/8`** — exact parity with Colab CPU.
  - `192E-Q3_K-v3` (`--n-cpu-moe 20`): **ARC-50 `43/50` (`86.0%`)**, **Tool Calling `8/8` (`100%`)**, **Short Instructions `7/8`** — native RTX 3060 parity with Colab's `212/250 (84.8%)` ARC-250.
- **Synthetic `llama-bench` (3 repeats, `-fa 1 -t 6 -lm none`):**
  - `160E-Q3_K-v3` (`-ncmoe 16`, [bench160q3v3.json](results/v3/bench160q3v3.json)): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
  - `192E-Q3_K-v3` (`-ncmoe 20`, [bench192q3v3.json](results/v3/bench192q3v3.json)): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).
- **Exact buffer placement:**
  - `160E-Q3_K-v3` (`--n-cpu-moe 16`): `41/41` GPU layers (`CUDA0 = 9,627.85 MiB`, `CUDA_Host = 4,969.50 MiB`, `KV = 20.00 MiB`).
  - `192E-Q3_K-v3` (`--n-cpu-moe 20`): `41/41` GPU layers (`CUDA0 = 9,555.85 MiB`, `CUDA_Host = 7,362.00 MiB`, `KV = 20.00 MiB`; `1,596 MiB` desktop VRAM used before launch, `17,762,631,734` bytes read once at startup with `0` post-load server file re-reads). Note: on a 16 GB RAM PC, close heavy desktop apps before launching `192E-v3` (requires ~8.3 GiB host RSS; `160E-v3` leaves `1.2 GiB+` comfortable free RAM).

---

## Quickstart (Windows x64 · RTX 3060 12 GB + 16 GB RAM)

Use Windows x64, PowerShell 7, Python 3.11+, an AVX2 CPU, an NVIDIA driver compatible with CUDA 12.4, and a dedicated folder with at least 18 GB free. Sign in with `gh auth login` and `hf auth login` if accessing private weights.

```powershell
gh repo clone saim-x/nemochonk-compression
Set-Location nemochonk-compression
python -m pip install requests huggingface-hub

# Recommended RTX 3060 12 GB + 16 GB RAM build (15.33 GB, --n-cpu-moe 16, 29.7 tok/s)
./start.ps1 -WorkDir E:\nemochonk-3060 -Variant 160E-v3

# Higher-accuracy 192E build (17.76 GB, --n-cpu-moe 20, 25.5 tok/s, 84.8% ARC-250)
# Automatically downloads only the 2.51 GB byte-exact upgrade patch on top of 160E-v3!
./start.ps1 -WorkDir E:\nemochonk-3060 -Variant 192E-v3
```

The [launcher](start.ps1) verifies the pinned runtime ZIP and CUDA 12.4 libraries, checks the full GGUF against [SHA256SUMS](SHA256SUMS), disables RAM prompt caching and context checkpoints (`--cache-ram 0 --ctx-checkpoints 0`) to prevent host memory growth, and serves an OpenAI-compatible API at `http://127.0.0.1:8080`.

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

## Reproducibility & Source

1. Pin and verify the [source checkpoint and llama.cpp commit](configs/source.json) (`c6a808e3c4b9dfd7f1691a891137490d6046c223`).
2. Generate the deterministic zero-leakage multi-domain calibration corpus via [calibrate_v3.py](scripts/calibrate_v3.py) (ARC-train excluding test IDs/stems, WikiText-train, Python traces, tool schemas, multilingual pairs, and instructions).
3. Collect activation statistics with `llama-imatrix` (`--parse-special`) and prune experts via [prune.py](scripts/prune.py) (supporting single-stage `512E → K` and multi-stage `224E → 192E / 160E` via `--source-experts`), keeping all 10 active experts per token and all shared experts intact.
4. Quantize routed experts to `Q3_K` or Layer-Aware Boundary `MXFP4 + Q3_K` (`blk.3–9, 36–37 = mxfp4`, middle layers `q3_k`, dense `Q4_K_M`) with `--allow-requantize --imatrix`.
5. Run all 23 automated unit tests (`python -m unittest discover -s tests -v`) and regenerate all figures (`python scripts/make_figures.py`).

This project builds on [Inkling's compression work (`saim-x/inkling-prune`)](https://github.com/saim-x/inkling-prune).

## License and Attribution

- [Apache 2.0](LICENSE) for all project code, scripts, and benchmark tooling.
- [Mistral 5 Ecosystem Open-Weight License](MODEL_LICENSE.md) for all model weights and derivatives. **Attribution notice 2026 - Mistral.**
- This checkpoint inherits upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`. Keep endpoints local and review generated code/tool calls before execution.
