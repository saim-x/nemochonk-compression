# `nemochonk-compression`: Hybrid MoE Pruning & Layer-Aware 3-Bit Compression for NemoChonk-Nano-95B

**Running a 95B-parameter, 512-expert multimodal MoE (`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`) on consumer RTX 3060 12 GB + 16 GB RAM hardware with CPU offloading — breaking the 2-bit collapse cliff to reach `100%` `Tools-8` (`8/8`), `91.7%–100%` unseen-schema `Tools-24` (`22/24–24/24`), `80.4%–90.0%` ARC-Challenge-250, `60.5%–71.9%` MMLU, `3/3` vision on `160E-v3`, and `27.0–29.7 tok/s` up to `16K` context.**

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](LICENSE)
[![Model License](https://img.shields.io/badge/Model_License-Mistral_5_Ecosystem-10b981.svg)](MODEL_LICENSE.md)
[![HF GGUF Suite](https://img.shields.io/badge/HF_Weights-saimcodes%2FNemoChonk--3060--GGUF-f59e0b.svg)](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF)

[Model files](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF) · [Checksums](SHA256SUMS) · [Methods](docs/methods.md) · [Reproduce](docs/reproduce.md) · [Model Card](docs/model-card.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Raw results](results)

---

## Highlights at a Glance

![Compression Pareto Frontier](docs/figures/card_1_pareto_frontier.png)

![Downstream Capability Recovery](docs/figures/card_2_downstream_recovery.png)

![Layer-Aware MoE Sparsity Profile](docs/figures/card_3_layer_routing_entropy.png)

![RTX 3060 12 GB + 16 GB RAM CPU-Offload Telemetry](docs/figures/card_4_rtx3060_memory_speed.png)

---

## Why v0.1 (`Q2_0`) Collapsed — and How `v3` Recovered Release-Standard Quality

Unlike [Inkling-2-Mini](https://github.com/saim-x/inkling-prune) (`30B`, `128E`), **NemoChonk-Nano-95B** packs **90.19 billion routed expert weights** across **28 routed layers × 512 experts** (`768 × 4096` latent projections). Even at `1.0` bit per weight, routed experts alone exceed `10.5 GiB` before dense layers, KV cache, or runtime buffers.

Our controlled ablations isolated three exact causes of v0.1 quality collapse — and fixed every one:

1. **Breaking the 2-bit collapse cliff (`Q2_0` / `IQ2_S` → `Q3_K` / `MXFP4`):** Every 2-bit build collapsed near chance on science reasoning (`112E-Q2_0`: `12/50` ARC, `0/8` tools; `224E-Q2_0`: `19/50`; `224E-IQ2_S`: `22/50`). Moving experts to **3-bit (`Q3_K`)** or **lossless `MXFP4`** with CPU offloading cut perplexity from `26.3–46.0` down to **`8.46–10.83`** and jumped ARC-Challenge-250 from **`28.8%` → `80.4%–90.0%`**.
2. **Dense `Q8_0 → Q4_K_M` is nearly free (`+0.024` nats KLD for `2.1 GB` saved):** Direct ablation of `160E-MXFP4-Q8_0` (`KLD 0.486`, `PPL 8.72`) vs `160E-MXFP4-Q4_K_M` (`KLD 0.510`, `PPL 9.01`) proved dense quantization costs almost nothing, freeing `2.1 GB` to retain more routed experts at higher precision.
3. **Multi-domain `v3` calibration + Unseen Generalization Check:** Expanding calibration ([calibrate_v3.py](scripts/calibrate_v3.py)) across ARC-train (excluding all 250 test IDs/stems), WikiText-train, Python traces, `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]` schemas, and multilingual pairs slightly traded WikiText-2 PPL (`10.56 → 10.83`) and ARC-50 (`44/50 → 42/50` on `160E-Q3_K`) to recover **`8/8 (100%)`** `Tools-8` and **`7/8`** short instructions. Testing on a completely disjoint 24-prompt unseen-schema suite (`Tools-24` in [capabilities.py](scripts/capabilities.py)) confirmed genuine generalization: **`22/24 (91.7%)`** on `160E-Q3_K-v3` and **`24/24 (100.0%)`** on `192E-Q3_K-v3` natively on RTX 3060. (Separately, Layer-Aware Boundary `MXFP4` on `blk.3–9, 36–37` in `160E-LAMix-v3`, `16.14 GB`, beat keeping all 28 `ffn_down_exps` in `MXFP4` while saving `620 MB`; `LAMix` is deferred from Hub upload for now.)

---

## Complete Compression Pareto Frontier (Colab CPU / T4 Screening)

All perplexity and KL metrics are measured on the same pinned 510-token WikiText-2 raw test slice (`heldout.txt`). `KLD vs 224E` measures divergence against the `224E-MXFP4-Q8_0-v2` ceiling (`PPL 7.08`). To avoid mixing backends, this table reports Colab CPU/T4 runs consistently; native Windows RTX 3060 CUDA parity runs are reported separately in the RTX 3060 section below.

| Variant | Experts / Precision | File Size | Perplexity ↓ | KLD vs 224E ↓ | Matched ARC-50 ↑ | Short-8 (512t) ↑ | Tools-8 ↑ | Status / Target Hardware |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 95B Reference | `512E` MXFP4 + Q8_0 | 53.38 GB | 5.58 | — | **46/50 (92%)** | — | — | Server / 64 GB+ RAM |
| `224E-MXFP4-Q8_0-v2` *(ceiling)* | `224E` MXFP4 + Q8_0 | 26.33 GB | 7.08 | 0.000 | **44/50 (88%)** | **7/8** | **8/8 (100%)** | Hosted · 32–64 GB RAM / 24 GB GPU |
| `224E-Q3_K-Q4_K_M-v3` | `224E` Q3_K + Q4_K_M | 20.19 GB | 8.46 | 0.120 | 42/50 (84%) | **7/8** | **8/8 (100%)** | Ablation control |
| `160E-MXFP4-Q4_K_M-v2` | `160E` MXFP4 + Q4_K_M | 18.19 GB | 9.00 | 0.198 | **45/50 (90%)** | 5/8 | **8/8 (100%)** | Patch `upgrades/hi-to-160mx.ncd` |
| **`192E-Q3_K-Q4_K_M-v3`** | `192E` Q3_K + Q4_K_M | **17.76 GB** | **9.53** | **0.213** | **44/50 (88%)** *(CPU)* | 6/8 *(CPU)* | **8/8 (100%)** | **Patch `upgrades/160-to-192-v3.ncd` · 12 GB GPU + 16–32 GB RAM** |
| `160E-LAMix-Q4_K_M-v3` | `160E` Boundary MXFP4 + Q3_K | 16.14 GB | 10.26 | 0.268 | 41/50 (82%) | **7/8** | **8/8 (100%)** | Verified ablation (Hub upload deferred) |
| `160E-Asym-Q4_K_M-v3` | `160E` down=MXFP4, up=Q3_K | 16.76 GB | 10.30 | 0.283 | 41/50 (82%) | **7/8** | **8/8 (100%)** | Ablation control |
| **`160E-Q3_K-Q4_K_M-v3`** *(recommended)* | `160E` Q3_K + Q4_K_M | **15.33 GB** | **10.83** | **0.304** | **42/50 (84%)** | **7/8** | **8/8 (100%)** | **Hosted · RTX 3060 12 GB + 16 GB RAM** |
| `128E-MXFP4-Q4_K_M-v2` | `128E` MXFP4 + Q4_K_M | 15.18 GB | 11.10 | — | 44/50 (88%) | — | — | Ablation control |
| `224E-IQ2_S-Q4_K_M-v2` | `224E` IQ2_S + Q4_K_M | 15.88 GB | 27.69 | — | 22/50 (44%) | — | — | Collapsed 2-bit control |
| `224E-Q2_0-Q4_K_M` *(v0.1)* | `224E` Q2_0 + Q4_K_M | 14.33 GB | 26.33 | — | 19/50 (38%) | 8/8 | — | Legacy research build (removed from Hub) |
| `112E-Q2_0-Q4_K_M` *(v0.1)* | `112E` Q2_0 + Q4_K_M | 8.75 GB | 45.98 | — | 12/50 (24%) | 4/8 | 0/8 (0%) | Legacy research build (removed from Hub) |

---

## Downstream Benchmark Suite

| Evaluation | `112E-Q2_0` (8.75 GB, v0.1) | **`160E-Q3_K-v3` (15.33 GB)** | **`192E-Q3_K-v3` (17.76 GB)** | `224E-MXFP4-Q8_0` (26.33 GB) |
|---|---:|---:|---:|---:|
| **ARC-Challenge (n=250)** | [72/250 (28.8%)](results/arc112.json) *(CUDA)* | **[201/250 (80.4%)](results/v3/arc250_160_q3k_v3.json)** *(CPU)* | **[212/250 (84.8%)](results/v3/arc250_192_q3k_v3.json)** *(CPU)* | [225/250 (90.0%)](results/hybrid/extended224hi.json) *(T4)* |
| **Matched ARC-50 (Native RTX 3060 CUDA)** | [12/50 (24.0%)](results/arc112.json) | **[42/50 (84.0%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[43/50 (86.0%)](results/v3/rtx3060-192e-q3k-v3.json)** | — *(T4: 44/50)* |
| **MMLU (n=114, 2/subject)** | [34/114 (29.8%)](results/hybrid/breadth112.json) *(CUDA)* | **[69/114 (60.5%)](results/v3/breadth_160_q3k_v3.json)** *(CPU)* | **[69/114 (60.5%)](results/v3/breadth_192_q3k_v3.json)** *(CPU)* | [82/114 (71.9%)](results/hybrid/breadth224hi.json) *(T4)* |
| **HellaSwag (n=200)** | [45/200 (22.5%)](results/hybrid/breadth112.json) *(CUDA)* | **[87/200 (43.5%)](results/v3/breadth_160_q3k_v3.json)** *(CPU)* | **[102/200 (51.0%)](results/v3/breadth_192_q3k_v3.json)** *(CPU)* | [126/200 (63.0%)](results/hybrid/breadth224hi.json) *(T4)* |
| **Structured Tool Calling (`Tools-8`)** | [0/8 (0%)](results/tools112.json) *(CUDA)* | **[8/8 (100%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** *(CPU & CUDA)* | **[8/8 (100%)](results/v3/rtx3060-192e-q3k-v3.json)** *(CPU & CUDA)* | [8/8 (100%)](results/hybrid/probes224hi.json) *(T4)* |
| **Unseen-Schema Tool Calling (`Tools-24`, RTX 3060 CUDA)** | — | **[22/24 (91.7%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[24/24 (100.0%)](results/v3/rtx3060-192e-q3k-v3-extended.json)** | — |
| **Short Instructions (`Short-8` @ 512t)** | [4/8 (50.0%)](results/long112.json) *(CUDA)* | **[7/8](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** *(CPU & CUDA `cpu-moe 16`; `6/8` at `cpu-moe 18`)* | [6/8](results/v3/st_192_q3k_v3.json) *(CPU)* / **[7/8](results/v3/rtx3060-192e-q3k-v3.json)** *(CUDA)* | [7/8](results/hybrid/probes224hi.json) *(T4)* |
| **CRUXEval Code Tracing (n=50 @ 512t)** | [3/50 (6.0%)](results/crux112.json) *(CUDA)* | [10/50 (20.0% / 62.5% non-trunc)](results/v3/crux50_160_q3k_v3.json) *(CPU)* | 14/50 *(≤512t subset, CUDA)* | [19/50 (38.0% / 73.1% non-trunc)](results/hybrid/probes224hi.json) *(T4)* |
| **CRUXEval Code Tracing (n=50 @ 1024t, RTX 3060 CUDA)** | — | **[19/50 (38.0% / 65.5% non-trunc)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[18/50 (36.0% / 62.1% non-trunc)](results/v3/rtx3060-192e-q3k-v3-extended.json)** | — |
| **Vision Smoke Check (`mmproj-F16`, n=3)** | — | **[3/3 (100%)](results/v3/vision_160_q3k_v3.json)** *(CPU)* | — | — *(not tested on `224E-MXFP4`)* |
| **MTP Compatibility Smoke Check (`mtp-MXFP4`)** | — | [Loads & accepts drafts](results/v3/mtp_160_q3k_v3.json) *(CPU smoke test only)* | — | — *(not tested on `224E-MXFP4`)* |

*Notes on honesty & scope:*
- *Vision & MTP attribution:* Legacy [results/vision.json](results/vision.json) (`3/3`) and [results/draft.json](results/draft.json) (`19/20`) were run on deleted v0.1 `224E-Q2_0`, **not** `224E-MXFP4-Q8_0-v2`; they are excluded from the `224E-MXFP4-Q8_0` column. [results/v3/mtp_160_q3k_v3.json](results/v3/mtp_160_q3k_v3.json) ran on a single repeated sentence on Colab CPU (`3.78 tok/s`) and verifies draft-head compatibility only—not real-world RTX 3060 speedup.
- *Why `'cat' → 'gato'` fails `Short-8` across all `v3` builds:* Inspecting the saved reasoning trace in [rtx3060-160e-q3k-v3-cpu16-full.json](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json) reveals a greedy (`temp=0`) `<think>` uncertainty/repetition loop (`"cat" no, "cat" = "cat" no...`) that exhausts all 512 tokens before emitting a final answer. At `--cpu-moe 18`, `160E-Q3_K-v3` also missed `python` (`'5'` instead of `'10'`, scoring `6/8` in [rtx3060-160e-q3k-v3.json](results/v3/rtx3060-160e-q3k-v3.json)); at the recommended `--cpu-moe 16`, it passes `python` reliably (`7/8` across two independent runs).

---

## Measured RTX 3060 12 GB + 16 GB RAM Serving Profiles

Measured natively on Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM (`-np 1 -fa on -lm none --fit off --cache-ram 0 --ctx-checkpoints 0`). Each server row reports the median of 3 warmed trials (`170` prompt tokens, `32` generated tokens):

### Baseline `2,048` Context (`f16` KV)

| Local Windows RTX 3060 Profile | File Size | `--n-cpu-moe` | Prompt tok/s | Decode tok/s | Peak VRAM (incl. desktop) | Peak Server RSS | Min Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **[`160E-Q3_K-v3` (recommended)](results/v3/rtx3060-160e-q3k-v3-cpu16.json)** | **15.33 GB** | **16** | **61.9 tok/s** | **29.69 tok/s** | **11,230 MiB** *(1,058 MiB free)* | **5,949 MiB** | **1,207 MiB** *(0 B re-read)* |
| **[`160E-Q3_K-v3` (extra VRAM headroom)](results/v3/rtx3060-160e-q3k-v3.json)** | **15.33 GB** | **18** | **58.2 tok/s** | **28.35 tok/s** | **10,943 MiB** *(1,345 MiB free)* | **6,361 MiB** | **843 MiB** *(0 B re-read)* |
| **[`192E-Q3_K-v3` (higher accuracy)](results/v3/rtx3060-192e-q3k-v3.json)** | **17.76 GB** | **20** | **48.1 tok/s** | **25.50 tok/s** | **11,847 MiB** *(441 MiB free)* | **8,343 MiB** | **457 MiB** *(0 B re-read)* |
| [`224E-Q2_0` (legacy hybrid)](results/hybrid/224e-cpu19-timing.json) | 14.33 GB | 19 | 77.6 tok/s | 30.32 tok/s | 9,790 MiB *(2,498 MiB free)* | 6,324 MiB | 2,058 MiB *(0 B re-read)* |
| [`112E-Q2_0` (legacy light offload)](results/hybrid/112e-cpu8-budget64.json) | 8.75 GB | 8 | 241.3 tok/s | 45.0 tok/s | 9,868 MiB | 2,187 MiB | ~4,000 MiB |
| [`112E-Q2_0` (legacy full GPU)](results/rtx3060-112e-2048-cpu0.json) | 8.75 GB | 0 | 426.6 tok/s | 57.25 tok/s | 11,387 MiB | 2,029 MiB | — |

### Longer-Context Serving (`4K / 8K / 16K` with `--cache-type-k q8_0 --cache-type-v q8_0`)

Because NemoChonk is a hybrid Mamba/Attention architecture, `q8_0` KV buffers stay under **85 MiB even at 16,384 context**:

| Variant | Context | `--n-cpu-moe` | CUDA0 KV Buffer | Prompt tok/s | Decode tok/s | Peak VRAM (incl. desktop) | Peak Server RSS | Min Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`160E-Q3_K-v3`](results/v3/rtx3060-160e-ctx4096-q8kv.json) | `4,096` | `16` | `21.3 MiB` | `60.1 tok/s` | **`28.10 tok/s`** | `11,613 MiB` *(675 MiB free)* | `5,946 MiB` | `2,785 MiB` |
| [`160E-Q3_K-v3`](results/v3/rtx3060-160e-ctx8192-q8kv.json) | `8,192` | `16` | `42.5 MiB` | `60.1 tok/s` | **`27.13 tok/s`** | `11,632 MiB` *(656 MiB free)* | `5,914 MiB` | `3,139 MiB` |
| [`160E-Q3_K-v3`](results/v3/rtx3060-160e-ctx16384-q8kv.json) | `16,384` | `16` | `85.0 MiB` | `60.2 tok/s` | **`27.02 tok/s`** | `11,601 MiB` *(687 MiB free)* | `5,948 MiB` | `3,140 MiB` |
| [`192E-Q3_K-v3`](results/v3/rtx3060-192e-cpu22-ctx8192-q8kv.json) | `8,192` | `22` | `42.5 MiB` | `44.6 tok/s` | **`22.95 tok/s`** | `10,975 MiB` *(1,313 MiB free)* | `8,766 MiB` | `636 MiB` |

- **Synthetic `llama-bench` (3 repeats, `-fa 1 -t 6 -lm none`):**
  - `160E-Q3_K-v3` (`-ncmoe 16`, [bench160q3v3.json](results/v3/bench160q3v3.json)): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
  - `192E-Q3_K-v3` (`-ncmoe 20`, [bench192q3v3.json](results/v3/bench192q3v3.json)): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).
- **Practical RAM guidance:** `160E-Q3_K-v3` (`5.9 GiB` RSS) leaves comfortable free RAM on a 16 GB desktop up through `16K` context. `192E-Q3_K-v3` (`8.3–8.8 GiB` RSS) runs on a quiet 16 GB PC (close heavy browsers; `--cpu-moe 22` gives `1.3 GiB` free VRAM for `8K` context) and is effortless on `24–32 GB` RAM hosts.

---

## Quickstart

### Windows x64 (`RTX 3060 12 GB + 16 GB RAM`)

Requires Windows x64, PowerShell 7, Python 3.11+, an AVX2 CPU, and an NVIDIA driver compatible with CUDA 12.4. Disk space needed: **~18 GB free** for `160E-v3`, or **~38 GB free** during `192E-v3` delta reconstruction (`15.33 GB` base + `2.51 GB` patch + `17.76 GB` target + safety margin; you may delete the patch afterward). Sign in with `gh auth login` and `hf auth login` while the repositories remain private.

```powershell
git clone https://github.com/saim-x/nemochonk-compression
Set-Location nemochonk-compression
python -m pip install requests huggingface-hub

# Recommended RTX 3060 12 GB + 16 GB RAM build (15.33 GB, --n-cpu-moe 16, 29.7 tok/s)
./start.ps1 -WorkDir E:\nemochonk-3060 -Variant 160E-v3

# Long-context 16K serving on RTX 3060 (auto-enables q8_0 KV cache, 27.0 tok/s)
./start.ps1 -WorkDir E:\nemochonk-3060 -Variant 160E-v3 -Context 16384

# Higher-accuracy 192E build (17.76 GB, --n-cpu-moe 20, 25.5 tok/s, 84.8% ARC-250, 24/24 unseen tools)
# Automatically downloads only the 2.51 GB byte-exact upgrade patch on top of 160E-v3!
./start.ps1 -WorkDir E:\nemochonk-3060 -Variant 192E-v3
```

### Linux x64 (`RTX 3060 12 GB + 16 GB RAM`)

Build `llama-server` from pinned commit `c6a808e3c4b9dfd7f1691a891137490d6046c223` with `-DGGML_CUDA=ON` (see [docs/reproduce.md](docs/reproduce.md)), download `NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf` via `scripts/fetch.py`, and run [scripts/run_3060_12gb.sh](scripts/run_3060_12gb.sh):

```bash
CONTEXT=8192 bash scripts/run_3060_12gb.sh models/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf
```

### OpenAI-Compatible API Request

The launcher binds strictly to `127.0.0.1:8080`, verifies all SHA-256 digests against [SHA256SUMS](SHA256SUMS), and disables RAM prompt caching and context checkpoints (`--cache-ram 0 --ctx-checkpoints 0`):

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

## Reproducibility & Verification

1. Pin and verify the [source checkpoint and llama.cpp commit](configs/source.json) (`c6a808e3c4b9dfd7f1691a891137490d6046c223`).
2. Follow [docs/reproduce.md](docs/reproduce.md) to rebuild `160E-Q3_K-v3`, `192E-Q3_K-v3`, and `upgrades/160-to-192-v3.ncd` bit-for-bit from `224E-MXFP4-Q8_0-v2 + calibration/imatrix_224_v3.gguf` or from the 95B source shards.
3. Run all automated unit & repository-integrity tests (`python -m unittest discover -s tests -v`) and regenerate all 4 figures (`python scripts/make_figures.py`).

This project builds on [Inkling's compression work (`saim-x/inkling-prune`)](https://github.com/saim-x/inkling-prune).

## License, Security & Attribution

- [Apache 2.0](LICENSE) for all project code, scripts, and benchmark tooling.
- [Mistral 5 Ecosystem Open-Weight License](MODEL_LICENSE.md) for all model weights and derivatives. **Attribution notice 2026 - Mistral.**
- See [SECURITY.md](SECURITY.md) and [CITATION.cff](CITATION.cff). This checkpoint inherits upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`; keep endpoints local and review generated code/tool calls before execution.
