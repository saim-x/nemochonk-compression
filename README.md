# NemoChonk compression

![NemoChonk compression](docs/figures/nemochonk-banner.gif)

Run a pruned version of [NemoChonk Nano](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) locally with a 12 GB NVIDIA GPU and CPU offloading. The 95.19B-parameter text model has 512 routed experts per layer. This project selects a smaller set for each layer, quantizes the expert weights, and keeps ten experts active per token.

**Start with 160E.** It stores 33.15B parameters in 15.33 GB. On the reference 12 GB desktop it generated 26.7–29.7 tokens/s in two short-prompt runs with the default settings. Both models put pressure on a 16 GB system. The 160E full suite left as little as 123 MiB of available host RAM.

[![License: Apache-2.0](https://img.shields.io/badge/Code_License-Apache_2.0-blue.svg)](LICENSE)
[![Model License](https://img.shields.io/badge/Model_License-Mistral_5_Ecosystem-10b981.svg)](MODEL_LICENSE.md)
[![HF GGUF Suite](https://img.shields.io/badge/HF_Weights-saimcodes%2FNemoChonk--GGUF-f59e0b.svg)](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--0077--6012-A6CE39.svg)](https://orcid.org/0009-0002-0077-6012)

[Model weights](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF) · [Checksums](SHA256SUMS) · [Methods](docs/methods.md) · [Reproduce](docs/reproduce.md) · [Model Card](docs/model-card.md) · [Security](SECURITY.md) · [Citation](CITATION.cff) · [Benchmark summary](results/v3/summary_v3.json) · [Raw results](results)

**Author:** **Muhammad Saim** ([`@saimcodes`](https://huggingface.co/saimcodes) · [`github.com/saim-x`](https://github.com/saim-x)), National University of Computer and Emerging Sciences (FAST NUCES) · [ORCID](https://orcid.org/0009-0002-0077-6012) · [X](https://x.com/saimcodes) · [LinkedIn](https://www.linkedin.com/in/contactsaim/) · `k230708@nu.edu.pk`

---

## Choose a model

| Variant | Stored parameters | Model size | How to get it | Hardware notes |
|---|---:|---:|---|---|
| **160E Q3_K** | 33.15B | 15.33 GB | Download the GGUF | Tested with 12 GB VRAM and 16 GB host RAM. Close memory-heavy apps first. |
| **192E Q3_K** | 38.79B | 17.76 GB | Apply the 2.51 GB patch to 160E | Allow 24–32 GB of host RAM as an estimate. The 16 GB test desktop reached **0.95 MiB** available. |
| **224E MXFP4** | 44.43B | 26.33 GB | Download the GGUF | Comparison model tested on a Colab T4 with CPU offload and about 51 GiB of host RAM. Standalone GPU fit is unverified. |

**What does 192E buy you?** On the same CPU evaluation items it answered 18 more ARC questions correctly and missed 7 that 160E got right. On HellaSwag it gained 26 and lost 11. The two models tied on MMLU and both hit the output limit in 21 of 50 code-tracing prompts on CUDA. These are small, fixed evaluation samples.

The optional vision projector and draft head have only passed small CPU compatibility checks. See the [artifact list](docs/model-card.md#prepared-artifacts) for filenames and sizes.

---

## Quickstart (Consumer 12 GB+ GPU)

Stop the server before starting a different configuration. *(No login is required for public downloads; if accessing a private mirror, sign in first with `gh auth login` and `hf auth login`.)*

**Check available memory before downloading.** From the project directory, run `python scripts/headroom.py 160E` or `python scripts/headroom.py 192E --context 8192`. This requires Python, `psutil` and NVIDIA's `nvidia-smi`, without any weights. Both launchers also print an estimate before loading a supported model. A low-memory warning is advisory. Close other applications and recheck before running a long workload. See [how the estimate works](docs/reproduce.md#check-available-memory).

### Windows x64

Requires Windows x64, Git, PowerShell 7, Python 3.11+, an AVX2 CPU, and an NVIDIA driver compatible with CUDA 12.4+. Disk space needed: **~18 GB free** for `160E`, or **~38 GB free** during `192E` delta reconstruction (`15.33 GB` base + `2.51 GB` patch + `17.76 GB` reconstructed file + working margin).

```powershell
git clone https://github.com/saim-x/nemochonk-compression.git
Set-Location nemochonk-compression
python -m pip install requests huggingface-hub psutil
python scripts/headroom.py 160E

# Recommended 12 GB+ GPU tier (15.33 GB, --n-cpu-moe 16)
./start.ps1 -WorkDir .\nemochonk -Variant 160E

# Allocate a 16K q8_0 KV buffer (short-prompt timing verified; long-context speed/quality untested)
./start.ps1 -WorkDir .\nemochonk -Variant 160E -Context 16384

# Optional 192E variant (downloads the 2.51 GB delta patch on top of 160E)
./start.ps1 -WorkDir .\nemochonk -Variant 192E
```

### Linux x64

Follow the [Linux setup guide](docs/reproduce.md#install-the-models-on-linux) to build the pinned CUDA server and set `LLAMA_SERVER`. With that server installed, run these commands from the project root. The same guide covers the [192E upgrade](docs/reproduce.md#install-the-models-on-linux).

```bash
python -m pip install requests huggingface-hub psutil
python scripts/headroom.py 160E --context 8192
python scripts/fetch.py NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf ./models --manifest SHA256SUMS
CONTEXT=8192 bash scripts/serve_12gb.sh ./models/NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf
```

Both launchers verify the model against [SHA256SUMS](SHA256SUMS). [Windows](start.ps1) also checks the runtime archives and installed binaries against hashes in the launcher. On [Linux](scripts/serve_12gb.sh), provide your own trusted build. Both bind to `127.0.0.1` on port `8080` by default, disable RAM prompt caching and context checkpoints, and switch to `q8_0` KV above 2,048 tokens. For 192E the default `--n-cpu-moe` rises from 20 to 22 at that threshold.

### Test the local server

Once the model has loaded, send a request from a second PowerShell window.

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

![NemoChonk-Nano-95B Pruned-Model Scorecard](docs/figures/card_2_downstream_recovery.png)

### Downstream Evaluation Summary (Diagnostic Slices)

Multiple-choice benchmarks (`ARC`, `MMLU-114`, `HellaSwag-200`) use zero-shot raw completions constrained to a single greedy `A–D` letter (`temperature=0`, `seed=3060`) via `root ::= " " [ABCD]` grammar; see [docs/methods.md](docs/methods.md) for split construction and limitations.

| Evaluation | `112E · Q2_0` *(24.69B, 8.75 GB)* | **`160E · Q3_K`** *(33.15B, 15.33 GB)* | **`192E · Q3_K`** *(38.79B, 17.76 GB)* | `224E · MXFP4` *(44.43B, 26.33 GB)* |
|---|---:|---:|---:|---:|
| **ARC-Challenge (n=250, first 250 A–D)** | [72/250 (28.8%)](results/arc112.json) *(CUDA)* | **[201/250 (80.4%)](results/v3/arc250_160_q3k_v3.json)** *(CPU)* | **[212/250 (84.8%)](results/v3/arc250_192_q3k_v3.json)** *(CPU)* | [225/250 (90.0%)](results/hybrid/extended224hi.json) *(T4)* |
| **Matched ARC-50 (CPU / T4; 95.19B ref `46/50`)** | — | **[42/50 (84.0%)](results/v3/arc250_160_q3k_v3.json)** *(ARC-250 prefix, CPU)* | [43/50 (86.0%)](results/v3/arc250_192_q3k_v3.json) *(ARC-250 prefix, CPU)* / [44/50 (88.0%)](results/v3/arc50_192_q3k_v3.json) *(dedicated CPU)* | [44/50 (88.0%)](results/hybrid/extended224hi.json) *(T4)* |
| **Matched ARC-50 (Reference RTX 3060 CUDA)** | [12/50 (24.0%)](results/arc112.json) | **[42/50 (84.0%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[43/50 (86.0%)](results/v3/rtx3060-192e-q3k-v3.json)** | — |
| **MMLU-114 (2/subject × 57, SHA-256 sample)** | [34/114 (29.8%)](results/hybrid/breadth112.json) *(CUDA)* | **[69/114 (60.5%)](results/v3/breadth_160_q3k_v3.json)** *(CPU)* | **[69/114 (60.5%)](results/v3/breadth_192_q3k_v3.json)** *(CPU)* | [82/114 (71.9%)](results/hybrid/breadth224hi.json) *(T4)* |
| **HellaSwag-200 (validation, SHA-256 sample)** | [45/200 (22.5%)](results/hybrid/breadth112.json) *(CUDA)* | **[87/200 (43.5%)](results/v3/breadth_160_q3k_v3.json)** *(CPU)* | **[102/200 (51.0%)](results/v3/breadth_192_q3k_v3.json)** *(CPU)* | [126/200 (63.0%)](results/hybrid/breadth224hi.json) *(T4)* |
| **Mock Tool Calling (`Tools-8`)** | [0/8 (0%)](results/tools112.json) *(CUDA)* | **[8/8 (100%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** *(CUDA)* | **[8/8 (100%)](results/v3/rtx3060-192e-q3k-v3.json)** *(CPU & CUDA)* | [8/8 (100%)](results/hybrid/probes224hi.json) *(T4)* |
| **Unseen-Schema Mock Tools (`Tools-24`, CUDA)** | — | **[22/24 (91.7%)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[24/24 (100.0%)](results/v3/rtx3060-192e-q3k-v3-extended.json)** | — |
| **Short Prompts (`Short-8` @ 512t)** | [4/8 (50.0%)](results/long112.json) *(CUDA)* | **[7/8](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** *(CUDA `cpu-moe 16`)* / [6/8](results/v3/rtx3060-160e-q3k-v3.json) *(CUDA `cpu-moe 18`)* | [6/8](results/v3/st_192_q3k_v3.json) *(CPU)* / **[7/8](results/v3/rtx3060-192e-q3k-v3.json)** *(CUDA)* | [7/8](results/hybrid/probes224hi.json) *(T4)* |
| **CRUXEval-50 @ 512t cap** | [3/50 (6.0%)](results/crux112.json) *(CUDA)* | [10/50 (20.0% / 62.5% non-trunc)](results/v3/crux50_160_q3k_v3.json) *(CPU)* | — *(not run at 512t cap)* | [19/50 (38.0% / 73.1% non-trunc)](results/hybrid/probes224hi.json) *(T4)* |
| **CRUXEval-50 @ 1024t cap (CUDA)** | — | **[19/50 (38.0% / 65.5% non-trunc; 21 trunc)](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | **[18/50 (36.0% / 62.1% non-trunc; 21 trunc)](results/v3/rtx3060-192e-q3k-v3-extended.json)** | — |
| **Vision Smoke Check (`mmproj-F16`, n=3)** | — | **[3/3 (100%)](results/v3/vision_160_q3k_v3.json)** *(CPU)* | — | — |
| **MTP Companion (`mtp-MXFP4-Q8_0`)** | — | [Loads & accepts drafts](results/v3/mtp_160_q3k_v3.json) *(CPU repeated-prompt smoke check)* | — | — |

### Reference Consumer Testbed Telemetry (12 GB VRAM / 16 GB RAM)

![Reference Testbed Telemetry](docs/figures/card_4_rtx3060_memory_speed.png)

All serving rows below were recorded on the reference consumer testbed (Windows 11, Intel Core i5-10400, GeForce RTX 3060 12 GB, 16 GB DDR4 RAM; `-np 1 -fa on -lm none --fit off --cache-ram 0 --ctx-checkpoints 0`).

> **Timing scope:** Every server speed row reports the median of 3 warmed trials of **170 prompt tokens and 32 generated tokens**. The `4K`, `8K`, and `16K` rows test **allocated `q8_0` KV buffer headroom** with that same short prompt (`170p/32g`) — they do **not** measure long-context throughput or long-context quality.

| Tier & Run | Context Alloc / KV | `--n-cpu-moe` (CPU / GPU routed) | Prompt tok/s | Decode tok/s | Peak VRAM (incl. desktop) | Peak Server RSS | Min Free Host RAM |
|---|---|---|---:|---:|---:|---:|---:|
| **[`160E · Q3_K` 2K short run](results/v3/rtx3060-160e-q3k-v3-cpu16.json)** | `2,048` / `f16` (`20 MiB`) | `16` (`11 / 17`) | `61.9` | **`29.69`** | `11,230 MiB` *(1,058 MiB free)* | `5,949 MiB` | `1,207.2 MiB` |
| **[`160E · Q3_K` 2K full suite](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)** | `2,048` / `f16` (`20 MiB`) | `16` (`11 / 17`) | `61.5` | **`26.73`** | **`11,998 MiB`** *(290 MiB free)* | `5,609 MiB` | **`123.37 MiB`** |
| [`160E · Q3_K` 2K extra VRAM margin](results/v3/rtx3060-160e-q3k-v3.json) | `2,048` / `f16` (`20 MiB`) | `18` (`12 / 16`) | `58.2` | `28.35` | `10,943 MiB` *(1,345 MiB free)* | `6,361 MiB` | `842.9 MiB` |
| [`160E · Q3_K` 4K alloc (`170p/32g`)](results/v3/rtx3060-160e-ctx4096-q8kv.json) | `4,096` / `q8_0` (`21 MiB`) | `16` (`11 / 17`) | `60.1` | `28.10` | `11,613 MiB` *(675 MiB free)* | `5,946 MiB` | `2,784.5 MiB` |
| [`160E · Q3_K` 8K alloc (`170p/32g`)](results/v3/rtx3060-160e-ctx8192-q8kv.json) | `8,192` / `q8_0` (`43 MiB`) | `16` (`11 / 17`) | `60.1` | `27.13` | `11,632 MiB` *(656 MiB free)* | `5,914 MiB` | `3,138.6 MiB` |
| [`160E · Q3_K` 16K alloc (`170p/32g`)](results/v3/rtx3060-160e-ctx16384-q8kv.json) | `16,384` / `q8_0` (`85 MiB`) | `16` (`11 / 17`) | `60.2` | `27.02` | `11,601 MiB` *(687 MiB free)* | `5,948 MiB` | `3,140.2 MiB` |
| **[`192E · Q3_K` 2K primary run](results/v3/rtx3060-192e-q3k-v3.json)** | `2,048` / `f16` (`20 MiB`) | `20` (`14 / 14`) | `48.1` | **`25.50`** | `11,847 MiB` *(441 MiB free)* | `8,343 MiB` | `456.7 MiB` |
| **[`192E · Q3_K` 2K extended eval](results/v3/rtx3060-192e-q3k-v3-extended.json)** | `2,048` / `f16` (`20 MiB`) | `20` (`14 / 14`) | — | — | **`12,010 MiB`** *(278 MiB free)* | `8,406 MiB` | **`0.95 MiB`** *(999,424 B)* |
| [`192E · Q3_K` 8K alloc (`170p/32g`)](results/v3/rtx3060-192e-cpu22-ctx8192-q8kv.json) | `8,192` / `q8_0` (`43 MiB`) | `22` (`15 / 13`) | `44.6` | `22.95` | `10,975 MiB` *(1,313 MiB free)* | `8,766 MiB` | `636.0 MiB` |

- **Synthetic `llama-bench` (3 repeats, `-fa 1 -t 6 -lm none`):**
  - `160E · Q3_K` (`-ncmoe 16`, [bench160q3v3.json](results/v3/bench160q3v3.json)): **`157.38 ± 0.98 tok/s`** (`pp512`), **`29.88 ± 0.34 tok/s`** (`tg128`).
  - `192E · Q3_K` (`-ncmoe 20`, [bench192q3v3.json](results/v3/bench192q3v3.json)): **`104.34 ± 7.87 tok/s`** (`pp512`), **`23.41 ± 2.79 tok/s`** (`tg128`).
- **Host RAM constraints & variance:** **16 GB system RAM is constrained** when offloading MoE weights on a desktop OS. Under identical `--n-cpu-moe 16` `2K` settings, `160E · Q3_K` measured `29.69 tok/s` (`1,207.2 MiB` min free RAM, `11,230 MiB` peak VRAM) in the short timing run but `26.73 tok/s` (`123.37 MiB` min free RAM, `11,998 MiB` peak VRAM) across the full multi-suite run. For `192E · Q3_K` (`8,343–8,766 MiB` peak RSS), the extended CUDA run dropped to **`0.95 MiB` (`999,424 B`)** minimum available RAM (`12,010 MiB` peak VRAM). Although `llama-server` itself recorded `0 B` change in its process read counter after startup across checked runs, background OS/desktop activity can still exhaust free RAM and trigger host paging. We advise **24–32 GB system RAM for `192E · Q3_K` as an estimate**, and closing memory-heavy desktop apps on 16 GB systems.

---

## Design Findings & What Didn't Work

The upstream `NemoChonk-Nano-95B` text architecture stores **90.19 billion routed expert weights** across **28 routed layers × 512 experts** (`768 × 4096` projections) inside its `95.19B` total text parameters. Even at `1.0` bit per weight, routed weights alone occupy `10.50 GiB` before scales, dense weights, KV cache, or runtime buffers. Observed ablation findings:

1. **2-bit routed-expert builds (`Q2_0` / `IQ2_S`) collapsed on science reasoning:** Fitting entirely in 12 GB VRAM (`112E · Q2_0`, `24.69B`, `8.75 GB`) achieved `57.25 tok/s` short-prompt decode (`41/41` layers on GPU), but dropped to `24.0%` ARC-50 (`28.8%` ARC-250), `PPL 45.98`, and `0/8` on `Tools-8`. Keeping twice as many experts in 2-bit (`224E · Q2_0` at `14.33 GB` and `224E · IQ2_S` at `15.88 GB`, neither tested on `Tools-8`) scored below the 3-bit variants on ARC-50 (`38%–44%`, `PPL 26.33–27.69`). Even an unpruned `512E · Q2_0` control (`28.70 GB`, [inventory512.json](results/inventory512.json)) dropped to `66.3%` top-token agreement (`PPL 12.99`, [kld512.txt](results/kld512.txt)). Moving pruned experts to **3-bit `Q3_K`** with CPU MoE offloading yielded `PPL 9.53–10.83`, `80.4%–84.8%` ARC-250, and `8/8` `Tools-8`.
2. **Multi-domain calibration (`calibrate_v3.py`) & unseen-schema mock tool check:** Stage-2 calibration (`224E → 160E / 192E`) used `16 × 512` tokens (`81,920` expert assignments/layer on `224E · MXFP4`) spanning `ARC-Challenge` train (excluding all ARC-250 test IDs and case-folded stems), `WikiText-2` train prose, and small synthetic Python trace, `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`, and multilingual sets. Compared with an earlier `160E · Q3_K` build calibrated without those extra domains (`PPL 10.56`, `ARC-50 44/50`), the `v3` `160E · Q3_K` build showed `PPL 10.83`, `ARC-250 201/250 (80.4%)`, `8/8` `Tools-8`, and `7/8` `Short-8`. Because calibration includes tool-call formatting templates, we also ran a 24-prompt synthetic unseen-schema mock tool suite (`Tools-24` in [capabilities.py](scripts/capabilities.py), disjoint in tool names and schemas from both `Tools-8` and `calibrate_v3.py`): on reference CUDA, `160E · Q3_K` scored **`22/24` (`91.7%`)** and `192E · Q3_K` scored **`24/24` (`100.0%`)**.
3. **Layer-aware boundary `MXFP4` vs. all-down `MXFP4`:** In Stage-2 calibration (`selection-160-v3.json`, `224E → 160E`, `81,920` assignments/layer, mean `88.90%`), route coverage is lower in the early entry blocks (`L3–L9`: `81.6%–85.3%`) and slightly lower at output blocks (`L36–L37`: `88.2%–88.3%`) than across the core (`L10–L34`: `87.6%–93.9%`). Keeping those 8 boundary layers in **source `MXFP4`** (`16.14 GB`, `PPL 10.26`, `KLD 0.268` vs. `224E`) edged out keeping all 28 `ffn_down_exps` in source `MXFP4` (`16.76 GB`, `PPL 10.30`, `KLD 0.283`) while using `620 MB` less weight.

![Per-Layer Calibration Route Coverage](docs/figures/card_3_layer_routing_entropy.png)

### Screening Ablation Table (510-Token WikiText-2 & Matched ARC-50)

| Model / Ablation | Experts / Precision | Stored Params | File Size | Perplexity ↓ | KLD vs 224E ↓ | Matched ARC-50 ↑ | Short-8 ↑ | Tools-8 ↑ | Role |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 95.19B Text Reference | `512E` MXFP4 + Q8_0 | 95.19B | 53.38 GB | 5.58 | — | **46/50 (92%)** *(CPU)* | — | — | Converted text reference |
| **`224E · MXFP4`** | `224E` MXFP4 + Q8_0 | **44.43B** | **26.33 GB** | **7.08–7.09** | 0.000 | **44/50 (88%)** *(T4)* | **7/8** *(T4)* | **8/8** *(T4)* | **Prepared Comparison** |
| `224E · Q3_K` | `224E` Q3_K + Q4_K_M | 44.43B | 20.19 GB | 8.46 | 0.120 | 42/50 (84%) *(CPU)* | 7/8 *(CPU)* | 8/8 *(CPU)* | Ablation control |
| `160E · MXFP4` | `160E` MXFP4 + Q4_K_M | 33.15B | 18.19 GB | 9.00 | 0.198 | 45/50 *(v3 log)* / 44/50 *(hybrid)* | 5/8 *(CPU)* | 8/8 *(CPU)* | Optional patch (`hi-to-160mx.ncd`) |
| **`192E · Q3_K`** | `192E` Q3_K + Q4_K_M | **38.79B** | **17.76 GB** | **9.53** | **0.213** | **43/50** *(prefix CPU & CUDA)* / **44/50** *(ded. CPU)* | 6/8 *(CPU)* / **7/8** *(CUDA)* | **8/8** | **Prepared Larger Q3_K (`160-to-192-v3.ncd`)** |
| `160E · Boundary MXFP4` | `160E` Boundary MXFP4 + Q3_K | 33.15B | 16.14 GB | 10.26 | 0.268 | 41/50 (82%) *(CPU)* | 7/8 *(CPU)* | 8/8 *(CPU)* | Layer-aware ablation |
| `160E · Asym Down` | `160E` down=MXFP4, up=Q3_K | 33.15B | 16.76 GB | 10.30 | 0.283 | 41/50 (82%) *(CPU)* | 7/8 *(CPU)* | 8/8 *(CPU)* | Ablation control |
| **`160E · Q3_K`** | `160E` Q3_K + Q4_K_M | **33.15B** | **15.33 GB** | **10.83** | **0.304** | **42/50 (84%)** *(prefix CPU & CUDA)* | **7/8** *(CUDA `cpu16`)* | **8/8** | **Prepared Recommended** |
| `128E · MXFP4` | `128E` MXFP4 + Q4_K_M | 27.51B | 15.18 GB | 11.10 | — | 44/50 (88%) *(CPU)* | — | — | Same-size precision ablation |
| `224E · IQ2_S` | `224E` IQ2_S + Q4_K_M | 44.43B | 15.88 GB | 27.69 | — | 22/50 (44%) *(CPU)* | — | — | Collapsed 2-bit baseline |
| `224E · Q2_0` | `224E` Q2_0 + Q4_K_M | 44.43B | 14.33 GB | 26.33 | — | 19/50 (38%) *(CPU)* | 8/8 *(CPU)* | — | Collapsed 2-bit baseline |
| `112E · Q2_0` | `112E` Q2_0 + Q4_K_M | 24.69B | 8.75 GB | 45.98 | — | 12/50 (24%) *(CUDA)* | 4/8 *(CUDA)* | 0/8 *(CUDA)* | Collapsed 2-bit full-VRAM baseline |

### Known Caveats & Failure Modes

- **Greedy `<think>` repetition loop on `'cat' → 'gato'`:** The consistent `Short-8` failure across `160E · Q3_K` (`--n-cpu-moe 16`) and `192E · Q3_K` (CUDA) is the Spanish translation prompt at `temperature=0`, where `<think>` loops until hitting the 512-token cap ([rtx3060-160e-q3k-v3-cpu16-full.json](results/v3/rtx3060-160e-q3k-v3-cpu16-full.json)).
- **Run-to-run variation.** Greedy results varied by run, backend and offload setting (`192E · Q3_K`: `44/50` dedicated CPU ARC-50 vs. `43/50` ARC-250 CPU prefix and `43/50` CUDA; `6/8` Short-8 on CPU vs. `7/8` on CUDA; `160E · Q3_K`: `7/8` Short-8 at `--n-cpu-moe 16` vs. `6/8` at `--n-cpu-moe 18`). All runs are reported separately without combining backends.
- **Evaluation scope limits:** `WikiText-2` (`510` tokens), `ARC-50/250`, `MMLU-114`, `HellaSwag-200`, `Tools-8`, `Tools-24`, `Short-8`, `CRUXEval-50`, and `Vision-3` are diagnostic slices rather than full-leaderboard evaluations. `Tools-24` tests synthetic single-turn mock schemas and does not establish general multi-turn agentic reliability. The `mtp-MXFP4-Q8_0.gguf` log verifies CPU load-and-accept behavior on a repeated sentence only, not real-world GPU speedup. See [docs/methods.md](docs/methods.md) for full caveats.

---

## Reproducibility, License & Attribution

1. Pinned source checkpoint and `llama.cpp` revision (`c6a808e3c4b9dfd7f1691a891137490d6046c223`): [configs/source.json](configs/source.json).
2. Rebuild instructions from `224E · MXFP4 + imatrix_224_v3.gguf` or the pinned source shards: [docs/reproduce.md](docs/reproduce.md).
3. [Audit the saved results](docs/reproduce.md#audit-the-results-without-a-gpu), run the tests and regenerate the four figures.
4. [Run the separate ARC and near-full context checks](docs/reproduce.md#additional-evaluations). The tables above contain only the original runs.

- **Code license:** [Apache 2.0](LICENSE) for all compression scripts, launchers, and evaluation tooling — Copyright 2026 **Muhammad Saim** (`@saimcodes`).
- **Model license:** [Mistral 5 Ecosystem Open-Weight License](MODEL_LICENSE.md) for all model weights and derivatives. **Attribution notice 2026 - Mistral.**
- **Security & Citation:** See [SECURITY.md](SECURITY.md) and [CITATION.cff](CITATION.cff). Derived weights inherit upstream refusal-behavior edits from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`; keep endpoints bound locally and review generated code or tool calls before execution.

### Related MoE Compression Research

- **[`inkling-prune`](https://github.com/saim-x/inkling-prune)** — Loop-Aware Compression (`LA-Quant` & `LA-REAP`) for Inkling 2 Mini on 12 GB GPUs ([Zenodo DOI: `10.5281/zenodo.25058774`](https://doi.org/10.5281/zenodo.25058774) · [HF `LA-Quant` GGUF](https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF)).
- **[`qwen4-35b-a3b-s8`](https://github.com/saim-x/qwen4-35b-a3b-s8)** — Running Alibaba's 56.4B Qwen4-35B-A3B MoE offline on a stock 2017 Samsung Galaxy S8 ([Write-Up](https://saim-x.github.io/qwen4-35b-a3b-s8/blog/) · [HF GGUFs](https://huggingface.co/saimcodes/Qwen4-35B-A3B-S8-Turbo-GGUF)).

### Citation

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
