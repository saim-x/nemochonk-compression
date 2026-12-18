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
  - experimental
---

# NemoChonk Nano Uncensored · 12 GB experiments

These experimental GGUFs by Muhammad Saim target a GeForce RTX 3060 with 12 GB VRAM. Both models come from the exact OpenUncensored checkpoint linked below. The source has 95B text parameters. The derivatives retain 24.69B and 44.43B parameters respectively. Both lose substantial accuracy on next-token prediction.

[Source and evaluation](https://github.com/saim-x/nemochonk-compression) · [Parent weights](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2) · [SHA-256 checksums](SHA256SUMS) · [Model license](LICENSE.md)

## Choose a file

| File | GB | Purpose |
|---|---:|---|
| `NemoChonk-112E-Q2_0-Q4_K_M.gguf` | 8.75 | Text model targeting 12 GB GPUs |
| `NemoChonk-224E-Q2_0-Q4_K_M.gguf` | 14.33 | Larger text model requiring host offload on a 12 GB card |
| `mmproj-F16.gguf` | 3.34 | Optional vision projector |
| `mtp-MXFP4-Q8_0.gguf` | 3.53 | Optional multi-token prediction draft model |

Choose one text file. Each auxiliary file consumes additional memory. The Windows launcher starts with text only. The two text models keep ten active experts in each of 28 routed layers. The expert weights use signed Q2_0 scales. Other weights use mixed precision, primarily Q4_K. Both are structurally pruned.

## Run

Use the [Windows launcher and setup instructions](https://github.com/saim-x/nemochonk-compression#quickstart) or build [this llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223) with CUDA. The development revision implements this architecture and Q2_0. Compatibility with other clients has not been established.

```bash
llama-server -m NemoChonk-112E-Q2_0-Q4_K_M.gguf -ngl 99 --fit off -lm none \
  -c 2048 -np 1 -fa on -b 256 -ub 128 --jinja --cache-ram 0 --ctx-checkpoints 0 \
  --host 127.0.0.1 --port 8080
```

## Measured limits

**Use these files for compression research.** The 112E build scored 72/250 on a four-choice ARC-Challenge slice, close to chance. For the same first 50 items, the converted reference scored 46/50, the 224E build 19/50 and the 112E build 12/50. The reference and 224E ran on CPU. The 112E model ran on the RTX 3060.

At a 512-token limit, 224E passed eight of eight short instructions and 112E passed four. The 112E build returned three correct answers on 50 CRUXEval code traces, with 45 truncated responses, and produced no structured calls in eight mock tool tests. See the [evaluation summary](results/summary.json). Avoid relying on these models for autonomous actions or production coding.

On an RTX 3060 12 GB with 16 GB host RAM, 112E generated a median **57.25 tokens/s** in [three warmed 32-token trials](https://github.com/saim-x/nemochonk-compression/blob/main/results/rtx3060-112e-2048-cpu0.json). At 2,048 context, peak total device usage was 11,387 MiB, including the desktop. Windows also reported shared GPU memory. The 224E build has CPU results only.

| Model | Perplexity ↓ | KL in nats ↓ | Same top token ↑ |
|---|---:|---:|---:|
| Converted reference, MXFP4 experts and Q8_0 dense | 5.58 | 0 | 100% |
| All 512 experts, Q2_0 and Q4_K_M | 12.99 | 0.860 | 66.3% |
| 224E | 26.33 | 1.622 | 53.9% |
| 112E | 45.98 | 2.202 | 46.3% |

These are paired scores over 510 positions in the first two 512-token chunks of WikiText-2 raw test. Top-token agreement measures how often the candidate and reference choose the same next token. It does not estimate the fraction of general ability preserved. The calibration sample contained 1,536 tokens. The [measurements and controls](https://github.com/saim-x/nemochonk-compression/tree/main/results) document this limitation.

In CPU compatibility tests, 224E with the projector identified the left color on three of three two-color panels. Its MTP companion accepted 19 of 20 proposed tokens in one 32-token generation. These narrow checks establish neither GUI grounding accuracy nor a speed advantage.

## Use and attribution

Attribution notice 2026 - Mistral. The Mistral 5 Ecosystem Open-Weight License applies to the model and its derivatives. Consult its commercial and service provisions before deploying.

This model inherits the upstream modification to refusal behavior. Outputs can be inaccurate or unsuitable for unmoderated use. Keep test endpoints local. Review generated code before running it.
