# NemoChonk Nano for RTX 3060 · v0.1.0-rc.1

This research release ships a Windows x64 AVX2 runtime, two experimental text GGUFs, a vision projector, an MTP draft model and reproducible evaluation scripts.

## Findings

- The 8.75 GB build ran on an RTX 3060 with 12 GB VRAM and a 16 GB host. Median server generation was 57.25 tok/s. Peak total device usage was 11,387 MiB at a 2,048-token context.
- The larger 14.33 GB build completed eight short instructions with a 512-token budget. It requires host offload on a 12 GB card and was tested on CPU.
- The converted reference answered 46/50 matched ARC-Challenge items correctly. The 224E build scored 19/50 and the 112E build scored 12/50. The smaller build produced no valid calls on eight mock tool prompts. These results do not support production use.

## Getting started

Follow the [Windows quickstart](https://github.com/saim-x/nemochonk-compression#quickstart). The launcher verifies the runtime ZIP and retrieves the CUDA files separately from the pinned upstream release. It checks the model SHA-256 before starting a loopback server. The ZIP contains the compiled llama.cpp programs and license notices. Weights are hosted separately on [Hugging Face](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF).

[Scores and raw records](https://github.com/saim-x/nemochonk-compression/tree/main/results) · [Reproduction guide](https://github.com/saim-x/nemochonk-compression/blob/main/docs/reproduce.md) · [Model license](https://github.com/saim-x/nemochonk-compression/blob/main/MODEL_LICENSE.md)

Attribution notice 2026 - Mistral.
