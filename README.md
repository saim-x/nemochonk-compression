# NemoChonk Nano on a 12 GB RTX 3060

Private research build for [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored). The hardware target is a GeForce RTX 3060 with 12 GB VRAM and a 16 GB host. Model candidates are experimental until measured on that hardware.

## How much needs to fit?

The [source audit](results/audit.json) accounts for 60,861 tensors across four safetensors shards. The 28 routed layers each select ten of 512 experts. Their two projections operate through a 768-dimensional latent space. Together they account for 90,194,313,216 weights. At one bit each these would occupy 10.5 GiB before scales, dense tensors, caches or scratch space.

| Component | Source bytes |
|---|---:|
| Packed routed experts and scales | 47,915,728,896 |
| Other text tensors | 10,150,420,926 |
| Vision | 3,339,231,232 |
| Multi-token prediction | 1,878,470,656 |

## Design

1. Pin and check the [original checkpoint and runtime](configs/source.json). Convert routed weights losslessly from packed MXFP4. The text reference uses Q8_0 on eligible dense tensors.
2. Collect routing counts and squared activations on [mixed calibration text](scripts/calibration.py). Compare frequency selection with a ranking that also accounts for the magnitude of inputs to each expert's down projection.
3. Remap both projection stacks, the router matrix, its selection bias and importance statistics with identical per-layer indices. Keep ten active experts and every shared expert. Evaluate smaller GPU and larger hybrid budgets separately.
4. Optimize a signed FP16 scale for each group of 64 weights. The exported codes use llama.cpp's standard Q2_0 packing. A separate test checks decoding against GGML. Code-level parity alone says nothing about language quality.

This project builds on [Inkling's compression work](https://github.com/saim-x/inkling-prune). NemoChonk uses a different hybrid architecture. Its draft head, calibration, context limits and benchmarks need independent verification.

## Source and terms

- [Private model staging](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF)
- [Pinned llama.cpp development branch](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223)
- [Apache 2.0 for project code](LICENSE) and [Mistral 5 Ecosystem Open-Weight License for model materials](MODEL_LICENSE.md). Attribution notice 2026 - Mistral. See the license for conditions on commercial and hosted use.
