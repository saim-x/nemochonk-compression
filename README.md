# NemoChonk Nano on a 12 GB RTX 3060

Expert pruning and activation-weighted quantization for [OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2). The target machine has a GeForce RTX 3060 with 12 GB VRAM and 16 GB system memory.

[Model files](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF) · [Checksums](SHA256SUMS) · [Methods](docs/methods.md) · [Reproduce](docs/reproduce.md) · [Raw results](results)

**Experimental.** The 8.75 GB text model retains 112 experts per layer and 24.69B parameters. The 14.33 GB version retains 224 experts and 44.43B parameters. The larger file alone exceeds the card's capacity. Both lose substantial next-token accuracy relative to a converted 95B reference.

## Quickstart

Use Windows x64, PowerShell 7, Python 3.11+, an AVX2 CPU, an NVIDIA driver compatible with CUDA 12.4 and a dedicated folder with at least 13 GB free. GitHub CLI and Hugging Face must have access to the repositories. Sign in with `gh auth login` and `hf auth login` if needed.

```powershell
gh repo clone saim-x/nemochonk-compression
Set-Location nemochonk-compression
python -m pip install requests huggingface-hub
./start.ps1 -WorkDir E:\nemochonk-3060
```

The [launcher](start.ps1) verifies the pinned runtime ZIP and CUDA archives, resumes any interrupted model download, and checks the entire GGUF against [SHA256SUMS](SHA256SUMS). It serves a single text session at `http://127.0.0.1:8080`. Stop it with Ctrl+C. To build the runtime from source, see [Windows and CUDA](docs/reproduce.md#windows-and-cuda).

In a second PowerShell window, try a short request. The token limit includes reasoning.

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

## Quality trade-off

![File size and paired top-token agreement](docs/fidelity.svg)

| Expert selection | Text file | Perplexity ↓ | KL in nats ↓ | Same top token ↑ |
|---|---:|---:|---:|---:|
| 512E MXFP4 reference, Q8_0 dense | 53.38 GB | 5.58 | 0 | 100% |
| 512E Q2_0 control | 28.70 GB | 12.99 | 0.860 | 66.3% |
| 112E MXFP4 control | 13.68 GB | 24.39 | 1.521 | 55.9% |
| 224E Q2_0 | 14.33 GB | 26.33 | 1.622 | 53.9% |
| 112E Q2_0 | 8.75 GB | 45.98 | 2.202 | 46.3% |

The [paired comparison](results/paired.json) scores 510 next-token positions from two 512-token WikiText-2 raw test chunks. All rows after the reference use Q4_K_M for the dense pass. At the same 112E expert count, preserving MXFP4 nearly halves perplexity but adds 4.93 GB. At fixed low precision, retaining more experts helps. Neither intervention recovers reference quality on its own. The small sample cannot establish a general ranking between similarly scoring models.

The [vision projector](results/vision.json) passed three of three synthetic left-color prompts on 224E. The [draft head](results/draft.json) accepted 19 of 20 proposals in a single 32-token trial. Both checks ran on CPU. Each companion adds more than 3 GB to the download. The launcher leaves them off.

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

- [Model card and use limitations](docs/model-card.md)
- [Pinned llama.cpp development branch](https://github.com/ggml-org/llama.cpp/commit/c6a808e3c4b9dfd7f1691a891137490d6046c223)
- [Apache 2.0 for project code](LICENSE) and [Mistral 5 Ecosystem Open-Weight License for model materials](MODEL_LICENSE.md). Attribution notice 2026 - Mistral. See the license for conditions on commercial and hosted use.
