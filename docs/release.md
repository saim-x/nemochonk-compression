# Windows runtime and model downloads

The GitHub pre-release `v0.1.0-rc.1` hosts the **Windows runtime** used by the current [launcher](https://github.com/saim-x/nemochonk-compression/blob/main/start.ps1). Its historical model notes and checksum attachment describe the initial two-bit experiments. For the current weights, use the [current manifest](https://github.com/saim-x/nemochonk-compression/blob/main/SHA256SUMS) and [model card](https://github.com/saim-x/nemochonk-compression/blob/main/docs/model-card.md).

- The Windows x64 AVX2 runtime archive is `nemochonk-win-x64-avx2.zip`. Its SHA-256 is `fabef794a3795454103e79d9c2381d5f11c950469e0fab434cc5f13d62fea5a1`. It contains the compiled programs, revision and notices. The launcher retrieves CUDA libraries separately.
- [Hugging Face](https://huggingface.co/saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF) hosts the 160E Q3_K and 224E MXFP4 GGUFs. The 192E Q3_K file is reconstructed locally from 160E Q3_K and a 2.51 GB patch. The optional 160E MXFP4 file has a separate patch and requires the 224E parent.
- Follow the [current setup instructions](https://github.com/saim-x/nemochonk-compression#readme) and [reproduction guide](https://github.com/saim-x/nemochonk-compression/blob/main/docs/reproduce.md). Do not use the obsolete 112E or 224E Q2_0 files as patch inputs.

The code and model weights have separate licenses. See [model terms](https://github.com/saim-x/nemochonk-compression/blob/main/MODEL_LICENSE.md).

Attribution notice 2026 - Mistral.
