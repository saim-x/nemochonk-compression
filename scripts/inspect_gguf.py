"""Inspect the final GGUF inventory and reject incompatible expert formats."""

import argparse
import json
from collections import Counter
from pathlib import Path

import gguf
import numpy as np


def inspect(path, keep, fmt="Q2_0"):
    reader = gguf.GGUFReader(path)
    fields = reader.fields
    if fields["general.architecture"].contents() != "nemochonk":
        raise ValueError("Expected NemoChonk")
    if fields["nemochonk.expert_count"].contents() != keep:
        raise ValueError("Expert count mismatch")
    if fields["nemochonk.expert_used_count"].contents() != 10:
        raise ValueError("Incorrect active expert count")
    tensors = {t.name: t for t in reader.tensors}
    layers = [name.split(".")[1] for name in tensors if name.endswith(".ffn_up_exps.weight")]
    if len(layers) != 28:
        raise ValueError("Unexpected routed layer count")
    negative = 0
    samples = 0
    for layer in layers:
        for name, shape in [
            ("ffn_up_exps.weight", (768, 4096, keep)),
            ("ffn_down_exps.weight", (4096, 768, keep)),
            ("ffn_gate_inp.weight", (3072, keep)),
            ("exp_probs_b.bias", (keep,)),
        ]:
            t = tensors[f"blk.{layer}.{name}"]
            if tuple(t.shape[: len(shape)]) != shape or any(i != 1 for i in t.shape[len(shape) :]):
                raise ValueError(f"Invalid {t.name} shape {t.shape}")
            if "exps" in name:
                if t.tensor_type.name != fmt:
                    raise ValueError(f"Lost {fmt} codes for {t.name}")
                if fmt != "Q2_0":
                    continue
                sample = t.data.reshape(keep, shape[1], -1)[0, :128]
                scales = sample.reshape(-1, 18)[:, :2].copy().view("<f2")
                if not np.isfinite(scales).all():
                    raise ValueError("Non-finite scale")
                negative += int((scales < 0).sum())
                samples += scales.size
    if fmt == "Q2_0" and not 0 < negative < samples:
        raise ValueError("No signed scale variation in sample")
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "experts": keep,
        "tensor_types": dict(Counter(t.tensor_type.name for t in reader.tensors)),
        "parameters": sum(int(t.n_elements) for t in reader.tensors),
        "scale_sample": samples,
        "negative_scales": negative,
        "chat_template": "tokenizer.chat_template" in fields,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--keep", type=int, required=True)
    p.add_argument("--fmt", choices=["MXFP4", "Q2_0", "IQ2_S", "Q3_K"], default="Q2_0")
    opts = p.parse_args()
    print(json.dumps(inspect(opts.path, opts.keep, opts.fmt), indent=2))
