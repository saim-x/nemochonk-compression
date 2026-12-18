"""Combine disjoint routing profiles, then subset the already quantized 512E control."""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from prune import matrix, plan, write_subset


def read_profile(path):
    reader = gguf.GGUFReader(path)
    return {
        t.name: matrix(t.data)
        for t in reader.tensors
        if "ffn_down_exps.weight.in_sum2" in t.name
        or t.name.endswith(("ffn_up_exps.weight.counts", "ffn_down_exps.weight.counts"))
    }


def combine(a, b):
    if a.keys() != b.keys() or len(a) != 28 * 3:
        raise ValueError("Expected complete matching profiles")
    for k, v in a.items():
        if v.shape != b[k].shape:
            raise ValueError("Mismatched profile shape")
        if k.endswith(".counts") and not (v.sum() == b[k].sum() == 15360):
            raise ValueError("Expected exactly three 512-token chunks per profile")
    return {k: np.add(t, b[k], dtype=np.float64) for k, t in a.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("extra", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--keep", type=int, default=112)
    args = p.parse_args()
    layers = plan(
        combine(read_profile(args.original), read_profile(args.extra)), args.keep, "energy"
    )
    args.out.with_suffix(".json").write_text(json.dumps(layers, indent=2) + "\n")
    write_subset(gguf.GGUFReader(args.control), args.out, layers, args.keep)
