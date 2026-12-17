"""Cross-check Python, the custom encoder and the pinned GGML shared library."""

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
from quant import compress


def compare(src, w, library, native):
    n = src.size // 17 * 32
    x = np.empty(n, np.float32)
    y = np.empty_like(x)
    ref = np.empty_like(x)
    raw = np.empty(n // 64 * 18, dtype=np.uint8)

    def call(name, source, dest):
        f = getattr(library, name)
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        f.restype = None
        f(source.ctypes.data, dest.ctypes.data, n)

    call("dequantize_row_mxfp4", src, x)
    call("quantize_row_q2_0_ref", x, raw)
    call("dequantize_row_q2_0", raw, ref)
    call("dequantize_row_q2_0", native, y)
    packed = native.reshape(-1, 18)
    codes = (packed[:, 2:, None] >> np.arange(0, 8, 2)) & 3
    scales = packed[:, :2].copy().view("<f2").astype(np.float32)
    decoded = (codes.reshape(-1, 64) - 1) * scales
    np.testing.assert_array_equal(y, decoded.ravel())
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite output")

    def nmse(z):
        return float(
            np.sum((x - z).reshape(len(w), -1, w.shape[-1]) ** 2 * w)
            / np.sum(x.reshape(len(w), -1, w.shape[-1]) ** 2 * w)
        )

    return {
        "values": n,
        "ggml_decode_max_error": float(abs(y - decoded.ravel()).max()),
        "negative_scale_rate": float((scales < 0).mean()),
        "reference_nmse": nmse(ref),
        "signed_nmse": nmse(y),
    }


if __name__ == "__main__":
    lib = ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
    rng = np.random.default_rng(3060)
    results = []
    for rows, cols in [(4096, 768), (768, 4096)]:
        src = rng.integers(256, size=(2, rows, cols // 32 * 17), dtype=np.uint8)
        src[:, :, ::17] = rng.integers(118, 124, size=src[:, :, ::17].shape, dtype=np.uint8)
        w = rng.uniform(0.1, 2, size=(2, 1, cols)).astype(np.float32)
        start = time.perf_counter()
        native = compress(src, w[:, 0])
        elapsed = time.perf_counter() - start
        result = compare(src, w, lib, native)
        if result["signed_nmse"] >= result["reference_nmse"]:
            raise AssertionError("Synthetic test failed to improve on reference")
        results.append(dict(rows=rows, cols=cols, seconds=elapsed, **result))
    print(
        json.dumps(
            {"input": "synthetic MXFP4 blocks", "seed": 3060, "results": results},
            indent=2,
        )
    )
