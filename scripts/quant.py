"""Quantize selected expert rows using measured activation second moments."""

import ctypes
from pathlib import Path

import numpy as np


def weights(sums, counts):
    counts = np.asarray(counts, dtype=np.float64).reshape(-1, 1)
    prior = sums.sum(axis=0, dtype=np.float64) / counts.sum()
    estimate = (sums + 8 * prior) / (counts + 8)
    avg = estimate.mean(axis=1, keepdims=True)
    if not np.isfinite(estimate).all() or np.any(estimate < 0) or np.any(avg <= 0):
        raise ValueError("Invalid activation magnitude")
    return np.ascontiguousarray(0.1 + 0.9 * estimate / avg, dtype=np.float32)


def compress(src, w):
    n, rows, stride = src.shape
    cols = stride // 17 * 32
    if (
        stride % 34
        or w.shape != (n, cols)
        or src.dtype != np.uint8
        or w.dtype != np.float32
        or not src.flags.c_contiguous
        or not w.flags.c_contiguous
    ):
        raise ValueError("Invalid native input layout")
    dst = np.empty((n, rows, cols // 64 * 18), np.uint8)
    native = ctypes.CDLL(str(Path(__file__).with_name("libquant.so"))).quant
    native.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    native.restype = None
    native(src.ctypes.data, w.ctypes.data, dst.ctypes.data, n, rows, cols)
    return dst
