"""Estimate free memory for the two measured Q2_0 text files before starting a run."""

import time

import psutil

ROUTED = (
    3,
    4,
    5,
    7,
    8,
    9,
    10,
    12,
    13,
    14,
    15,
    17,
    18,
    19,
    20,
    22,
    23,
    24,
    25,
    27,
    28,
    29,
    30,
    32,
    33,
    34,
    36,
    37,
)
EXPERT_MIB = {
    "NemoChonk-112E-Q2_0-Q4_K_M.gguf": 189,
    "NemoChonk-224E-Q2_0-Q4_K_M.gguf": 378,
    "NemoChonk-160E-Q3_K-Q4_K_M-v2.gguf": 413,
    "NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf": 413,
    "NemoChonk-160E-LAMix-Q4_K_M-v3.gguf": 441,
    "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf": 495,
    "NemoChonk-160E-MXFP4-Q4_K_M-v2.gguf": 510,
}


def estimate(model, cpu_moe):
    per_layer = EXPERT_MIB.get(model.name)
    if not per_layer:
        return None
    # GGUF text weights, host-side embedding, and conservative runtime allowances.
    host = 432 + sum(layer < cpu_moe for layer in ROUTED) * per_layer
    cuda = round(model.stat().st_size / 2**20) - host
    return max(4608, host + 1792), cuda + 1024


def wait_for_memory(model, cpu_moe, gpu, seconds):
    needed = estimate(model, cpu_moe)
    if not needed or seconds <= 0:
        return
    deadline = time.monotonic() + seconds
    while True:
        device = gpu()
        free = psutil.virtual_memory().available // 2**20, device["total_mib"] - device["used_mib"]
        if all(x >= y for x, y in zip(free, needed, strict=True)):
            return
        print(f"Waiting for RAM/VRAM in MiB. Free {free}, estimated need {needed}", flush=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "Low free memory. Retry later, change --cpu-moe or use --wait-memory 0."
            )
        time.sleep(min(30, remaining))
