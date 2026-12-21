"""Compare available RAM and VRAM to estimates for one direct-load CUDA server."""

import argparse
import math
import os
import subprocess
import time
from pathlib import Path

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
    "NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf": 412.5,
    "NemoChonk-160E-LAMix-Q4_K_M-v3.gguf": 441,
    "NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf": 495,
    "NemoChonk-160E-MXFP4-Q4_K_M-v2.gguf": 510,
    "NemoChonk-224E-MXFP4-Q8_0-v2.gguf": 714,
}

# File, default block cutoff, host embedding MiB, combined model buffer MiB.
# Derived from the single-device placement lines in the three reference logs.
LAYOUTS = {
    "160E": ("NemoChonk-160E-Q3_K-Q4_K_M-v3.gguf", 16, 432, 14597.35),
    "192E": ("NemoChonk-192E-Q3_K-Q4_K_M-v3.gguf", 20, 432, 16917.85),
    "224E": ("NemoChonk-224E-MXFP4-Q8_0-v2.gguf", 26, 816, 25092.97),
}


def estimate(model, cpu_moe, context=2048):
    per_layer = EXPERT_MIB.get(model.name)
    if not per_layer:
        return None
    layout = next((v for v in LAYOUTS.values() if v[0] == model.name), None)
    embedding, total = layout[2:] if layout else (432, model.stat().st_size / 2**20)
    host = embedding + sum(layer < cpu_moe for layer in ROUTED) * per_layer
    # Allow for runtime buffers and desktop activity. Budget f16 for any extra KV,
    # even when the launcher uses the more compact q8_0 cache.
    extra_kv = max(0, context - 2048) * 20 / 2048
    return max(4608, math.ceil(host + 1792)), math.ceil(total - host + 1024 + extra_kv)


def available():
    try:
        import psutil

        ram = psutil.virtual_memory().available // 2**20
    except (ImportError, OSError):
        ram = None
    # CUDA ordinals may be remapped. Don't report GPU 0 as the target by guesswork.
    try:
        readings = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).splitlines()
        if len(readings) == 1 and os.environ.get("CUDA_VISIBLE_DEVICES", "0") == "0":
            return ram, int(readings[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return ram, None


def check(variant, context, cpu_moe=None):
    filename, default, _, _ = LAYOUTS[variant]
    if cpu_moe is None:
        cpu_moe = 22 if variant == "192E" and context > 2048 else default
    needed = estimate(Path(filename), cpu_moe, context)
    free = available()
    print(f"{variant} | context {context} | --n-cpu-moe {cpu_moe} | single GPU estimate")
    for label, have, need in zip(("RAM", "VRAM"), free, needed, strict=True):
        value = f"{have} MiB" if have is not None else "unknown"
        print(f"{label}: {value} available, estimated {need} MiB needed")
    if any(have is not None and have < need for have, need in zip(free, needed, strict=True)):
        print(
            "WARNING: Low free memory. Close other workloads or retry later to avoid paging or failure."
        )
        return 1
    if None in free:
        print("Memory check incomplete. Check psutil, nvidia-smi and the selected GPU.")
        return 2
    return 0


def wait_for_memory(model, cpu_moe, gpu, seconds, context=2048):
    import psutil

    needed = estimate(model, cpu_moe, context)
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
                "Low free memory. Retry later or adjust --cpu-moe after checking RAM and VRAM."
            )
        time.sleep(min(30, remaining))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=LAYOUTS, type=str.upper)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--cpu-moe", type=int)
    parser.add_argument("--advisory", action="store_true", help="Warn without stopping a launcher")
    args = parser.parse_args()
    if not 256 <= args.context <= 131072 or (
        args.cpu_moe is not None and not 0 <= args.cpu_moe <= 40
    ):
        parser.error("context must be 256..131072 and cpu-moe must be 0..40")
    status = check(args.variant, args.context, args.cpu_moe)
    raise SystemExit(0 if args.advisory else status)
