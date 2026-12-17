"""Pin and audit the source without allocating tensor payloads."""

import argparse
import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

LOCK = json.loads((Path(__file__).resolve().parents[1] / "configs/source.json").read_text())


def header(name, size, local=None):
    if local:
        with (local / name).open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if not 0 < n < 16 << 20:
                raise ValueError("Invalid header size")
            return f.read(n)
    import requests

    url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**LOCK) + name
    with requests.get(url, headers={"Range": "bytes=0-3145727"}, stream=True, timeout=120) as r:
        if r.status_code != 206 or r.headers["Content-Range"] != f"bytes 0-3145727/{size}":
            raise ValueError(f"Unexpected range for {name}")
        b = r.content
    (n,) = struct.unpack_from("<Q", b)
    if n > len(b) - 8:
        raise ValueError("Truncated header")
    return b[8 : 8 + n]


def inspect_shard(raw, total_size):
    records = json.loads(raw)
    records.pop("__metadata__", None)
    offset = 0
    for name, entry in sorted(records.items(), key=lambda pair: pair[1]["data_offsets"][0]):
        lo, hi = entry["data_offsets"]
        if lo != offset or hi <= lo:
            raise ValueError(f"Non-contiguous data for {name}")
        offset = hi
    if offset + len(raw) + 8 != total_size:
        raise ValueError("Size mismatch")
    return records


def audit(local=None, cache=None):
    groups = Counter()
    counts = Counter()
    shapes = Counter()
    layers = Counter()
    seen = set()
    stamps = {}
    for i, (name, spec) in enumerate(LOCK["shards"].items(), 1):
        raw = (
            (cache / f"header{i}.json").read_bytes() if cache else header(name, spec["size"], local)
        )
        stamps[name] = hashlib.sha256(raw).hexdigest()
        for key, t in inspect_shard(raw, spec["size"]).items():
            if key in seen:
                raise ValueError(f"Duplicate {key}")
            seen.add(key)
            if key.startswith("mtp_"):
                group = "mtp"
            elif key.startswith(("vision_", "patch_merger.", "pre_mm_")):
                group = "vision"
            elif m := re.fullmatch(r"layers\.(\d+)\.experts\.(\d+)\.w([12])\.weight(_scale)?", key):
                group = "routed"
                layers[int(m[1])] += 1
                shapes[(m[3], bool(m[4]), tuple(t["shape"]))] += 1
            else:
                group = "other_text"
            counts[group] += 1
            lo, hi = t["data_offsets"]
            groups[group] += hi - lo
    if len(layers) != 28 or set(layers.values()) != {512 * 4} or len(shapes) != 4:
        raise ValueError("Unexpected expert layout")
    if set(shapes.values()) != {28 * 512}:
        raise ValueError("Unexpected tensor count")
    params = 28 * 512 * 2 * 768 * 4096
    return {
        "header_sha256": stamps,
        "tensor_count": len(seen),
        "tensors": dict(counts),
        "payload_bytes": dict(groups),
        "source_layer_ids": sorted(layers),
        "routed_parameters": params,
        "routed_one_bit_bytes": params // 8,
        "total_payload_bytes": sum(groups.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--local", type=Path)
    group.add_argument("--cache", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))
