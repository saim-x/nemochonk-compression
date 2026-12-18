"""Byte-exact GGUF upgrade. Only pack needs the pinned gguf-py library."""

import argparse
import hashlib
import os
import shutil
import struct
from pathlib import Path

MAGIC = b"NCD1"
OP = struct.Struct("<qQ")
LIMIT = 16 * 1024 * 1024


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


def pieces(path):
    import gguf

    tensors = sorted(gguf.GGUFReader(path).tensors, key=lambda t: t.data_offset)
    pos = 0
    with path.open("rb") as f:
        for tensor in tensors:
            size = int(tensor.n_bytes)
            start = int(tensor.data_offset)
            while pos < start:
                data = f.read(min(LIMIT, start - pos))
                if not data:
                    raise EOFError("Incomplete header")
                yield pos, data
                pos += len(data)
            if pos != start:
                raise ValueError("Overlap in tensor directory")
            stride = size // int(tensor.shape[2]) if "_exps.weight" in tensor.name else LIMIT
            if not 0 < stride <= LIMIT:
                raise ValueError("Invalid expert size")
            while size:
                data = f.read(min(size, stride))
                if not data:
                    raise EOFError("Incomplete model")
                yield pos, data
                size -= len(data)
                pos += len(data)
        while data := f.read(LIMIT):
            yield pos, data
            pos += len(data)


def pack(source, target, delta):
    index = {}
    old = hashlib.sha256()
    for offset, data in pieces(source):
        old.update(data)
        index[hashlib.sha256(data).digest()] = offset
    new = hashlib.sha256()
    with delta.open("xb") as out:
        out.write(MAGIC + old.digest() + bytes(32))
        out.write(struct.pack("<Q", target.stat().st_size))
        for _, data in pieces(target):
            new.update(data)
            offset = index.get(hashlib.sha256(data).digest(), -1)
            out.write(OP.pack(offset, len(data)))
            if offset == -1:
                out.write(data)
        out.seek(36)
        out.write(new.digest())
    print("Patch", delta.stat().st_size, digest(delta).hex())


def apply(source, delta, target, expected):
    if target.exists():
        raise FileExistsError(target)
    temp = target.with_suffix(".upgrade.partial")
    with source.open("rb") as base, delta.open("rb") as patch:
        if patch.read(4) != MAGIC or patch.read(32) != digest(source):
            raise ValueError("Incorrect source file or patch version")
        if patch.read(32).hex() != expected.lower():
            raise ValueError("Target does not match the release manifest")
        remaining = struct.unpack("<Q", patch.read(8))[0]
        if not 0 < remaining <= 128 * 1024**3:
            raise ValueError("Invalid output size")
        reusable = temp.stat().st_size if temp.exists() else 0
        if shutil.disk_usage(target.parent).free + reusable < remaining + 1024**3:
            raise ValueError("Insufficient free space to reconstruct the model")
        sha = hashlib.sha256()
        with temp.open("wb") as out:
            while remaining:
                offset, size = OP.unpack(patch.read(OP.size))
                if not 0 < size <= min(LIMIT, remaining) or offset < -1:
                    raise ValueError("Invalid patch operation")
                if offset >= 0:
                    base.seek(offset)
                data = (base if offset >= 0 else patch).read(size)
                if len(data) != size:
                    raise EOFError("Incomplete patch or model")
                out.write(data)
                sha.update(data)
                remaining -= size
            if patch.read(1) or sha.hexdigest() != expected.lower():
                raise ValueError("Output digest mismatch")
    os.replace(temp, target)
    print("Verified", target.name, sha.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pack", "apply"])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("patch", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "SHA256SUMS"
    )
    args = parser.parse_args()
    if args.mode == "pack":
        pack(args.source, args.target, args.patch)
    else:
        hashes = dict(s.split("  ")[::-1] for s in args.manifest.read_text().splitlines())
        apply(args.source, args.patch, args.target, hashes[args.target.name])
