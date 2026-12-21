"""Byte-exact GGUF upgrade. Only pack needs the pinned gguf-py library."""

import argparse
import hashlib
import os
import re
import shutil
import struct
import tempfile
from pathlib import Path

MAGIC = b"NCD1"
OP = struct.Struct("<qQ")
LIMIT = 16 * 1024 * 1024
MAX_OUTPUT_BYTES = 128 * 1024**3
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def digest(path: Path) -> bytes:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


def _validate_hex_sha256(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Invalid {label}: expected hex SHA-256 string")
    norm = value.strip().lower()
    if not HEX64_RE.fullmatch(norm):
        raise ValueError(f"Invalid {label}: {value!r}")
    return norm


def load_manifest(manifest: Path) -> dict[str, str]:
    locked: dict[str, str] = {}
    for lineno, raw in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed manifest line {lineno} in {manifest}: {raw!r}")
        sha = _validate_hex_sha256(parts[0], f"manifest digest on line {lineno}")
        name = parts[1].strip()
        if not name:
            raise ValueError(f"Missing filename on manifest line {lineno} in {manifest}")
        if name in locked and locked[name] != sha:
            raise ValueError(f"Conflicting manifest entries for {name!r} in {manifest}")
        locked[name] = sha
    return locked


def _read_exact(stream, size: int, message: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(message)
    return data


def pieces(path: Path):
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


def pack(source: Path, target: Path, delta: Path):
    if delta.exists():
        raise FileExistsError(delta)
    delta.parent.mkdir(parents=True, exist_ok=True)
    index = {}
    old = hashlib.sha256()
    for offset, data in pieces(source):
        old.update(data)
        index[hashlib.sha256(data).digest()] = offset
    new = hashlib.sha256()
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=delta.parent,
            prefix=f".{delta.name}.",
            suffix=".pack.partial",
            delete=False,
        ) as out:
            temp_path = Path(out.name)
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
            out.flush()
            os.fsync(out.fileno())
        if delta.exists():
            raise FileExistsError(delta)
        os.replace(temp_path, delta)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    print("Patch", delta.stat().st_size, digest(delta).hex())


def apply(
    source: Path,
    delta: Path,
    target: Path,
    expected: str,
    *,
    expected_source: str | None = None,
    expected_patch: str | None = None,
    min_free_bytes: int = 1024**3,
):
    expected_hex = _validate_hex_sha256(expected, "expected target digest")
    expected_source_hex = (
        _validate_hex_sha256(expected_source, "expected source digest")
        if expected_source is not None
        else None
    )
    expected_patch_hex = (
        _validate_hex_sha256(expected_patch, "expected patch digest")
        if expected_patch is not None
        else None
    )

    if not source.is_file():
        raise FileNotFoundError(f"Source file not found: {source}")
    if not delta.is_file():
        raise FileNotFoundError(f"Patch file not found: {delta}")
    if target.exists():
        raise FileExistsError(target)

    resolved_target = target.resolve()
    if resolved_target == source.resolve() or resolved_target == delta.resolve():
        raise ValueError("Target path must differ from source and patch paths")

    if expected_patch_hex is not None:
        actual_patch_hex = digest(delta).hex()
        if actual_patch_hex != expected_patch_hex:
            raise ValueError(
                f"Patch SHA-256 mismatch for {delta}: expected {expected_patch_hex}, got {actual_patch_hex}"
            )

    source_digest = digest(source)
    if expected_source_hex is not None and source_digest.hex() != expected_source_hex:
        raise ValueError(
            f"Source SHA-256 mismatch for {source}: expected {expected_source_hex}, got {source_digest.hex()}"
        )

    base_size = source.stat().st_size
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None

    try:
        with source.open("rb") as base, delta.open("rb") as patch:
            magic = _read_exact(patch, 4, "Incomplete patch header (magic)")
            if magic != MAGIC:
                raise ValueError("Invalid patch magic header")
            header_src = _read_exact(patch, 32, "Incomplete patch header (source digest)")
            if header_src != source_digest:
                raise ValueError("Incorrect source file or patch version")
            header_dst = _read_exact(patch, 32, "Incomplete patch header (target digest)")
            if header_dst.hex() != expected_hex:
                raise ValueError("Target does not match the release manifest")
            remaining = struct.unpack(
                "<Q", _read_exact(patch, 8, "Incomplete patch header (size)")
            )[0]
            if not 0 < remaining <= MAX_OUTPUT_BYTES:
                raise ValueError("Invalid output size")

            free = shutil.disk_usage(target.parent).free
            if free < remaining + min_free_bytes:
                raise ValueError("Insufficient free space to reconstruct the model")

            sha = hashlib.sha256()
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".upgrade.partial",
                delete=False,
            ) as out:
                temp_path = Path(out.name)
                while remaining:
                    offset, size = OP.unpack(
                        _read_exact(patch, OP.size, "Incomplete patch operation header")
                    )
                    if not 0 < size <= min(LIMIT, remaining) or offset < -1:
                        raise ValueError("Invalid patch operation")
                    if offset >= 0:
                        if offset + size > base_size:
                            raise ValueError("Patch source offset out of bounds")
                        base.seek(offset)
                        data = _read_exact(base, size, "Incomplete source model read")
                    else:
                        data = _read_exact(patch, size, "Incomplete literal payload in patch")
                    out.write(data)
                    sha.update(data)
                    remaining -= size
                if patch.read(1):
                    raise ValueError("Unexpected trailing data in patch")
                if sha.hexdigest() != expected_hex:
                    raise ValueError("Output digest mismatch")
                out.flush()
                os.fsync(out.fileno())
        if target.exists():
            raise FileExistsError(target)
        os.replace(temp_path, target)
    except BaseException:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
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
    parser.add_argument("--expected-source", help="Optional override SHA-256 for source model")
    parser.add_argument("--expected-patch", help="Optional override SHA-256 for patch file")
    args = parser.parse_args()
    if args.mode == "pack":
        pack(args.source, args.target, args.patch)
    else:
        hashes = load_manifest(args.manifest)
        if args.target.name not in hashes:
            raise ValueError(f"Target {args.target.name!r} is not listed in {args.manifest}")
        expected_source = args.expected_source or hashes.get(args.source.name)
        if expected_source is None:
            raise ValueError(f"Source {args.source.name!r} is not listed in {args.manifest}")
        expected_patch = (
            args.expected_patch
            or hashes.get(f"upgrades/{args.patch.name}")
            or hashes.get(args.patch.name)
        )
        if expected_patch is None:
            raise ValueError(f"Patch {args.patch.name!r} is not listed in {args.manifest}")
        apply(
            args.source,
            args.patch,
            args.target,
            hashes[args.target.name],
            expected_source=expected_source,
            expected_patch=expected_patch,
        )
