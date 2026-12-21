"""Resumable, digest-checked artifact download and offline verification."""

import argparse
import hashlib
import os
import shutil
import time
from pathlib import Path

import requests
from upgrade import HEX64_RE, load_manifest


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest().lower()


def _safe_target(folder: Path, name: str) -> Path:
    if not name or name.endswith(("/", "\\")) or name.startswith(("/", "\\")):
        raise ValueError(f"Invalid artifact name: {name!r}")
    if "\\" in name or ":" in name:
        raise ValueError(f"Unsafe artifact path: {name!r}")
    parts = Path(name).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe artifact path: {name!r}")
    leaf = parts[-1]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / leaf
    if target.resolve().parent != folder.resolve():
        raise ValueError(f"Artifact path escapes destination folder: {name!r}")
    if target.is_dir():
        raise ValueError(f"Destination path is a directory, not a file: {target}")
    return target


def fetch(
    repo: str,
    name: str,
    folder: Path,
    manifest: Path | None = None,
    *,
    verify_only: bool = False,
    min_free_bytes: int = 1024**3,
):
    expected: str | None = None
    if manifest is not None:
        locked = load_manifest(manifest)
        if name not in locked:
            raise ValueError(f"Artifact {name!r} is not listed in release manifest {manifest}")
        expected = locked[name]
    elif verify_only:
        raise ValueError("--verify-only requires --manifest")

    target = _safe_target(folder, name)

    # Verify already-present local file against the trusted manifest BEFORE any network call.
    # This allows offline launches and supports locally reconstructed files (e.g. 192E).
    if expected is not None and target.exists():
        actual = sha256_file(target)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for local file {target}: expected {expected}, got {actual}. "
                "Remove or replace the corrupted file and retry."
            )
        print(target, "local", expected)
        return target, "local", expected

    if verify_only:
        raise FileNotFoundError(f"Local artifact not found for offline verification: {target}")

    from huggingface_hub import HfApi, get_token, hf_hub_url

    api = HfApi()
    model = api.model_info(repo, files_metadata=True)
    spec = next((x for x in model.siblings if x.rfilename == name), None)
    if spec is None:
        raise FileNotFoundError(
            f"Artifact {name!r} is not hosted in {repo!r}. "
            "If this is a reconstructed variant (such as 192E), rebuild it from its base model and upgrade patch."
        )
    if not spec.lfs or not spec.lfs.sha256 or not spec.size:
        raise ValueError(f"Expected large-file SHA-256 and size metadata for {name!r}")

    remote_sha = spec.lfs.sha256.lower()
    if not HEX64_RE.fullmatch(remote_sha):
        raise ValueError(f"Invalid remote SHA-256 for {name!r}: {remote_sha!r}")
    if expected is not None and expected != remote_sha:
        raise ValueError(
            f"Hub artifact {name!r} digest ({remote_sha}) does not match release manifest ({expected})"
        )
    target_sha = expected or remote_sha

    if target.exists():
        actual = sha256_file(target)
        if actual != target_sha:
            raise ValueError(
                f"SHA-256 mismatch for local file {target}: expected {target_sha}, got {actual}. "
                "Remove or replace the corrupted file and retry."
            )
        print(target, model.sha, target_sha)
        return target, model.sha, target_sha

    part = target.with_name(f"{target.name}.{target_sha[:16]}.partial")
    if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink != 1)):
        raise ValueError(f"Expected a private regular file for the partial transfer: {part}")

    offset = part.stat().st_size if part.exists() else 0
    if offset > spec.size:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"Partial download {part} ({offset} bytes) exceeds expected size ({spec.size} bytes); "
            "removed corrupt partial file. Retry the download."
        )

    needed = max(0, spec.size - offset) + min_free_bytes
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise ValueError(
            f"Insufficient free space in {folder}: need {needed} bytes, have {free} bytes"
        )

    if offset < spec.size:
        url = hf_hub_url(repo, name, revision=model.sha)
        start = time.monotonic()
        last = start
        initial = offset
        retries = 0
        while offset < spec.size:
            headers = {"Range": f"bytes={offset}-"}
            if token := get_token():
                headers["Authorization"] = "Bearer " + token
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(20, 90)) as r:
                    if r.status_code in (401, 403, 404):
                        raise RuntimeError(
                            f"Hub returned HTTP {r.status_code} for {name!r} in {repo!r}"
                        )
                    if r.status_code == 416:
                        part.unlink(missing_ok=True)
                        raise ValueError(
                            f"Range rejected (HTTP 416) at offset {offset} for {name!r}; "
                            "removed stale partial file. Retry the download."
                        )
                    expected_range = f"bytes {offset}-{spec.size - 1}/{spec.size}"
                    if r.status_code == 206:
                        if r.headers.get("Content-Range") != expected_range:
                            raise ConnectionError(
                                f"Bad Content-Range {r.headers.get('Content-Range')!r}, expected {expected_range!r}"
                            )
                    elif r.status_code == 200 and offset == 0:
                        cl = r.headers.get("Content-Length")
                        if cl is not None and int(cl) != spec.size:
                            raise ConnectionError(
                                f"Bad Content-Length {cl!r}, expected {spec.size}"
                            )
                    else:
                        raise ConnectionError(f"Bad range response {r.status_code}")

                    with part.open("ab") as out:
                        for data in r.iter_content(1024**2):
                            if not data:
                                continue
                            if offset + len(data) > spec.size:
                                out.close()
                                part.unlink(missing_ok=True)
                                raise ValueError(
                                    f"Server sent more bytes than expected for {name!r}; removed corrupt partial file."
                                )
                            out.write(data)
                            offset += len(data)
                            retries = 0
                            now = time.monotonic()
                            if now - last > 30:
                                elapsed = max(now - start, 1e-6)
                                print(
                                    f"{offset / spec.size:.2%}, {(offset - initial) / elapsed / 1e6:.2f} MB/s",
                                    flush=True,
                                )
                                last = now
                        out.flush()
                if offset < spec.size:
                    raise ConnectionError("Short read")
            except (ConnectionError, requests.RequestException) as exc:
                retries += 1
                if retries > 8:
                    raise RuntimeError(
                        f"Transfer failed repeatedly ({type(exc).__name__}). The partial download can resume."
                    ) from None
                time.sleep(min(60, 2**retries))

    if not part.exists() or part.stat().st_size != spec.size:
        actual_size = part.stat().st_size if part.exists() else 0
        part.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded size mismatch for {part}: expected {spec.size}, got {actual_size}; removed corrupt partial file."
        )

    actual = sha256_file(part)
    if actual != target_sha:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for downloaded file {part}: expected {target_sha}, got {actual}; "
            "removed corrupt partial file."
        )
    os.replace(part, target)
    print(target, model.sha, target_sha)
    return target, model.sha, target_sha


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--repo", default="saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF")
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing local file against --manifest without any network requests.",
    )
    args = p.parse_args()
    fetch(args.repo, args.name, args.folder, args.manifest, verify_only=args.verify_only)
