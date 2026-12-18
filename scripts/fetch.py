"""Resumable, digest-checked private artifact download with small bounded buffers."""

import argparse
import hashlib
import os
import shutil
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi, get_token, hf_hub_url


def fetch(repo, name, folder, manifest=None):
    api = HfApi()
    model = api.model_info(repo, files_metadata=True)
    spec = next(x for x in model.siblings if x.rfilename == name)
    if not spec.lfs or not spec.size:
        raise ValueError("Expected a large-file SHA-256")
    if manifest:
        locked = dict(line.split("  ", 1)[::-1] for line in manifest.read_text().splitlines())
        if locked.get(name) != spec.lfs.sha256:
            raise ValueError("The Hub artifact does not match this release")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / Path(name).name
    part = target.with_suffix("." + spec.lfs.sha256[:16] + ".partial")
    if not target.exists():
        offset = part.stat().st_size if part.exists() else 0
        if shutil.disk_usage(folder).free < spec.size - offset + 1024**3:
            raise ValueError("Insufficient free space")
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
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range")
                        != f"bytes {offset}-{spec.size - 1}/{spec.size}"
                    ):
                        raise ConnectionError(f"Bad range response {r.status_code}")
                    with part.open("ab") as out:
                        for data in r.iter_content(1024**2):
                            out.write(data)
                            offset += len(data)
                            retries = 0
                            now = time.monotonic()
                            if now - last > 30:
                                print(
                                    f"{offset / spec.size:.2%}, {(offset - initial) / (now - start) / 1e6:.2f} MB/s",
                                    flush=True,
                                )
                                last = now
                if offset < spec.size:
                    raise ConnectionError("Short read")
            except (ConnectionError, requests.RequestException):
                retries += 1
                if retries > 8:
                    raise RuntimeError(
                        "Transfer failed repeatedly. The partial download can resume."
                    ) from None
                time.sleep(min(60, 2**retries))
    src = target if target.exists() else part
    with src.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec.lfs.sha256:
            raise ValueError(f"SHA-256 mismatch for {src}")
    if src != target:
        os.replace(src, target)
    print(target, model.sha, spec.lfs.sha256)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--repo", default="saimcodes/NemoChonk-Nano-95B-A7B-Uncensored-3060-GGUF")
    args = p.parse_args()
    fetch(args.repo, args.name, args.folder, args.manifest)
