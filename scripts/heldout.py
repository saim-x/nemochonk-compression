"""Prepare the first 32 KiB of WikiText-2 raw test prose for paired smoke checks."""

import argparse
import hashlib
import io
from pathlib import Path

import pyarrow.parquet as pq
import requests

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
ROOT = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/wikitext-2-raw-v1"
DIGESTS = {
    "test": "f709034858f641c6aba21cef949780382adefca62fe9adf0805e2e3693deeb8a",
    "train": "827deb5b33baeba281d95c526af492566408ac8ee905987add71d3ca69f8419f",
}


def prepare(split="test"):
    r = requests.get(f"{ROOT}/{split}-00000-of-00001.parquet", timeout=120)
    r.raise_for_status()
    text = pq.read_table(io.BytesIO(r.content), columns=["text"])["text"].to_pylist()
    data = "\n".join(text).encode()[:32768].decode(errors="ignore").encode()
    if hashlib.sha256(data).hexdigest() != DIGESTS[split]:
        raise ValueError(f"Unexpected WikiText-2 {split} content")
    Path("heldout.txt" if split == "test" else "train.txt").write_bytes(data)
    print(DIGESTS[split])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=list(DIGESTS), default="test")
    prepare(parser.parse_args().split)
