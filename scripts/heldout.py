"""Prepare the first 32 KiB of WikiText-2 raw test prose for paired smoke checks."""

import hashlib
import io
from pathlib import Path

import pyarrow.parquet as pq
import requests

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    + REVISION
    + "/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)


def prepare():
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    text = pq.read_table(io.BytesIO(r.content), columns=["text"])["text"].to_pylist()
    data = "\n".join(text).encode()[:32768].decode(errors="ignore").encode()
    Path("heldout.txt").write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    prepare()
