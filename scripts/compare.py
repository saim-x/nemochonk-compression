"""Parse paired llama-perplexity outputs, preserving uncertainty and provenance."""

import argparse
import hashlib
import json
import re
from pathlib import Path

FIELDS = {
    "perplexity": "Mean PPL(Q)",
    "reference_perplexity": "Mean PPL(base)",
    "perplexity_ratio": "Mean PPL(Q)/PPL(base)",
    "kl_nats": "Mean    KLD",
    "same_top_percent": "Same top p",
}


def read_metrics(text):
    metrics = {}
    for name, label in FIELDS.items():
        match = re.search(
            rf"^{re.escape(label)}\s*:\s*(\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)", text, re.MULTILINE
        )
        if not match:
            raise ValueError(f"Incomplete evaluation, missing {label}")
        metrics[name] = {"value": float(match[1]), "se": float(match[2])}
    return metrics


def compare(folder, counts):
    records = []
    reference = None
    for n in counts:
        name = f"kld{n}.txt"
        raw = (folder / name).read_bytes()
        data = read_metrics(raw.decode("utf8"))
        base = data["reference_perplexity"]["value"]
        if reference is not None and base != reference:
            raise ValueError("Mismatched reference perplexities")
        reference = base
        inventory = json.loads((folder / f"inventory{n}.json").read_text())
        if inventory["experts"] != n:
            raise ValueError("Mismatched inventory")
        records.append(
            {
                "experts": n,
                "model": inventory["name"],
                "bytes": inventory["bytes"],
                "log": name,
                "log_sha256": hashlib.sha256(raw).hexdigest(),
                **data,
            }
        )
    return {
        "dataset": "Salesforce/wikitext wikitext-2-raw-v1 test, beginning",
        "reference": "512E MXFP4 experts and Q8_0 dense reference",
        "chunks": 2,
        "context": 512,
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("experts", type=int, nargs="+")
    args = p.parse_args()
    print(json.dumps(compare(args.folder, args.experts), indent=2))
