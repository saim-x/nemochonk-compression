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
        variant = re.fullmatch(r"(\d+)(mx|mix|hi|iq|q3)?", str(n))
        if not variant:
            raise ValueError("Invalid variant")
        keep = int(variant[1])
        name = f"kld{n}.txt"
        raw = (folder / name).read_bytes()
        if b"computing over 2 chunks, n_ctx=512" not in raw:
            raise ValueError("Unexpected score window")
        data = read_metrics(raw.decode("utf8"))
        base = data["reference_perplexity"]["value"]
        if reference is not None and base != reference:
            raise ValueError("Mismatched reference perplexities")
        reference = base
        inventory = json.loads((folder / f"inventory{n}.json").read_text())
        types = {"mx": "MXFP4", "hi": "MXFP4", "iq": "IQ2_S", "q3": "Q3_K"}
        fmt = types.get(variant[2], "Q2_0")
        if inventory["experts"] != keep or inventory["tensor_types"].get(fmt) != 56:
            raise ValueError("Mismatched inventory")
        records.append(
            {
                "variant": str(n),
                "experts": keep,
                "expert_type": fmt,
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
    p.add_argument("experts", nargs="+", help="Counts or controls, e.g. 112 224 224hi 224iq 160q3")
    args = p.parse_args()
    print(json.dumps(compare(args.folder, args.experts), indent=2))
