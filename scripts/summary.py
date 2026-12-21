"""Historical Q2_0 runs and paired score helpers. See release_summary.py for current weights."""

import argparse
import json
import statistics
from pathlib import Path


def read(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    if r.get("complete") is not True:
        raise ValueError(f"Incomplete run {path}")
    return r


def score(rows):
    return {
        "correct": sum(row["pass"] for row in rows),
        "n": len(rows),
        "truncated": sum(row.get("finish") == "length" for row in rows),
    }


def paired_arc(runs):
    common = min(len(r["rows"]) for r in runs.values())
    if not common:
        raise ValueError("Empty result set")
    baseline = runs["reference"]
    keys = [(x["id"], x["expected"]) for x in baseline["rows"][:common]]
    if len(set(keys)) != common:
        raise ValueError("Duplicate ARC items")
    out = {}
    for name, r in runs.items():
        if any(r[k] != baseline[k] for k in ("revision", "split", "protocol")):
            raise ValueError("Incompatible ARC protocols")
        if [(x["id"], x["expected"]) for x in r["rows"][:common]] != keys:
            raise ValueError("Mismatched ARC items")
        if any((x["predicted"] == x["expected"]) != x["pass"] for x in r["rows"]):
            raise ValueError("Invalid ARC grading")
        pairs = list(zip(baseline["rows"][:common], r["rows"][:common], strict=True))
        out[name] = {
            "common": score(r["rows"][:common]),
            "all": score(r["rows"]),
            "gained": sum(not b["pass"] and c["pass"] for b, c in pairs),
            "lost": sum(b["pass"] and not c["pass"] for b, c in pairs),
            "same_label": sum(b["predicted"] == c["predicted"] for b, c in pairs),
        }
    return out


def summarize(folder, gpu):
    r = read(gpu)
    if len(r["trials"]) != 3 or not r["gpu_before"]:
        raise ValueError("Need three warmed CUDA trials")
    report = {
        "gpu_run": gpu.name,
        "gpu": r["gpu_before"],
        "peak_device_mib": r["peak_device_mib"],
        "load_s": r["load_s"],
        "median_server_tps": {
            kind: statistics.median(t[kind + "_per_second"] for t in r["trials"])
            for kind in ("prompt", "predicted")
        },
        "strict": {"gpu_112_96": score(r["tasks"])},
    }
    for name in (
        "colab-cpu-112-short",
        "colab-cpu-224-short",
        "long224",
        "long112",
        "vision",
        "draft",
    ):
        path = folder / (name + ".json")
        if path.is_file():
            report["strict"][name] = score(read(path)["tasks"])
    for name in ("tools", "crux"):
        path = folder / (name + "112.json")
        if path.is_file():
            report[name] = score(read(path)[name]["rows"])
    arc = {}
    for label, stem in (("reference", "arcbase"), ("224E", "arc224"), ("112E", "arc112")):
        path = folder / (stem + ".json")
        if path.is_file():
            arc[label] = read(path)["arc"]
    report["arc"] = (
        paired_arc(arc) if "reference" in arc else {k: score(r["rows"]) for k, r in arc.items()}
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gpu", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.gpu.parent, args.gpu), indent=2))
