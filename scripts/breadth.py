"""Reproducible zero-shot MMLU and HellaSwag label probes. No dataset code is run."""

import hashlib
import io
from collections import defaultdict

import requests

from arc_eval import grade_choices

SOURCES = {
    "mmlu": (
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "all/test-00000-of-00001.parquet",
        "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    ),
    "hellaswag": (
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data/validation-00000-of-00001.parquet",
        "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    ),
}


def load(name, folder):
    import pyarrow.parquet as pq

    repo, revision, file, digest = SOURCES[name]
    if folder:
        data = (folder / f"{name}.parquet").read_bytes()
    else:
        r = requests.get(
            f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}", timeout=120
        )
        r.raise_for_status()
        data = r.content
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Failed {name} integrity check")
    return pq.read_table(io.BytesIO(data)).to_pylist()


def samples(name, rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        group = row["subject"] if name == "mmlu" else "validation"
        key = f"{name}/{group}/{i}"
        groups[group].append((hashlib.sha256(key.encode()).digest(), key, row))
    for group in sorted(groups):
        for _, key, row in sorted(groups[group])[: 2 if name == "mmlu" else 200]:
            if name == "mmlu":
                prompt = "Question: " + row["question"]
                choices, correct = row["choices"], int(row["answer"])
            else:
                prompt = "Which ending best continues the passage?\n" + row["ctx"]
                choices, correct = row["endings"], int(row["label"])
            if not 0 <= correct < 4:
                raise ValueError("Invalid answer index")
            options = "\n".join(f"{k}. {v}" for k, v in zip("ABCD", choices, strict=True))
            yield key, f"{prompt}\n{options}\nAnswer:", "ABCD"[correct]


def evaluate_breadth(post, folder, output, workers=1):
    runs = {}
    for name, (repo, revision, file, digest) in SOURCES.items():
        cases = list(samples(name, load(name, folder)))
        if len(cases) != {"mmlu": 114, "hellaswag": 200}[name]:
            raise ValueError("Unexpected sample size")
        rows = grade_choices(
            post, cases, name, workers=workers, checkpoint=output.with_suffix(f".{name}.partial")
        )
        runs[name] = {
            "dataset": repo,
            "revision": revision,
            "split": file,
            "source_sha256": digest,
            "protocol": "SHA256 of dataset/group/row ID ascending, 2 per MMLU subject or 200 HellaSwag validation, zero-shot raw completion, grammar-constrained greedy label",
            "correct": sum(row["pass"] for row in rows),
            "n": len(rows),
            "rows": rows,
        }
    return runs
