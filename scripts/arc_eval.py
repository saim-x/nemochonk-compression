"""Greedy 4-way label selection for a fixed ARC-Challenge test slice."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "210d026faf9955653af8916fad021475a3f00453"
URL = f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{REVISION}/ARC-Challenge/test-00000-of-00001.parquet"
DIGEST = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"


def cases(count, local=None):
    import pyarrow.parquet as pq

    if local:
        raw = Path(local).read_bytes()
    else:
        resp = requests.get(URL, timeout=120)
        resp.raise_for_status()
        raw = resp.content
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("ARC test file failed verification")
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    selected = [r for r in rows if r["choices"]["label"] == list("ABCD")]
    if not 1 <= count <= len(selected):
        raise ValueError("Requested example count unavailable")
    for row in selected[:count]:
        options = "\n".join(
            f"{k}. {v}" for k, v in zip("ABCD", row["choices"]["text"], strict=True)
        )
        yield row["id"], f"Question: {row['question']}\n{options}\nAnswer:", row["answerKey"]


def grade_choices(post, items, label, workers=1, checkpoint=None, resume=False):
    """Restrict greedy generation to a single answer label using a grammar."""

    def grade(case):
        key, prompt, answer = case
        resp = post(
            "/completion",
            {
                "prompt": prompt,
                "temperature": 0,
                "seed": 3060,
                "n_predict": 1,
                "cache_prompt": False,
                "grammar": 'root ::= " " [ABCD]',
            },
        )
        raw = resp["content"]
        if raw == " ":
            # With some vocabularies a space can be its own token.
            resp = post(
                "/completion",
                {
                    "prompt": prompt + " ",
                    "temperature": 0,
                    "seed": 3060,
                    "n_predict": 1,
                    "cache_prompt": False,
                    "grammar": "root ::= [ABCD]",
                },
            )
            raw = resp["content"]
        pred = raw.strip()
        if pred not in list("ABCD"):
            raise RuntimeError(f"Missing answer label for {key}")
        return {"id": key, "expected": answer, "predicted": pred, "pass": answer == pred}

    rows = []
    items = list(items)
    if resume:
        rows = json.loads(checkpoint.read_text())
        if len(rows) > len(items):
            raise ValueError("Checkpoint longer than dataset")
        for row, (key, _, truth) in zip(rows, items):
            prediction = row["predicted"]
            if (row["id"], row["expected"]) != (key, truth) or prediction not in list("ABCD"):
                raise ValueError("Mismatched ARC checkpoint")
            if row["pass"] != (truth == prediction):
                raise ValueError("Invalid ARC checkpoint grade")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(grade, items[len(rows) :]):
            rows.append(row)
            if checkpoint:
                tmp = checkpoint.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows))
                tmp.replace(checkpoint)
            if len(rows) % 10 == 0:
                print(label, len(rows), sum(r["pass"] for r in rows), flush=True)
    return rows


def run_arc(post, count, local=None, workers=1, checkpoint=None, resume=False):
    rows = grade_choices(post, cases(count, local), "ARC-C", workers, checkpoint, resume)
    return {
        "dataset": "allenai/ai2_arc",
        "revision": REVISION,
        "split": "ARC-Challenge/test",
        "protocol": "First n canonical ABCD items, zero-shot raw completion, grammar-constrained greedy label",
        "correct": sum(r["pass"] for r in rows),
        "n": len(rows),
        "rows": rows,
    }
