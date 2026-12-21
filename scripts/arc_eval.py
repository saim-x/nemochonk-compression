"""Greedy 4-way label selection for a fixed ARC-Challenge test slice."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "210d026faf9955653af8916fad021475a3f00453"
URL = f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{REVISION}/ARC-Challenge/test-00000-of-00001.parquet"
DIGEST = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
TRAIN_DIGEST = "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"
FOLLOWUP_IDS = "b3302ee40496d48fbf01b2e1e6cc81f8bfec575ec66638575d45b03dfac4c085"
PROTOCOL = (
    "First n canonical ABCD items, zero-shot raw completion, grammar-constrained greedy label"
)
FOLLOWUP_PROTOCOL = "Follow-up 250 after excluding the first 250 canonical ABCD items, SHA256 order, zero-shot raw completion, grammar-constrained greedy label"


def load_rows(local, train=False):
    import pyarrow.parquet as pq

    if local:
        raw = Path(local).read_bytes()
    else:
        resp = requests.get(URL.replace("/test-", "/train-") if train else URL, timeout=120)
        resp.raise_for_status()
        raw = resp.content
    if hashlib.sha256(raw).hexdigest() != (TRAIN_DIGEST if train else DIGEST):
        raise ValueError("ARC file failed verification")
    return pq.read_table(io.BytesIO(raw)).to_pylist()


def followup_rows(canonical):
    def rank(row):
        return hashlib.sha256(("nemochonk/arc-followup/" + row["id"]).encode()).digest()

    picked = sorted(canonical[250:], key=rank)[:250]
    ordered_ids = "\n".join(r["id"] for r in picked)
    if hashlib.sha256(ordered_ids.encode()).hexdigest() != FOLLOWUP_IDS:
        raise ValueError("ARC follow-up item selection changed")
    return picked


def audit_followup(folder):
    test = load_rows(folder / "arc.parquet" if folder else None)
    train = load_rows(folder / "arc-train.parquet" if folder else None, train=True)
    canonical = [r for r in test if r["choices"]["label"] == list("ABCD")]
    picked = followup_rows(canonical)
    previous = canonical[:250] + train

    def values(rows, key):
        return {" ".join(r[key].casefold().split()) for r in rows}

    for key in ("id", "question"):
        if len(values(picked, key)) != 250 or values(previous, key) & values(picked, key):
            raise ValueError(f"ARC follow-up repeated {key}")
    print(
        f"Verified 250 distinct follow-up IDs and stems against ARC-250 and {len(train)} training items"
    )


def cases(count, local=None, *, followup=False):
    return sample_cases(load_rows(local), count, followup=followup)


def sample_cases(rows, count, *, followup=False):
    selected = [r for r in rows if r["choices"]["label"] == list("ABCD")]
    if followup:
        if count != 250:
            raise ValueError("The frozen follow-up contains exactly 250 items")
        selected = followup_rows(selected)
    if not 1 <= count <= len(selected):
        raise ValueError("Requested example count unavailable")
    for row in selected[:count]:
        options = "\n".join(
            f"{k}. {v}" for k, v in zip("ABCD", row["choices"]["text"], strict=True)
        )
        yield row["id"], f"Question: {row['question']}\n{options}\nAnswer:", row["answerKey"]


def read_checkpoint(path, identity):
    saved = json.loads(path.read_text())
    if not isinstance(saved, dict) or "identity" not in saved or saved["identity"] != identity:
        raise ValueError(
            "Different model, server, flags or protocol, or legacy ARC checkpoint. Start a fresh run."
        )
    if not isinstance(saved.get("rows"), list):
        raise ValueError("Invalid checkpoint rows")
    return saved["rows"]


def grade_choices(post, items, label, workers=1, checkpoint=None, resume=False, identity=None):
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
        if resp.get("truncated"):
            raise ValueError(f"Truncated choice prompt for {key}")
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
            if resp.get("truncated"):
                raise ValueError(f"Truncated choice prompt for {key}")
            raw = resp["content"]
        pred = raw.strip()
        if pred not in list("ABCD"):
            raise RuntimeError(f"Missing answer label for {key}")
        return {"id": key, "expected": answer, "predicted": pred, "pass": answer == pred}

    rows = []
    items = list(items)
    if resume:
        rows = read_checkpoint(checkpoint, identity)
        if len(rows) > len(items):
            raise ValueError("Checkpoint longer than dataset")
        for row, (key, _, truth) in zip(rows, items):
            prediction = row["predicted"]
            if (row["id"], row["expected"]) != (key, truth) or prediction not in list("ABCD"):
                raise ValueError("Mismatched ARC checkpoint")
            if row["pass"] is not (truth == prediction):
                raise ValueError("Invalid ARC checkpoint grade")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(grade, items[len(rows) :]):
            rows.append(row)
            if checkpoint:
                tmp = checkpoint.with_name(checkpoint.name + ".tmp")
                tmp.write_text(json.dumps({"identity": identity, "rows": rows}))
                tmp.replace(checkpoint)
            if len(rows) % 10 == 0:
                print(label, len(rows), sum(r["pass"] for r in rows), flush=True)
    return rows


def run_arc(
    post,
    count,
    local=None,
    workers=1,
    checkpoint=None,
    resume=False,
    *,
    followup=False,
    identity=None,
):
    rows = grade_choices(
        post, cases(count, local, followup=followup), "ARC-C", workers, checkpoint, resume, identity
    )
    return {
        "dataset": "allenai/ai2_arc",
        "revision": REVISION,
        "split": "ARC-Challenge/test",
        "protocol": FOLLOWUP_PROTOCOL if followup else PROTOCOL,
        **({"ordered_ids_sha256": FOLLOWUP_IDS} if followup else {}),
        "correct": sum(r["pass"] for r in rows),
        "n": len(rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify the frozen ARC follow-up without inference"
    )
    parser.add_argument("--data-dir", type=Path, help="Local arc.parquet and arc-train.parquet")
    audit_followup(parser.parse_args().data_dir)
