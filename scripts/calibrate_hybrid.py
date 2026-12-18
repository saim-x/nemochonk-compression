"""A deterministic mix of training-only science questions, prose and instructions."""

import argparse
import hashlib
import io
import random
from pathlib import Path

import pyarrow.parquet as pq
import requests
from arc_eval import URL, cases
from calibration import corpus
from heldout import DIGESTS

ARC_TRAIN = "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"


def build(path, arc_test=None):
    if not path.is_file():
        resp = requests.get(URL.replace("/test-", "/train-"), timeout=120)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARC_TRAIN:
        raise ValueError("ARC training split changed")
    wiki = Path("train.txt").read_bytes()
    if hashlib.sha256(wiki).hexdigest() != DIGESTS["train"]:
        raise ValueError("WikiText training split changed")
    heldout = list(cases(250, arc_test))
    ids = {item[0] for item in heldout}
    texts = {item[1].splitlines()[0].casefold().strip() for item in heldout}
    train = pq.read_table(io.BytesIO(raw)).to_pylist()
    rows = []
    for item in train:
        stem = "Question: " + item["question"]
        if item["id"] in ids or stem.strip().casefold() in texts:
            continue
        if item["choices"]["label"] != list("ABCD"):
            continue
        choices = "\n".join(
            f"{key}. {value}" for key, value in zip("ABCD", item["choices"]["text"], strict=True)
        )
        rows.append(f"{stem}\n{choices}\nAnswer: {item['answerKey']}")
    rng = random.Random(3060)
    prose = [line for line in wiki.decode().splitlines() if len(line) > 180]
    rng.shuffle(prose)
    instructions = list(corpus())
    questions = rng.sample(rows, len(instructions))
    mix = []
    for i, (question, instruction) in enumerate(zip(questions, instructions, strict=True)):
        mix.extend([instruction, question, prose[i % len(prose)][:350]])
    return "\n\n".join(mix).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("arctrain.parquet"))
    p.add_argument("--test", type=Path)
    args = p.parse_args()
    data = build(args.train, args.test)
    Path("hybrid.txt").write_bytes(data)
    print(len(data), hashlib.sha256(data).hexdigest())
