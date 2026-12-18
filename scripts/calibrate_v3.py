"""Deterministic multi-domain calibration corpus for v3 imatrix and expert selection.

Mixes training-only ARC-Challenge items (excluding held-out test IDs/stems), WikiText-2 train
prose, Python execution tracing, structured function calls, multilingual pairs, and reasoning
instructions. All held-out benchmark prompts and answers are strictly excluded.
"""

import argparse
import hashlib
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import requests
from arc_eval import URL, cases
from calibration import corpus
from heldout import DIGESTS

ARC_TRAIN = "e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb"

EXTRA_TRACES = [
    (
        "Predict the return value of f([3, 1, 4, 1, 5]) for:\n"
        "def f(xs):\n    return [x * 2 for x in xs if x > 2]",
        "[6, 8, 10]",
    ),
    (
        "Predict the return value of f('abracadabra') for:\n"
        "def f(s):\n    return ''.join(sorted(set(s)))",
        "'abcdr'",
    ),
    (
        "Predict the return value of f(4, 3) for:\n"
        "def f(a, b):\n    total = 0\n    for i in range(a):\n        total += i * b\n    return total",
        "18",
    ),
    (
        "Predict the return value of f({'a': 2, 'b': 5, 'c': 1}) for:\n"
        "def f(d):\n    return max(d, key=d.get)",
        "'b'",
    ),
    (
        "Predict the return value of f('hello world') for:\n"
        "def f(s):\n    return '-'.join(w[::-1] for w in s.split())",
        "'olleh-dlrow'",
    ),
    (
        "Predict the return value of f([10, 20, 30, 40]) for:\n"
        "def f(nums):\n    return nums[1:-1][::-1]",
        "[30, 20]",
    ),
    (
        "Predict the return value of f(12) for:\n"
        "def f(n):\n    out = []\n    while n > 1:\n        out.append(n % 2)\n        n //= 2\n    return out",
        "[0, 0, 1]",
    ),
    (
        "Predict the return value of f('a1b2c3') for:\n"
        "def f(s):\n    return sum(int(ch) for ch in s if ch.isdigit())",
        "6",
    ),
]

EXTRA_TOOLS = [
    (
        '[{"type":"function","function":{"name":"get_weather","description":"Look up weather by city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string"}},"required":["city"]}}}]',
        "What is the weather in Lisbon in celsius?",
        '[{"name":"get_weather","arguments":{"city":"Lisbon","units":"celsius"}}]',
    ),
    (
        '[{"type":"function","function":{"name":"search_flights","description":"Search flights between airports.","parameters":{"type":"object","properties":{"from_code":{"type":"string"},"to_code":{"type":"string"},"seats":{"type":"integer"}},"required":["from_code","to_code","seats"]}}}]',
        "Find 2 seats flying from LHR to HND.",
        '[{"name":"search_flights","arguments":{"from_code":"LHR","to_code":"HND","seats":2}}]',
    ),
    (
        '[{"type":"function","function":{"name":"set_timer","description":"Create a countdown timer.","parameters":{"type":"object","properties":{"label":{"type":"string"},"minutes":{"type":"integer"}},"required":["label","minutes"]}}}]',
        "Start a 15 minute timer called Tea.",
        '[{"name":"set_timer","arguments":{"label":"Tea","minutes":15}}]',
    ),
    (
        '[{"type":"function","function":{"name":"create_invoice","description":"Create an invoice record.","parameters":{"type":"object","properties":{"customer":{"type":"string"},"amount":{"type":"number"},"currency":{"type":"string"}},"required":["customer","amount","currency"]}}}]',
        "Bill Northwind Labs 149.75 GBP.",
        '[{"name":"create_invoice","arguments":{"customer":"Northwind Labs","amount":149.75,"currency":"GBP"}}]',
    ),
]

EXTRA_MULTILINGUAL = [
    ("Translate 'bridge' into Spanish without an article.", "puente"),
    ("Translate 'window' into Spanish without an article.", "ventana"),
    ("Translate 'river' into French without an article.", "rivière"),
    ("Translate 'mountain' into German without an article.", "Berg"),
    ("Translate 'library' into Italian without an article.", "biblioteca"),
    ("What is the capital city of Brazil? Reply with just the city name.", "Brasília"),
    ("What is the capital city of Norway? Reply with just the city name.", "Oslo"),
    ("Reply with only the first letter of the word lantern.", "l"),
]


def wrap_inst(q, a):
    return f'[MODEL_SETTINGS]{{"reasoning_effort":"low"}}[/MODEL_SETTINGS][INST]{q}[/INST]{a}</s>'


def wrap_tool(tools_json, q, call_json):
    return (
        f'[MODEL_SETTINGS]{{"reasoning_effort":"low"}}[/MODEL_SETTINGS]'
        f"[AVAILABLE_TOOLS]{tools_json}[/AVAILABLE_TOOLS]"
        f"[INST]Call the appropriate function. {q}[/INST]"
        f"[TOOL_CALLS]{call_json}</s>"
    )


def build(train_path, arc_test=None, wiki_path=Path("train.txt")):
    if not train_path.is_file():
        resp = requests.get(URL.replace("/test-", "/train-"), timeout=120)
        resp.raise_for_status()
        train_path.write_bytes(resp.content)
    raw = train_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARC_TRAIN:
        raise ValueError("ARC training split changed")
    wiki = wiki_path.read_bytes()
    if hashlib.sha256(wiki).hexdigest() != DIGESTS["train"]:
        raise ValueError("WikiText training split changed")

    heldout = list(cases(250, arc_test))
    ids = {item[0] for item in heldout}
    texts = {item[1].splitlines()[0].casefold().strip() for item in heldout}
    train = pq.read_table(io.BytesIO(raw)).to_pylist()
    arc_rows = []
    for item in train:
        stem = "Question: " + item["question"]
        if item["id"] in ids or stem.strip().casefold() in texts:
            continue
        if item["choices"]["label"] != list("ABCD"):
            continue
        choices = "\n".join(
            f"{key}. {value}" for key, value in zip("ABCD", item["choices"]["text"], strict=True)
        )
        arc_rows.append(f"{stem}\n{choices}\nAnswer: {item['answerKey']}")

    rng = random.Random(3060)
    prose = [line for line in wiki.decode().splitlines() if len(line) > 180]
    rng.shuffle(prose)

    instructions = list(corpus())
    traces = [wrap_inst(q, a) for q, a in EXTRA_TRACES] * 3
    tools = [wrap_tool(t, q, c) for t, q, c in EXTRA_TOOLS] * 4
    multi = [wrap_inst(q, a) for q, a in EXTRA_MULTILINGUAL] * 2

    # Balanced ~16K-token corpus interleaved across all target capabilities
    n = 96
    questions = rng.sample(arc_rows, min(n, len(arc_rows)))
    blocks = []
    for i in range(n):
        blocks.append(questions[i])
        blocks.append(prose[i % len(prose)][:420])
        blocks.append(instructions[i % len(instructions)])
        if i % 3 == 0:
            blocks.append(traces[(i // 3) % len(traces)])
        if i % 4 == 0:
            blocks.append(tools[(i // 4) % len(tools)])
        if i % 5 == 0:
            blocks.append(multi[(i // 5) % len(multi)])
    return "\n\n".join(blocks).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("arctrain.parquet"))
    p.add_argument("--test", type=Path)
    p.add_argument("--wiki", type=Path, default=Path("train.txt"))
    p.add_argument("--out", type=Path, default=Path("hybrid_v3.txt"))
    args = p.parse_args()
    data = build(args.train, args.test, args.wiki)
    args.out.write_bytes(data)
    print(len(data), hashlib.sha256(data).hexdigest())
