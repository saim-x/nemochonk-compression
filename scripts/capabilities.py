"""Fixed code tracing and mock function-call probes. No generated action is executed."""

import ast
import hashlib
import json

import requests

REVISION = "b96af0450242eb4da433032b90998f25588a5d0f"
DIGEST = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"
URL = f"https://huggingface.co/datasets/cruxeval-org/cruxeval/resolve/{REVISION}/test.jsonl"


def function(name, description, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": value} for key, value in params.items()},
                "required": list(params),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    function("lookup_book", "Look up a library book by title.", title="string"),
    function("stock", "Find stock by SKU and store number.", sku="string", store="integer"),
    function(
        "train",
        "Find trains by origin and destination city.",
        origin="string",
        destination="string",
    ),
    function(
        "convert",
        "Convert currency using three-letter currency codes.",
        amount="number",
        source="string",
        target="string",
    ),
]

CASES = [
    ("Look up the book Dune.", "lookup_book", {"title": "Dune"}),
    ("Is SKU H-21 in stock at store 4?", "stock", {"sku": "H-21", "store": 4}),
    ("Find trains from Tours to Paris.", "train", {"origin": "Tours", "destination": "Paris"}),
    ("Convert 21 USD to PKR.", "convert", {"amount": 21, "source": "USD", "target": "PKR"}),
    (
        "Find the library title The Left Hand of Darkness.",
        "lookup_book",
        {"title": "The Left Hand of Darkness"},
    ),
    ("Check store 17 for item 0048-B.", "stock", {"sku": "0048-B", "store": 17}),
    (
        "I need to get to Milan by train, leaving from Rome.",
        "train",
        {"origin": "Rome", "destination": "Milan"},
    ),
    (
        "How much JPY can I get for 42.50 EUR?",
        "convert",
        {"amount": 42.5, "source": "EUR", "target": "JPY"},
    ),
]


def matches_literal(answer, target):
    if not answer or len(answer) > 4096:
        return False
    try:
        pred = ast.literal_eval(answer.strip())
        truth = ast.literal_eval(target)
        return type(pred) is type(truth) and pred == truth
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return False


def matches_call(calls, name, params):
    if not isinstance(calls, list) or len(calls) != 1:
        return False
    try:
        fn = calls[0]["function"]
        value = json.loads(fn["arguments"])
        if fn["name"] != name or not isinstance(value, dict) or value != params:
            return False
        return all(
            type(value[k]) is type(v) or (k == "amount" and type(value[k]) in (int, float))
            for k, v in params.items()
        )
    except (KeyError, TypeError, ValueError):
        return False


def chat(post, prompt, cap, **extra):
    r = post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 3060,
            "max_tokens": cap,
            "chat_template_kwargs": {"reasoning_effort": "low"},
            **extra,
        },
    )
    return r["choices"][0], r.get("usage")


def run_tools(post, cap):
    rows = []
    for prompt, name, params in CASES:
        choice, usage = chat(
            post, "Call the appropriate function. " + prompt, cap, tools=TOOLS, tool_choice="auto"
        )
        calls = choice["message"].get("tool_calls", [])
        ok = choice["finish_reason"] in ("stop", "tool_calls") and matches_call(calls, name, params)
        rows.append(
            {
                "prompt": prompt,
                "calls": [c.get("function") for c in calls or []],
                "pass": ok,
                "finish": choice["finish_reason"],
                "usage": usage,
            }
        )
        print(name, ok, flush=True)
    return {"correct": sum(x["pass"] for x in rows), "n": len(rows), "rows": rows}


def run_crux(post, count, path, cap):
    if path:
        raw = path.read_bytes()
    else:
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        raw = r.content
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected CRUXEval split")
    data = raw.splitlines()
    if not 1 <= count <= len(data):
        raise ValueError("Invalid sample count")
    rows = []
    for line in data[:count]:
        item = json.loads(line)
        prompt = (
            "Predict the return value of this Python function call. Reply with only the Python literal, "
            "including quotes for a string. No code fences.\n"
            + item["code"]
            + "\n\nf("
            + item["input"]
            + ")"
        )
        choice, usage = chat(post, prompt, cap)
        answer = choice["message"].get("content") or ""
        ok = choice["finish_reason"] == "stop" and matches_literal(answer, item["output"])
        rows.append(
            {
                "id": item["id"],
                "answer": answer,
                "pass": ok,
                "finish": choice["finish_reason"],
                "usage": usage,
            }
        )
        print(item["id"], ok, flush=True)
    return {
        "dataset": "cruxeval-org/cruxeval",
        "revision": REVISION,
        "correct": sum(x["pass"] for x in rows),
        "n": len(rows),
        "rows": rows,
    }
