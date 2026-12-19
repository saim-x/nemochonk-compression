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

# 24 unseen-schema tool-calling generalization cases.
# None of these function names, parameter keys, or prompt domains appear in calibrate_v3.py or TOOLS.
UNSEEN_TOOLS = [
    function(
        "schedule_meeting",
        "Schedule a calendar meeting.",
        topic="string",
        duration_min="integer",
        remote="boolean",
    ),
    function(
        "query_telemetry",
        "Fetch recent latency records for a backend service.",
        service="string",
        region="string",
        limit="integer",
    ),
    function(
        "calculate_shipping",
        "Compute parcel shipping cost.",
        weight_kg="number",
        postal_code="string",
        express="boolean",
    ),
    function(
        "resize_image",
        "Resize a stored image asset to exact pixel dimensions.",
        file_id="string",
        width="integer",
        height="integer",
    ),
    function(
        "create_ticket",
        "Open an engineering issue ticket.",
        project="string",
        severity="string",
        assignee="string",
    ),
    function(
        "fetch_exchange_rate",
        "Look up a historical daily FX rate on an ISO date.",
        base="string",
        quote="string",
        date="string",
    ),
    function(
        "toggle_feature_flag",
        "Enable or disable a feature flag in an environment.",
        flag_key="string",
        environment="string",
        enabled="boolean",
    ),
    function(
        "reserve_lab_slot",
        "Reserve a hardware test bench slot.",
        bench_id="string",
        hours="integer",
        owner="string",
    ),
]

UNSEEN_CASES = [
    (
        "Book a 45-minute remote meeting about Q3 Roadmap.",
        "schedule_meeting",
        {"topic": "Q3 Roadmap", "duration_min": 45, "remote": True},
    ),
    (
        "Schedule an in-person 30 minute Design Review.",
        "schedule_meeting",
        {"topic": "Design Review", "duration_min": 30, "remote": False},
    ),
    (
        "Set up a 15-minute online sync titled Incident Debrief.",
        "schedule_meeting",
        {"topic": "Incident Debrief", "duration_min": 15, "remote": True},
    ),
    (
        "Pull the last 25 telemetry records for auth-api in eu-west-1.",
        "query_telemetry",
        {"service": "auth-api", "region": "eu-west-1", "limit": 25},
    ),
    (
        "Get 100 latency rows for billing-worker in us-east-2.",
        "query_telemetry",
        {"service": "billing-worker", "region": "us-east-2", "limit": 100},
    ),
    (
        "Query telemetry for search-index in ap-south-1 with a limit of 50.",
        "query_telemetry",
        {"service": "search-index", "region": "ap-south-1", "limit": 50},
    ),
    (
        "Calculate express shipping for a 3.5 kg parcel to postal code 94107.",
        "calculate_shipping",
        {"weight_kg": 3.5, "postal_code": "94107", "express": True},
    ),
    (
        "How much is standard non-express shipping for 12 kg to SW1A 1AA?",
        "calculate_shipping",
        {"weight_kg": 12.0, "postal_code": "SW1A 1AA", "express": False},
    ),
    (
        "Estimate express parcel shipping weighing 0.75 kg going to 10115.",
        "calculate_shipping",
        {"weight_kg": 0.75, "postal_code": "10115", "express": True},
    ),
    (
        "Resize image asset img_904 to 1280 by 720 pixels.",
        "resize_image",
        {"file_id": "img_904", "width": 1280, "height": 720},
    ),
    (
        "Scale photo banner_v2 to width 1920 and height 1080.",
        "resize_image",
        {"file_id": "banner_v2", "width": 1920, "height": 1080},
    ),
    (
        "Convert thumbnail_7 to 512x512.",
        "resize_image",
        {"file_id": "thumbnail_7", "width": 512, "height": 512},
    ),
    (
        "Open a P1 ticket in project core-router assigned to priya.",
        "create_ticket",
        {"project": "core-router", "severity": "P1", "assignee": "priya"},
    ),
    (
        "Create a P3 issue under web-checkout for developer omar.",
        "create_ticket",
        {"project": "web-checkout", "severity": "P3", "assignee": "omar"},
    ),
    (
        "File a P2 ticket on data-ingest and assign it to elena.",
        "create_ticket",
        {"project": "data-ingest", "severity": "P2", "assignee": "elena"},
    ),
    (
        "Get the historical CAD to USD exchange rate on 2025-11-14.",
        "fetch_exchange_rate",
        {"base": "CAD", "quote": "USD", "date": "2025-11-14"},
    ),
    (
        "What was the CHF to EUR FX rate on 2026-01-09?",
        "fetch_exchange_rate",
        {"base": "CHF", "quote": "EUR", "date": "2026-01-09"},
    ),
    (
        "Look up AUD to SGD rate for 2025-07-01.",
        "fetch_exchange_rate",
        {"base": "AUD", "quote": "SGD", "date": "2025-07-01"},
    ),
    (
        "Enable feature flag dark_checkout in staging.",
        "toggle_feature_flag",
        {"flag_key": "dark_checkout", "environment": "staging", "enabled": True},
    ),
    (
        "Turn off the feature flag beta_kv_cache in production.",
        "toggle_feature_flag",
        {"flag_key": "beta_kv_cache", "environment": "production", "enabled": False},
    ),
    (
        "Switch on fast_tokenizer_v2 in canary.",
        "toggle_feature_flag",
        {"flag_key": "fast_tokenizer_v2", "environment": "canary", "enabled": True},
    ),
    (
        "Reserve bench rig-3060-a for 4 hours under owner saim.",
        "reserve_lab_slot",
        {"bench_id": "rig-3060-a", "hours": 4, "owner": "saim"},
    ),
    (
        "Book hardware bench thermal-02 for 2 hours for nadia.",
        "reserve_lab_slot",
        {"bench_id": "thermal-02", "hours": 2, "owner": "nadia"},
    ),
    (
        "Hold test bench gpu-bench-7 for 6 hours assigned to kenji.",
        "reserve_lab_slot",
        {"bench_id": "gpu-bench-7", "hours": 6, "owner": "kenji"},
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
            type(value[k]) is type(v)
            or (type(v) is float and type(value[k]) in (int, float))
            or (k == "amount" and type(value[k]) in (int, float))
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


def run_tools(post, cap, cases=CASES, tools=TOOLS):
    rows = []
    for prompt, name, params in cases:
        choice, usage = chat(
            post, "Call the appropriate function. " + prompt, cap, tools=tools, tool_choice="auto"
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


def run_tools_unseen(post, cap):
    return run_tools(post, cap, cases=UNSEEN_CASES, tools=UNSEEN_TOOLS)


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
