"""Measure retrieval at three depths with nearly full, uncached token prompts."""

import hashlib
import json
import random
import time

DEPTHS = (10, 50, 90)
DECODE_LIMIT = 16


def run_probe(post, context):
    if context < 2048:
        raise ValueError("The context probe requires at least 2048 tokens")
    target = context * 95 // 100

    def encode(text, bos=False):
        tokens = post("/tokenize", {"content": text, "add_special": bos})["tokens"]
        if not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("Expected a nonempty list of token IDs")
        return tokens

    opening = encode(
        "Read the shipping register. Look up the requested parcel and return only its six-digit code.\n",
        bos=True,
    )
    newline = encode("\n")
    if len(newline) != 1:
        raise ValueError("Expected a single newline token for padding")
    rows = []
    for depth in DEPTHS:
        rng = random.Random(3060 + depth)
        # Unique, equally formatted records. Only the question distinguishes the requested parcel.
        count = target // 4
        ids = rng.sample(range(100000, 500000), count)
        codes = rng.sample(range(500000, 1000000), count)
        records = [f"Parcel {i} has code {c}.\n" for i, c in zip(ids, codes, strict=True)]
        needle = encode(records[0])
        query = encode(f"\nQuestion: What is the code for parcel {ids[0]}?\nAnswer:")
        filler = encode("".join(records[1:]))
        room = target - len(opening) - len(needle) - len(query)
        # Insert only between complete lines. Keep padding next to the question so
        # whitespace cannot reveal which record contains the answer.
        ends = [i + 1 for i, token in enumerate(filler) if token == needle[-1]]
        if len(ends) != count - 1 or ends[-1] != len(filler) or room > len(filler):
            raise ValueError("Tokenizer cannot fit the requested retrieval layout")
        end = max(pos for pos in ends if pos <= room)
        offset = min(ends, key=lambda pos: abs(pos + len(opening) - target * depth / 100))
        if offset >= end:
            raise ValueError("Record placement exceeds the usable context")
        prompt = (
            opening + filler[:offset] + needle + filler[offset:end] + newline * (room - end) + query
        )
        start = time.monotonic()
        response = post(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": DECODE_LIMIT,
                "stop": ["\n"],
                "seed": 3060,
                "temperature": 0,
                "cache_prompt": False,
            },
        )
        elapsed = time.monotonic() - start
        timings = response["timings"]
        if (
            response.get("truncated") is not False
            or response.get("tokens_evaluated") != target
            or timings["prompt_n"] != target
            or not 1 <= timings["predicted_n"] <= DECODE_LIMIT
        ):
            raise ValueError("Incomplete, cached or truncated context probe")
        answer = response["content"].strip()
        passed = answer == str(codes[0]) and response.get("stop_type") in ("eos", "word")
        rows.append(
            {
                "depth_percent": depth,
                "record_token_offset": len(opening) + offset,
                "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode("ascii")).hexdigest(),
                "parcel": str(ids[0]),
                "expected": str(codes[0]),
                "answer": answer,
                "pass": passed,
                "stop": response.get("stop_type"),
                "elapsed_s": elapsed,
                "timings": timings,
            }
        )
        print(
            "Context probe", depth, "% depth,", target, "input tokens, correct:", passed, flush=True
        )
    return {
        "protocol": "parcel-lookup-v1",
        "context": context,
        "prompt_tokens": target,
        "decode_limit": DECODE_LIMIT,
        "correct": sum(row["pass"] for row in rows),
        "n": len(rows),
        "rows": rows,
    }
