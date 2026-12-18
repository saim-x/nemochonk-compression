"""Probe how reasoning budgets affect the eight short checks on a running local server."""

import argparse
import json
from pathlib import Path

import requests
from capabilities import chat
from evaluate import CASES, correct


def sweep(post, budgets, out, cap=512):
    results = {"max_tokens": cap, "budgets": {}}
    for budget in budgets:
        rows = []
        for name, prompt, target in CASES:
            choice, usage = chat(post, prompt, cap, reasoning_budget_tokens=budget)
            answer = choice["message"].get("content") or ""
            rows.append(
                {
                    "name": name,
                    "finish": choice["finish_reason"],
                    "pass": choice["finish_reason"] == "stop" and correct(answer, target),
                    "answer": answer,
                    "usage": usage,
                }
            )
        results["budgets"][str(budget)] = {"rows": rows, "passed": sum(r["pass"] for r in rows)}
        print(budget, results["budgets"][str(budget)]["passed"], flush=True)
        out.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("port", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--budgets", type=int, nargs="+", default=[0, 64, 256])
    args = p.parse_args()

    def request(endpoint, payload):
        response = requests.post(
            f"http://127.0.0.1:{args.port}" + endpoint, json=payload, timeout=300
        )
        response.raise_for_status()
        return response.json()

    sweep(request, args.budgets, args.out)
