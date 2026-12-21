"""Replay saved evaluation runs against the pinned datasets without loading weights."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import arc_eval
import breadth
import capabilities
import requests
from release_summary import RESULTS, grade, require


def load_answers(folder):
    answers = {"arc": list(arc_eval.cases(250, folder / "arc.parquet" if folder else None))}
    for name in breadth.SOURCES:
        answers[name] = list(breadth.samples(name, breadth.load(name, folder)))
    if folder:
        raw = (folder / "crux.jsonl").read_bytes()
    else:
        response = requests.get(capabilities.URL, timeout=120)
        response.raise_for_status()
        raw = response.content
    require(hashlib.sha256(raw).hexdigest() == capabilities.DIGEST, "CRUXEval digest")
    answers["crux"] = [(r["id"], None, r["output"]) for r in map(json.loads, raw.splitlines())]
    return answers


def replay(answers):
    totals = Counter()
    for file in sorted(RESULTS.rglob("*.json")):
        run = json.loads(file.read_text(encoding="utf8"))
        if not isinstance(run, dict) or "model" not in run or "flags" not in run:
            continue
        require(run.get("complete") is True, file)
        for task, truth in answers.items():
            group = run.get("breadth", {}) if task in breadth.SOURCES else run
            if task not in group:
                continue
            data = group[task]
            grade(group, task, len(data["rows"]))
            for row, (key, _, answer) in zip(data["rows"], truth[: data["n"]], strict=True):
                require(row["id"] == key, (file, task, key))
                if task == "crux":
                    passed = row["finish"] == "stop" and capabilities.matches_literal(
                        row["answer"], answer
                    )
                    require(row["pass"] is passed, (file, task, key))
                else:
                    require(row["expected"] == answer, (file, task, key))
            totals[task] += data["n"]
        for task, n in (("tools", 8), ("tools_unseen", 24)):
            if task in run:
                grade(run, task, n)
                totals[task] += n
        if run.get("tasks"):
            n = 3 if "--mmproj" in run["flags"] else 8
            grade(run, "tasks", n)
            totals["vision" if n == 3 else "short"] += n
    require(all(totals[k] for k in (*answers, "tools", "tools_unseen", "short", "vision")), totals)
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Local arc.parquet, mmlu.parquet, hellaswag.parquet and crux.jsonl",
    )
    print(
        "Verified rows across all runs (includes repeated items)",
        replay(load_answers(parser.parse_args().data_dir)),
    )
