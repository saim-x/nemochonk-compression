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
    arc_rows = arc_eval.load_rows(folder / "arc.parquet" if folder else None)
    answers = {
        "arc": list(arc_eval.sample_cases(arc_rows, 250)),
        "arc_followup": list(arc_eval.sample_cases(arc_rows, 250, followup=True)),
    }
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
    answers = answers.copy()
    followup = answers.pop("arc_followup")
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
            label = task
            if task == "arc":
                require(
                    data["revision"] == arc_eval.REVISION and data["split"] == "ARC-Challenge/test",
                    file,
                )
                if data["protocol"] == arc_eval.FOLLOWUP_PROTOCOL:
                    require(
                        data["n"] == 250 and data["ordered_ids_sha256"] == arc_eval.FOLLOWUP_IDS,
                        file,
                    )
                    label, truth = "arc_followup", followup
                else:
                    require(data["protocol"] == arc_eval.PROTOCOL, file)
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
            totals[label] += data["n"]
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
