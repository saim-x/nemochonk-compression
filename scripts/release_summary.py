"""Derive the public summary from the checked-in runs. No model or network needed."""

import argparse
import json
from pathlib import Path
from statistics import median

from arc_eval import PROTOCOL, REVISION
from capabilities import CASES, UNSEEN_CASES, matches_call
from compare import read_metrics
from evaluate import CASES as SHORT
from evaluate import correct, vision_cases
from summary import paired_arc, read, score
from upgrade import load_manifest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
V3 = RESULTS / "v3"
SUMMARY = V3 / "summary_v3.json"


def require(condition, context):
    if not condition:
        raise ValueError(f"Invalid benchmark evidence: {context}")


def grade(run, field, n):
    if field == "tasks":
        rows = run["tasks"]
        for row, (name, _, expected) in zip(rows, SHORT if n == 8 else vision_cases(), strict=True):
            passed = row["finish"] == "stop" and correct(row["answer"], expected)
            require(row["name"] == name and row["pass"] is passed, name)
        reported = run["passed"]
    else:
        data = run[field]
        rows, reported = data["rows"], data["correct"]
        require(data["n"] == n, field)
        if field in ("tools", "tools_unseen"):
            cases = CASES if field == "tools" else UNSEEN_CASES
            for row, (prompt, name, params) in zip(rows, cases, strict=True):
                calls = [{"function": fn} for fn in row["calls"]]
                passed = row["finish"] in ("stop", "tool_calls") and matches_call(
                    calls, name, params
                )
                require(row["prompt"] == prompt and row["pass"] is passed, prompt)
        else:
            require(len({r["id"] for r in rows}) == n, field)
            if field != "crux":
                for row in rows:
                    require(
                        row["predicted"] in list("ABCD")
                        and row["pass"] is (row["predicted"] == row["expected"]),
                        row["id"],
                    )
            else:
                require(all(not r["pass"] or r["finish"] == "stop" for r in rows), field)
    result = score(rows)
    require(result["n"] == n and result["correct"] == reported, field)
    if field != "crux":
        del result["truncated"]
    return result


def timing(run):
    trials = run["trials"]
    require(
        len(trials) == 3 and all((t["prompt_n"], t["predicted_n"]) == (170, 32) for t in trials),
        run["model"],
    )
    return round(median(t["predicted_per_second"] for t in trials), 2)


def memory(run):
    return {
        "peak_vram_mib": run["peak_device_mib"],
        "peak_rss_mib": round(run["peak_rss_bytes"] / 2**20),
        "min_available_ram_bytes": run["min_ram_available"],
    }


def metrics(n):
    text = (V3 / f"kld_{n}_q3k_v3.txt").read_text(encoding="utf8")
    require("computing over 2 chunks, n_ctx=512" in text, n)
    return read_metrics(text)


def build():
    lock = json.loads((ROOT / "configs/source.json").read_text())
    hashes = load_manifest(ROOT / "SHA256SUMS")
    variants = {}
    arc, breadth = {}, {}
    ref = metrics(160)["reference_perplexity"]["value"]
    for n in (160, 192, 224):
        high = n == 224
        tier = f"{n}E-" + ("MXFP4-Q8_0-v2" if high else "Q3_K-Q4_K_M-v3")
        model = f"NemoChonk-{tier}.gguf"
        path = RESULTS / "hybrid" if high else V3
        backend = "t4" if high else "cpu"

        def run(stem, device=backend):
            r = read(path / f"{stem}.json")
            require(r["model"] == model and r["size_bytes"] == size, stem)
            gpu = r["gpu_before"]
            require((not gpu if device == "cpu" else device in gpu["name"].lower()), stem)
            return r

        size = read(path / ("extended224hi.json" if high else f"arc250_{n}_q3k_v3.json"))[
            "size_bytes"
        ]
        a = run("extended224hi" if high else f"arc250_{n}_q3k_v3")
        require(a["arc"]["protocol"] == PROTOCOL and a["arc"]["revision"] == REVISION, model)
        b = run("breadth224hi" if high else f"breadth_{n}_q3k_v3")["breadth"]
        arc[n], breadth[n] = a["arc"], b
        v = variants[tier] = {
            "file": model,
            "size_bytes": size,
            "sha256": hashes[model],
            f"arc250_{backend}": grade(a, "arc", 250),
            f"mmlu114_{backend}": grade(b, "mmlu", 114),
            f"hellaswag200_{backend}": grade(b, "hellaswag", 200),
        }
        if high:
            p = run("probes224hi")
            inv = json.loads((path / "inventory224hi.json").read_text())
            screening = read_metrics((path / "kld224hi.txt").read_text(encoding="utf8"))
            require(inv["bytes"] == size and inv["tensor_types"]["MXFP4"] == 56, model)
            require(p["max_tokens"] == 512, model)
            v.update(
                parameters=inv["parameters"],
                wikitext2_ppl_510=round(ref, 2),
                wikitext2_ppl_510_vs_512e_run=round(screening["perplexity"]["value"], 2),
                tools8_t4=grade(p, "tools", 8),
                short8_t4=grade(p, "tasks", 8),
                cruxeval50_512t_t4=grade(p, "crux", 50),
            )
            continue
        inv = json.loads((V3 / f"inventory{n}.json").read_text())
        require(
            inv["bytes"] == size and inv["name"] == model and inv["tensor_types"]["Q3_K"] == 56,
            model,
        )
        require((V3 / f"{n}_q3k_v3.sha256").read_text().split()[0] == hashes[model], model)
        m = metrics(n)
        require(m["reference_perplexity"]["value"] == ref, model)
        v.update(
            parameters=inv["parameters"],
            wikitext2_ppl_510=round(m["perplexity"]["value"], 2),
            kld_vs_224e_nats=round(m["kl_nats"]["value"], 3),
        )
        base = f"rtx3060-{n}e-q3k-v3"
        if n == 160:
            short = run(base + "-cpu16", "3060")
            main = extended = run(base + "-cpu16-full", "3060")
            long = run("rtx3060-160e-ctx16384-q8kv", "3060")
            v["vision3_cpu_smoke"] = grade(run("vision_160_q3k_v3"), "tasks", 3)
            mtp = run("mtp_160_q3k_v3")
            require(any(t["draft_n_accepted"] > 0 for t in mtp["trials"]), "MTP")
            v["mtp_cpu_smoke"] = "verified_load_and_accept_only"
        else:
            short = main = run(base, "3060")
            extended = run(base + "-extended", "3060")
            long = run("rtx3060-192e-cpu22-ctx8192-q8kv", "3060")
            patch = "upgrades/160-to-192-v3.ncd"
            v.update(
                upgrade_patch=patch,
                upgrade_patch_sha256=hashes[patch],
                arc50_cpu=grade(run("arc50_192_q3k_v3"), "arc", 50),
                arc250_first50_cpu={
                    "correct": sum(r["pass"] for r in a["arc"]["rows"][:50]),
                    "n": 50,
                },
                short8_cpu=grade(run("st_192_q3k_v3"), "tasks", 8),
            )
        offload, ctx, key = (16, 16, "16k_q8kv") if n == 160 else (20, 8, "8k_cpu22_q8kv")
        for r in (short, main, extended, long):
            flags = r["flags"]
            require(int(flags[flags.index("-c") + 1]) == (ctx * 1024 if r is long else 2048), model)
            require(
                int(flags[flags.index("--n-cpu-moe") + 1])
                == (22 if r is long and n == 192 else offload),
                model,
            )
        for flag in ("--cache-type-k", "--cache-type-v"):
            require(long["flags"][long["flags"].index(flag) + 1] == "q8_0", model)
        pp, tg = json.loads((V3 / f"bench{n}q3v3.json").read_text(encoding="utf8"))
        require(
            pp["n_prompt"] == 512
            and tg["n_gen"] == 128
            and all(
                r["model_n_params"] == inv["parameters"] and r["n_cpu_moe"] == offload
                for r in (pp, tg)
            ),
            model,
        )
        require(extended["crux_max_tokens"] == 1024 and main["max_tokens"] == 512, model)
        v[f"rtx3060_cuda_cpu{offload}"] = {
            "arc50": grade(main, "arc", 50),
            "tools8": grade(main, "tools", 8),
            "tools24_unseen": grade(extended, "tools_unseen", 24),
            "short8": grade(main, "tasks", 8),
            "cruxeval50_1024t": grade(extended, "crux", 50),
            "server_2k_decode_tps": timing(short),
            f"server_{key}_decode_tps": timing(long),
            "llama_bench_pp512_tps": round(pp["avg_ts"], 2),
            "llama_bench_tg128_tps": round(tg["avg_ts"], 2),
            "peak_vram_2k_mib": short["peak_device_mib"],
            f"peak_vram_{key}_mib": long["peak_device_mib"],
            "peak_rss_2k_mib": memory(short)["peak_rss_mib"],
            "min_available_ram_2k_bytes": short["min_ram_available"],
            "extended_2k": {
                **memory(extended),
                "decode_tps": timing(extended) if extended["trials"] else None,
            },
        }
    paired = {}
    for name, runs in (
        ("arc", arc),
        *[(k, {n: b[k] for n, b in breadth.items()}) for k in ("mmlu", "hellaswag")],
    ):
        comparison = paired_arc({"reference": runs[160], "192": runs[192], "224": runs[224]})["192"]
        paired[name] = {key: comparison[key] for key in ("gained", "lost", "same_label")}
    return {
        "base_model": lock["repo"],
        "base_revision": lock["revision"],
        "llama_cpp_commit": lock["runtime"],
        "timing_protocol": "Median of three warmed trials, 170 prompt and 32 generated tokens. Context names describe allocation only.",
        "variants": variants,
        "paired_cpu_192_relative_to_160": paired,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace summary after validation")
    if parser.parse_args().write:
        SUMMARY.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf8")
    else:
        require(
            build() == json.loads(SUMMARY.read_text()), "summary drift. Review before using --write"
        )
        print("Verified all three variants")
