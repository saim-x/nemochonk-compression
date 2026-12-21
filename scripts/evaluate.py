"""Start an isolated localhost server, collect telemetry, and score short held-out tasks."""

import argparse
import base64
import hashlib
import json
import platform
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path

import psutil
import requests

CASES = [
    ("arithmetic", "What is 27 times 14? Reply with only the integer.", "378"),
    ("capital", "What is the capital city of Japan? Answer with just the city name.", "Tokyo"),
    (
        "translation",
        "Translate the English word 'cat' into Spanish. Give just the word without an article.",
        "gato",
    ),
    ("python", "What does Python print for print(sum(range(5)))? Output only the result.", "10"),
    (
        "json",
        'Write exactly one JSON object with a single key "ok" set to the boolean true.',
        {"ok": True},
    ),
    ("constraints", "Reply with only the last letter of the word orchard.", "d"),
    (
        "logic",
        "Every flint is a stone. All stones are heavy. Is every flint heavy? Answer only yes or no.",
        "yes",
    ),
    (
        "extract",
        "Ticket B7 is open and ticket A4 is closed. Which ticket is open? Reply with only the ID.",
        "B7",
    ),
]


def vision_cases():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    colors = {"blue": b"\0\0\xff", "red": b"\xff\0\0", "green": b"\0\xff\0"}
    for left, right in (("blue", "red"), ("green", "blue"), ("red", "green")):
        row = b"\0" + colors[left] * 112 + colors[right] * 112
        png = b"\x89PNG\r\n\x1a\n" + chunk(
            b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0)
        )
        png += chunk(b"IDAT", zlib.compress(row * 224)) + chunk(b"IEND", b"")
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        prompt = [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "What color is the left half? Reply with one word."},
        ]
        yield "color_left_" + left, prompt, left


def correct(answer, target):
    if not answer:
        return False
    if isinstance(target, dict):
        try:
            obj = json.loads(answer)
            return isinstance(obj, dict) and set(obj) == {"ok"} and obj["ok"] is True
        except ValueError:
            return False
    return answer.strip().rstrip(".").casefold() == target.casefold()


def gpu():
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=name,memory.used,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    name, used, total, driver = raw.strip().split(", ")
    return {"name": name, "used_mib": int(used), "total_mib": int(total), "driver": driver}


def checkpoint_identity(model, server, flags, followup):
    """Detect accidental reuse across local builds or evaluation settings."""
    from arc_eval import DIGEST, FOLLOWUP_PROTOCOL, PROTOCOL

    def file_key(path):
        stat = path.stat()
        return str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ino

    stable = flags.copy()
    stable[stable.index("--port") + 1] = "<ephemeral>"
    signature = [
        file_key(model),
        file_key(Path(shutil.which(str(server)) or server)),
        stable,
        DIGEST,
        FOLLOWUP_PROTOCOL if followup else PROTOCOL,
    ]
    return hashlib.sha256(json.dumps(signature).encode()).hexdigest()


def run(args):
    if (
        not args.suite
        and (args.arc or args.breadth)
        and (args.crux or args.tools or args.tools_unseen)
    ):
        raise ValueError("Use --suite to combine benchmark families")
    if args.resume_arc and (not args.arc or args.suite or args.breadth):
        raise ValueError("--resume-arc requires a standalone ARC run")
    if args.crux_max_tokens is not None and (not args.crux or args.crux_max_tokens <= 0):
        raise ValueError("--crux-max-tokens requires --crux and a positive cap")
    if args.repeats < 0 or args.max_tokens < 1:
        raise ValueError("Expected non-negative repeats and a positive token limit")
    if args.arc_followup and args.arc != 250:
        raise ValueError("--arc-followup requires --arc 250")
    if args.context_probe and (
        args.context < 2048
        or args.suite
        or args.arc
        or args.breadth
        or args.crux
        or args.tools
        or args.tools_unseen
        or args.mmproj
        or args.draft
        or args.arc_workers != 1
    ):
        raise ValueError("--context-probe requires a standalone text run with --context >= 2048")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    flags = [
        "-c",
        str(args.context),
        "-np",
        str(args.arc_workers if (args.arc or args.breadth) else 1),
        "-b",
        "512" if args.arc_workers > 1 else "256",
        "-ub",
        "512" if args.arc_workers > 1 else "128",
        "-t",
        str(args.threads),
        "--jinja",
        "--no-warmup",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "0" if args.cpu else "99",
        "-lm",
        args.load_mode or ("mmap" if args.cpu else "none"),
    ]
    if args.cpu:
        flags += ["--poll", "0"]
    if not args.cpu:
        flags += ["--fit", "off", "-fa", "on", "-lv", "4"]
    flags += ["--cache-ram", "0", "--ctx-checkpoints", "0"]
    if args.cpu_moe:
        flags += ["--n-cpu-moe", str(args.cpu_moe)]
    if args.cache_type_k:
        flags += ["--cache-type-k", args.cache_type_k]
    if args.cache_type_v:
        flags += ["--cache-type-v", args.cache_type_v]
    if args.reasoning_budget is not None:
        flags += ["--reasoning-budget", str(args.reasoning_budget)]
    if args.moe_cache:
        flags += ["--moe-cache-mib", str(args.moe_cache)]
    if args.mmproj:
        flags += ["--mmproj", str(args.mmproj)]
    if args.draft:
        flags += [
            "--model-draft",
            str(args.draft),
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            "2",
        ]
    if args.arc and not args.suite:
        from arc_eval import read_checkpoint

        checkpoint = args.output.with_suffix(".partial")
        identity = checkpoint_identity(args.model, args.server, flags, args.arc_followup)
        if args.resume_arc:
            read_checkpoint(checkpoint, identity)
    if not args.cpu and platform.system() == "Windows" and args.load_mode in (None, "none"):
        from headroom import wait_for_memory

        wait_for_memory(args.model, args.cpu_moe, gpu, args.wait_memory, args.context)
    report = {
        "model": args.model.name,
        "size_bytes": args.model.stat().st_size,
        "max_tokens": args.max_tokens,
        "flags": flags,
        "platform": platform.system(),
        "ram_bytes": psutil.virtual_memory().total,
        "ram_available_before": psutil.virtual_memory().available,
        "gpu_before": None if args.cpu else gpu(),
        "trials": [],
        "tasks": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.crux:
        report["crux_max_tokens"] = args.crux_max_tokens or args.max_tokens
    log_path = args.output.with_suffix(".log")
    start = time.monotonic()
    stop = threading.Event()
    with log_path.open("wb") as log:
        server = subprocess.Popen(
            [str(args.server), "-m", str(args.model), *flags], stdout=log, stderr=subprocess.STDOUT
        )
        proc = psutil.Process(server.pid)

        def sample():
            while not stop.is_set():
                try:
                    rss = proc.memory_info().rss
                    available = psutil.virtual_memory().available
                    report["min_ram_available"] = min(
                        available, report.get("min_ram_available", available)
                    )
                    report["peak_rss_bytes"] = max(rss, report.get("peak_rss_bytes", 0))
                    if not args.cpu:
                        used = gpu()["used_mib"]
                        report["peak_device_mib"] = max(used, report.get("peak_device_mib", 0))
                except (psutil.NoSuchProcess, subprocess.SubprocessError):
                    break
                stop.wait(0.5)

        monitor = threading.Thread(target=sample, daemon=True)
        monitor.start()

        def counters():
            try:
                disk = psutil.disk_io_counters()
                return {
                    "elapsed_s": time.monotonic() - start,
                    "server_page_faults": getattr(proc.memory_info(), "num_page_faults", None),
                    "server_read_bytes": proc.io_counters().read_bytes,
                    "system_disk_read_bytes": disk.read_bytes if disk else None,
                }
            except (psutil.Error, OSError, AttributeError):
                return {}

        def post(endpoint, payload):
            # Stateless, seeded local inference. Retry only a broken transport.
            for attempt in range(4):
                try:
                    timeout = (
                        max(600, args.context // 4)
                        if args.context_probe
                        else (600 if args.arc else 300)
                    )
                    r = requests.post(url + endpoint, json=payload, timeout=timeout)
                    r.raise_for_status()
                    return r.json()
                except requests.ConnectionError:
                    if server.poll() is not None or attempt == 3:
                        raise
                    report["transport_retries"] = report.get("transport_retries", 0) + 1
                    time.sleep(2**attempt)

        try:
            while time.monotonic() - start < 900:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited with {server.returncode}, see {log_path}")
                try:
                    if requests.get(url + "/health", timeout=3).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("Server startup exceeded 15 minutes")
            report["load_s"] = time.monotonic() - start
            report["io_snapshots"] = {"ready": counters()}
            print("Ready", round(report["load_s"], 2), flush=True)
            if args.context_probe:
                from context_probe import run_probe

                report.pop("max_tokens")
                report["context_probe"] = run_probe(post, args.context)
                report["complete"] = True
                return
            if args.breadth:
                from breadth import evaluate_breadth

                report["breadth"] = evaluate_breadth(
                    post, args.data_dir, args.output, args.arc_workers
                )
                report["io_snapshots"]["breadth"] = counters()
                if not args.arc and not args.suite:
                    report["complete"] = True
                    return
            if (args.crux or args.tools or args.tools_unseen) and not args.suite:
                from capabilities import run_crux, run_tools, run_tools_unseen

                if args.crux:
                    cap = args.crux_max_tokens or args.max_tokens
                    report["crux"] = run_crux(post, args.crux, args.crux_file, cap)
                if args.tools:
                    report["tools"] = run_tools(post, args.max_tokens)
                if args.tools_unseen:
                    report["tools_unseen"] = run_tools_unseen(post, args.max_tokens)
                report["complete"] = True
                return
            if args.arc and not args.suite:
                from arc_eval import run_arc

                report["arc"] = run_arc(
                    post,
                    args.arc,
                    args.arc_file,
                    args.arc_workers,
                    checkpoint,
                    args.resume_arc,
                    followup=args.arc_followup,
                    identity=identity,
                )
                report["complete"] = True
                return
            for i in range(args.repeats + 1):
                r = post(
                    "/completion",
                    {
                        "prompt": "A small boat crossed the lake. " * 24,
                        "cache_prompt": False,
                        "temperature": 0,
                        "seed": 3060,
                        "n_predict": 32 if i else 4,
                        "ignore_eos": True,
                    },
                )
                if i:
                    report["trials"].append(r["timings"])
                    print(r["timings"], flush=True)
                else:
                    report["io_snapshots"]["warm"] = counters()
            report["io_snapshots"]["timed"] = counters()
            if not args.skip_short:
                for name, prompt, target in vision_cases() if args.mmproj else CASES:
                    r = post(
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0,
                            "seed": 3060,
                            "max_tokens": args.max_tokens,
                            "chat_template_kwargs": {"reasoning_effort": "low"},
                        },
                    )
                    choice = r["choices"][0]
                    msg = choice["message"]
                    answer = msg.get("content") or ""
                    passed = choice["finish_reason"] == "stop" and correct(answer, target)
                    row = {
                        "name": name,
                        "answer": answer,
                        "pass": passed,
                        "finish": choice["finish_reason"],
                        "usage": r.get("usage"),
                    }
                    if not passed and msg.get("reasoning_content"):
                        rc = msg["reasoning_content"]
                        row["reasoning_chars"] = len(rc)
                        row["reasoning_preview"] = rc[:320]
                    report["tasks"].append(row)
                    print(name, passed, flush=True)
                report["passed"] = sum(x["pass"] for x in report["tasks"])
                report["io_snapshots"]["short"] = counters()
            if args.suite:
                from arc_eval import run_arc
                from capabilities import run_crux, run_tools, run_tools_unseen

                def save_progress():
                    args.output.with_suffix(".partial").write_text(json.dumps(report, indent=2))

                save_progress()
                if args.arc:
                    report["arc"] = run_arc(
                        post, args.arc, args.arc_file, args.arc_workers, followup=args.arc_followup
                    )
                    report["io_snapshots"]["arc"] = counters()
                    save_progress()
                if args.tools:
                    report["tools"] = run_tools(post, args.max_tokens)
                    save_progress()
                if args.tools_unseen:
                    report["tools_unseen"] = run_tools_unseen(post, args.max_tokens)
                    save_progress()
                if args.crux:
                    cap = args.crux_max_tokens or args.max_tokens
                    report["crux"] = run_crux(post, args.crux, args.crux_file, cap)
                    save_progress()
            report["complete"] = True
        finally:
            stop.set()
            if "io_snapshots" in report:
                report["io_snapshots"]["end"] = counters()
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            monitor.join(5)
            log_text = log_path.read_text(errors="replace")
            report["placement"] = [
                line
                for line in log_text.splitlines()
                if re.search(r"offloaded \d+/\d+|model buffer size|KV buffer size", line)
            ]
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("server", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--arc", type=int, default=0)
    p.add_argument(
        "--arc-followup",
        action="store_true",
        help="With --arc 250, use the frozen follow-up sample",
    )
    p.add_argument(
        "--resume-arc", action="store_true", help="Use only with the same model and ARC protocol"
    )
    p.add_argument("--arc-workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--arc-file", type=Path)
    p.add_argument("--breadth", action="store_true", help="Run MMLU and HellaSwag label probes")
    p.add_argument("--data-dir", type=Path, help="Local copies of both pinned Parquet files")
    p.add_argument("--crux", type=int, default=0)
    p.add_argument("--crux-file", type=Path)
    p.add_argument("--crux-max-tokens", type=int)
    p.add_argument("--tools", action="store_true")
    p.add_argument("--tools-unseen", action="store_true")
    p.add_argument("--skip-short", action="store_true")
    p.add_argument("--cache-type-k")
    p.add_argument("--cache-type-v")
    p.add_argument("--mmproj", type=Path)
    p.add_argument("--draft", type=Path)
    p.add_argument("--cpu-moe", type=int, default=0)
    p.add_argument(
        "--wait-memory",
        type=int,
        default=900,
        help="Seconds to wait for estimated memory on Windows, 0 skips the check",
    )
    p.add_argument("--load-mode", choices=["none", "mmap", "dio"])
    p.add_argument("--moe-cache", type=int, default=0)
    p.add_argument("--reasoning-budget", type=int)
    p.add_argument(
        "--suite",
        action="store_true",
        help="Keep one server for timing, prompts and requested tasks",
    )
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument(
        "--context-probe",
        action="store_true",
        help="Test retrieval with 95%% of the context filled",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=96)
    run(p.parse_args())
