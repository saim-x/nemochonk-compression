"""Generate publication-grade dark-slate benchmark cards from verified checked-in results."""

import json
import re
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

BG = "#0d1117"
PANEL = "#131a24"
BORDER = "#243040"
TEXT = "#e6edf3"
MUTED = "#8b949e"
EMERALD = "#10b981"
BLUE = "#3b82f6"
AMBER = "#f59e0b"
ROSE = "#f43f5e"
VIOLET = "#8b5cf6"


def setup_style():
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": BORDER,
            "grid.alpha": 0.65,
            "font.family": ["Segoe UI", "DejaVu Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def parse_ppl(path: Path) -> float:
    txt = path.read_text(errors="replace")
    m = re.search(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)", txt)
    if m:
        return float(m.group(1))
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", txt)
    if m:
        return float(m.group(1))
    raise ValueError(f"Could not parse PPL from {path}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def card_1_pareto():
    """Card 1: Model size vs WikiText-2 Perplexity & Matched ARC-50 Pareto frontier."""
    points = [
        # (label, gb, ppl, arc50, group)
        (
            "112E Q2_0\n(v0.1)",
            8.75,
            parse_ppl(ROOT / "results/kld112.txt"),
            read_json(ROOT / "results/arc112.json")["arc"]["rows"][:50],
            "q2",
        ),
        (
            "224E Q2_0\n(v0.1)",
            14.33,
            parse_ppl(ROOT / "results/kld224.txt"),
            read_json(ROOT / "results/arc224.json")["arc"]["rows"][:50],
            "q2",
        ),
        (
            "224E IQ2_S\n(v2)",
            15.88,
            parse_ppl(ROOT / "results/hybrid/kld224iq.txt"),
            read_json(ROOT / "results/hybrid/arc224iq.json")["arc"]["rows"][:50],
            "q2",
        ),
        (
            "128E MXFP4\n(v2)",
            15.18,
            parse_ppl(ROOT / "results/hybrid/kld128mx.txt"),
            read_json(ROOT / "results/hybrid/arc128mx.json")["arc"]["rows"][:50],
            "v2",
        ),
        (
            "160E Q3_K\n(v3 RTX 3060)",
            15.33,
            parse_ppl(ROOT / "results/v3/kld_160_q3k_v3.txt"),
            read_json(ROOT / "results/v3/arc50_160_q3k_v3.json")["arc"]["rows"][:50],
            "hero",
        ),
        (
            "160E LAMix\n(v3 Boundary)",
            16.14,
            parse_ppl(ROOT / "results/v3/kld_160_lamix_true_v3.txt"),
            read_json(ROOT / "results/v3/arc50_160_lamix_true_v3.json")["arc"]["rows"][:50],
            "hero",
        ),
        (
            "192E Q3_K\n(v3)",
            17.76,
            parse_ppl(ROOT / "results/v3/kld_192_q3k_v3.txt"),
            read_json(ROOT / "results/v3/arc50_192_q3k_v3.json")["arc"]["rows"][:50],
            "hero",
        ),
        (
            "160E MXFP4\n(v2)",
            18.19,
            parse_ppl(ROOT / "results/v3/kld_160_mxfp4_v2.txt"),
            read_json(ROOT / "results/v3/arc50_160_mxfp4_v2.json")["arc"]["rows"][:50],
            "v2",
        ),
        (
            "224E Q3_K\n(v3)",
            20.19,
            parse_ppl(ROOT / "results/v3/kld_224_q3k_v3.txt"),
            read_json(ROOT / "results/v3/arc50_224_q3k_v3.json")["arc"]["rows"][:50],
            "v3",
        ),
        (
            "224E MXFP4\n(Ceiling)",
            26.33,
            parse_ppl(ROOT / "results/hybrid/kld224hi.txt"),
            read_json(ROOT / "results/hybrid/arc224hi.json")["arc"]["rows"][:50],
            "ref",
        ),
        (
            "95B Ref\n(512E MXFP4)",
            53.38,
            5.58,
            read_json(ROOT / "results/arcbase.json")["arc"]["rows"][:50],
            "ref",
        ),
    ]
    parsed = [(lbl, gb, ppl, 100.0 * sum(r["pass"] for r in rows) / 50.0, grp) for lbl, gb, ppl, rows, grp in points]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=200)
    fig.suptitle(
        "NemoChonk-Nano-95B Compression Pareto Frontier: Breaking the 2-Bit Collapse Cliff",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )
    fig.text(
        0.5,
        0.92,
        "Shrinking 53.38 GB (512E MXFP4) to 15.33–17.76 GB (v3 Q3_K / LAMix) recovers 84–88% matched ARC-50 & 100% tool calling",
        ha="center",
        fontsize=10.5,
        color=MUTED,
    )

    colors = {"q2": ROSE, "v2": AMBER, "v3": BLUE, "hero": EMERALD, "ref": VIOLET}
    sizes = {"q2": 85, "v2": 95, "v3": 100, "hero": 155, "ref": 135}

    # Shade RTX 3060 12 GB + 16 GB RAM CPU-offload sweet spot
    for ax in (ax1, ax2):
        ax.axvspan(14.5, 18.2, color=EMERALD, alpha=0.07, zorder=0)
        ax.grid(True, linestyle="--", linewidth=0.6)

    # Panel 1: Size vs Perplexity (log-friendly linear)
    for lbl, gb, ppl, arc, grp in parsed:
        ax1.scatter(gb, ppl, s=sizes[grp], color=colors[grp], edgecolors="#0d1117", linewidth=1.2, zorder=4)
    offsets_ppl = {
        "112E Q2_0\n(v0.1)": (3.2, -1.5),
        "224E Q2_0\n(v0.1)": (-7.2, -3.5),
        "224E IQ2_S\n(v2)": (3.5, 2.5),
        "128E MXFP4\n(v2)": (-7.8, 5.2),
        "160E Q3_K\n(v3 RTX 3060)": (-8.2, -5.5),
        "160E LAMix\n(v3 Boundary)": (6.0, 9.8),
        "192E Q3_K\n(v3)": (11.5, 5.0),
        "160E MXFP4\n(v2)": (3.2, -5.2),
        "224E Q3_K\n(v3)": (14.5, 1.2),
        "224E MXFP4\n(Ceiling)": (6.0, -4.5),
        "95B Ref\n(512E MXFP4)": (-11.5, 5.5),
    }
    for lbl, gb, ppl, arc, grp in parsed:
        dx, dy = offsets_ppl.get(lbl, (1.0, 1.0))
        short = lbl.replace("\n", " ")
        ax1.annotate(
            f"{short}\n({ppl:.2f})",
            xy=(gb, ppl),
            xytext=(gb + dx, ppl + dy),
            fontsize=8.0,
            fontweight="bold" if grp == "hero" else "normal",
            color=EMERALD if grp == "hero" else TEXT,
            arrowprops={"arrowstyle": "-", "color": BORDER, "lw": 0.9},
        )
    ax1.set_title("WikiText-2 Perplexity vs. Model Size (Lower is Better)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("GGUF File Size (Decimal GB)", fontsize=10)
    ax1.set_ylabel("Perplexity (510 held-out tokens)", fontsize=10)
    ax1.set_xlim(5.5, 58)
    ax1.set_ylim(2, 52)
    ax1.text(16.35, 38.0, "RTX 3060 12 GB +\n16 GB RAM Zone", ha="center", va="center", fontsize=8.0, color=EMERALD, alpha=0.9, bbox={"boxstyle": "round,pad=0.3", "facecolor": BG, "edgecolor": EMERALD, "alpha": 0.75, "lw": 0.7})

    # Panel 2: Size vs Matched ARC-Challenge-50
    for lbl, gb, ppl, arc, grp in parsed:
        ax2.scatter(gb, arc, s=sizes[grp], color=colors[grp], edgecolors="#0d1117", linewidth=1.2, zorder=4)
    offsets_arc = {
        "112E Q2_0\n(v0.1)": (2.8, -1.8),
        "224E Q2_0\n(v0.1)": (2.8, -4.5),
        "224E IQ2_S\n(v2)": (2.8, 1.5),
        "128E MXFP4\n(v2)": (-8.5, 4.8),
        "160E Q3_K\n(v3 RTX 3060)": (-8.5, -13.0),
        "160E LAMix\n(v3 Boundary)": (1.8, -15.5),
        "192E Q3_K\n(v3)": (11.0, 4.8),
        "160E MXFP4\n(v2)": (1.8, 5.2),
        "224E Q3_K\n(v3)": (6.5, -9.0),
        "224E MXFP4\n(Ceiling)": (6.2, -3.5),
        "95B Ref\n(512E MXFP4)": (-12.5, -9.5),
    }
    for lbl, gb, ppl, arc, grp in parsed:
        dx, dy = offsets_arc.get(lbl, (1.0, 1.0))
        short = lbl.replace("\n", " ")
        ax2.annotate(
            f"{short}\n({arc:.0f}%)",
            xy=(gb, arc),
            xytext=(gb + dx, arc + dy),
            fontsize=8.0,
            fontweight="bold" if grp == "hero" else "normal",
            color=EMERALD if grp == "hero" else TEXT,
            arrowprops={"arrowstyle": "-", "color": BORDER, "lw": 0.8},
        )
    ax2.axhline(25.0, color=ROSE, linestyle=":", linewidth=1.0, alpha=0.8)
    ax2.text(56.5, 26.2, "Random chance (25%)", ha="right", fontsize=8.2, color=ROSE)
    ax2.set_title("Matched ARC-Challenge-50 Accuracy (Higher is Better)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("GGUF File Size (Decimal GB)", fontsize=10)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ax2.set_xlim(6, 58)
    ax2.set_ylim(18, 100)

    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "card_1_pareto_frontier.png", facecolor=BG)
    plt.close(fig)


def card_2_downstream():
    """Card 2: Downstream Capability Recovery v0.1 -> v3 (160E & 192E) -> 224E Ceiling."""
    arc112 = read_json(ROOT / "results/arc112.json")["arc"]
    br112 = read_json(ROOT / "results/hybrid/breadth112.json")["breadth"]
    tools112 = read_json(ROOT / "results/tools112.json")["tools"]
    long112 = read_json(ROOT / "results/long112.json")
    c112 = read_json(ROOT / "results/crux112.json")["crux"]

    arc160 = read_json(ROOT / "results/v3/arc250_160_q3k_v3.json")["arc"]
    br160 = read_json(ROOT / "results/v3/breadth_160_q3k_v3.json")["breadth"]
    full160 = read_json(ROOT / "results/v3/rtx3060-160e-q3k-v3-cpu16-full.json")

    arc192 = read_json(ROOT / "results/v3/arc250_192_q3k_v3.json")["arc"]
    br192 = read_json(ROOT / "results/v3/breadth_192_q3k_v3.json")["breadth"]
    cuda192 = read_json(ROOT / "results/v3/rtx3060-192e-q3k-v3.json")
    ext192 = read_json(ROOT / "results/v3/rtx3060-192e-q3k-v3-extended.json")

    arc224 = read_json(ROOT / "results/hybrid/extended224hi.json")["arc"]
    br224 = read_json(ROOT / "results/hybrid/breadth224hi.json")["breadth"]
    pr224 = read_json(ROOT / "results/hybrid/probes224hi.json")

    metrics = [
        "ARC-C\n(n=250)",
        "MMLU\n(n=114)",
        "HellaSwag\n(n=200)",
        "Tools-8\n(n=8)",
        "Unseen\nTools-24",
        "Short Inst.\n(n=8 @512t)",
        "CRUXEval-50\n(512t / 1024t*)",
    ]
    v01 = [
        100 * arc112["correct"] / arc112["n"],
        100 * br112["mmlu"]["correct"] / br112["mmlu"]["n"],
        100 * br112["hellaswag"]["correct"] / br112["hellaswag"]["n"],
        100 * tools112["correct"] / tools112["n"],
        None,
        100 * long112["passed"] / len(long112["tasks"]),
        100 * c112["correct"] / c112["n"],
    ]
    v3_160 = [
        100 * arc160["correct"] / arc160["n"],
        100 * br160["mmlu"]["correct"] / br160["mmlu"]["n"],
        100 * br160["hellaswag"]["correct"] / br160["hellaswag"]["n"],
        100 * full160["tools"]["correct"] / full160["tools"]["n"],
        100 * full160["tools_unseen"]["correct"] / full160["tools_unseen"]["n"],
        100 * full160["passed"] / len(full160["tasks"]),
        100 * full160["crux"]["correct"] / full160["crux"]["n"],
    ]
    v3_192 = [
        100 * arc192["correct"] / arc192["n"],
        100 * br192["mmlu"]["correct"] / br192["mmlu"]["n"],
        100 * br192["hellaswag"]["correct"] / br192["hellaswag"]["n"],
        100 * cuda192["tools"]["correct"] / cuda192["tools"]["n"],
        100 * ext192["tools_unseen"]["correct"] / ext192["tools_unseen"]["n"],
        100 * cuda192["passed"] / len(cuda192["tasks"]),
        100 * ext192["crux"]["correct"] / ext192["crux"]["n"],
    ]
    v2_224 = [
        100 * arc224["correct"] / arc224["n"],
        100 * br224["mmlu"]["correct"] / br224["mmlu"]["n"],
        100 * br224["hellaswag"]["correct"] / br224["hellaswag"]["n"],
        100 * pr224["tools"]["correct"] / pr224["tools"]["n"],
        None,
        100 * pr224["passed"] / len(pr224["tasks"]),
        100 * pr224["crux"]["correct"] / pr224["crux"]["n"],
    ]

    x = np.arange(len(metrics))
    w = 0.20

    fig, ax = plt.subplots(figsize=(14.4, 6.0), dpi=200)
    series = [
        (x - 1.5 * w, v01, "v0.1 112E-Q2_0 (8.75 GB · Collapsed)", ROSE, 0.85, False),
        (x - 0.5 * w, v3_160, "v3 160E-Q3_K (15.33 GB · RTX 3060 Rec.)", EMERALD, 0.95, True),
        (x + 0.5 * w, v3_192, "v3 192E-Q3_K (17.76 GB · RTX 3060 High-Acc.)", BLUE, 0.95, True),
        (x + 1.5 * w, v2_224, "v2 224E-MXFP4-Q8_0 (26.33 GB · Ceiling)", VIOLET, 0.85, False),
    ]
    for pos, vals, label, col, alpha, bold in series:
        heights = [0.0 if v is None else v for v in vals]
        bars = ax.bar(pos, heights, w, label=label, color=col, alpha=alpha)
        for bar, v in zip(bars, vals):
            if v is None:
                ax.text(bar.get_x() + bar.get_width() / 2, 1.8, "n/a", ha="center", va="bottom", fontsize=7.0, color=MUTED)
            else:
                txt = f"{v:.0f}%" if v >= 99.5 or v == 0 else f"{v:.1f}%"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 1.3,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold" if bold else "normal",
                    color=col if bold else TEXT,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", linewidth=0.6)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=8.8)
    fig.suptitle(
        "Downstream Capability Recovery: From 2-Bit Collapse to Release-Standard 3-Bit Compression",
        fontsize=15,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )
    fig.text(
        0.5,
        0.912,
        "160E-v3 (15.33 GB) & 192E-v3 (17.76 GB) recover 80.4–84.8% ARC-250, 91.7–100% unseen Tools-24 & 36–38% CRUXEval (*1024t on v3 CUDA; 512t on 112E/224E)",
        ha="center",
        fontsize=9.6,
        color=MUTED,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.89])
    fig.savefig(OUT / "card_2_downstream_recovery.png", facecolor=BG)
    plt.close(fig)


def card_3_layer_entropy():
    """Card 3: Per-layer routing coverage across all 28 MoE layers (explaining Boundary LAMix)."""
    sel160 = read_json(ROOT / "results/hybrid/selection-160-hybrid.json")["layers"]
    sel224 = read_json(ROOT / "results/hybrid/selection-224-hybrid.json")["layers"]
    keys = sorted(sel160.keys(), key=lambda k: int(k.split(".")[1]))
    layer_ids = [int(k.split(".")[1]) for k in keys]
    cov160 = [100 * sel160[k]["coverage"] for k in keys]
    cov224 = [100 * sel224[k]["coverage"] for k in keys]
    boundary = {3, 4, 5, 7, 8, 9, 36, 37}

    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=200)
    x = np.arange(len(layer_ids))
    bar_colors = [AMBER if lid in boundary else BLUE for lid in layer_ids]
    ax.bar(x, cov160, width=0.62, color=bar_colors, alpha=0.88, label="160E Route Coverage (Amber = Protected MXFP4 Boundary)")
    ax.plot(x, cov224, color=EMERALD, marker="o", linewidth=2.0, markersize=4.5, label="224E Route Coverage")

    ax.set_xticks(x)
    ax.set_xticklabels([f"L{lid}" for lid in layer_ids], fontsize=8.5, rotation=0)
    ax.set_ylim(40, 100)
    ax.set_ylabel("Calibration Routing Coverage (%)", fontsize=10.5)
    ax.set_xlabel("Routed MoE Transformer Block Index (28 Routed Layers)", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=9.5)

    ax.annotate(
        "High-entropy lexical entry layers\n(52.6%–64.5% coverage @ 160E)\nProtected in lossless MXFP4",
        xy=(2.0, 58.0),
        xytext=(0.0, 86.5),
        fontsize=8.8,
        color=AMBER,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": AMBER, "alpha": 0.85, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
    )
    ax.annotate(
        "Spiky semantic middle layers\n(79%–90% coverage @ 160E)\nSafe for 3-bit Q3_K",
        xy=(15, 89.9),
        xytext=(16.5, 93.5),
        fontsize=8.8,
        color=TEXT,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.2},
    )

    fig.suptitle(
        "Layer-Aware MoE Sparsity Profile: Why Boundary MXFP4 Beats Asymmetric Down-Projection",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )
    fig.text(
        0.5,
        0.91,
        "160E-LAMix-Boundary (16.14 GB, PPL 10.26, KLD 0.268) beats 160E-Asym-DownMXFP4 (16.76 GB, PPL 10.30, KLD 0.283) at 620 MB less weight",
        ha="center",
        fontsize=10.0,
        color=MUTED,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.88])
    fig.savefig(OUT / "card_3_layer_routing_entropy.png", facecolor=BG)
    plt.close(fig)


def card_4_rtx3060():
    """Card 4: Measured RTX 3060 12 GB + 16 GB RAM Throughput & Memory Headroom."""
    runs = [
        ("112E Q2_0\n8.75 GB\ncpu0 · 2K", ROOT / "results/rtx3060-112e-2048-cpu0.json", BLUE),
        ("112E Q2_0\n8.75 GB\ncpu8 · 2K", ROOT / "results/hybrid/112e-cpu8-budget64.json", BLUE),
        ("224E Q2_0\n14.33 GB\ncpu19 · 2K", ROOT / "results/hybrid/224e-cpu19-timing.json", AMBER),
        ("160E Q3_K\n15.33 GB\ncpu16 · 2K", ROOT / "results/v3/rtx3060-160e-q3k-v3-cpu16.json", EMERALD),
        ("160E Q3_K\n15.33 GB\ncpu16 · 16K*", ROOT / "results/v3/rtx3060-160e-ctx16384-q8kv.json", EMERALD),
        ("192E Q3_K\n17.76 GB\ncpu20 · 2K", ROOT / "results/v3/rtx3060-192e-q3k-v3.json", EMERALD),
        ("192E Q3_K\n17.76 GB\ncpu22 · 8K*", ROOT / "results/v3/rtx3060-192e-cpu22-ctx8192-q8kv.json", EMERALD),
    ]

    labels, decodes, prompts, vrams, rsss, cols = [], [], [], [], [], []
    for lbl, path, col in runs:
        if not path.exists():
            continue
        d = read_json(path)
        labels.append(lbl)
        decodes.append(median(t["predicted_per_second"] for t in d["trials"]))
        prompts.append(median(t["prompt_per_second"] for t in d["trials"]))
        vrams.append(d["peak_device_mib"])
        rsss.append(d["peak_rss_bytes"] / 2**20)
        cols.append(col)

    x = np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=200)

    bars1 = ax1.bar(x, decodes, width=0.52, color=cols)
    for bar, val in zip(bars1, decodes):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f} tok/s", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, max(decodes) * 1.18)
    ax1.set_ylabel("Median Decode Throughput (tok/s)", fontsize=10)
    ax1.set_title("RTX 3060 12 GB + i5-10400 Decode Speed (*q8_0 KV)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", linewidth=0.6)

    w = 0.36
    bv = ax2.bar(x - w / 2, vrams, w, label="Peak VRAM (incl. desktop)", color=VIOLET)
    br = ax2.bar(x + w / 2, rsss, w, label="Peak Host RSS (RAM)", color=EMERALD)
    for bar, val in zip(bv, vrams):
        if val > 11500:
            ax2.text(bar.get_x() + bar.get_width() / 2, val - 260, f"{val:,.0f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#ffffff")
        else:
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 220, f"{val:,.0f}", ha="center", va="bottom", fontsize=7.6)
    for bar, val in zip(br, rsss):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 220, f"{val:,.0f}", ha="center", va="bottom", fontsize=7.6)
    ax2.axhline(12288, color=ROSE, linestyle="--", linewidth=1.1, label="12 GB VRAM Cap (12,288 MiB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylim(0, 15600)
    ax2.set_ylabel("Memory (MiB)", fontsize=10)
    ax2.set_title("Measured VRAM & Host RAM Footprint (Zero Server Re-Reads)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", linewidth=0.6)
    ax2.legend(loc="upper center", ncol=3, frameon=True, facecolor=PANEL, edgecolor=BORDER, fontsize=7.8)

    fig.suptitle(
        "Measured Windows RTX 3060 12 GB + 16 GB RAM CPU-Offload Telemetry",
        fontsize=14.8,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.91])
    fig.savefig(OUT / "card_4_rtx3060_memory_speed.png", facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    setup_style()
    card_1_pareto()
    card_2_downstream()
    card_3_layer_entropy()
    card_4_rtx3060()
    print("Generated 4 figures in", OUT)
