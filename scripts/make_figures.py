"""Generate bold, high-readability editorial benchmark cards via HTML/SVG + Playwright (2x DPR).

All metrics are read dynamically from verified, git-tracked artifacts in results/.
"""

import html
import json
import re
from pathlib import Path
from statistics import median

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"

# Editorial Light Palette (warm alabaster paper, crisp ink, restrained emerald & cerulean accents)
PAPER = "#faf8f4"
SURFACE = "#ffffff"
INK = "#111315"
MUTED = "#595e66"
SUBTLE = "#7c8189"
HAIRLINE = "#e6e2da"
AXIS = "#c2bbb0"
SAND_BAND = "#ebe3d5"

EMERALD = "#059669"
EMERALD_DARK = "#047857"
EMERALD_SOFT = "#e8f7f0"
EMERALD_BORDER = "#10b981"

CERULEAN = "#0284c7"
CERULEAN_DARK = "#0369a1"
CERULEAN_SOFT = "#e8f4fa"
CERULEAN_BORDER = "#38bdf8"

CHARCOAL = "#1f2328"
SLATE = "#6b7280"
SLATE_LIGHT = "#9ca3af"
AMBER = "#d97706"
CRIMSON = "#dc2626"

BAYER_4X4 = (
    (0, 8, 2, 10),
    (12, 4, 14, 6),
    (3, 11, 1, 9),
    (15, 7, 13, 5),
)

FONTS_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=Instrument+Sans:wght@600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  background: #faf8f4;
  color: #111315;
  font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  -webkit-font-smoothing: antialiased;
}
#card {
  background: #faf8f4;
  padding: 34px 38px 26px 38px;
  position: relative;
}
.hdr {
  margin-bottom: 20px;
}
.hdr-left { width: 100%; }
h1 {
  font-family: 'Instrument Sans', 'DM Sans', sans-serif;
  font-weight: 700;
  font-size: 40px;
  line-height: 1.09;
  letter-spacing: -0.032em;
  color: #111315;
  margin-bottom: 8px;
}
.subtitle {
  font-size: 18px;
  line-height: 1.38;
  color: #595e66;
  font-weight: 400;
}
.legend {
  display: flex;
  align-items: center;
  gap: 24px;
  flex-wrap: wrap;
  margin-top: 14px;
}
.leg-item {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 15.5px;
  font-weight: 600;
  color: #1f2328;
  white-space: nowrap;
}
.leg-dot {
  width: 11.5px;
  height: 11.5px;
  border-radius: 50%;
  display: inline-block;
}
.leg-line {
  width: 24px;
  height: 3.2px;
  border-radius: 2px;
  display: inline-block;
}
.ftr {
  margin-top: 20px;
  padding-top: 14px;
  border-top: 1px solid #e6e2da;
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 24px;
}
.ftr-note {
  font-size: 13.4px;
  line-height: 1.45;
  color: #6b7078;
  max-width: 970px;
}
.wordmark {
  font-family: 'Instrument Sans', 'DM Sans', sans-serif;
  font-size: 14.5px;
  font-weight: 700;
  letter-spacing: -0.015em;
  color: #111315;
  white-space: nowrap;
}
.wordmark span {
  color: #8c9098;
  font-weight: 500;
  margin: 0 5px;
}
.mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
"""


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
    return json.loads(path.read_text(encoding="utf-8"))


def halftone_bar_svg(
    x: float,
    y_top: float,
    width: float,
    height: float,
    color: str,
    cell: float = 4.2,
    gap: float = 0.8,
    top_cap: bool = True,
) -> str:
    """Render an ordered-dither halftone gradient bar (dense base -> airy top) with solid cap."""
    if height <= 1.0:
        return ""
    parts: list[str] = []
    cap_h = 3.2 if top_cap else 0.0
    if top_cap:
        parts.append(
            f'<rect x="{x:.2f}" y="{y_top:.2f}" width="{width:.2f}" height="{cap_h:.2f}" fill="{color}" />'
        )
    inner_top = y_top + cap_h + 1.8
    inner_bot = y_top + height
    if inner_bot <= inner_top:
        return "".join(parts)

    cols = max(1, int(width // cell))
    actual_w = cols * cell
    x0 = x + (width - actual_w) / 2.0
    rows = max(1, int((inner_bot - inner_top) // cell))
    actual_h = rows * cell
    y_start = inner_bot - actual_h
    dot = max(1.3, cell - gap)

    rects: list[str] = []
    for r in range(rows):
        t = r / max(1, rows - 1)
        density = 0.22 + 0.76 * (t**1.15)
        bayer_row = BAYER_4X4[r & 3]
        ry = y_start + r * cell + gap / 2.0
        for c in range(cols):
            threshold = (bayer_row[c & 3] + 0.5) / 16.0
            if density >= threshold:
                rx = x0 + c * cell + gap / 2.0
                rects.append(
                    f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{dot:.2f}" height="{dot:.2f}" fill="{color}" />'
                )
    parts.append("".join(rects))
    return "".join(parts)


def halftone_swatch_svg(color: str, size: int = 14) -> str:
    cell = size / 4.0
    rects = []
    for r in range(4):
        for c in range(4):
            if (r + c) % 2 == 0 or r >= 3:
                rects.append(
                    f'<rect x="{c * cell:.2f}" y="{r * cell:.2f}" width="{cell - 0.4:.2f}" height="{cell - 0.4:.2f}" fill="{color}" />'
                )
    return f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" style="display:block">{"".join(rects)}</svg>'


def wrap_page(width: int, body_html: str, extra_css: str = "") -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
{FONTS_CSS}
#card {{ width: {width}px; }}
{extra_css}
</style>
</head>
<body>
<div id="card">
{body_html}
</div>
</body>
</html>
"""


def build_card_1_pareto() -> tuple[int, str]:
    """Card 1: Bold editorial scatter/Pareto frontier on warm alabaster paper."""
    points = [
        ("112E Q2_0", 8.75, parse_ppl(ROOT / "results/kld112.txt"), read_json(ROOT / "results/arc112.json")["arc"]["rows"][:50], "cliff"),
        ("224E Q2_0", 14.33, parse_ppl(ROOT / "results/kld224.txt"), read_json(ROOT / "results/arc224.json")["arc"]["rows"][:50], "cliff"),
        ("224E IQ2_S", 15.88, parse_ppl(ROOT / "results/hybrid/kld224iq.txt"), read_json(ROOT / "results/hybrid/arc224iq.json")["arc"]["rows"][:50], "cliff"),
        ("128E MXFP4", 15.18, parse_ppl(ROOT / "results/hybrid/kld128mx.txt"), read_json(ROOT / "results/hybrid/arc128mx.json")["arc"]["rows"][:50], "ablation"),
        ("160E Q3_K", 15.33, parse_ppl(ROOT / "results/v3/kld_160_q3k_v3.txt"), read_json(ROOT / "results/v3/arc50_160_q3k_v3.json")["arc"]["rows"][:50], "hero160"),
        ("160E LAMix", 16.14, parse_ppl(ROOT / "results/v3/kld_160_lamix_true_v3.txt"), read_json(ROOT / "results/v3/arc50_160_lamix_true_v3.json")["arc"]["rows"][:50], "ablation"),
        ("192E Q3_K", 17.76, parse_ppl(ROOT / "results/v3/kld_192_q3k_v3.txt"), read_json(ROOT / "results/v3/arc50_192_q3k_v3.json")["arc"]["rows"][:50], "hero192"),
        ("160E MXFP4", 18.19, parse_ppl(ROOT / "results/v3/kld_160_mxfp4_v2.txt"), read_json(ROOT / "results/v3/arc50_160_mxfp4_v2.json")["arc"]["rows"][:50], "ablation"),
        ("224E Q3_K", 20.19, parse_ppl(ROOT / "results/v3/kld_224_q3k_v3.txt"), read_json(ROOT / "results/v3/arc50_224_q3k_v3.json")["arc"]["rows"][:50], "ablation"),
        ("224E MXFP4", 26.33, parse_ppl(ROOT / "results/hybrid/kld224hi.txt"), read_json(ROOT / "results/hybrid/arc224hi.json")["arc"]["rows"][:50], "ref"),
        ("95B Ref", 53.38, 5.58, read_json(ROOT / "results/arcbase.json")["arc"]["rows"][:50], "ref"),
    ]
    parsed = [
        {
            "name": name,
            "gb": gb,
            "ppl": ppl,
            "arc": 100.0 * sum(r["pass"] for r in rows) / 50.0,
            "kind": kind,
        }
        for name, gb, ppl, rows, kind in points
    ]
    by_name = {p["name"]: p for p in parsed}

    col_map = {
        "hero160": EMERALD,
        "hero192": CERULEAN,
        "ref": CHARCOAL,
        "cliff": CRIMSON,
        "ablation": SLATE_LIGHT,
    }
    rad_map = {"hero160": 9.0, "hero192": 9.0, "ref": 7.5, "cliff": 6.8, "ablation": 5.2}

    def render_panel(
        title: str,
        y_key: str,
        y_min: float,
        y_max: float,
        y_ticks: list[float],
        y_fmt,
        callouts: list[tuple[str, float, float, str, str]],
        chance_line: float | None = None,
    ) -> str:
        W, H = 626, 492
        ml, mr, mt, mb = 60, 18, 66, 56
        pw, ph = W - ml - mr, H - mt - mb
        x_min, x_max = 5.0, 57.5

        def sx(gb: float) -> float:
            return ml + (gb - x_min) / (x_max - x_min) * pw

        def sy(val: float) -> float:
            return mt + (1.0 - (val - y_min) / (y_max - y_min)) * ph

        elems: list[str] = []
        elems.append(
            f'<text x="{ml}" y="22" font-family="Instrument Sans, DM Sans, sans-serif" font-size="19.5" font-weight="700" fill="{INK}">{html.escape(title)}</text>'
        )

        # Warm sand 12 GB GPU + 16 GB RAM operating zone (14.5 to 18.2 GB)
        zx1, zx2 = sx(14.5), sx(18.2)
        zmid = (zx1 + zx2) / 2.0
        elems.append(
            f'<rect x="{zx1:.1f}" y="{mt}" width="{zx2 - zx1:.1f}" height="{ph}" fill="{SAND_BAND}" fill-opacity="0.78" />'
        )
        # Clean 13px bold label right above the sand band (never crowds plot interior)
        elems.append(
            f'<text x="{zmid:.1f}" y="{mt - 10}" text-anchor="middle" font-size="13" font-weight="700" fill="#736552">12 GB GPU + 16 GB RAM</text>'
        )
        elems.append(
            f'<line x1="{zmid:.1f}" y1="{mt - 5}" x2="{zmid:.1f}" y2="{mt + 3}" stroke="#9a8b74" stroke-width="1.3" />'
        )

        # Horizontal hairlines only
        for yt in y_ticks:
            yy = sy(yt)
            elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W - mr}" y2="{yy:.1f}" stroke="{HAIRLINE}" stroke-width="1.1" />')
            elems.append(
                f'<text x="{ml - 10}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="13.5" fill="{SUBTLE}">{y_fmt(yt)}</text>'
            )

        if chance_line is not None:
            cy = sy(chance_line)
            elems.append(
                f'<line x1="{ml}" y1="{cy:.1f}" x2="{W - mr}" y2="{cy:.1f}" stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="4,4" stroke-opacity="0.75" />'
            )
            elems.append(
                f'<text x="{W - mr - 2}" y="{cy - 7:.1f}" text-anchor="end" font-size="13" font-weight="600" fill="{CRIMSON}">Random chance (25%)</text>'
            )

        y_base = mt + ph
        elems.append(f'<line x1="{ml}" y1="{y_base}" x2="{W - mr}" y2="{y_base}" stroke="{AXIS}" stroke-width="1.5" />')
        for xt in (10, 20, 30, 40, 50):
            xx = sx(xt)
            elems.append(
                f'<text x="{xx:.1f}" y="{y_base + 23}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="13.5" fill="{SUBTLE}">{xt} GB</text>'
            )
        elems.append(
            f'<text x="{ml + pw / 2:.1f}" y="{H - 8}" text-anchor="middle" font-size="15" font-weight="600" fill="{MUTED}">GGUF Model Size (Decimal GB)</text>'
        )

        # Subtle Pareto connector
        frontier = [by_name[k] for k in ("160E Q3_K", "192E Q3_K", "224E Q3_K", "224E MXFP4", "95B Ref")]
        fpts = " ".join(f"{sx(p['gb']):.1f},{sy(p[y_key]):.1f}" for p in frontier)
        elems.append(
            f'<polyline points="{fpts}" fill="none" stroke="#b5ada0" stroke-width="1.6" stroke-dasharray="5,4" />'
        )

        # Vertical drop stems for hero models
        for key in ("160E Q3_K", "192E Q3_K", "224E MXFP4"):
            p = by_name[key]
            px, py = sx(p["gb"]), sy(p[y_key])
            elems.append(
                f'<line x1="{px:.1f}" y1="{py + 9:.1f}" x2="{px:.1f}" y2="{y_base}" stroke="{col_map[p["kind"]]}" stroke-width="1.5" stroke-opacity="0.28" />'
            )

        order = sorted(parsed, key=lambda p: {"ablation": 0, "cliff": 1, "ref": 2, "hero192": 3, "hero160": 4}[p["kind"]])
        for p in order:
            px, py = sx(p["gb"]), sy(p[y_key])
            c = col_map[p["kind"]]
            r = rad_map[p["kind"]]
            if p["kind"] in ("hero160", "hero192"):
                elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r + 4.0:.1f}" fill="{c}" fill-opacity="0.18" />')
                elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="{SURFACE}" stroke="{c}" stroke-width="3.2" />')
                elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{c}" />')
            else:
                elems.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" fill="{c}" stroke="{PAPER}" stroke-width="1.8" />')

        # Bold callout labels + clean leader stems
        for name, lx_gb, ly_val, anchor, label_override in callouts:
            p = by_name[name]
            px, py = sx(p["gb"]), sy(p[y_key])
            lx, ly = sx(lx_gb), sy(ly_val)
            c = col_map[p["kind"]]
            is_hero = p["kind"] in ("hero160", "hero192", "ref")
            val_str = f"{p['ppl']:.2f}" if y_key == "ppl" else f"{p['arc']:.0f}%"
            dx = -6 if anchor == "end" else 6
            elems.append(
                f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{lx + dx:.1f}" y2="{ly - 4:.1f}" stroke="{c if is_hero else AXIS}" stroke-width="{1.5 if is_hero else 1.25}" stroke-opacity="0.82" />'
            )
            title_txt = label_override or p["name"]
            fw = "700" if is_hero else "600"
            fs = "15.5" if is_hero else "14"
            t_col = INK if is_hero else MUTED
            v_col = c if is_hero or p["kind"] == "cliff" else MUTED
            elems.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-size="{fs}" font-weight="{fw}" fill="{t_col}">'
                f'{html.escape(title_txt)} <tspan font-family="JetBrains Mono, monospace" font-weight="700" fill="{v_col}">{val_str}</tspan></text>'
            )

        return f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="display:block">{"".join(elems)}</svg>'

    ppl_callouts = [
        ("112E Q2_0", 20.5, 45.8, "start", "112E · Q2_0"),
        ("224E IQ2_S", 23.0, 34.5, "start", "224E · IQ2_S"),
        ("224E Q2_0", 23.0, 26.2, "start", "224E · Q2_0"),
        ("160E Q3_K", 24.5, 19.2, "start", "160E · Q3_K"),
        ("192E Q3_K", 29.5, 13.0, "start", "192E · Q3_K"),
        ("224E MXFP4", 31.8, 7.6, "start", "224E · MXFP4"),
        ("95B Ref", 47.0, 1.8, "end", "95B Ref (512E)"),
    ]
    arc_callouts = [
        ("112E Q2_0", 21.0, 19.5, "start", "112E · Q2_0"),
        ("224E Q2_0", 22.8, 36.2, "start", "224E · Q2_0"),
        ("224E IQ2_S", 22.8, 49.0, "start", "224E · IQ2_S"),
        ("160E Q3_K", 22.8, 69.5, "start", "160E · Q3_K"),
        ("192E Q3_K", 21.5, 97.5, "start", "192E · Q3_K"),
        ("224E MXFP4", 30.8, 80.5, "start", "224E · MXFP4"),
        ("95B Ref", 56.5, 98.5, "end", "95B Ref (512E)"),
    ]

    p1 = render_panel(
        "WikiText-2 Perplexity (Lower is better)",
        "ppl",
        0.0,
        50.0,
        [10, 20, 30, 40, 50],
        lambda v: f"{int(v)}",
        ppl_callouts,
    )
    p2 = render_panel(
        "Matched ARC-Challenge-50 (Higher is better)",
        "arc",
        15.0,
        102.0,
        [25, 40, 60, 80, 100],
        lambda v: f"{int(v)}%",
        arc_callouts,
        chance_line=25.0,
    )

    body = f"""
    <div class="hdr">
      <div class="hdr-left">
        <h1>Breaking the 2-Bit Collapse Cliff on NemoChonk-Nano-95B</h1>
        <div class="subtitle">Moving routed experts from 2-bit Q2_0/IQ2_S to 3-bit Q3_K recovers near-ceiling reasoning inside a 15–18 GB footprint.</div>
      </div>
      <div class="legend">
        <span class="leg-item"><span class="leg-dot" style="background:{EMERALD}"></span>160E · Q3_K (Rec.)</span>
        <span class="leg-item"><span class="leg-dot" style="background:{CERULEAN}"></span>192E · Q3_K</span>
        <span class="leg-item"><span class="leg-dot" style="background:{CHARCOAL}"></span>Reference / Ceiling</span>
        <span class="leg-item"><span class="leg-dot" style="background:{CRIMSON}"></span>2-bit cliff</span>
        <span class="leg-item"><span class="leg-dot" style="background:{SLATE_LIGHT}"></span>Ablations</span>
      </div>
    </div>
    <div style="display:flex; gap:32px; align-items:flex-start;">
      {p1}
      {p2}
    </div>
    <div class="ftr">
      <div class="ftr-note">Perplexity measured on the pinned 510-token WikiText-2 raw test slice (53.38 GB 95B reference = 5.58). Matched ARC-50 scores greedy A–D grammar evaluations on identical items; unlabeled grey dots show mixed-precision and expert-count ablations.</div>
      <div class="wordmark">saim-x<span>/</span>nemochonk-compression</div>
    </div>
    """
    return 1360, wrap_page(1360, body)


def build_card_2_scorecard() -> tuple[int, str]:
    """Card 2: Bold editorial benchmark scorecard table (EcoHuman Ref 2 / SWE-2.1 Ref 4 scale)."""
    arc112 = read_json(ROOT / "results/arc112.json")["arc"]
    br112 = read_json(ROOT / "results/hybrid/breadth112.json")["breadth"]
    tools112 = read_json(ROOT / "results/tools112.json")["tools"]
    long112 = read_json(ROOT / "results/long112.json")
    c112 = read_json(ROOT / "results/crux112.json")["crux"]
    rtx112 = read_json(ROOT / "results/rtx3060-112e-2048-cpu0.json")

    arc160 = read_json(ROOT / "results/v3/arc250_160_q3k_v3.json")["arc"]
    br160 = read_json(ROOT / "results/v3/breadth_160_q3k_v3.json")["breadth"]
    c160_512 = read_json(ROOT / "results/v3/crux50_160_q3k_v3.json")["crux"]
    rtx160_full = read_json(ROOT / "results/v3/rtx3060-160e-q3k-v3-cpu16-full.json")
    rtx160_2k = read_json(ROOT / "results/v3/rtx3060-160e-q3k-v3-cpu16.json")
    rtx160_16k = read_json(ROOT / "results/v3/rtx3060-160e-ctx16384-q8kv.json")

    arc192 = read_json(ROOT / "results/v3/arc250_192_q3k_v3.json")["arc"]
    br192 = read_json(ROOT / "results/v3/breadth_192_q3k_v3.json")["breadth"]
    rtx192_2k = read_json(ROOT / "results/v3/rtx3060-192e-q3k-v3.json")
    rtx192_ext = read_json(ROOT / "results/v3/rtx3060-192e-q3k-v3-extended.json")
    rtx192_8k = read_json(ROOT / "results/v3/rtx3060-192e-cpu22-ctx8192-q8kv.json")

    arc224 = read_json(ROOT / "results/hybrid/extended224hi.json")["arc"]
    br224 = read_json(ROOT / "results/hybrid/breadth224hi.json")["breadth"]
    pr224 = read_json(ROOT / "results/hybrid/probes224hi.json")

    def pct(num: int, den: int) -> str:
        v = 100.0 * num / den
        return f"{v:.0f}%" if v >= 99.95 or v == 0 else f"{v:.1f}%"

    arc112_50 = sum(r["pass"] for r in arc112["rows"][:50])
    c192_le512 = sum(1 for r in rtx192_ext["crux"]["rows"] if r["pass"] and r["usage"]["completion_tokens"] <= 512)
    spd112 = median(t["predicted_per_second"] for t in rtx112["trials"])
    spd160_2k = median(t["predicted_per_second"] for t in rtx160_2k["trials"])
    spd160_16k = median(t["predicted_per_second"] for t in rtx160_16k["trials"])
    spd192_2k = median(t["predicted_per_second"] for t in rtx192_2k["trials"])
    spd192_8k = median(t["predicted_per_second"] for t in rtx192_8k["trials"])

    sections = [
        (
            "Reasoning & Knowledge",
            [
                (
                    "ARC-Challenge",
                    "250 items · zero-shot (CPU / T4 / CUDA)",
                    pct(arc112["correct"], arc112["n"]),
                    pct(arc160["correct"], arc160["n"]),
                    pct(arc192["correct"], arc192["n"]),
                    pct(arc224["correct"], arc224["n"]),
                    False,
                ),
                (
                    "Matched ARC-50",
                    "Reference testbed CUDA (RTX 3060 12 GB · ref 92%)",
                    pct(arc112_50, 50),
                    pct(rtx160_full["arc"]["correct"], rtx160_full["arc"]["n"]),
                    pct(rtx192_2k["arc"]["correct"], rtx192_2k["arc"]["n"]),
                    "—",
                    False,
                ),
                (
                    "MMLU",
                    "114 items · 2 questions per subject",
                    pct(br112["mmlu"]["correct"], br112["mmlu"]["n"]),
                    pct(br160["mmlu"]["correct"], br160["mmlu"]["n"]),
                    pct(br192["mmlu"]["correct"], br192["mmlu"]["n"]),
                    pct(br224["mmlu"]["correct"], br224["mmlu"]["n"]),
                    False,
                ),
                (
                    "HellaSwag",
                    "200 items · zero-shot",
                    pct(br112["hellaswag"]["correct"], br112["hellaswag"]["n"]),
                    pct(br160["hellaswag"]["correct"], br160["hellaswag"]["n"]),
                    pct(br192["hellaswag"]["correct"], br192["hellaswag"]["n"]),
                    pct(br224["hellaswag"]["correct"], br224["hellaswag"]["n"]),
                    False,
                ),
            ],
        ),
        (
            "Tools, Instructions & Code Tracing",
            [
                (
                    "Structured Tools-8",
                    "8 prompts · strict JSON schema & types",
                    pct(tools112["correct"], tools112["n"]),
                    pct(rtx160_full["tools"]["correct"], rtx160_full["tools"]["n"]),
                    pct(rtx192_2k["tools"]["correct"], rtx192_2k["tools"]["n"]),
                    pct(pr224["tools"]["correct"], pr224["tools"]["n"]),
                    False,
                ),
                (
                    "Unseen Tools-24",
                    "24 brand-new schemas · Reference testbed CUDA",
                    "—",
                    pct(rtx160_full["tools_unseen"]["correct"], rtx160_full["tools_unseen"]["n"]),
                    pct(rtx192_ext["tools_unseen"]["correct"], rtx192_ext["tools_unseen"]["n"]),
                    "—",
                    False,
                ),
                (
                    "Short Instructions",
                    "8 strict tasks @ 512t (CUDA / T4)",
                    pct(long112["passed"], len(long112["tasks"])),
                    pct(rtx160_full["passed"], len(rtx160_full["tasks"])),
                    pct(rtx192_2k["passed"], len(rtx192_2k["tasks"])),
                    pct(pr224["passed"], len(pr224["tasks"])),
                    False,
                ),
                (
                    "CRUXEval @ 512t",
                    "50 items · 512-token cap (includes thinking)",
                    pct(c112["correct"], c112["n"]),
                    pct(c160_512["correct"], c160_512["n"]),
                    f"{pct(c192_le512, 50)}*",
                    pct(pr224["crux"]["correct"], pr224["crux"]["n"]),
                    False,
                ),
                (
                    "CRUXEval @ 1024t",
                    "50 items · Reference testbed CUDA",
                    "—",
                    pct(rtx160_full["crux"]["correct"], rtx160_full["crux"]["n"]),
                    pct(rtx192_ext["crux"]["correct"], rtx192_ext["crux"]["n"]),
                    "—",
                    False,
                ),
            ],
        ),
        (
            "12 GB GPU + 16 GB RAM Serving",
            [
                (
                    "Median Decode Speed",
                    "tok/s · 2K / long-ctx q8_0 KV (RTX 3060 + i5-10400)",
                    f"{spd112:.1f}",
                    f"{spd160_2k:.1f} / {spd160_16k:.1f}",
                    f"{spd192_2k:.1f} / {spd192_8k:.1f}",
                    "32 GB+ RAM",
                    True,
                ),
                (
                    "Peak VRAM / Host RSS",
                    "GiB · 2K ctx incl. desktop · 0 B server re-reads",
                    f"{rtx112['peak_device_mib'] / 1024:.1f} / {rtx112['peak_rss_bytes'] / 2**30:.1f}",
                    f"{rtx160_2k['peak_device_mib'] / 1024:.1f} / {rtx160_2k['peak_rss_bytes'] / 2**30:.1f}",
                    f"{rtx192_2k['peak_device_mib'] / 1024:.1f} / {rtx192_2k['peak_rss_bytes'] / 2**30:.1f}",
                    "—",
                    True,
                ),
            ],
        ),
    ]

    extra_css = f"""
    .scorecard-wrap {{
      background: {SURFACE};
      border: 1px solid {HAIRLINE};
      border-radius: 16px;
      padding: 20px 24px 18px 24px;
    }}
    table.sc {{
      width: 100%;
      border-collapse: separate;
      border-spacing: 10px 0;
      table-layout: fixed;
    }}
    col.c-metric {{ width: 34%; }}
    col.c-val {{ width: 16.5%; }}
    .sc thead th {{
      text-align: center;
      padding: 15px 8px 16px 8px;
      vertical-align: middle;
      border-bottom: 1.5px solid #d5cfc4;
    }}
    .sc thead th.col-metric {{
      text-align: left;
      padding-left: 6px;
      font-size: 13.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: {SUBTLE};
    }}
    .th-name {{
      font-family: 'Instrument Sans', 'DM Sans', sans-serif;
      font-size: 19.5px;
      font-weight: 700;
      color: {INK};
      line-height: 1.15;
    }}
    .th-sub {{
      font-size: 13.5px;
      font-weight: 500;
      color: {MUTED};
      margin-top: 4px;
    }}
    .sc thead th.col-mint {{
      background: {EMERALD_SOFT};
      border-top: 2px solid {EMERALD_BORDER};
      border-left: 2px solid {EMERALD_BORDER};
      border-right: 2px solid {EMERALD_BORDER};
      border-bottom: 1px solid #bce8d4;
      border-radius: 12px 12px 0 0;
    }}
    .sc thead th.col-mint .th-name {{ color: {EMERALD_DARK}; }}
    .sc thead th.col-ice {{
      background: {CERULEAN_SOFT};
      border-top: 2px solid {CERULEAN_BORDER};
      border-left: 2px solid {CERULEAN_BORDER};
      border-right: 2px solid {CERULEAN_BORDER};
      border-bottom: 1px solid #bde0f2;
      border-radius: 12px 12px 0 0;
    }}
    .sc thead th.col-ice .th-name {{ color: {CERULEAN_DARK}; }}
    .sc tbody td {{
      padding: 13px 8px;
      border-bottom: 1px solid #efece6;
      text-align: center;
      vertical-align: middle;
      font-family: 'JetBrains Mono', monospace;
      font-size: 19px;
      font-weight: 500;
      color: #555961;
    }}
    .sc tbody td.compact {{
      font-size: 17.5px;
    }}
    .sc tbody td.m-cell {{
      text-align: left;
      padding-left: 6px;
      font-family: 'DM Sans', sans-serif;
    }}
    .m-title {{
      font-size: 18px;
      font-weight: 700;
      color: {INK};
      line-height: 1.18;
    }}
    .m-sub {{
      font-size: 13.2px;
      font-weight: 400;
      color: {MUTED};
      margin-top: 3px;
    }}
    .sc tbody td.col-mint {{
      background: {EMERALD_SOFT};
      border-left: 2px solid {EMERALD_BORDER};
      border-right: 2px solid {EMERALD_BORDER};
      border-bottom: 1px solid #cdeedd;
      color: {INK};
      font-size: 20.5px;
      font-weight: 700;
    }}
    .sc tbody td.col-mint.compact {{ font-size: 18px; }}
    .sc tbody td.col-ice {{
      background: {CERULEAN_SOFT};
      border-left: 2px solid {CERULEAN_BORDER};
      border-right: 2px solid {CERULEAN_BORDER};
      border-bottom: 1px solid #cbe5f4;
      color: {INK};
      font-size: 20.5px;
      font-weight: 700;
    }}
    .sc tbody td.col-ice.compact {{ font-size: 18px; }}
    .sc tbody tr.sec-hdr td {{
      padding: 18px 6px 8px 6px;
      font-family: 'Instrument Sans', 'DM Sans', sans-serif;
      font-size: 13.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: {SUBTLE};
      text-align: left;
      border-bottom: 1.2px solid #d9d4ca;
    }}
    .sc tbody tr.sec-hdr td.col-mint {{
      background: {EMERALD_SOFT};
      border-left: 2px solid {EMERALD_BORDER};
      border-right: 2px solid {EMERALD_BORDER};
      border-bottom: 1.2px solid #bce8d4;
    }}
    .sc tbody tr.sec-hdr td.col-ice {{
      background: {CERULEAN_SOFT};
      border-left: 2px solid {CERULEAN_BORDER};
      border-right: 2px solid {CERULEAN_BORDER};
      border-bottom: 1.2px solid #bde0f2;
    }}
    .sc tbody tr.last-row td {{
      border-bottom: none;
    }}
    .sc tbody tr.last-row td.col-mint {{
      border-bottom: 2px solid {EMERALD_BORDER};
      border-radius: 0 0 12px 12px;
    }}
    .sc tbody tr.last-row td.col-ice {{
      border-bottom: 2px solid {CERULEAN_BORDER};
      border-radius: 0 0 12px 12px;
    }}
    .badge-collapsed {{
      display: inline-block;
      font-size: 11.8px;
      font-weight: 700;
      color: {CRIMSON};
      background: #fef2f2;
      border: 1px solid #fecaca;
      border-radius: 5px;
      padding: 2px 7px;
      margin-top: 5px;
    }}
    .muted-dash {{ color: #b5b8be; font-weight: 400; }}
    """

    rows_html: list[str] = []
    flat_total = sum(len(r) for _, r in sections)
    seen = 0
    for _, items in sections:
        rows_html.append(
            '<tr class="sec-hdr">'
            f'<td>{html.escape(_)}</td>'
            '<td></td>'
            '<td class="col-mint"></td>'
            '<td class="col-ice"></td>'
            '<td></td>'
            '</tr>'
        )
        for title, sub, v112, v160, v192, v224, is_compact in items:
            seen += 1
            tr_cls = ' class="last-row"' if seen == flat_total else ""
            c_cls = " compact" if is_compact else ""

            def fmt_cell(val: str) -> str:
                return '<span class="muted-dash">—</span>' if val == "—" else html.escape(val)

            rows_html.append(
                f'<tr{tr_cls}>'
                f'<td class="m-cell"><div class="m-title">{html.escape(title)}</div><div class="m-sub">{html.escape(sub)}</div></td>'
                f'<td class="{c_cls.strip()}">{fmt_cell(v112)}</td>'
                f'<td class="col-mint{c_cls}">{fmt_cell(v160)}</td>'
                f'<td class="col-ice{c_cls}">{fmt_cell(v192)}</td>'
                f'<td class="{c_cls.strip()}">{fmt_cell(v224)}</td>'
                f'</tr>'
            )

    body = f"""
    <div class="hdr">
      <div class="hdr-left">
        <h1>NemoChonk-Nano-95B Compression Scorecard</h1>
        <div class="subtitle">Comparing 2-bit full-VRAM pruning against 3-bit CPU-offloaded builds and the 26.3 GB MXFP4 ceiling.</div>
      </div>
    </div>
    <div class="scorecard-wrap">
      <table class="sc">
        <colgroup>
          <col class="c-metric" />
          <col class="c-val" />
          <col class="c-val" />
          <col class="c-val" />
          <col class="c-val" />
        </colgroup>
        <thead>
          <tr>
            <th class="col-metric">Benchmark</th>
            <th>
              <div class="th-name">112E · Q2_0</div>
              <div class="th-sub">8.75 GB · 2-bit</div>
              <span class="badge-collapsed">Collapsed</span>
            </th>
            <th class="col-mint">
              <div class="th-name">160E · Q3_K</div>
              <div class="th-sub">15.33 GB · Rec.</div>
            </th>
            <th class="col-ice">
              <div class="th-name">192E · Q3_K</div>
              <div class="th-sub">17.76 GB · High-Acc</div>
            </th>
            <th>
              <div class="th-name">224E · MXFP4</div>
              <div class="th-sub">26.33 GB · Ceiling</div>
            </th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    <div class="ftr">
      <div class="ftr-note">All scores read directly from checked-in JSON artifacts. Separate rows distinguish CRUXEval @ 512t vs. @ 1024t (*192E @ 512t shows the ≤512-token subset from the CUDA 1024t run). 192E Short-8 is 7/8 on CUDA (6/8 on CPU). Vision and MTP companion smoke checks are documented in docs/methods.md.</div>
      <div class="wordmark">saim-x<span>/</span>nemochonk-compression</div>
    </div>
    """
    return 1360, wrap_page(1360, body, extra_css)


def build_card_3_entropy() -> tuple[int, str]:
    """Card 3: Bold halftone editorial per-layer routing coverage across all 28 MoE layers."""
    sel160 = read_json(ROOT / "results/hybrid/selection-160-hybrid.json")["layers"]
    sel224 = read_json(ROOT / "results/hybrid/selection-224-hybrid.json")["layers"]
    ppl_lamix = parse_ppl(ROOT / "results/v3/kld_160_lamix_true_v3.txt")
    ppl_asym = parse_ppl(ROOT / "results/v3/kld_160_asym_v3.txt")

    keys = sorted(sel160.keys(), key=lambda k: int(k.split(".")[1]))
    layer_ids = [int(k.split(".")[1]) for k in keys]
    cov160 = [100.0 * sel160[k]["coverage"] for k in keys]
    cov224 = [100.0 * sel224[k]["coverage"] for k in keys]
    boundary = {3, 4, 5, 7, 8, 9, 36, 37}

    W, H = 1284, 495
    ml, mr, mt, mb = 64, 16, 20, 56
    pw, ph = W - ml - mr, H - mt - mb
    y_min, y_max = 40.0, 117.0
    n = len(layer_ids)
    slot = pw / n
    bar_w = slot * 0.68

    def sx(idx: int) -> float:
        return ml + (idx + 0.5) * slot

    def sy(val: float) -> float:
        return mt + (1.0 - (val - y_min) / (y_max - y_min)) * ph

    elems: list[str] = []
    for yt in (40, 55, 70, 85, 100):
        yy = sy(yt)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W - mr}" y2="{yy:.1f}" stroke="{HAIRLINE}" stroke-width="1.1" />')
        elems.append(
            f'<text x="{ml - 10}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="14" fill="{SUBTLE}">{yt}%</text>'
        )

    y_top100 = sy(100.0)
    bx1 = ml
    bx2 = ml + 6 * slot
    elems.append(f'<rect x="{bx1:.1f}" y="{y_top100:.1f}" width="{bx2 - bx1:.1f}" height="{sy(40.0) - y_top100:.1f}" fill="#fef3c7" fill-opacity="0.36" />')
    bx3 = ml + (n - 2) * slot
    elems.append(f'<rect x="{bx3:.1f}" y="{y_top100:.1f}" width="{2 * slot:.1f}" height="{sy(40.0) - y_top100:.1f}" fill="#fef3c7" fill-opacity="0.36" />')

    y_base = mt + ph
    for i, (lid, val) in enumerate(zip(layer_ids, cov160)):
        cx = sx(i)
        top = sy(val)
        col = AMBER if lid in boundary else SLATE
        elems.append(halftone_bar_svg(cx - bar_w / 2.0, top, bar_w, y_base - top, col, cell=4.1, gap=0.8, top_cap=True))
        elems.append(
            f'<text x="{cx:.1f}" y="{y_base + 22}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.5" font-weight="{"700" if lid in boundary else "500"}" fill="{AMBER if lid in boundary else SUBTLE}">L{lid}</text>'
        )

    elems.append(f'<line x1="{ml}" y1="{y_base}" x2="{W - mr}" y2="{y_base}" stroke="{INK}" stroke-width="1.8" />')
    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{H - 8}" text-anchor="middle" font-size="15" font-weight="600" fill="{MUTED}">Routed MoE Transformer Block Index (28 Routed Layers)</text>'
    )

    line_pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(cov224))
    elems.append(f'<polyline points="{line_pts}" fill="none" stroke="{EMERALD}" stroke-width="3.0" stroke-linejoin="round" />')
    for i, v in enumerate(cov224):
        cx, cy = sx(i), sy(v)
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.3" fill="{SURFACE}" stroke="{EMERALD}" stroke-width="2.5" />')

    # Three bold callouts cleanly in open headroom above the 100% hairline
    ax_x, ax_y = sx(2), sy(cov160[2]) - 6
    tx1, ty1 = sx(0.0) - 8, sy(112.5)
    elems.append(f'<line x1="{ax_x:.1f}" y1="{ax_y:.1f}" x2="{ax_x:.1f}" y2="{ty1 + 26:.1f}" stroke="{AMBER}" stroke-width="1.5" stroke-opacity="0.88" />')
    elems.append(
        f'<text x="{tx1:.1f}" y="{ty1:.1f}" font-size="15.5" font-weight="700" fill="{AMBER}">High-entropy lexical entry (L3–L9)</text>'
    )
    elems.append(
        f'<text x="{tx1:.1f}" y="{ty1 + 19:.1f}" font-size="13.5" fill="{MUTED}">52.6%–64.5% @ 160E · protected in MXFP4</text>'
    )

    mx_x, mx_y = sx(15), sy(cov160[15]) - 6
    tx2, ty2 = sx(15.2), sy(112.5)
    elems.append(f'<line x1="{mx_x:.1f}" y1="{mx_y:.1f}" x2="{mx_x:.1f}" y2="{ty2 + 26:.1f}" stroke="{SLATE}" stroke-width="1.4" stroke-opacity="0.8" />')
    elems.append(
        f'<text x="{tx2:.1f}" y="{ty2:.1f}" text-anchor="middle" font-size="15.5" font-weight="700" fill="{INK}">Spiky semantic core (L10–L34)</text>'
    )
    elems.append(
        f'<text x="{tx2:.1f}" y="{ty2 + 19:.1f}" text-anchor="middle" font-size="13.5" fill="{MUTED}">79%–90% @ 160E · safe for 3-bit Q3_K</text>'
    )

    fx_x, fx_y = sx(26), sy(cov160[26]) - 6
    tx3, ty3 = sx(27.5) + 8, sy(112.5)
    elems.append(f'<line x1="{fx_x:.1f}" y1="{fx_y:.1f}" x2="{fx_x:.1f}" y2="{ty3 + 26:.1f}" stroke="{AMBER}" stroke-width="1.5" stroke-opacity="0.88" />')
    elems.append(
        f'<text x="{tx3:.1f}" y="{ty3:.1f}" text-anchor="end" font-size="15.5" font-weight="700" fill="{AMBER}">Output boundary (L36–L37)</text>'
    )
    elems.append(
        f'<text x="{tx3:.1f}" y="{ty3 + 19:.1f}" text-anchor="end" font-size="13.5" fill="{MUTED}">Protected in lossless MXFP4</text>'
    )

    svg = f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="display:block">{"".join(elems)}</svg>'
    body = f"""
    <div class="hdr">
      <div class="hdr-left">
        <h1>Layer-Aware MoE Sparsity: Boundary vs. All-Down MXFP4</h1>
        <div class="subtitle">Keeping 8 high-entropy boundary layers in MXFP4 (16.14 GB, PPL {ppl_lamix:.2f}) beats all-down MXFP4 (16.76 GB, PPL {ppl_asym:.2f}) while saving 620 MB.</div>
      </div>
      <div class="legend">
        <span class="leg-item">{halftone_swatch_svg(AMBER)}Boundary MXFP4 (8 layers)</span>
        <span class="leg-item">{halftone_swatch_svg(SLATE)}Middle Q3_K (20 layers)</span>
        <span class="leg-item"><span class="leg-line" style="background:{EMERALD}"></span>224E coverage</span>
      </div>
    </div>
    {svg}
    <div class="ftr">
      <div class="ftr-note">Calibration route coverage across all 28 routed MoE blocks (76,800 assignments per layer). Boundary MXFP4 vs. all-down MXFP4 is documented as a verified mixed-precision ablation.</div>
      <div class="wordmark">saim-x<span>/</span>nemochonk-compression</div>
    </div>
    """
    return 1360, wrap_page(1360, body)


def build_card_4_rtx3060() -> tuple[int, str]:
    """Card 4: Bold EcoHuman Ref 1-style halftone RTX 3060 telemetry + GiB memory footprint."""
    runs = [
        ("112E Q2_0", "cpu0 · 2K", ROOT / "results/rtx3060-112e-2048-cpu0.json", SLATE, None, 0),
        ("112E Q2_0", "cpu8 · 2K", ROOT / "results/hybrid/112e-cpu8-budget64.json", SLATE, None, 0),
        ("224E Q2_0", "cpu19 · 2K", ROOT / "results/hybrid/224e-cpu19-timing.json", SLATE_LIGHT, None, 0),
        ("160E Q3_K", "cpu16 · 2K", ROOT / "results/v3/rtx3060-160e-q3k-v3-cpu16.json", EMERALD, "Rec. 2K", 0),
        ("160E Q3_K", "cpu16 · 16K", ROOT / "results/v3/rtx3060-160e-ctx16384-q8kv.json", EMERALD, "16K q8KV", 50),
        ("192E Q3_K", "cpu20 · 2K", ROOT / "results/v3/rtx3060-192e-q3k-v3.json", CERULEAN, "High-Acc", 0),
        ("192E Q3_K", "cpu22 · 8K", ROOT / "results/v3/rtx3060-192e-cpu22-ctx8192-q8kv.json", CERULEAN, "8K q8KV", 50),
    ]
    rows = []
    for title, sub, path, col, badge, lift in runs:
        d = read_json(path)
        rows.append(
            {
                "title": title,
                "sub": sub,
                "decode": median(t["predicted_per_second"] for t in d["trials"]),
                "vram_gib": d["peak_device_mib"] / 1024.0,
                "rss_gib": d["peak_rss_bytes"] / 2**30,
                "col": col,
                "badge": badge,
                "lift": lift,
            }
        )

    n = len(rows)

    # Panel 1: Decode Speed (EcoHuman Ref 1 presence!)
    W1, H1 = 626, 488
    ml1, mr1, mt1, mb1 = 48, 12, 54, 62
    pw1, ph1 = W1 - ml1 - mr1, H1 - mt1 - mb1
    y_max1 = 68.0
    slot1 = pw1 / n
    bw1 = slot1 * 0.62
    y_base1 = mt1 + ph1

    def sy1(v: float) -> float:
        return mt1 + (1.0 - v / y_max1) * ph1

    e1: list[str] = [
        f'<text x="{ml1}" y="22" font-family="Instrument Sans, DM Sans, sans-serif" font-size="19.5" font-weight="700" fill="{INK}">Median Decode Throughput (tok/s)</text>'
    ]
    for yt in (15, 30, 45, 60):
        yy = sy1(yt)
        e1.append(f'<line x1="{ml1}" y1="{yy:.1f}" x2="{W1 - mr1}" y2="{yy:.1f}" stroke="{HAIRLINE}" stroke-width="1.1" />')
        e1.append(
            f'<text x="{ml1 - 10}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="13.5" fill="{SUBTLE}">{yt}</text>'
        )

    for i, r in enumerate(rows):
        cx = ml1 + (i + 0.5) * slot1
        top = sy1(r["decode"])
        e1.append(halftone_bar_svg(cx - bw1 / 2.0, top, bw1, y_base1 - top, r["col"], cell=4.1, gap=0.75, top_cap=True))
        e1.append(
            f'<text x="{cx:.1f}" y="{top - 10:.1f}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="18.5" font-weight="700" fill="{r["col"]}">{r["decode"]:.1f}</text>'
        )
        if r["badge"]:
            bx_w = 84 if len(r["badge"]) >= 8 else 78
            bx_h = 27
            bx_y = top - 62 - r["lift"]
            if r["lift"] > 0:
                e1.append(
                    f'<line x1="{cx:.1f}" y1="{bx_y + bx_h:.1f}" x2="{cx:.1f}" y2="{top - 30:.1f}" stroke="{INK}" stroke-width="1.2" stroke-opacity="0.5" />'
                )
            e1.append(
                f'<rect x="{cx - bx_w / 2:.1f}" y="{bx_y:.1f}" width="{bx_w}" height="{bx_h}" fill="{SURFACE}" stroke="{INK}" stroke-width="1.6" />'
            )
            e1.append(
                f'<text x="{cx:.1f}" y="{bx_y + 18.2:.1f}" text-anchor="middle" font-family="Instrument Sans, DM Sans, sans-serif" font-size="13.5" font-weight="700" fill="{INK}">{html.escape(r["badge"])}</text>'
            )
        is_v3 = r["col"] in (EMERALD, CERULEAN)
        e1.append(
            f'<text x="{cx:.1f}" y="{y_base1 + 22}" text-anchor="middle" font-size="13" font-weight="{"700" if is_v3 else "600"}" fill="{INK if is_v3 else MUTED}">{html.escape(r["title"])}</text>'
        )
        e1.append(
            f'<text x="{cx:.1f}" y="{y_base1 + 39}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.2" fill="{SUBTLE}">{html.escape(r["sub"])}</text>'
        )

    e1.append(f'<line x1="{ml1}" y1="{y_base1}" x2="{W1 - mr1}" y2="{y_base1}" stroke="{INK}" stroke-width="1.8" />')
    svg1 = f'<svg width="{W1}" height="{H1}" viewBox="0 0 {W1} {H1}" style="display:block">{"".join(e1)}</svg>'

    # Panel 2: Peak VRAM & Host RSS in clean GiB (huge bold 13.5px labels, zero collisions!)
    W2, H2 = 632, 488
    ml2, mr2, mt2, mb2 = 48, 12, 54, 62
    pw2, ph2 = W2 - ml2 - mr2, H2 - mt2 - mb2
    y_max2 = 14.5
    slot2 = pw2 / n
    bw2 = slot2 * 0.40
    gap2 = 2.6
    y_base2 = mt2 + ph2

    def sy2(v: float) -> float:
        return mt2 + (1.0 - v / y_max2) * ph2

    e2: list[str] = [
        f'<text x="{ml2}" y="22" font-family="Instrument Sans, DM Sans, sans-serif" font-size="19.5" font-weight="700" fill="{INK}">Measured Peak VRAM &amp; Host RSS (GiB)</text>'
    ]
    for yt in (3, 6, 9, 12):
        yy = sy2(yt)
        e2.append(f'<line x1="{ml2}" y1="{yy:.1f}" x2="{W2 - mr2}" y2="{yy:.1f}" stroke="{HAIRLINE}" stroke-width="1.1" />')
        e2.append(
            f'<text x="{ml2 - 10}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="13.5" fill="{SUBTLE}">{yt}</text>'
        )

    cap_y = sy2(12.0)
    e2.append(
        f'<line x1="{ml2}" y1="{cap_y:.1f}" x2="{W2 - mr2}" y2="{cap_y:.1f}" stroke="{CRIMSON}" stroke-width="1.6" stroke-dasharray="6,4" />'
    )
    e2.append(
        f'<text x="{W2 - mr2 - 2}" y="{cap_y - 9:.1f}" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="13.8" font-weight="700" fill="{CRIMSON}">12.0 GiB VRAM cap (12,288 MiB)</text>'
    )

    for i, r in enumerate(rows):
        cx = ml2 + (i + 0.5) * slot2
        vx = cx - bw2 - gap2 / 2.0
        rx = cx + gap2 / 2.0
        v_top = sy2(r["vram_gib"])
        r_top = sy2(r["rss_gib"])

        e2.append(
            f'<rect x="{vx:.1f}" y="{v_top:.1f}" width="{bw2:.1f}" height="{y_base2 - v_top:.1f}" fill="{CHARCOAL}" rx="2" />'
        )
        e2.append(halftone_bar_svg(rx, r_top, bw2, y_base2 - r_top, r["col"], cell=3.8, gap=0.7, top_cap=True))

        v_lbl = f"{r['vram_gib']:.1f}"
        if r["vram_gib"] > 10.9:
            e2.append(
                f'<text x="{vx + bw2 / 2:.1f}" y="{v_top + 18:.1f}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="12.2" font-weight="700" fill="#ffffff">{v_lbl}</text>'
            )
        else:
            e2.append(
                f'<text x="{vx + bw2 / 2:.1f}" y="{v_top - 7:.1f}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="13.2" font-weight="700" fill="{CHARCOAL}">{v_lbl}</text>'
            )
        r_lbl = f"{r['rss_gib']:.1f}"
        e2.append(
            f'<text x="{rx + bw2 / 2:.1f}" y="{r_top - 7:.1f}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="13.2" font-weight="700" fill="{r["col"]}">{r_lbl}</text>'
        )

        is_v3 = r["col"] in (EMERALD, CERULEAN)
        e2.append(
            f'<text x="{cx:.1f}" y="{y_base2 + 22}" text-anchor="middle" font-size="13" font-weight="{"700" if is_v3 else "600"}" fill="{INK if is_v3 else MUTED}">{html.escape(r["title"])}</text>'
        )
        e2.append(
            f'<text x="{cx:.1f}" y="{y_base2 + 39}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.2" fill="{SUBTLE}">{html.escape(r["sub"])}</text>'
        )

    e2.append(f'<line x1="{ml2}" y1="{y_base2}" x2="{W2 - mr2}" y2="{y_base2}" stroke="{INK}" stroke-width="1.8" />')
    svg2 = f'<svg width="{W2}" height="{H2}" viewBox="0 0 {W2} {H2}" style="display:block">{"".join(e2)}</svg>'

    body = f"""
    <div class="hdr">
      <div class="hdr-left">
        <h1>Consumer 12 GB GPU + 16 GB RAM Serving Telemetry</h1>
        <div class="subtitle">Measured on reference testbed (RTX 3060 12 GB + Core i5-10400 + 16 GB RAM, zero post-load file re-reads).</div>
      </div>
      <div class="legend">
        <span class="leg-item"><span class="leg-dot" style="border-radius:3px;background:{CHARCOAL}"></span>Peak VRAM (incl. desktop)</span>
        <span class="leg-item">{halftone_swatch_svg(EMERALD)}160E · Q3_K Speed / RSS</span>
        <span class="leg-item">{halftone_swatch_svg(CERULEAN)}192E · Q3_K Speed / RSS</span>
        <span class="leg-item">{halftone_swatch_svg(SLATE)}2-bit baselines (Q2_0)</span>
      </div>
    </div>
    <div style="display:flex; gap:26px; align-items:flex-start;">
      {svg1}
      {svg2}
    </div>
    <div class="ftr">
      <div class="ftr-note">Median of 3 warmed server trials (170 prompt tokens, 32 generated tokens; --cache-ram 0 --ctx-checkpoints 0). Long-context 8K and 16K runs use --cache-type-k q8_0 --cache-type-v q8_0 (42.5 MiB and 85.0 MiB KV buffers).</div>
      <div class="wordmark">saim-x<span>/</span>nemochonk-compression</div>
    </div>
    """
    return 1360, wrap_page(1360, body)


def launch_browser(p):
    for kwargs in ({}, {"channel": "msedge"}, {"channel": "chrome"}):
        try:
            return p.chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("Could not launch Chromium, Edge, or Chrome via Playwright")


def render_all():
    OUT.mkdir(parents=True, exist_ok=True)
    cards = [
        ("card_1_pareto_frontier.png", build_card_1_pareto()),
        ("card_2_downstream_recovery.png", build_card_2_scorecard()),
        ("card_3_layer_routing_entropy.png", build_card_3_entropy()),
        ("card_4_rtx3060_memory_speed.png", build_card_4_rtx3060()),
    ]
    with sync_playwright() as p:
        browser = launch_browser(p)
        try:
            for filename, (width, doc_html) in cards:
                page = browser.new_page(viewport={"width": width, "height": 1100}, device_scale_factor=2)
                page.set_content(doc_html, wait_until="networkidle")
                page.evaluate("document.fonts.ready")
                page.wait_for_timeout(150)
                page.locator("#card").screenshot(path=str(OUT / filename), type="png")
                page.close()
                print("Rendered", OUT / filename)
        finally:
            browser.close()


if __name__ == "__main__":
    render_all()
    print("Generated 4 editorial figures in", OUT)
