"""Create a static GitHub figure from the verified paired experiment JSON."""

import json
import sys
from pathlib import Path

LABELS = {
    "112": ("112E · Q2_0", "release"),
    "224": ("224E · Q2_0", "release"),
    "112mx": ("112E · MXFP4", "control"),
    "112mix": ("112E · mixed profile", "control"),
    "512": ("512E · Q2_0", "control"),
}


def render(report):
    rows = {r["variant"]: r for r in report["records"]}
    order = [key for key in LABELS if key in rows]
    h = 170 + len(rows) * 66
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{h}" viewBox="0 0 980 {h}" role="img" aria-labelledby="title desc">',
        '<title id="title">NemoChonk file size and next-token agreement</title>',
        '<desc id="desc">Text model sizes in decimal gigabytes compared to top-token agreement with a converted MXFP4 reference.</desc>',
        f'<rect width="980" height="{h}" rx="12" fill="#101c2b"/>',
        '<g font-family="Inter,Arial,sans-serif" font-size="17" fill="#ecf1fa">',
    ]

    def text(x, y, label, color="#ecf1fa", size=17, bold=400):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{bold}">{label}</text>'
        )

    text(28, 43, "NemoChonk Nano", size=26, bold=700)
    text(28, 82, "Expert configuration", "#b5c7dc", 16)
    text(271, 82, "Text file   /   0–30 GB", "#b5c7dc", 16)
    text(607, 82, "Same top token   /   0–100%", "#b5c7dc", 16)
    for i, key in enumerate(order):
        row = rows[key]
        name, kind = LABELS[key]
        color = "#71dec0" if kind == "release" else "#9cb9fc"
        y = 123 + i * 66
        text(28, y, name, bold=600)
        text(28, y + 19, kind, "#b5c7dc", 14)
        size = row["bytes"] / 1e9
        agree = row["same_top_percent"]["value"]
        for x, ratio, value in [
            (271, size / 30, f"{size:.2f}"),
            (607, agree / 100, f"{agree:.1f}%"),
        ]:
            parts.append(
                f'<rect x="{x}" y="{y - 9}" width="230" height="15" rx="3" fill="#273952"/>'
            )
            parts.append(
                f'<rect x="{x}" y="{y - 9}" width="{230 * ratio:.2f}" height="15" rx="3" fill="{color}"/>'
            )
            text(x + 242, y + 5, value, size=18, bold=600)
    text(
        28,
        h - 23,
        "WikiText-2 raw test   /   510 positions   /   Reference uses all 512 experts at MXFP4 and Q8_0 dense weights.",
        "#b5c7dc",
        15,
    )
    return "\n".join(parts + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    report = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(render(report), encoding="utf-8", newline="\n")
