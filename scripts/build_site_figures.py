#!/usr/bin/env python3
"""Draw the site's figures and numbers from the study result files.

Every figure, every table and every number on the landing page, on the study pages and
in the README's results section is generated here from `studies/*/data/*.json`, so those
cannot drift from the results. The study pages and the README's results are templates in
`studies/_pages/`: a number there is a placeholder, and a numeral typed by hand stops
this script unless the template declares it as a fixed fact with a reason.

    python scripts/build_site_figures.py           # rewrite the partials
    python scripts/build_site_figures.py --check   # exit 1 if they are out of date

Outputs under `docs/studies/` (the study pages), in `README.md` (between its two
`results` markers), and under `overrides/partials/`:

    garage_data.html                 numbers, as a Jinja template to import
    figures/parts_diagram.html       the parts of a model, numbered
    figures/fig_head_sets.html       most-changed heads against random sets
    figures/fig_layers.html          share reached by the heads of each layer
    figures/fig_sham_cloud.html      a swap inside the range of its sham controls
    figures/fig_two_pairs.html       the head-set test on two pairs of models, one axis
    figures/fig_part_shares.html     which kind of part closes the gap, in each pair
    figures/fig_layers_gpt2.html     the second pair's layer profile
    figures/fig_heads_grid.html      which heads the second pair's fine-tune changed most
    figures/fig_skill_neurons.html   the skill study: most-changed neurons against random sets
    figures/fig_skill_kinds.html     the skill study: each kind of part, on two measures
    figures/fig_skill_layers.html    the skill study: the MLP block of each layer
    tables/*.md                      the second and fourth studies' tables, as Markdown
    figures/code_sample.html         the code sample, highlighted
    figures/diagram_*.html           the explainer diagrams (what a part is, a swap, a run,
                                     the controls, the edits, a result file), each with
                                     its caption
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUDIES = ROOT / "studies"
PAGES = STUDIES / "_pages"
OUT = ROOT / "overrides" / "partials"

MINUS = "−"


# ----------------------------------------------------------------------------- helpers


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def pct(x: float, digits: int = 1) -> str:
    """0.416 -> '41.6%' with a real minus sign."""
    s = f"{abs(x) * 100:.{digits}f}%"
    return (MINUS + s) if round(x * 100, digits) < 0 else s


def spct(x: float, digits: int = 1) -> str:
    """pct with a plus sign on a rise: 0.014 -> '+1.4%'."""
    s = pct(x, digits)
    return s if s.startswith(MINUS) or float(s.rstrip("%")) == 0 else "+" + s


def and_list(items: list[str]) -> str:
    """['a', 'b', 'c'] -> 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def signed(x: float, digits: int = 3) -> str:
    s = f"{abs(x):.{digits}f}"
    if float(s) == 0:
        return s
    return (MINUS if x < 0 else "+") + s


def pval(p: float) -> str:
    """Two decimals from 0.10 up, three below, four below 0.001. 0.04 stays '0.04'."""
    if p < 0.001:
        return f"{p:.4f}"
    if p >= 0.095 or abs(p - round(p, 2)) < 1e-9:
        return f"{p:.2f}"
    return f"{p:.3f}"


def load(rel: str) -> dict:
    return json.loads((STUDIES / rel).read_text())


def mark(tip_value: str, tip_label: str, inner: str, cls: str = "") -> str:
    """One hoverable, focusable mark. The tooltip reads the two data attributes."""
    label = f"{tip_label}: {tip_value}"
    return (
        f'<g class="mgc-mark {cls}" tabindex="0" role="img" aria-label="{esc(label)}" '
        f'data-v="{esc(tip_value)}" data-l="{esc(tip_label)}">{inner}</g>'
    )


def table(headers: list[str], rows: list[list[str]], numeric_from: int = 1) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = ""
    for row in rows:
        cells = "".join(
            f'<td class="{"mg-num" if i >= numeric_from else ""}">{esc(c)}</td>'
            for i, c in enumerate(row)
        )
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def figure(name: str, svg: str, caption: str, data_table: str, min_width: int = 560) -> str:
    return (
        f'<figure class="mg-fig" id="{name}">'
        f'<div class="mg-fig__plot"><div style="min-width:{min_width}px">{svg}</div></div>'
        f"<figcaption>{caption}</figcaption>"
        f'<details class="mg-fig__data"><summary>Data behind this figure</summary>'
        f"{data_table}</details>"
        f"</figure>\n"
    )


# ----------------------------------------------------------------------------- strip plot


def beeswarm(xs: list[float], fixed: list[tuple[float, float]], r: float, step: float) -> list:
    """Vertical offsets so that dots at pixel positions `xs` do not overlap.

    `fixed` are (x, radius) of marks already sitting on the centre line.
    """
    placed: list[tuple[float, float, float]] = [(x, 0.0, rr) for x, rr in fixed]
    offsets = []
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    result = [0.0] * len(xs)
    candidates = [0.0]
    for k in range(1, 4):
        candidates += [-k * step, k * step]
    for i in order:
        x = xs[i]
        chosen = candidates[-1]
        for dy in candidates:
            ok = all((x - px) ** 2 + (dy - py) ** 2 >= (r + pr + 2) ** 2 for px, py, pr in placed)
            if ok:
                chosen = dy
                break
        placed.append((x, chosen, r))
        result[i] = chosen
        offsets.append(chosen)
    return result


def strip_plot(
    *,
    controls: list[float],
    control_tips: list[tuple[str, str]],
    highlights: list[dict],
    domain: tuple[float, float],
    ticks: list[float],
    tick_fmt,
    cloud_label: str,
    zero_label: str | None = None,
    title: str,
) -> str:
    W, H = 720, 208
    x0, x1 = 40, 690
    cy, axis_y = 100, 180
    lo, hi = domain

    def sx(v: float) -> float:
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    parts = [
        f'<svg class="mgc" viewBox="0 0 {W} {H}" role="group" aria-label="{esc(title)}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]
    # axis
    parts.append(f'<line class="mgc-axis" x1="{x0}" y1="{axis_y}" x2="{x1}" y2="{axis_y}"/>')
    for t in ticks:
        x = sx(t)
        parts.append(
            f'<line class="mgc-axis" x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{axis_y + 4}"/>'
        )
        parts.append(
            f'<text class="mgc-tick" x="{x:.1f}" y="{axis_y + 18}" text-anchor="middle">'
            f"{esc(tick_fmt(t))}</text>"
        )
    if zero_label is not None and lo < 0 < hi:
        x = sx(0)
        parts.append(f'<line class="mgc-grid" x1="{x:.1f}" y1="50" x2="{x:.1f}" y2="{axis_y}"/>')
        parts.append(
            f'<text class="mgc-tick" x="{x + 6:.1f}" y="58" text-anchor="start">'
            f"{esc(zero_label)}</text>"
        )

    # control cloud
    r = 5
    xs = [sx(v) for v in controls]
    fixed = [(sx(h["value"]), h.get("r", 6.5)) for h in highlights]
    dys = beeswarm(xs, fixed, r, step=2 * r + 2)
    for x, dy, (tv, tl) in zip(xs, dys, control_tips, strict=True):
        inner = (
            f'<circle class="mgc-hit" cx="{x:.1f}" cy="{cy + dy:.1f}" r="12"/>'
            f'<circle class="mgc-control" cx="{x:.1f}" cy="{cy + dy:.1f}" r="{r}"/>'
        )
        parts.append(mark(tv, tl, inner))

    # bracket under the cloud
    bx0, bx1 = min(xs) - r, max(xs) + r
    by = 148
    parts.append(f'<path class="mgc-bracket" d="M{bx0:.1f},{by - 5} V{by} H{bx1:.1f} V{by - 5}"/>')
    mid = (bx0 + bx1) / 2
    anchor, lx = "middle", mid
    if mid < 170:
        anchor, lx = "start", bx0
    elif mid > W - 170:
        anchor, lx = "end", bx1
    parts.append(
        f'<text class="mgc-label" x="{lx:.1f}" y="{by + 16}" text-anchor="{anchor}">'
        f"{esc(cloud_label)}</text>"
    )

    # highlighted marks, each with a leader and a direct label
    for h in highlights:
        x = sx(h["value"])
        hr = h.get("r", 6.5)
        cls = "mgc-treatment" if h["kind"] == "treatment" else "mgc-reference"
        inner = (
            f'<circle class="mgc-hit" cx="{x:.1f}" cy="{cy}" r="14"/>'
            f'<circle class="{cls}" cx="{x:.1f}" cy="{cy}" r="{hr}"/>'
        )
        parts.append(
            f'<line class="mgc-leader" x1="{x:.1f}" y1="42" x2="{x:.1f}" y2="{cy - hr - 4}"/>'
        )
        parts.append(mark(h["tip_value"], h["tip_label"], inner))
        anchor, lx = "middle", x
        if x < 170:
            anchor, lx = "start", x - 8
        elif x > W - 170:
            anchor, lx = "end", x + 8
        parts.append(
            f'<text class="mgc-label" x="{lx:.1f}" y="32" text-anchor="{anchor}">'
            f'{esc(h["label"])} <tspan class="mgc-value">{esc(h["value_text"])}</tspan></text>'
        )
    parts.append("</svg>")
    return "".join(parts)


# ----------------------------------------------------------------------------- bar chart


def column(x: float, w: float, y0: float, y: float, r: float = 4) -> str:
    """A column from the baseline y0 to y, rounded at the data end only."""
    h = abs(y0 - y)
    if h < 1.5:
        y = y0 - 1.5 if y <= y0 else y0 + 1.5
        return f"M{x:.1f},{y0:.1f} V{y:.1f} H{x + w:.1f} V{y0:.1f} Z"
    r = min(r, h / 2, w / 2)
    s = -1 if y < y0 else 1  # direction the bar grows on screen
    return (
        f"M{x:.1f},{y0:.1f} V{y - s * r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
        f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y - s * r:.1f} V{y0:.1f} Z"
    )


def layer_chart(
    profile: list[dict],
    title: str,
    *,
    lo: float = -0.02,
    hi: float = 0.12,
    ticks: tuple[float, ...] = (0.0, 0.05, 0.10),
    label_lowest: bool = False,
) -> str:
    W, H = 720, 276
    x0, x1, top, bottom = 44, 704, 30, 232
    n = len(profile)
    band = (x1 - x0) / n
    bw = min(14, band - 4)

    def sy(v: float) -> float:
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    y0 = sy(0)
    parts = [
        f'<svg class="mgc" viewBox="0 0 {W} {H}" role="group" aria-label="{esc(title)}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]
    for t in ticks:
        y = sy(t)
        cls = "mgc-axis" if t == 0 else "mgc-grid"
        parts.append(f'<line class="{cls}" x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}"/>')
        parts.append(
            f'<text class="mgc-tick" x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">'
            f"{pct(t, 0)}</text>"
        )
    best = max(profile, key=lambda p: p["share"])
    lowest = min(profile, key=lambda p: p["share"]) if label_lowest else None
    for i, p in enumerate(profile):
        x = x0 + i * band + (band - bw) / 2
        stands_out = p["p_vs_other_layers"] <= 0.05
        cls = "mgc-treatment" if stands_out else "mgc-bar"
        tip_v = pct(p["share"])
        tip_l = p.get("tip") or (
            f"Layer {p['layer']}, 95% CI {pct(p['ci95'][0])} to {pct(p['ci95'][1])}, "
            f"p = {pval(p['p_vs_other_layers'])} against the other layers"
        )
        inner = (
            f'<rect class="mgc-hit" x="{x0 + i * band:.1f}" y="{top}" width="{band:.1f}" '
            f'height="{bottom - top}"/>'
            f'<path class="{cls}" d="{column(x, bw, y0, sy(p["share"]))}"/>'
        )
        parts.append(mark(tip_v, tip_l, inner))
        if p is best:
            parts.append(
                f'<text class="mgc-label" x="{x + bw / 2:.1f}" y="{sy(p["share"]) - 8:.1f}" '
                f'text-anchor="middle">Layer {p["layer"]} '
                f'<tspan class="mgc-value">{pct(p["share"])}</tspan></text>'
            )
        if p is lowest:
            parts.append(
                f'<text class="mgc-label" x="{x:.1f}" y="{sy(p["share"]) + 18:.1f}" '
                f'text-anchor="start">Layer {p["layer"]} '
                f'<tspan class="mgc-value">{pct(p["share"])}</tspan></text>'
            )
        if p["layer"] % 4 == 0 or p["layer"] == n - 1:
            parts.append(
                f'<text class="mgc-tick" x="{x + bw / 2:.1f}" y="{bottom + 18}" '
                f'text-anchor="middle">{p["layer"]}</text>'
            )
    parts.append(
        f'<text class="mgc-tick" x="{x1}" y="{bottom + 36}" text-anchor="end">layer</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def strip_rows(
    *,
    rows: list[dict],
    domain: tuple[float, float],
    ticks: list[float],
    tick_fmt,
    title: str,
) -> str:
    """Strip plots of several experiments on one axis, one row each.

    A row has ``name``, ``note``, ``controls``, ``control_tips``, ``cloud_label`` and one
    ``highlight`` (as in :func:`strip_plot`).
    """
    W, x0, x1, top, row_h = 720, 40, 690, 4, 176
    axis_y = top + row_h * len(rows) + 6
    H = axis_y + 30
    lo, hi = domain

    def sx(v: float) -> float:
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)

    parts = [
        f'<svg class="mgc" viewBox="0 0 {W} {H}" role="group" aria-label="{esc(title)}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]
    parts.append(f'<line class="mgc-axis" x1="{x0}" y1="{axis_y}" x2="{x1}" y2="{axis_y}"/>')
    for t in ticks:
        x = sx(t)
        parts.append(
            f'<line class="mgc-axis" x1="{x:.1f}" y1="{axis_y}" x2="{x:.1f}" y2="{axis_y + 4}"/>'
        )
        parts.append(
            f'<text class="mgc-tick" x="{x:.1f}" y="{axis_y + 18}" text-anchor="middle">'
            f"{esc(tick_fmt(t))}</text>"
        )
    r = 5
    for k, row in enumerate(rows):
        y = top + k * row_h
        cy = y + 106
        if k:
            parts.append(f'<line class="mgc-grid" x1="{x0}" y1="{y}" x2="{x1}" y2="{y}"/>')
        if lo < 0 < hi:
            x = sx(0)
            parts.append(
                f'<line class="mgc-grid" x1="{x:.1f}" y1="{y + 62}" x2="{x:.1f}" y2="{y + 150}"/>'
            )
        parts.append(
            f'<text class="mgc-label" x="{x0}" y="{y + 18}">'
            f'<tspan class="mgc-value">{esc(row["name"])}</tspan> {esc(row["note"])}</text>'
        )
        h = row["highlight"]
        hx, hr = sx(h["value"]), 6.5
        xs = [sx(v) for v in row["controls"]]
        dys = beeswarm(xs, [(hx, hr)], r, step=2 * r + 2)
        for x, dy, (tv, tl) in zip(xs, dys, row["control_tips"], strict=True):
            inner = (
                f'<circle class="mgc-hit" cx="{x:.1f}" cy="{cy + dy:.1f}" r="12"/>'
                f'<circle class="mgc-control" cx="{x:.1f}" cy="{cy + dy:.1f}" r="{r}"/>'
            )
            parts.append(mark(tv, tl, inner))
        bx0, bx1, by = min(xs) - r, max(xs) + r, y + 150
        parts.append(
            f'<path class="mgc-bracket" d="M{bx0:.1f},{by - 5} V{by} H{bx1:.1f} V{by - 5}"/>'
        )
        mid = (bx0 + bx1) / 2
        anchor, lx = "middle", mid
        if mid < 170:
            anchor, lx = "start", bx0
        elif mid > W - 170:
            anchor, lx = "end", bx1
        parts.append(
            f'<text class="mgc-label" x="{lx:.1f}" y="{by + 16}" text-anchor="{anchor}">'
            f"{esc(row['cloud_label'])}</text>"
        )
        inner = (
            f'<circle class="mgc-hit" cx="{hx:.1f}" cy="{cy}" r="14"/>'
            f'<circle class="mgc-treatment" cx="{hx:.1f}" cy="{cy}" r="{hr}"/>'
        )
        parts.append(
            f'<line class="mgc-leader" x1="{hx:.1f}" y1="{y + 60}" x2="{hx:.1f}" '
            f'y2="{cy - hr - 4}"/>'
        )
        parts.append(mark(h["tip_value"], h["tip_label"], inner))
        anchor, lx = "middle", hx
        if hx < 170:
            anchor, lx = "start", hx - 8
        elif hx > W - 170:
            anchor, lx = "end", hx + 8
        parts.append(
            f'<text class="mgc-label" x="{lx:.1f}" y="{y + 50}" text-anchor="{anchor}">'
            f'{esc(h["label"])} <tspan class="mgc-value">{esc(h["value_text"])}</tspan></text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def bar_right(x0: float, x: float, y: float, h: float, r: float = 4) -> str:
    """A horizontal bar from the baseline x0 to x, rounded at the data end only."""
    x = max(x, x0 + 1.5)
    r = min(r, (x - x0) / 2, h / 2)
    return (
        f"M{x0:.1f},{y:.1f} H{x - r:.1f} Q{x:.1f},{y:.1f} {x:.1f},{y + r:.1f} "
        f"V{y + h - r:.1f} Q{x:.1f},{y + h:.1f} {x - r:.1f},{y + h:.1f} H{x0:.1f} Z"
    )


def part_bars(panels: list[dict], title: str) -> str:
    """One panel per pair of models: the share of its gap closed by each kind of part."""
    W, H = 720, 140
    label_w, full, pitch, bh = 176, 118, 34, 14
    parts = [
        f'<svg class="mgc" viewBox="0 0 {W} {H}" role="group" aria-label="{esc(title)}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]
    for panel, px in zip(panels, (16, 372), strict=True):
        base = px + label_w
        parts.append(
            f'<text class="mgc-label" x="{px}" y="18">'
            f'<tspan class="mgc-value">{esc(panel["name"])}</tspan> {esc(panel["note"])}</text>'
        )
        parts.append(
            f'<line class="mgc-axis" x1="{base}" y1="32" x2="{base}" '
            f'y2="{36 + len(panel["rows"]) * pitch - 8}"/>'
        )
        for i, row in enumerate(panel["rows"]):
            y = 38 + i * pitch
            end = base + row["value"] * full
            cls = "mgc-treatment" if row.get("emphasis") else "mgc-bar"
            parts.append(
                f'<text class="mgc-label" x="{base - 10}" y="{y + 11.5}" text-anchor="end">'
                f"{esc(row['label'])}</text>"
            )
            inner = (
                f'<rect class="mgc-hit" x="{base}" y="{y - 8}" width="{full + 50}" '
                f'height="{bh + 16}"/>'
                f'<path class="{cls}" d="{bar_right(base, end, y, bh)}"/>'
            )
            parts.append(mark(row["value_text"], row["tip_label"], inner))
            parts.append(
                f'<text class="mgc-label" x="{end + 8:.1f}" y="{y + 11.5}">'
                f'<tspan class="mgc-value">{esc(row["value_text"])}</tspan></text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    """A Markdown table: the first column left-aligned, the others right-aligned."""
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|---|" + "---:|" * (len(headers) - 1))
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- parts diagram

PARTS = [
    ("Output head", "PartRef.output_head()"),
    ("Whole layer", "PartRef.whole_layer(12)"),
    ("Attention head", "PartRef.head(12, 7)"),
    ("Key/value group", "PartRef.kv_group(12, 3)"),
    ("MLP block", "PartRef.mlp(12)"),
    ("MLP neuron", "PartRef.neuron(12, 15)"),
    ("Embedding", "PartRef.embedding()"),
]


def parts_diagram() -> str:
    W, H = 474, 454
    sx0, sx1 = 24, 246  # the stack of layers
    cx = 284  # the callout circles; the labels start 20 to their right
    p: list[str] = [
        f'<svg class="mgd" viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="The parts of a transformer language model that Model Garage can edit: '
        f"output head, whole layer, attention head, key/value group, MLP block, MLP neuron "
        f'and embedding" xmlns="http://www.w3.org/2000/svg">'
    ]

    def slab(y: float, h: float, cls: str = "mgd-slab") -> None:
        p.append(f'<rect class="{cls}" x="{sx0}" y="{y}" width="{sx1 - sx0}" height="{h}" rx="2"/>')

    def callout(n: int, y: float, from_x: float, from_y: float | None = None) -> None:
        fy = y if from_y is None else from_y
        if fy == y:
            p.append(f'<line class="mgd-leader" x1="{from_x}" y1="{y}" x2="{cx - 11}" y2="{y}"/>')
        else:
            p.append(f'<path class="mgd-leader" d="M{from_x},{fy} H{cx - 24} V{y} H{cx - 11}"/>')
        p.append(f'<circle class="mgd-dot" cx="{from_x}" cy="{fy}" r="2"/>')
        p.append(f'<circle class="mgd-num" cx="{cx}" cy="{y}" r="10.5"/>')
        p.append(f'<text class="mgd-numt" x="{cx}" y="{y + 3.8}" text-anchor="middle">{n}</text>')
        name, ref = PARTS[n - 1]
        p.append(f'<text class="mgd-name" x="{cx + 20}" y="{y - 1}">{esc(name)}</text>')
        p.append(f'<text class="mgd-ref" x="{cx + 20}" y="{y + 14}">{esc(ref)}</text>')

    # 1 output head, then the final norm and the layers above
    slab(18, 30, "mgd-block")
    callout(1, 33, sx1)
    slab(54, 5, "mgd-norm")
    for y in (68, 82, 96, 110):
        slab(y, 9)

    # 2 the layer taken out of the stack. Callouts 2 to 6 sit 40 apart.
    ly, lh = 126, 204
    frame_w = sx1 - sx0 + 16
    p.append(
        f'<rect class="mgd-frame" x="{sx0 - 8}" y="{ly}" width="{frame_w}" height="{lh}" rx="3"/>'
    )
    p.append(f'<text class="mgd-tag" x="{sx0}" y="{ly + 17}">LAYER 12 OF 32</text>')
    callout(2, 140, sx1 + 8)
    slab(ly + 26, 5, "mgd-norm")

    # 3 attention heads: 8 cells, each with its query, key, value and output rows
    gap = 4
    aw = (sx1 - sx0 - 7 * gap) / 8
    ay, ah = 164, 46
    for i in range(8):
        x = sx0 + i * (aw + gap)
        on = i == 7
        cls = "mgd-cell mgd-on" if on else "mgd-cell"
        p.append(
            f'<rect class="{cls}" x="{x:.1f}" y="{ay}" width="{aw:.1f}" height="{ah}" rx="1.5"/>'
        )
        for k in (1, 2, 3):
            yy = ay + k * ah / 4
            lc = "mgd-rule mgd-rule-on" if on else "mgd-rule"
            p.append(f'<line class="{lc}" x1="{x:.1f}" y1="{yy}" x2="{x + aw:.1f}" y2="{yy}"/>')
    callout(3, 180, sx1)

    # 4 key/value groups: one bar under every two heads
    ky, kh = 216.5, 7
    for g in range(4):
        x = sx0 + g * 2 * (aw + gap)
        cls = "mgd-kv mgd-kv-on" if g == 3 else "mgd-kv"
        kw = 2 * aw + gap
        p.append(
            f'<rect class="{cls}" x="{x:.1f}" y="{ky}" width="{kw:.1f}" height="{kh}" rx="1.5"/>'
        )
    callout(4, ky + kh / 2, sx1)
    slab(234, 5, "mgd-norm")

    # 5 the MLP block and 6 one neuron of it
    my, cols, rows, cs, pitch_y = 266, 16, 4, 10, 14
    pitch_x = (sx1 - sx0 - cs) / (cols - 1)
    for c in range(cols):
        for rr in range(rows):
            x = sx0 + c * pitch_x
            y = my + rr * pitch_y
            cls = "mgd-unit mgd-on" if c == cols - 1 else "mgd-unit"
            p.append(
                f'<rect class="{cls}" x="{x:.1f}" y="{y}" width="{cs}" height="{cs}" rx="1.5"/>'
            )
    p.append(f'<path class="mgd-brace" d="M{sx0},{my - 6} H{sx1 + 2}"/>')
    callout(5, my - 6, sx1 + 2)
    callout(6, my + 2 * pitch_y + cs / 2, sx1)

    # the layers below, then 7 the embedding
    for y in (342, 356, 370, 384):
        slab(y, 9)
    slab(406, 30, "mgd-block")
    callout(7, 421, sx1)
    p.append("</svg>")
    return "".join(p) + "\n"


# ----------------------------------------------------------------------------- explainers

# Diagrams that explain the method. They hold no results: every number in them is a
# dimension of Phi-3.5-mini (32 heads of 96 rows in a layer 3,072 wide), the model of the
# first study, so they match Fig. 1.


class Draw:
    """A small SVG builder for the explainer diagrams."""

    def __init__(self, w: float, h: float, label: str) -> None:
        self.p = [
            f'<svg class="mgd" viewBox="0 0 {w:g} {h:g}" role="img" '
            f'aria-label="{esc(label)}" xmlns="http://www.w3.org/2000/svg">'
        ]

    def rect(self, cls: str, x: float, y: float, w: float, h: float, rx: float = 1.5) -> None:
        self.p.append(
            f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx:g}"/>'
        )

    def line(self, cls: str, x1: float, y1: float, x2: float, y2: float) -> None:
        self.p.append(
            f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>'
        )

    def text(self, cls: str, x: float, y: float, s: str, anchor: str = "") -> None:
        a = f' text-anchor="{anchor}"' if anchor else ""
        self.p.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}"{a}>{esc(s)}</text>')

    def arrow_down(self, x: float, y1: float, y2: float) -> None:
        self.line("mgd-arrow", x, y1, x, y2 - 6)
        self.p.append(
            f'<path class="mgd-arrowhead" d="M{x - 5:.1f},{y2 - 8:.1f} L{x + 5:.1f},{y2 - 8:.1f} '
            f'L{x:.1f},{y2:.1f} Z"/>'
        )

    def number(self, n: int, x: float, y: float) -> None:
        self.p.append(f'<circle class="mgd-num" cx="{x:.1f}" cy="{y:.1f}" r="10.5"/>')
        self.text("mgd-numt", x, y + 3.8, str(n), "middle")

    def check(self, x: float, y: float) -> None:
        self.p.append(
            f'<path class="mgd-check" d="M{x:.1f},{y:.1f} l4,4.5 l8,-10" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def strip(self, x: float, y: float, w: float, h: float, cells: dict[int, str], n: int = 8):
        """A row of ``n`` cells; ``cells`` gives the class of the ones that are not plain."""
        gap = 4
        cw = (w - (n - 1) * gap) / n
        for i in range(n):
            self.rect(cells.get(i, "mgd-cell"), x + i * (cw + gap), y, cw, h)
        return cw, gap

    def done(self) -> str:
        return "".join(self.p) + "</svg>\n"


def head_weights_diagram() -> str:
    W, H = 712, 246
    d = Draw(
        W,
        H,
        "One attention head is the same band in four matrices: a band of rows in the query, "
        "key and value matrices and a band of columns in the output matrix. One MLP neuron "
        "is one row of the matrix going in and one column of the matrix coming out.",
    )
    m, gap, top, bands = 92, 16, 50, 8
    step = m / bands
    on = 5  # the band that is drawn filled

    def matrix(x: float, name: str, note: str, rows: bool, thin: bool = False) -> None:
        d.rect("mgd-mat", x, top, m, m)
        if not thin:
            for k in range(1, bands):
                if rows:
                    d.line("mgd-rule", x, top + k * step, x + m, top + k * step)
                else:
                    d.line("mgd-rule", x + k * step, top, x + k * step, top + m)
        size = 4 if thin else step
        at = 58 if thin else on * step
        if rows:
            d.rect("mgd-band", x, top + at, m, size, 0)
        else:
            d.rect("mgd-band", x + at, top, size, m, 0)
        d.text("mgd-name", x + m / 2, top + m + 22, name, "middle")
        d.text("mgd-note", x + m / 2, top + m + 38, note, "middle")

    x0 = 24
    d.text("mgd-tag", x0, 18, "ONE ATTENTION HEAD")
    d.text("mgd-ref", x0, 35, "PartRef.head(12, 7)")
    for i, (name, note, rows) in enumerate(
        [
            ("Query", "96 rows", True),
            ("Key", "96 rows", True),
            ("Value", "96 rows", True),
            ("Output", "96 columns", False),
        ]
    ):
        matrix(x0 + i * (m + gap), name, note, rows)
    d.text("mgd-say", x0, H - 26, "A head is not one tensor. It is the same band in four matrices:")
    d.text("mgd-say", x0, H - 9, "rows that compute it, and columns that read it back out.")

    x1 = x0 + 4 * (m + gap) + 32
    d.line("mgd-rule", x1 - 24, 10, x1 - 24, H - 6)
    d.text("mgd-tag", x1, 18, "ONE MLP NEURON")
    d.text("mgd-ref", x1, 35, "PartRef.neuron(12, 15)")
    matrix(x1, "In", "1 row", True, thin=True)
    matrix(x1 + m + gap, "Out", "1 column", False, thin=True)
    d.text("mgd-say", x1, H - 26, "A neuron is one row going in")
    d.text("mgd-say", x1, H - 9, "and one column coming out.")
    return d.done()


def swap_diagram() -> str:
    W, H = 712, 216
    d = Draw(
        W,
        H,
        "A swap copies one part from the donor model into the same place in the target model. "
        "The harness then checks that the target's part equals the donor's, that every other "
        "weight tensor keeps its checksum, and that the model is restored after scoring.",
    )
    x0, sw, ch, on = 24, 352, 40, 5
    d.text("mgd-tag", x0, 18, "DONOR")
    d.text("mgd-name", x0 + 52, 18.5, "the fine-tune, layer 12")
    cw, gap = d.strip(x0, 30, sw, ch, {on: "mgd-cell mgd-on"})
    cx = x0 + on * (cw + gap) + cw / 2
    d.arrow_down(cx, 30 + ch + 5, 124)
    d.text("mgd-note", cx + 12, 101, "copied exactly,")
    d.text("mgd-note", cx + 12, 116, "to the same place")
    d.text("mgd-tag", x0, 118, "TARGET")
    d.text("mgd-name", x0 + 56, 118.5, "the base, layer 12")
    d.strip(x0, 130, sw, ch, {on: "mgd-cell mgd-on"})
    d.text(
        "mgd-note", x0, 130 + ch + 20, "Every other head, and every other weight, stays as it was."
    )

    x1 = x0 + sw + 44
    d.line("mgd-rule", x1 - 22, 10, x1 - 22, H - 6)
    d.text("mgd-tag", x1, 18, "WHAT THE HARNESS CHECKS")
    for i, (name, note) in enumerate(
        [
            ("Read back", "The target's part now equals the donor's."),
            ("Nothing else changed", "Every other tensor keeps its checksum."),
            ("Restored", "After scoring, the model is put back."),
        ]
    ):
        y = 50 + i * 54
        d.check(x1, y - 3)
        d.text("mgd-name", x1 + 22, y, name)
        d.text("mgd-note", x1 + 22, y + 17, note)
    return d.done()


def run_diagram() -> str:
    W, H = 712, 318
    d = Draw(
        W,
        H,
        "One run of the harness, in six steps: the baseline scored twice, an identity edit, "
        "the treatment read back before and after scoring, location shams, noise shams, and "
        "the result, which is valid only if every check passed.",
    )
    cw_, xs, ys = 216, (24, 248, 472), (14, 152)
    ghost, on, sham, noise = "mgd-ghost", "mgd-cell mgd-on", "mgd-sham", "mgd-noise"
    steps = [
        (
            "Baseline",
            {},
            ["The untouched model,", "scored twice."],
            "Does the scorer move by itself?",
        ),
        (
            "Identity",
            {5: "mgd-ident"},
            ["The part written back", "into itself."],
            "Does writing alone change anything?",
        ),
        (
            "Treatment",
            {5: on},
            ["The edit. Read back before and after", "scoring, then saved and reloaded."],
            "Was it in the model that was scored?",
        ),
        (
            "Location shams",
            {5: ghost, 1: sham, 3: sham, 6: sham},
            ["The same edit", "at other places."],
            "These parts, or any parts?",
        ),
        (
            "Noise shams",
            {5: noise},
            ["The same place, a random", "change of the same size."],
            "The donor's content, or any change?",
        ),
    ]
    for i, (name, cells, notes, question) in enumerate(steps):
        x, y = xs[i % 3], ys[i // 3]
        d.number(i + 1, x + 11, y + 12)
        d.text("mgd-name", x + 30, y + 17, name)
        d.strip(x, y + 34, cw_, 22, cells)
        for k, note in enumerate(notes):
            d.text("mgd-note", x, y + 76 + k * 15, note)
        d.text("mgd-q", x, y + 112, question)

    x, y = xs[2], ys[1]
    d.number(6, x + 11, y + 12)
    d.text("mgd-name", x + 30, y + 17, "Result")
    d.rect("mgd-plate", x, y + 34, cw_, 84, 3)
    for k, row in enumerate(
        ["effect, with a 95% interval", "p against the baseline", "p against the shams"]
    ):
        d.text("mgd-note", x + 12, y + 54 + k * 17, row)
    d.check(x + 12, y + 104)
    d.text("mgd-say", x + 32, y + 108, "valid: every check passed")

    d.line("mgd-rule", 24, H - 30, W - 24, H - 30)
    d.text(
        "mgd-note",
        24,
        H - 11,
        "After every arm: no other weight changed, and the model is back to what it was.",
    )
    return d.done()


def controls_diagram() -> str:
    W, H = 712, 232
    d = Draw(
        W,
        H,
        "The two controls. A location sham makes the same edit at other places: it asks "
        "whether these parts matter, or any parts. A noise sham changes the same places by "
        "the same amount at random: it asks whether the donor's content matters, or any "
        "change of that size.",
    )
    pw, xs, rows, cols, gap = 216, (24, 248, 472), 4, 8, 4
    cs = (pw - (cols - 1) * gap) / cols
    treated = {(0, 5), (1, 2), (2, 6), (3, 1)}
    elsewhere = {(0, 1), (1, 6), (2, 3), (3, 4)}
    panels = [
        ("THE EDIT", {c: "mgd-cell mgd-on" for c in treated}, "Heads copied from the donor", []),
        (
            "LOCATION SHAM",
            {**{c: "mgd-ghost" for c in treated}, **{c: "mgd-sham" for c in elsewhere}},
            "The same edit, other places",
            ["Is it these parts,", "or any parts?"],
        ),
        (
            "NOISE SHAM",
            {c: "mgd-noise" for c in treated},
            "The same places, random change",
            ["Is it the donor's content,", "or any change of this size?"],
        ),
    ]
    for (tag, cells, name, question), x in zip(panels, xs, strict=True):
        d.text("mgd-tag", x, 18, tag)
        for r in range(rows):
            for c in range(cols):
                d.rect(
                    cells.get((r, c), "mgd-cell"), x + c * (cs + gap), 28 + r * (cs + gap), cs, cs
                )
        y = 28 + rows * (cs + gap) + 18
        d.text("mgd-name", x, y, name)
        for k, row in enumerate(question):
            d.text("mgd-q", x, y + 18 + k * 15, row)
    d.text(
        "mgd-say", 24, H - 9, "An effect counts only when it stands out from both kinds of sham."
    )
    return d.done()


def edits_diagram() -> str:
    W, H = 712, 204
    d = Draw(
        W,
        H,
        "The six edits: SwapEdit copies a part from a donor, ExchangeEdit makes two parts "
        "trade places, AblateEdit sets a part to zero, ScaleEdit multiplies a part by a "
        "factor, NoiseEdit adds random noise of a chosen size, and IdentityEdit writes a "
        "part back unchanged.",
    )
    tw, th, xs, ys = 216, 88, (24, 248, 472), (10, 106)
    out, on = "mgd-ident", "mgd-cell mgd-on"
    tiles = [
        ("SwapEdit", {2: (on, "")}, "Copy a part from a donor."),
        ("ExchangeEdit", {1: (out, "b"), 3: (out, "a")}, "Two parts trade places."),
        ("AblateEdit", {2: (out, "0")}, "Set a part to zero."),
        ("ScaleEdit", {2: (out, "×½")}, "Multiply a part by a factor."),
        ("NoiseEdit", {2: ("mgd-noise", "±")}, "Add random noise of a chosen size."),
        ("IdentityEdit", {2: (out, "=")}, "Write a part back unchanged."),
    ]
    for i, (name, cells, note) in enumerate(tiles):
        x, y = xs[i % 3], ys[i // 3]
        d.rect("mgd-plate", x, y, tw, th, 3)
        d.text("mgd-code", x + 12, y + 21, name)
        size, gap = 24, 4
        for k in range(5):
            cls, glyph = cells.get(k, ("mgd-cell", ""))
            cx = x + 12 + k * (size + gap)
            d.rect(cls, cx, y + 31, size, size)
            if glyph:
                glyph_cls = "mgd-glyph mgd-glyph-ink" if cls == "mgd-noise" else "mgd-glyph"
                d.text(glyph_cls, cx + size / 2, y + 47.5, glyph, "middle")
        d.text("mgd-note", x + 12, y + 75, note)
    return d.done()


def result_file_diagram() -> str:
    W, H = 712, 286
    d = Draw(
        W,
        H,
        "The six sections of a result file, in the order to read them: valid says whether "
        "the run can be used at all, checks says what was verified, evidence says what kind "
        "of evidence the run is, stats gives the effect beside its controls, arms records "
        "every edit and its scores, and task, model and env say what was scored on what.",
    )
    fx, fw, top, row = 24, 190, 30, 40
    rows = [
        ("valid", "Can this run be used at all?", "True only when every required check passed."),
        (
            "checks",
            "What was verified?",
            "The edit read back, nothing else moved, the model was restored.",
        ),
        (
            "evidence",
            "What kind of evidence is it?",
            "Items, shams, read-back, and how many independent sources.",
        ),
        (
            "stats",
            "How big is the effect?",
            "Against the untouched model, and against the sham edits.",
        ),
        (
            "arms",
            "What exactly was changed?",
            "Every arm: its edit, the weights it wrote, its scores.",
        ),
        (
            "task  model  env",
            "Is this the same test as another file?",
            "Fingerprints of the items and the weights; library versions.",
        ),
    ]
    d.text("mgd-tag", fx, 18, "RESULT FILE")
    d.rect("mgd-plate", fx, top - 6, fw, len(rows) * row + 4, 3)
    for i, (key, question, note) in enumerate(rows):
        y = top + i * row
        if i:
            d.line("mgd-rule", fx, y - 6, fx + fw, y - 6)
        d.text("mgd-code", fx + 14, y + 18, key)
        d.line("mgd-leader", fx + fw, y + 14, fx + fw + 22, y + 14)
        d.number(i + 1, fx + fw + 34, y + 14)
        d.text("mgd-name", fx + fw + 56, y + 11, question)
        d.text("mgd-note", fx + fw + 56, y + 27, note)
    d.check(fx + 62, top + 17)
    return d.done()


def heads_grid(study: dict) -> str:
    """Every head of a model, one row per layer, marked most-changed or least-changed."""
    n_layers, n_heads = study["n_layers"], study["n_heads_per_layer"]
    marked = {(h["layer"], h["head"]): h["set"] for h in study["head_change"]}
    most = [key for key, kind in marked.items() if kind == "most"]
    least = [key for key, kind in marked.items() if kind == "least"]
    late = sum(1 for layer, _ in most if layer >= n_layers - 3)
    early = sum(1 for layer, _ in least if layer <= 1)
    changes = [h["relative_change"] for h in study["head_change"]]
    W, H = 712, 276
    d = Draw(
        W,
        H,
        f"The {n_layers * n_heads} attention heads of GPT-2, one row per layer. The "
        f"{len(most)} heads the fine-tune changed most are filled; {late} of them are in the "
        f"last three layers. The {len(least)} it changed least are dashed; {early} of them "
        "are in layers 0 and 1.",
    )
    gx, gy, size, pitch = 92, 30, 15, 19
    d.text("mgd-tag", gx, 18, "HEAD 0")
    d.text("mgd-tag", gx + n_heads * pitch - 4, 18, str(n_heads - 1), "end")
    classes = {"most": "mgd-cell mgd-on", "least": "mgd-ghost", "": "mgd-cell"}
    for layer in range(n_layers):
        y = gy + layer * pitch
        d.text("mgd-ref", gx - 12, y + 11.5, f"layer {layer}", "end")
        for head in range(n_heads):
            d.rect(classes[marked[(layer, head)]], gx + head * pitch, y, size, size)
    lx = gx + n_heads * pitch + 44
    rest = n_layers * n_heads - len(most) - len(least)
    legend = [
        ("mgd-cell mgd-on", f"the {len(most)} heads the fine-tune changed most"),
        ("mgd-ghost", f"the {len(least)} it changed least"),
        ("mgd-cell", f"the other {rest}"),
    ]
    for i, (cls, label) in enumerate(legend):
        y = gy + 4 + i * 26
        d.rect(cls, lx, y, size, size)
        d.text("mgd-note", lx + size + 10, y + 11.5, label)
    notes = [
        ("mgd-say", f"{late} of the {len(most)} most-changed heads are in"),
        ("mgd-say", f"layers {n_layers - 3} to {n_layers - 1}."),
        ("mgd-note", f"{early} of the {len(least)} least-changed are in layers 0 and 1."),
        ("mgd-note", f"Every head changed, by {pct(min(changes))} to {pct(max(changes))}"),
        ("mgd-note", "of the size of its weights."),
    ]
    y = gy + 110
    for cls, line in notes:
        d.text(cls, lx, y, line)
        y += 30 if line.endswith(".") and cls == "mgd-say" else 18
    return d.done()


EXPLAINERS = {
    "head-weights": (
        head_weights_diagram,
        "What a part is, in the weights. Some models keep the query, key and value matrices "
        "as one, or store them the other way round; the harness finds the same slices.",
    ),
    "swap": (
        swap_diagram,
        "What a swap does. The donor and the target have the same architecture and size.",
    ),
    "run": (
        run_diagram,
        "One run, given shams and asked to save and reload. Each numbered arm is scored on "
        "the same items.",
    ),
    "controls": (
        controls_diagram,
        "The two kinds of sham edit, on a grid of four layers of eight heads.",
    ),
    "edits": (edits_diagram, "The six edits. Each can be read back from the model and undone."),
    "result-file": (
        result_file_diagram,
        "What a result file holds. Read it from the top: the first line decides whether the "
        "rest is worth reading.",
    ),
}


def diagram(name: str, svg: str, caption: str, min_width: int = 620) -> str:
    return (
        f'<figure class="mg-fig mg-fig--diagram" id="{name}">'
        f'<div class="mg-fig__plot"><div style="min-width:{min_width}px">{svg}</div></div>'
        f"<figcaption>{caption}</figcaption>"
        f"</figure>\n"
    )


# ----------------------------------------------------------------------------- code sample

CODE = """from model_garage.surgery import (
    Experiment, PartRef, SwapEdit, location_shams, noise_shams,
)

# every head of layer 12, copied from the fine-tune into its base
heads = [PartRef.head(layer=12, head=h) for h in range(32)]
swap = SwapEdit(donor, heads, donor_name="MediPhi")

# controls: the same swap elsewhere, and random changes of the same size
shams = location_shams(donor, target, heads, n=20, seed=0)
shams += noise_shams(target, swap, n=4, seed=0)

result = Experiment(
    target, task, name="heads-L12", part="attention_head", operation="swap",
).run(swap, shams=shams, recompile=True)

result.valid  # False if the swap changed nothing, or changed anything else
result.save("results/heads_L12.json")
"""


def code_sample() -> str:
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer

    body = highlight(CODE, PythonLexer(), HtmlFormatter(nowrap=True, classprefix="mgk-"))
    # Pygments 2.19 escapes quotes in element text and 2.21 does not. Both forms render
    # the same, so write the unescaped one: --check then passes whichever version ran.
    body = body.replace("&quot;", '"').replace("&#39;", "'")
    return f'<pre class="mg-code"><code>{body.rstrip()}</code></pre>\n'


# ----------------------------------------------------------------------------- stand-alone copies

# The figures on the site are inline and take their colours from garage.css. A README
# shows an image, which cannot see that stylesheet, so each figure is also written as a
# stand-alone SVG with the colours filled in, once per colour scheme. The rules below
# mirror the .mgc-* and .mgd-* rules in docs/stylesheets/garage.css: change both together.
ASSETS = "@docs/assets/figures/"
SCHEMES = {
    "light": {
        "raised": "#ffffff",
        "surface": "#f2f0ea",
        "border": "#d9d8d4",
        "border2": "#b9b9b8",
        "text": "#171a1f",
        "text2": "#434b57",
        "text3": "#606a78",
        "accent": "#c2410c",
        "accent_ink": "#ffffff",
        "control": "#8a919c",
        "bar": "#5a6370",
    },
    "dark": {
        "raised": "#20242b",
        "surface": "#1b1e24",
        "border": "#373b42",
        "border2": "#585c63",
        "text": "#e9eaec",
        "text2": "#b4b9c2",
        "text3": "#8d94a0",
        "accent": "#f58a4b",
        "accent_ink": "#14161a",
        "control": "#7c8491",
        "bar": "#9aa1ad",
    },
}
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
STYLE = """
svg{{font-family:{sans}}}
.mgc-axis{{stroke:{border2};stroke-width:1}}.mgc-grid{{stroke:{border};stroke-width:1}}
.mgc-tick{{font-family:{mono};font-size:11px;fill:{text3}}}
.mgc-label{{font-size:12.5px;fill:{text2}}}.mgc-value{{font-weight:600;fill:{text}}}
.mgc-control{{fill:{control};stroke:{raised};stroke-width:2;paint-order:stroke}}
.mgc-treatment{{fill:{accent};stroke:{raised};stroke-width:2;paint-order:stroke}}
path.mgc-treatment{{stroke:none}}
.mgc-reference{{fill:{raised};stroke:{text};stroke-width:2}}.mgc-bar{{fill:{bar}}}
.mgc-bracket,.mgc-leader{{fill:none;stroke:{text3};stroke-width:1}}.mgc-hit{{fill:none}}
.mgd-slab{{fill:{surface};stroke:{border2};stroke-width:1}}.mgd-norm{{fill:{border}}}
.mgd-block{{fill:{surface};stroke:{text2};stroke-width:1.2}}
.mgd-frame{{fill:none;stroke:{text};stroke-width:1.4}}
.mgd-cell,.mgd-unit{{fill:{raised};stroke:{text2};stroke-width:1}}
.mgd-kv{{fill:{surface};stroke:{text2};stroke-width:1}}
.mgd-on,.mgd-kv-on{{fill:{accent};stroke:{accent}}}
.mgd-rule{{stroke:{border2};stroke-width:1}}.mgd-rule-on{{stroke:{accent_ink};opacity:.55}}
.mgd-brace{{fill:none;stroke:{text2};stroke-width:1}}
.mgd-leader{{fill:none;stroke:{text3};stroke-width:1}}.mgd-dot{{fill:{text}}}
.mgd-num{{fill:{raised};stroke:{text};stroke-width:1.2}}
.mgd-numt{{font-family:{mono};font-size:11px;font-weight:500;fill:{text}}}
.mgd-name{{font-size:14px;font-weight:500;fill:{text}}}
.mgd-ref{{font-family:{mono};font-size:11.5px;fill:{text3}}}
.mgd-tag{{font-family:{mono};font-size:9.5px;letter-spacing:.08em;fill:{text3}}}
.mgd-mat{{fill:{raised};stroke:{text2};stroke-width:1}}.mgd-band{{fill:{accent}}}
.mgd-sham{{fill:{control};stroke:{control}}}
.mgd-noise{{fill:{control};stroke:{accent};stroke-width:2}}
.mgd-ident{{fill:{raised};stroke:{accent};stroke-width:2}}
.mgd-ghost{{fill:none;stroke:{border2};stroke-width:1;stroke-dasharray:3 2}}
.mgd-plate{{fill:{surface};stroke:{border};stroke-width:1}}
.mgd-arrow{{fill:none;stroke:{text};stroke-width:1.4}}.mgd-arrowhead{{fill:{text}}}
.mgd-check{{fill:none;stroke:{accent};stroke-width:2}}
.mgd-note{{font-size:12px;fill:{text2}}}
.mgd-q{{font-size:12px;font-style:italic;fill:{text3}}}
.mgd-say{{font-size:13px;font-weight:500;fill:{text}}}
.mgd-code{{font-family:{mono};font-size:12px;font-weight:500;fill:{text}}}
.mgd-glyph{{font-family:{mono};font-size:12px;font-weight:500;fill:{text}}}
.mgd-glyph-ink{{fill:{raised}}}
"""


def standalone(svg: str, scheme: str) -> str:
    """The same figure as a self-contained SVG file, on a plate of the scheme's surface."""
    colours = SCHEMES[scheme]
    style = STYLE.format(sans=SANS, mono=MONO, **colours).replace("\n", "")
    head, rest = svg.split(">", 1)
    box = head.split('viewBox="')[1].split('"')[0].split()
    w, h = float(box[2]), float(box[3])
    pad = 16
    head = head.replace(
        f'viewBox="{" ".join(box)}"',
        f'viewBox="{-pad} {-pad} {w + 2 * pad:g} {h + 2 * pad:g}" width="{w + 2 * pad:g}"',
    )
    plate = (
        f'<rect x="{-pad}" y="{-pad}" width="{w + 2 * pad:g}" height="{h + 2 * pad:g}" rx="6" '
        f'fill="{colours["raised"]}" stroke="{colours["border"]}"/>'
    )
    return f"{head}><style>{style}</style>{plate}{rest}\n"


# ----------------------------------------------------------------------------- build


def stand_out_text(n: int) -> str:
    if n == 0:
        return "None stands out"
    return "One stands out" if n == 1 else f"{n} stand out"


# ------------------------------------------------------------------------------- pages
#
# The study pages and the README's results are written as templates in studies/_pages/.
# A number in a template is a placeholder, {{ d.s1.top256 }}, filled from the same values
# as the landing page. A numeral typed into a template stops the build unless the template
# declares it as a fixed fact, with a reason, in its first comment.

PLACEHOLDER = re.compile(r"\{\{\s*d\.([A-Za-z0-9_.]+)\s*(?:\|\s*([A-Za-z]+)\s*)?\}\}")
FIXED_BLOCK = re.compile(r"\A<!-- fixed numbers:\n(.*?)-->\n", re.S)
NUMERAL = re.compile(r"(?<![\w.])[−+-]?\d(?:[\d,]*\d)?(?:\.\d+)?%?(?!\w)")
# Names that contain digits and are not numbers.
NAMES = re.compile(
    r"Phi-3\.5(?:-mini)?(?:-instruct)?|gemma-3-270m(?:-it)?|GPT-2|gpt2(?:-imdb)?|MedQA-USMLE"
)
SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_word(text: str) -> str:
    """'20' -> 'twenty'. For counts that read better as words."""
    n = int(text.replace(",", ""))
    if n < 20:
        return SMALL[n]
    if n < 100:
        return TENS[n // 10 - 2] + ("" if n % 10 == 0 else "-" + SMALL[n % 10])
    raise SystemExit(f"no word for {text}")


FILTERS = {
    "word": number_word,
    "Word": lambda s: number_word(s).capitalize(),
    # for alt text, which is read aloud
    "spoken": lambda s: s.replace(MINUS, "minus ").replace("+", "plus "),
}


def runs_text(numbers: list[int]) -> str:
    """[0, 1, 6, 7, 8] -> '0, 1 and 6 to 8'. A run of three or more is written as a range."""
    runs: list[list[int]] = []
    for n in sorted(numbers):
        if runs and n == runs[-1][-1] + 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    items: list[str] = []
    for run in runs:
        items += [f"{run[0]} to {run[-1]}"] if len(run) >= 3 else [str(n) for n in run]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def fill(template: str, data: dict, name: str) -> str:
    """Replace every placeholder with its value. A missing value stops the build."""

    def value(match: re.Match) -> str:
        node = data
        for key in match.group(1).split("."):
            if not isinstance(node, dict) or key not in node:
                raise SystemExit(f"{name}: no value d.{match.group(1)}")
            node = node[key]
        if not isinstance(node, str):
            raise SystemExit(f"{name}: d.{match.group(1)} is not text")
        if match.group(2) is None:
            return node
        if match.group(2) not in FILTERS:
            raise SystemExit(f"{name}: no filter {match.group(2)}")
        return FILTERS[match.group(2)](node)

    return PLACEHOLDER.sub(value, template)


def typed_numerals(template: str) -> list[str]:
    """The numerals a template states in its own text, outside placeholders and code."""
    t = re.sub(r"<!--.*?-->", " ", template, flags=re.S)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"^--8<--.*$", " ", t, flags=re.M)
    t = re.sub(r"^\s*\d+\. ", " ", t, flags=re.M)  # the numbers of a numbered list
    t = re.sub(r"`[^`\n]*`", " ", t)
    t = re.sub(r"\]\([^)]*\)", "]", t)
    t = re.sub(r'<img\b[^>]*\balt="([^"]*)"[^>]*>', r" \1 ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = PLACEHOLDER.sub(" ", t)
    t = NAMES.sub(" ", t)
    return NUMERAL.findall(t)


def render_page(name: str, data: dict) -> str:
    """One template, filled, after checking that it types no number it has not declared."""
    template = (PAGES / name).read_text()
    fixed: dict[str, str] = {}
    block = FIXED_BLOCK.match(template)
    if block:
        template = template[block.end() :]
        for line in block.group(1).strip().splitlines():
            tokens, sep, reason = line.partition(" = ")
            if not sep or not reason.strip():
                raise SystemExit(f"{name}: a fixed number needs a reason: {line!r}")
            for token in tokens.split(";"):
                fixed[token.strip()] = reason.strip()
    typed = typed_numerals(template)
    undeclared = sorted({n for n in typed if n not in fixed})
    if undeclared:
        raise SystemExit(
            f"studies/_pages/{name} types {', '.join(undeclared)}: use a placeholder, or "
            "declare a fixed fact with its reason in the first comment"
        )
    unused = sorted(set(fixed) - set(typed))
    if unused:
        raise SystemExit(f"studies/_pages/{name} declares {', '.join(unused)} and does not use it")
    return fill(template, data, name)


GENERATED = (
    "\n<!-- GENERATED from studies/_pages/{name} by scripts/build_site_figures.py. "
    "Edit that file. -->\n"
)
STUDY_PAGES = (
    "index.md",
    "phi35-mediphi-head-swap.md",
    "gemma-270m-layer9-swaps.md",
    "gpt2-imdb-head-swap.md",
    "gpt2-imdb-skill-swap.md",
)
README_START = (
    "<!-- results:start (generated from studies/_pages/readme-results.md by "
    "scripts/build_site_figures.py; edit that file) -->\n"
)
README_END = "<!-- results:end -->\n"


def render_pages(data: dict) -> dict[str, str]:
    out = {}
    for name in STUDY_PAGES:
        out[f"@docs/studies/{name}"] = render_page(name, data) + GENERATED.format(name=name)
    readme = (ROOT / "README.md").read_text()
    if readme.count(README_START) != 1 or readme.count(README_END) != 1:
        raise SystemExit("README.md has lost the markers around its results")
    head, rest = readme.split(README_START)
    tail = rest.split(README_END)[1]
    out["@README.md"] = (
        head + README_START + render_page("readme-results.md", data) + README_END + tail
    )
    return out


def build() -> dict[str, str]:
    s1 = load("phi35-mediphi-head-swap/data/analysis.json")
    s2 = load("gemma-270m-layer9-swaps/data/summary.json")
    models = load("selfcheck/data/models.json")["models"]
    parts_s1 = s1["parts"]
    out: dict[str, str] = {}

    # --- figure: most-changed heads against random sets
    hs = s1["head_sets"]["256"]
    rnd = s1["random_sets_256"]
    svg = strip_plot(
        controls=rnd,
        control_tips=[
            (pct(v), f"Random set of 256 heads, number {i + 1} of {len(rnd)}")
            for i, v in enumerate(rnd)
        ],
        highlights=[
            {
                "value": hs["most_changed"],
                "kind": "treatment",
                "label": "256 most-changed heads",
                "value_text": pct(hs["most_changed"]),
                "tip_value": pct(hs["most_changed"]),
                "tip_label": (
                    f"The 256 heads the fine-tune changed most, 95% CI "
                    f"{pct(hs['most_changed_ci95'][0])} to {pct(hs['most_changed_ci95'][1])}"
                ),
            },
            {
                "value": hs["least_changed"],
                "kind": "reference",
                "r": 5.5,
                "label": "256 least-changed heads",
                "value_text": pct(hs["least_changed"]),
                "tip_value": pct(hs["least_changed"]),
                "tip_label": "The 256 heads the fine-tune changed least",
            },
        ],
        domain=(0.0, 0.5),
        ticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
        tick_fmt=lambda t: f"{int(round(t * 100))}%",
        cloud_label=f"{len(rnd)} random sets of 256 heads: {pct(min(rnd))} to {pct(max(rnd))}",
        title="Share of the gap to the fine-tune closed by sets of 256 heads",
    )
    rows = [["256 most-changed heads", pct(hs["most_changed"])]]
    rows += [[f"Random set {i + 1}", pct(v)] for i, v in enumerate(rnd)]
    rows += [["256 least-changed heads", pct(hs["least_changed"])]]
    svgs = {"head-sets": svg}
    out["figures/fig_head_sets.html"] = figure(
        "fig-head-sets",
        svg,
        "Share of the gap between Phi-3.5-mini and its fine-tune MediPhi that is closed by "
        "copying 256 of the fine-tune's 1,024 attention heads into the base. "
        f"{s1['n_items']} medical questions from three sources.",
        table(["Heads copied", "Share of the gap closed"], rows),
    )

    # --- figure: layer profile
    lp = s1["layer_profile"]
    svgs["layers"] = layer_chart(lp, "Share of the gap closed by the 32 heads of each layer")
    out["figures/fig_layers.html"] = figure(
        "fig-layers",
        svgs["layers"],
        "Share of the same gap closed by copying the 32 heads of one layer at a time. "
        "The highlighted layer is the only one that stands out from the other 31 at p ≤ 0.05.",
        table(
            ["Layer", "Share", "95% CI", "p against the other layers"],
            [
                [
                    str(p["layer"]),
                    pct(p["share"]),
                    f"{pct(p['ci95'][0])} to {pct(p['ci95'][1])}",
                    pval(p["p_vs_other_layers"]),
                ]
                for p in lp
            ],
        ),
    )

    # --- figure: a swap inside the range of its shams
    mlp = s2["parts"]["mlp_block"]["by_source"]["arc_easy"]
    shams = mlp["sham_effects"]
    svg = strip_plot(
        controls=shams,
        control_tips=[
            (signed(v), f"Sham edit {i + 1} of {len(shams)}") for i, v in enumerate(shams)
        ],
        highlights=[
            {
                "value": mlp["effect"],
                "kind": "treatment",
                "label": "The swap",
                "value_text": signed(mlp["effect"]),
                "tip_value": signed(mlp["effect"]),
                "tip_label": (
                    f"The fine-tune's layer-9 MLP block copied into the base, 95% CI "
                    f"{signed(mlp['ci95'][0])} to {signed(mlp['ci95'][1])}"
                ),
            }
        ],
        domain=(-0.15, 0.08),
        ticks=[-0.15, -0.10, -0.05, 0.0, 0.05],
        tick_fmt=lambda t: signed(t, 2) if abs(t) > 1e-9 else "0",
        cloud_label=f"{len(shams)} sham edits: {signed(min(shams))} to {signed(max(shams))}",
        zero_label="no change",
        title="Effect of one MLP swap against the same edit made at random",
    )
    svgs["sham-cloud"] = svg
    out["figures/fig_sham_cloud.html"] = figure(
        "fig-sham-cloud",
        svg,
        "Change in score when the layer-9 MLP block of gemma-3-270m-it is copied into "
        f"gemma-3-270m, on {mlp['n_items']} ARC-Easy questions. Grey: the same kind of edit "
        "at other layers, and random changes of the same size at layer 9.",
        table(
            ["Edit", "Change in score"],
            [["The swap (layer 9)", signed(mlp["effect"])]]
            + [[f"Sham edit {i + 1}", signed(v)] for i, v in enumerate(shams)],
        ),
    )

    # --- the second pair: the same test, both pairs on one axis
    s3 = load("gpt2-imdb-head-swap/data/analysis.json")
    hs3 = s3["head_sets"]["36"]
    rnd3 = s3["random_sets"]["36"]
    p3 = s3["parts"]
    svg = strip_rows(
        rows=[
            {
                "name": "Phi-3.5-mini \u2190 MediPhi",
                "note": f"{hs['k']} of 1,024 heads",
                "controls": rnd,
                "control_tips": [
                    (pct(v), f"Random set of 256 heads, number {i + 1} of {len(rnd)}")
                    for i, v in enumerate(rnd)
                ],
                "cloud_label": (
                    f"{len(rnd)} random sets of 256 heads: {pct(min(rnd))} to {pct(max(rnd))}"
                ),
                "highlight": {
                    "value": hs["most_changed"],
                    "label": "256 most-changed heads",
                    "value_text": pct(hs["most_changed"]),
                    "tip_value": pct(hs["most_changed"]),
                    "tip_label": (
                        "Phi-3.5-mini: the 256 heads MediPhi changed most, 95% CI "
                        f"{pct(hs['most_changed_ci95'][0])} to {pct(hs['most_changed_ci95'][1])}"
                    ),
                },
            },
            {
                "name": "GPT-2 \u2190 gpt2-imdb",
                "note": f"{hs3['k']} of {s3['n_heads']} heads",
                "controls": rnd3,
                "control_tips": [
                    (pct(v), f"Random set of 36 heads, number {i + 1} of {len(rnd3)}")
                    for i, v in enumerate(rnd3)
                ],
                "cloud_label": (
                    f"{len(rnd3)} random sets of 36 heads: {pct(min(rnd3))} to {pct(max(rnd3))}"
                ),
                "highlight": {
                    "value": hs3["most_changed"],
                    "label": "36 most-changed heads",
                    "value_text": pct(hs3["most_changed"]),
                    "tip_value": pct(hs3["most_changed"]),
                    "tip_label": (
                        "GPT-2: the 36 heads gpt2-imdb changed most, 95% CI "
                        f"{pct(hs3['most_changed_ci95'][0])} to "
                        f"{pct(hs3['most_changed_ci95'][1])}"
                    ),
                },
            },
        ],
        domain=(-0.10, 0.50),
        ticks=[-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5],
        tick_fmt=lambda t: pct(t, 0),
        title=(
            "Share of the gap to the fine-tune closed by the most-changed quarter of the "
            "heads, against random quarters, in two pairs of models"
        ),
    )
    svgs["two-pairs"] = svg
    rows = [["Phi-3.5-mini: 256 most-changed heads", pct(hs["most_changed"])]]
    rows += [[f"Phi-3.5-mini: random set {i + 1}", pct(v)] for i, v in enumerate(rnd)]
    rows += [["GPT-2: 36 most-changed heads", pct(hs3["most_changed"])]]
    rows += [[f"GPT-2: random set {i + 1}", pct(v)] for i, v in enumerate(rnd3)]
    out["figures/fig_two_pairs.html"] = figure(
        "fig-two-pairs",
        svg,
        "Share of the gap between a base model and its fine-tune that is closed by copying a "
        "quarter of the fine-tune's attention heads into the base. Orange: the heads the "
        "fine-tune changed most. Grey: random sets of the same size. Each row is one pair of "
        "models and its own gap.",
        table(["Heads copied", "Share of the gap closed"], rows),
    )

    # --- figure: which kind of part closes the gap, in each pair
    kinds = [
        ("attn_all", "All attention heads", True),
        ("mlp_all", "All MLP blocks", False),
        ("ends", "Embedding and output head", False),
    ]
    panels = []
    for name, note, study, model in (
        ("Phi-3.5-mini \u2190 MediPhi", "", s1, "Phi-3.5-mini"),
        ("GPT-2 \u2190 gpt2-imdb", "", s3, "GPT-2"),
    ):
        panels.append(
            {
                "name": name,
                "note": note,
                "rows": [
                    {
                        "label": label,
                        "value": study["parts"][key]["share"],
                        "value_text": pct(study["parts"][key]["share"]),
                        "emphasis": emphasis,
                        "tip_label": (
                            f"{model}, {label[0].lower()}{label[1:]}, 95% CI "
                            f"{pct(study['parts'][key]['ci95'][0])} to "
                            f"{pct(study['parts'][key]['ci95'][1])}"
                        ),
                    }
                    for key, label, emphasis in kinds
                ],
            }
        )
    svg = part_bars(panels, "Share of the gap closed by each kind of part, in two pairs of models")
    svgs["part-shares"] = svg
    out["figures/fig_part_shares.html"] = figure(
        "fig-part-shares",
        svg,
        "Share of each pair's gap closed by copying one kind of part from the fine-tune. "
        "The shares of a pair can sum to more than 100%: the parts overlap. \u201cEmbedding "
        "and output head\u201d includes the final norm.",
        table(
            ["Parts copied", "Phi-3.5-mini \u2190 MediPhi", "GPT-2 \u2190 gpt2-imdb"],
            [
                [label, pct(s1["parts"][key]["share"]), pct(p3[key]["share"])]
                for key, label, _ in kinds
            ],
        ),
    )

    # --- figure: the second pair's layer profile
    lp3 = s3["layer_profile"]
    far3 = min(lp3, key=lambda p: p["p_vs_other_layers"])
    if sum(p["p_vs_other_layers"] == far3["p_vs_other_layers"] for p in lp3) != 1:
        raise SystemExit("gpt2 layer profile: more than one layer is furthest from the rest")
    if far3["share"] >= 0:
        raise SystemExit("gpt2 layer profile: the caption says the furthest layer moves away")
    svgs["layers-gpt2"] = layer_chart(
        lp3,
        "Share of the gap closed by the 12 heads of each layer of GPT-2",
        lo=-0.16,
        hi=0.10,
        ticks=(-0.10, -0.05, 0.0, 0.05),
        label_lowest=True,
    )
    out["figures/fig_layers_gpt2.html"] = figure(
        "fig-layers-gpt2",
        svgs["layers-gpt2"],
        "Share of the gap closed by copying the 12 heads of one layer of gpt2-imdb into GPT-2. "
        f"Layer {far3['layer']} is the furthest from the rest, and it moves the base away from "
        "the fine-tune. With the other 11 layers as shams the smallest possible p is "
        f"{pval(1 / len(lp3))}, so no layer can be shown to stand out.",
        table(
            ["Layer", "Share", "95% CI", "p against the other layers"],
            [
                [
                    str(p["layer"]),
                    pct(p["share"]),
                    f"{pct(p['ci95'][0])} to {pct(p['ci95'][1])}",
                    pval(p["p_vs_other_layers"]),
                ]
                for p in lp3
            ],
        ),
    )

    # --- figure: which heads the fine-tune changed most
    svgs["heads-grid"] = heads_grid(s3).strip()
    by_layer = []
    for layer in range(s3["n_layers"]):
        row = [h for h in s3["head_change"] if h["layer"] == layer]
        by_layer.append(
            [
                str(layer),
                str(sum(1 for h in row if h["set"] == "most")),
                str(sum(1 for h in row if h["set"] == "least")),
                pct(sum(h["relative_change"] for h in row) / len(row), 2),
            ]
        )
    out["figures/fig_heads_grid.html"] = figure(
        "fig-heads-grid",
        svgs["heads-grid"],
        "Which heads of GPT-2 its fine-tune changed most and least, by the relative change of "
        "each head's weights. The ranking uses the weights alone.",
        table(
            ["Layer", "Among the 36 most changed", "Among the 36 least changed", "Mean change"],
            by_layer,
        ),
        min_width=620,
    )

    # --- tables of the second study, as Markdown
    src3 = s3["sources"]
    src_names = {"imdb": "IMDB", "rotten_tomatoes": "Rotten Tomatoes", "yelp": "Yelp"}
    out["tables/gpt2_head_sets.md"] = md_table(
        [
            "Heads copied from gpt2-imdb",
            "Share of the gap",
            "20 random sets of the same size",
            "Random sets that reach as far",
            "p against its shams, by source",
        ],
        [
            [
                f"{k} most changed" if k != "36" else "**36 most changed**",
                pct(row["most_changed"])
                if k != "36"
                else f"**{pct(row['most_changed'])}** (95% CI "
                f"{pct(row['most_changed_ci95'][0])} to {pct(row['most_changed_ci95'][1])})",
                f"{pct(row['random_min'])} to {pct(row['random_max'])}",
                f"{row['random_sets_above_most_changed']} of {row['random_draws']}",
                ", ".join(pval(row["most_changed_p_by_source"][g]) for g in src3),
            ]
            for k, row in s3["head_sets"].items()
        ]
        + [
            [
                "36 least changed",
                pct(hs3["least_changed"]),
                "the same 20 sets",
                f"{hs3['random_draws'] - hs3['random_sets_below_least_changed']} of "
                f"{hs3['random_draws']}",
                "",
            ]
        ],
    )
    part_rows = [
        ("full", "Every weight"),
        ("layers_all", "All 12 layers"),
        ("mlp_all", "All 12 MLP blocks"),
        ("ends", "Embedding, output head, final norm"),
        ("attn_all", "All 144 heads"),
    ]
    out["tables/gpt2_parts.md"] = md_table(
        ["Parts copied from gpt2-imdb", "Share of the gap", "95% CI"]
        + [src_names[g] for g in src3],
        [
            [
                label,
                "100%" if key == "full" else pct(p3[key]["share"]),
                "by construction"
                if key == "full"
                else f"{pct(p3[key]['ci95'][0])} to {pct(p3[key]['ci95'][1])}",
            ]
            + ["100%" if key == "full" else pct(p3[key]["by_source"][g]) for g in src3]
            for key, label in part_rows
        ],
    )
    t3 = s3["text"]
    text_rows = part_rows + [("top_k36", "The 36 most-changed heads")]
    out["tables/gpt2_text.md"] = md_table(
        ["Parts copied from gpt2-imdb"] + [src_names[g] for g in src3],
        [
            [label] + [signed(t3["parts"][key]["effect_by_source"][g]) for g in src3]
            for key, label in text_rows
        ],
    )
    two = [
        ("Models", "Phi-3.5-mini, 3.8B", "GPT-2, 124M"),
        ("Heads", "32 layers of 32", "12 layers of 12"),
        ("Fine-tune", "MediPhi", "gpt2-imdb"),
        ("Items", f"{s1['n_items']} medical questions", f"{s3['n_items']} review openings"),
        (
            "Gap between the two models, nats per token",
            f"{s1['gap_nats_per_token']:.3f}",
            f"{s3['gap_nats_per_token']:.3f}",
        ),
        ("All heads", pct(parts_s1["attn_all"]["share"]), pct(p3["attn_all"]["share"])),
        ("All MLP blocks", pct(parts_s1["mlp_all"]["share"]), pct(p3["mlp_all"]["share"])),
        (
            "Embedding, output head, final norm",
            pct(parts_s1["ends"]["share"]),
            pct(p3["ends"]["share"]),
        ),
        (
            "**Most-changed quarter of the heads**",
            f"**{pct(hs['most_changed'])}**",
            f"**{pct(hs3['most_changed'])}**",
        ),
        (
            "20 random quarters",
            f"{pct(hs['random_min'])} to {pct(hs['random_max'])}",
            f"{pct(hs3['random_min'])} to {pct(hs3['random_max'])}",
        ),
        (
            "Random quarters that reach as far",
            f"{sum(1 for v in rnd if v >= hs['most_changed'])} of {len(rnd)}",
            f"{hs3['random_sets_above_most_changed']} of {hs3['random_draws']}",
        ),
        (
            "p against its shams, in each of three sources",
            ", ".join(pval(v) for v in hs["most_changed_p_by_source"].values()),
            ", ".join(pval(hs3["most_changed_p_by_source"][g]) for g in src3),
        ),
        ("Least-changed quarter", pct(hs["least_changed"]), pct(hs3["least_changed"])),
    ]
    out["tables/two_pairs.md"] = md_table(
        ["", "First pair", "Second pair"], [list(row) for row in two]
    )

    # --- the fourth study: which parts carry a skill (GPT-2 and gpt2-imdb, real review text)
    s4 = load("gpt2-imdb-skill-swap/data/analysis.json")
    t4, b4 = s4["text"], s4["behaviour"]
    skill, controls4 = s4["skill_sources"], s4["control_sources"]
    k4 = str(s4["main_set"])
    names4 = {
        "rotten_tomatoes": "Rotten Tomatoes",
        "usenet": "Usenet",
        "amazon_film": "Amazon",
        "imdb": "IMDB",
        "yelp": "Yelp",
    }
    if t4["rules"]["rule_0_skill_exists"]["sources"] != skill:
        raise SystemExit("skill study: the pages say the fine-tune is better in every skill source")
    rule2 = t4["rules"]["rule_2_most_changed_neurons"]
    rule3 = b4["rules"]["rule_3_most_changed_neurons_behaviour"]
    kind_rules = {k: t4["rules"][f"rule_1_{k}"] for k in ("mlp_all", "attn_all", "ends")}
    verdicts = (
        rule2["holds"],
        rule3["holds"],
        kind_rules["mlp_all"]["holds"],
        kind_rules["attn_all"]["holds"],
        kind_rules["ends"]["holds"],
    )
    if verdicts != (True, False, True, True, False) or not s4["all_valid"]:
        raise SystemExit("skill study: the pages state other verdicts than the data holds")
    sets4 = {"text": t4["neuron_sets"][k4], "behaviour": b4["neuron_sets"][k4]}
    n_sets = sets4["text"]["random"]["draws"]
    rows = []
    for key, name, note in (
        ("text", "Real review text", "the skill"),
        ("behaviour", "The fine-tune's own continuations", "the measure of the head-swap studies"),
    ):
        row, top = sets4[key], sets4[key]["most_changed"]
        rows.append(
            {
                "name": name,
                "note": note,
                "controls": row["random_shares"],
                "control_tips": [
                    (
                        pct(v),
                        f"{name}: random set of {int(k4):,} neurons, number {i + 1} of {n_sets}",
                    )
                    for i, v in enumerate(row["random_shares"])
                ],
                "cloud_label": (
                    f"{n_sets} random sets of {int(k4):,} neurons: "
                    f"{pct(row['random']['min'])} to {pct(row['random']['max'])}"
                ),
                "highlight": {
                    "value": top["share"],
                    "label": f"{int(k4):,} most-changed neurons",
                    "value_text": pct(top["share"]),
                    "tip_value": pct(top["share"]),
                    "tip_label": (
                        f"{name}: the {int(k4):,} neurons gpt2-imdb changed most, 95% CI "
                        f"{pct(top['ci95'][0])} to {pct(top['ci95'][1])}"
                    ),
                },
            }
        )
    svgs["skill-neurons"] = strip_rows(
        rows=rows,
        domain=(0.10, 0.40),
        ticks=[0.1, 0.2, 0.3, 0.4],
        tick_fmt=lambda t: pct(t, 0),
        title=(
            "Share of the fine-tune's effect that comes with the most-changed quarter of its "
            "MLP neurons, against random quarters, on two measures"
        ),
    )
    data_rows = []
    for key, name in (("text", "Real review text"), ("behaviour", "Own continuations")):
        row = sets4[key]
        data_rows.append(
            [f"{name}: {int(k4):,} most-changed neurons", pct(row["most_changed"]["share"])]
        )
        data_rows += [
            [f"{name}: random set {i + 1}", pct(v)] for i, v in enumerate(row["random_shares"])
        ]
    out["figures/fig_skill_neurons.html"] = figure(
        "fig-skill-neurons",
        svgs["skill-neurons"],
        "Share of the fine-tune's effect that comes with a quarter of its MLP neurons, copied "
        "into the base. Orange: the neurons the fine-tune changed most. Grey: random sets of "
        "the same size. Top: scored on the real text of film reviews the fine-tune did not "
        "train on. Bottom: scored on the fine-tune's own continuations. Both are pooled over "
        "the three sources of unseen film reviews.",
        table(["Neurons copied", "Share of the full swap's effect"], data_rows),
    )

    kinds4 = [
        ("mlp_all", "All MLP blocks"),
        ("attn_all", "All attention heads"),
        ("ends", "Embedding and output head"),
    ]
    panels = [
        {
            "name": name,
            "note": "",
            "rows": [
                {
                    "label": label,
                    "value": m["parts"][key]["share"],
                    "value_text": pct(m["parts"][key]["share"]),
                    "emphasis": False,
                    "tip_label": (
                        f"{name}, {label[0].lower()}{label[1:]}, 95% CI "
                        f"{pct(m['parts'][key]['ci95'][0])} to {pct(m['parts'][key]['ci95'][1])}"
                    ),
                }
                for key, label in kinds4
            ],
        }
        for name, m in (("Real review text", t4), ("The fine-tune's own continuations", b4))
    ]
    svgs["skill-kinds"] = part_bars(
        panels, "Share of the fine-tune's effect that comes with each kind of part, on two measures"
    )
    out["figures/fig_skill_kinds.html"] = figure(
        "fig-skill-kinds",
        svgs["skill-kinds"],
        "Share of the fine-tune's effect that comes with one kind of part, on the two "
        "measures, pooled over the three sources of unseen film reviews. The shares of a "
        "measure can sum to more than 100%: the parts overlap. \u201cEmbedding and output "
        "head\u201d includes the final norm.",
        table(
            ["Parts copied", "Real review text", "The fine-tune's own continuations"],
            [
                [label, pct(t4["parts"][key]["share"]), pct(b4["parts"][key]["share"])]
                for key, label in kinds4
            ],
        ),
    )

    def ci_text(ci: list[float], fmt=pct) -> str:
        return f"{fmt(ci[0])} to {fmt(ci[1])}"

    full4 = t4["full_swap"]
    out["tables/skill_sources.md"] = md_table(
        ["Source of reviews", "Base", "Fine-tune", "Difference", "95% CI", "p"],
        [
            [
                f"**{names4[g]}**" if g in skill else f"{names4[g]} (control)",
                signed(full4[g]["base_mean"]),
                signed(full4[g]["fine_tune_mean"]),
                f"**{signed(full4[g]['effect'])}**" if g in skill else signed(full4[g]["effect"]),
                ci_text(full4[g]["ci95"], signed),
                pval(full4[g]["p_permutation"]),
            ]
            for g in t4["sources"]
        ],
    )

    def sham_range(name: str) -> str:
        lows = [t4["parts"][name]["harness"][g]["sham_effects"]["min"] for g in skill]
        highs = [t4["parts"][name]["harness"][g]["sham_effects"]["max"] for g in skill]
        return f"{signed(min(lows))} to {signed(max(highs))}"

    kind_labels = (
        ("mlp_all", "All 12 MLP blocks"),
        ("attn_all", "All 144 heads"),
        ("ends", "Embedding, output head, final norm"),
    )
    out["tables/skill_kinds.md"] = md_table(
        ["Parts copied from gpt2-imdb", "Share of the gain", "95% CI"] + [names4[g] for g in skill],
        [
            [label, pct(t4["parts"][key]["share"]), ci_text(t4["parts"][key]["ci95"])]
            + [pct(t4["parts"][key]["by_source"][g]["share"]) for g in skill]
            for key, label in kind_labels
        ],
    )
    out["tables/skill_kinds_test.md"] = md_table(
        [
            "Parts copied from gpt2-imdb",
            "Effect in the three sources",
            "24 random changes of the same size",
            "p in each source",
            "Rule",
        ],
        [
            [
                label,
                ", ".join(signed(kind_rules[key]["by_source"][g]["effect"]) for g in skill),
                sham_range(key),
                ", ".join(pval(kind_rules[key]["by_source"][g]["p_vs_shams"]) for g in skill),
                "**holds**" if kind_rules[key]["holds"] else "does not hold",
            ]
            for key, label in kind_labels
        ],
    )

    def set_rows(m: dict, sources: list[str]) -> list[list[str]]:
        rows = []
        for k, row in m["neuron_sets"].items():
            top, main = row["most_changed"], k == k4
            rows.append(
                [
                    f"**{int(k):,} most changed**" if main else f"{int(k):,} most changed",
                    f"**{pct(top['share'])}** (95% CI {ci_text(top['ci95'])})"
                    if main
                    else pct(top["share"]),
                    f"{pct(row['random']['min'])} to {pct(row['random']['max'])}",
                    f"{top['random_sets_at_or_above']} of {row['random']['draws']}",
                    ", ".join(pval(top["p_vs_shams_by_source"][g]) for g in sources),
                ]
            )
        row, lm = m["neuron_sets"][k4], m["layer_matched"]
        rows.append(
            [
                f"{int(k4):,} most changed, against sets matched by layer",
                pct(lm["most_changed"]),
                f"{pct(lm['matched']['min'])} to {pct(lm['matched']['max'])}",
                f"{lm['matched_sets_at_or_above']} of {lm['matched']['draws']}",
                ", ".join(pval(lm["p_vs_matched_by_source"][g]) for g in sources),
            ]
        )
        low = row["least_changed"]
        rows.append(
            [
                f"{int(k4):,} least changed",
                pct(low["share"]),
                "the same 24 sets",
                f"{row['random']['draws'] - low['random_sets_at_or_below']} of "
                f"{row['random']['draws']}",
                "",
            ]
        )
        return rows

    set_headers = [
        "Neurons copied from gpt2-imdb",
        "Share of the full swap's effect",
        "24 random sets of the same size",
        "Random sets that reach as far",
    ]
    out["tables/skill_neuron_sets.md"] = md_table(
        set_headers + ["p against its shams, in the three sources"], set_rows(t4, skill)
    )
    out["tables/skill_neuron_sets_behaviour.md"] = md_table(
        set_headers + ["p against its shams, in the five sources"], set_rows(b4, b4["sources"])
    )
    out["tables/skill_controls.md"] = md_table(
        ["Parts copied from gpt2-imdb"] + [names4[g] for g in controls4],
        [
            [label] + [pct(t4["parts"][key]["by_source"][g]["share"]) for g in controls4]
            for key, label in (
                ("mlp_all", "All 12 MLP blocks"),
                ("attn_all", "All 144 heads"),
                ("ends", "Embedding, output head, final norm"),
                (f"ntop_k{k4}", f"The {int(k4):,} most-changed neurons"),
            )
        ]
        + [
            [f"24 random sets of {int(k4):,} neurons"]
            + [
                f"{pct(sets4['text']['random_by_source'][g]['min'])} to "
                f"{pct(sets4['text']['random_by_source'][g]['max'])}"
                for g in controls4
            ]
        ],
    )
    # A block stands out only if it does in every skill source; with 11 shams none can.
    lp4 = [
        {
            "layer": r["layer"],
            "share": r["share"],
            "ci95": r["ci95"],
            "p_vs_other_layers": max(r["p_vs_other_layers"][g] for g in skill),
            "tip": f"MLP block of layer {r['layer']}, 95% CI {ci_text(r['ci95'])}",
        }
        for r in t4["layer_profile"]
    ]
    if any(r["p_vs_other_layers"] <= 0.05 for r in lp4):
        raise SystemExit("skill study: the caption says no MLP block stands out")
    out["figures/fig_skill_layers.html"] = figure(
        "fig-skill-layers",
        layer_chart(
            lp4,
            "Share of the fine-tune's gain that comes with the MLP block of each layer",
            lo=0.0,
            hi=0.16,
            ticks=(0.0, 0.05, 0.10, 0.15),
        ),
        "Share of the fine-tune's gain on unseen film reviews that comes with one MLP block "
        "of gpt2-imdb, copied into GPT-2. With the other 11 blocks as shams the smallest "
        f"possible p is {pval(1 / len(lp4))}, so no block can be shown to stand out.",
        table(
            ["Layer", "Share of the gain", "95% CI"],
            [[str(r["layer"]), pct(r["share"]), ci_text(r["ci95"])] for r in lp4],
        ),
    )

    out["figures/parts_diagram.html"] = parts_diagram()
    out["figures/code_sample.html"] = code_sample()
    svgs["parts"] = out["figures/parts_diagram.html"].strip()
    out["figures/diagram_parts.html"] = diagram(
        "fig-parts",
        out["figures/parts_diagram.html"],
        "The parts of a model, drawn for one layer of Phi-3.5-mini. Each is named in one "
        "line of code.",
        min_width=420,
    )
    for name, (draw, caption) in EXPLAINERS.items():
        svg = draw()
        out[f"figures/diagram_{name.replace('-', '_')}.html"] = diagram(f"fig-{name}", svg, caption)
        svgs[name] = svg.strip()
    for name, body in svgs.items():
        for scheme in SCHEMES:
            out[f"{ASSETS}{name}-{scheme}.svg"] = standalone(body, scheme)

    # --- numbers used in the page copy, all as ready-made strings
    parts = s1["parts"]
    layouts = sorted({m["layout"]["style"] for m in models})
    swaps = []
    labels = {
        "attention_layer": "Attention layer",
        "mlp_block": "MLP block",
        "layer": "Whole layer",
        "attention_head": "One attention head",
        "output_head": "Output head",
    }
    for key, label in labels.items():
        row = {"part": label, "n_shams": str(s2["parts"][key]["n_shams"])}
        for src in ("arc_easy", "hellaswag"):
            v = s2["parts"][key]["by_source"][src]
            row[src] = {
                "effect": signed(v["effect"]),
                "p_base": pval(v["p_vs_baseline"]),
                "p_shams": pval(v["p_vs_shams"]),
                "looks_significant": v["p_vs_baseline"] <= 0.05,
                "stands_out": v["p_vs_shams"] <= 0.05,
            }
        swaps.append(row)
    s2_items = sum(v["n_items"] for v in s2["parts"]["mlp_block"]["by_source"].values())
    n_shams = [part["n_shams"] for part in s2["parts"].values()]

    # The first study's page. Each statement the page makes in words is checked here.
    if not s1["all_valid"] or s1["full_swap_reproduces_donor_within"] != 0.0:
        raise SystemExit("the first study's page says every edit is valid and the full swap exact")
    phi = next(m for m in models if m["model"] == s1["target"])["layout"]
    noise1 = s1["noise_arms"]
    # A layer carries part of the change when its interval is above zero.
    carry = [p for p in lp if p["ci95"][0] > 0]
    level = [p for p in lp if p["ci95"][0] <= 0 <= p["ci95"][1]]
    if len(carry) + len(level) != len(lp):
        raise SystemExit("the first study's page has no words for a layer below zero")
    standout = [p for p in lp if p["p_vs_other_layers"] <= 0.05]
    if len(standout) != 1:
        raise SystemExit("the first study's page names one layer that stands out")
    standout_by_source = s1["layer_p_vs_other_layers_by_source"][str(standout[0]["layer"])]
    noise_attn = {signed(e) for e in noise1["attn_all"]["effects"]}
    if len(noise_attn) != 1:
        raise SystemExit("the first study's page gives one value for the noise edits at all heads")
    heads_mlp = [parts[k]["share"] for k in ("attn_all", "mlp_all")]
    if any(abs(v - 0.70) > 0.05 for v in heads_mlp):
        raise SystemExit("the first study's page says heads and MLP blocks each close about 70%")

    def head_set(k: str) -> dict:
        h = s1["head_sets"][k]
        return {
            "top": pct(h["most_changed"]),
            "rand_min": pct(h["random_min"]),
            "rand_max": pct(h["random_max"]),
            "rand_n": str(h["random_draws"]),
            "p": pval(h["most_changed_p_vs_random"]),
        }

    s1_page = {
        "n_layers": str(phi["n_layers"]),
        "heads_per_layer": str(phi["n_heads"]),
        "n_heads": f"{phi['n_layers'] * phi['n_heads']:,}",
        "head_change_min": pct(s1["head_change"]["smallest"]),
        "head_change_max": pct(s1["head_change"]["largest"]),
        "base_mean": signed(s1["baseline_mean"]),
        "donor_mean": signed(s1["donor_mean"]),
        "top256_lo": pct(hs["most_changed_ci95"][0]),
        "top256_hi": pct(hs["most_changed_ci95"][1]),
        "k128": head_set("128"),
        "k512": head_set("512"),
        "noise256_n": str(noise1["top_k256"]["n"]),
        "controls256_n": str(hs["random_draws"] + noise1["top_k256"]["n"]),
        "layers_carry": runs_text([p["layer"] for p in carry]),
        "layers_flat": runs_text([p["layer"] for p in level]),
        "flat_points": str(math.ceil(max(abs(p["share"]) for p in level) * 100)),
        "standout_layer": str(standout[0]["layer"]),
        "standout_p": f"{standout[0]['p_vs_other_layers']:.2f}",
        "standout_p_sources": (
            ", ".join(f"{standout_by_source[g]:.2f}" for g in s1["sources"][:-1])
            + f" and {standout_by_source[s1['sources'][-1]]:.2f}"
        ),
        "other_layers": str(len(lp) - 1),
        "ci": {
            k: {"lo": pct(parts[k]["ci95"][0]), "hi": pct(parts[k]["ci95"][1])}
            for k in ("layers_all", "attn_all", "mlp_all", "ends")
        },
        "about_heads_mlp": "70%",
        "noise_attn_n": str(noise1["attn_all"]["n"]),
        "noise_attn_effect": noise_attn.pop(),
        "attn_all_effect": signed(noise1["attn_all"]["treatment_effect"]),
        "mcq_gained": str(s1["mcq_full_swap"]["gained"]),
        "mcq_lost": str(s1["mcq_full_swap"]["lost"]),
        "full_swap_diff": "0",
    }

    # The second study's page.
    if mlp["effect"] >= 0 or mlp["ci95"][1] >= 0:
        raise SystemExit("the second study's page says the MLP swap lowers the score")
    per_source = {
        (src, part["by_source"][src]["n_items"])
        for part in s2["parts"].values()
        for src in ("arc_easy", "hellaswag")
    }
    if len(per_source) != 2:
        raise SystemExit("the second study's page gives one number of questions per source")
    if any(r["arc_easy"]["stands_out"] and r["hellaswag"]["stands_out"] for r in swaps):
        raise SystemExit("the second study's page says no swap is marked established")
    if not all(part["valid"] for part in s2["parts"].values()):
        raise SystemExit("the landing page says every swap of the second study is valid")
    s2_page = {
        "layer": str(s2["layer"]),
        "n_parts": str(len(s2["parts"])),
        "n_hellaswag": f"{s2['parts']['mlp_block']['by_source']['hellaswag']['n_items']:,}",
        "mlp_drop": f"{abs(mlp['effect']):.3f}",
        "mlp_drop_lo": f"{min(abs(v) for v in mlp['ci95']):.3f}",
        "mlp_drop_hi": f"{max(abs(v) for v in mlp['ci95']):.3f}",
        "mlp_n_location": str(s2["parts"]["mlp_block"]["n_location_shams"]),
        "mlp_n_noise": str(s2["parts"]["mlp_block"]["n_noise_shams"]),
        "sham_min": signed(min(shams)),
        "sham_max": signed(max(shams)),
        "rows": dict(zip(labels, swaps, strict=True)),
    }

    # The third study's page.
    top36 = p3["top_k36"]
    kept = {src["kept"] for src in s3["items"]["sources"]}
    if not s3["all_valid"] or len(kept) != 1:
        raise SystemExit("the third study's page says every result is valid, with equal sources")
    if s3["full_swap_reproduces_donor_within"] or t3["full_swap_reproduces_donor_within"]:
        raise SystemExit("the third study's page says the full swap is exact on both measures")
    if s3["rule"]["n_shams"] != hs3["random_draws"] + len(top36["noise_effects"]):
        raise SystemExit("the third study's shams are not its random sets and noise edits")
    s3_page = {
        "n_heads": str(s3["n_heads"]),
        "base_mean": signed(s3["base_mean"]),
        "donor_mean": signed(s3["fine_tune_mean"]),
        "controls36_n": str(s3["rule"]["n_shams"]),
        "noise36_n": str(len(top36["noise_effects"])),
        "min_p": pval(s3["rule"]["smallest_possible_p"]),
        "top36_p_sources_and": and_list([pval(hs3["most_changed_p_by_source"][g]) for g in src3]),
        "k18_as_far": str(s3["head_sets"]["18"]["random_sets_above_most_changed"]),
        "k18_rand_n": str(s3["head_sets"]["18"]["random_draws"]),
        "k72_as_far": str(s3["head_sets"]["72"]["random_sets_above_most_changed"]),
        "k72_rand_n": str(s3["head_sets"]["72"]["random_draws"]),
        "noise36_min": spct(min(top36["noise_shares"])),
        "noise36_max": spct(max(top36["noise_shares"])),
        "text_top36_p": pval(t3["rule"]["p_vs_shams"]),
        "n_items_behaviour": f"{s3['n_items']:,}",
        "n_empty": str(s3["items"]["donor_continuations"]["empty"]),
        "per_source": str(kept.pop()),
        "minutes": str(round(s3["seconds"] / 60)),
        "full_swap_diff": "0",
    }

    # The fourth study's page.
    unseen = load("gpt2-imdb-skill-swap/data/check_unseen.json")
    searched = unseen["by_source"]
    if any(searched[g]["found_in_imdb"] for g in skill) or not unseen["search_works"]:
        raise SystemExit("the fourth study's page says no unseen item is in IMDB")
    if not s4["all_valid"] or t4["full_swap_reproduces_donor_within"]:
        raise SystemExit("the fourth study's page says every result is valid, the full swap exact")
    if b4["full_swap_reproduces_donor_within"] or rule3["n_shams"] != rule2["n_shams"]:
        raise SystemExit("the fourth study's page gives one number of shams for rules 2 and 3")
    passing = [kind_rules[k]["by_source"][g] for k in ("mlp_all", "attn_all") for g in skill]
    sham_reach = max(max(abs(v["sham_min"]), abs(v["sham_max"])) for v in passing)
    ends4 = [kind_rules["ends"]["by_source"][g] for g in skill]
    if any(v["sham_max"] >= 0 for v in ends4):
        raise SystemExit("the fourth study's page says every sham of the ends is a loss")
    kept4 = {
        role: {x["kept"] for x in s4["items"]["sources"] if x["role"] == role}
        for role in ("skill", "control")
    }
    if any(len(v) != 1 for v in kept4.values()):
        raise SystemExit("the fourth study's page gives one number of items per kind of source")
    profile4 = [p["share"] for p in t4["layer_profile"]]
    matched4, matched_b4 = t4["layer_matched"], b4["layer_matched"]
    s4_page = {
        "n_tests": str(len(verdicts)),
        "n_hold": str(sum(verdicts)),
        "threshold": f"{rule2['threshold']:.2f}",
        "rule2_shams": str(rule2["n_shams"]),
        "noise_n": str(rule2["n_shams"] - n_sets),
        "kind_min_p": pval(kind_rules["mlp_all"]["smallest_possible_p"]),
        "rule2_min_p": pval(rule2["smallest_possible_p"]),
        "kind_sham_bound": f"{math.ceil(sham_reach * 100) / 100:.2f}",
        "kind_effect_min": f"{min(v['effect'] for v in passing):.2f}",
        "kind_effect_max": f"{max(v['effect'] for v in passing):.2f}",
        "ends_above_zero_n": str(sum(v["interval_above_zero"] for v in ends4)),
        "ends_sham_cost_min": f"{min(-v['sham_max'] for v in ends4):.2f}",
        "ends_sham_cost_max": f"{max(-v['sham_min'] for v in ends4):.2f}",
        "matched_min": pct(matched4["matched"]["min"]),
        "matched_max": pct(matched4["matched"]["max"]),
        "matched_n": str(matched_b4["matched"]["draws"]),
        "bottom": pct(sets4["text"]["least_changed"]["share"]),
        "nall": pct(t4["parts"]["nall"]["share"]),
        "layer_min": pct(min(profile4)),
        "layer_max": pct(max(profile4)),
        "beh_matched_as_far": str(matched_b4["matched_sets_at_or_above"]),
        "margin_points": str(
            round((sets4["text"]["most_changed"]["share"] - sets4["text"]["random"]["max"]) * 100)
        ),
        "full_swap_diff": "0",
        "imdb_searched": f"{sum(unseen['imdb_reviews_searched'].values()):,}",
        "unseen_searched": f"{sum(searched[g]['items'] for g in skill):,}",
        "imdb_found": str(searched["imdb"]["found_in_imdb"]),
        "per_skill": str(kept4["skill"].pop()),
        "per_control": str(kept4["control"].pop()),
        "n_empty": str(s4["donor_continuations"]["empty"]),
        "n_items_behaviour": f"{b4['n_items']:,}",
        "hours": str(round(max(s4["seconds"].values()) / 3600)),
        "threads": str(s4["threads"]),
    }

    data = {
        "s1": {
            "n_items": f"{s1['n_items']:,}",
            "n_edits": str(s1["n_arms"] + s1["n_noise_arms"]),
            "n_swaps": str(s1["n_arms"]),
            "gap": f"{s1['gap_nats_per_token']:.3f}",
            "layers_all": pct(parts["layers_all"]["share"]),
            "attn_all": pct(parts["attn_all"]["share"]),
            "mlp_all": pct(parts["mlp_all"]["share"]),
            "ends": pct(parts["ends"]["share"]),
            "top256": pct(hs["most_changed"]),
            "bottom256": pct(hs["least_changed"]),
            "rand256_min": pct(hs["random_min"]),
            "rand256_max": pct(hs["random_max"]),
            "rand256_mean": pct(hs["random_mean"]),
            "rand256_n": str(hs["random_draws"]),
            "top256_p": pval(hs["most_changed_p_vs_random"]),
            "sum_parts": pct(s1["additivity"]["sum"], 0),
            "acc_base": pct(s1["mcq"]["full"]["accuracy_baseline"]),
            "acc_donor": pct(s1["mcq"]["full"]["accuracy_treatment"]),
            "best_layer": str(max(lp, key=lambda p: p["share"])["layer"]),
            "best_layer_share": pct(max(lp, key=lambda p: p["share"])["share"]),
            **s1_page,
        },
        "s2": {
            "n_items": f"{mlp['n_items']:,}",
            "mlp_effect": signed(mlp["effect"]),
            "mlp_p_base": pval(mlp["p_vs_baseline"]),
            "mlp_p_shams": pval(mlp["p_vs_shams"]),
            "mlp_n_shams": str(len(shams)),
            "swaps": swaps,
            "n_look_significant": str(sum(r["arc_easy"]["looks_significant"] for r in swaps)),
            "n_stand_out_text": stand_out_text(
                sum(r["arc_easy"]["stands_out"] and r["hellaswag"]["stands_out"] for r in swaps)
            ),
            "n_items_total": f"{s2_items:,}",
            "sham_range": f"{min(n_shams)} to {max(n_shams)}",
            **s2_page,
        },
        "s3": {
            "n_items": f"{s3['items']['n_items']:,}",
            "n_swaps": str(s3["n_arms"]),
            "n_results": str(s3["n_results"]),
            "gap": f"{s3['gap_nats_per_token']:.3f}",
            "attn_all": pct(p3["attn_all"]["share"]),
            "mlp_all": pct(p3["mlp_all"]["share"]),
            "ends": pct(p3["ends"]["share"]),
            "top36": pct(hs3["most_changed"]),
            "bottom36": pct(hs3["least_changed"]),
            "rand36_min": pct(hs3["random_min"]),
            "rand36_max": pct(hs3["random_max"]),
            "rand36_n": str(hs3["random_draws"]),
            "rand36_as_far": str(hs3["random_sets_above_most_changed"]),
            "top36_p_sources": ", ".join(pval(hs3["most_changed_p_by_source"][g]) for g in src3),
            "holds": s3["rule"]["holds"],
            "text": {g: signed(t3["full_swap"][g]["effect"]) for g in src3},
            "text_mlp": {g: signed(t3["parts"]["mlp_all"]["effect_by_source"][g]) for g in src3},
            "text_ends": {g: signed(t3["parts"]["ends"]["effect_by_source"][g]) for g in src3},
            **s3_page,
        },
        "s4": {
            "n_items": f"{s4['items']['n_items']:,}",
            "n_swaps": str(s4["n_arms"]),
            "n_results": str(sum(s4["n_results"].values())),
            "n_sources": str(len(skill)),
            "gain_min": signed(min(full4[g]["effect"] for g in skill), 2),
            "gain_max": signed(max(full4[g]["effect"] for g in skill), 2),
            "mlp_all": pct(t4["parts"]["mlp_all"]["share"]),
            "attn_all": pct(t4["parts"]["attn_all"]["share"]),
            "ends": pct(t4["parts"]["ends"]["share"]),
            "kind_shams": str(kind_rules["mlp_all"]["n_shams"]),
            "kind_p": pval(
                max(v["p_vs_shams"] for v in kind_rules["mlp_all"]["by_source"].values())
            ),
            "k": f"{int(k4):,}",
            "n_neurons": f"{s4['n_neurons']:,}",
            "top": pct(sets4["text"]["most_changed"]["share"]),
            "rand_min": pct(sets4["text"]["random"]["min"]),
            "rand_max": pct(sets4["text"]["random"]["max"]),
            "rand_n": str(n_sets),
            "top_p": pval(max(v["p_vs_shams"] for v in rule2["by_source"].values())),
            "matched_as_far": str(t4["layer_matched"]["matched_sets_at_or_above"]),
            "beh_top": pct(sets4["behaviour"]["most_changed"]["share"]),
            "beh_rand_min": pct(sets4["behaviour"]["random"]["min"]),
            "beh_rand_max": pct(sets4["behaviour"]["random"]["max"]),
            "beh_as_far": str(sets4["behaviour"]["most_changed"]["random_sets_at_or_above"]),
            "beh_ends": pct(b4["parts"]["ends"]["share"]),
            "beh_attn_all": pct(b4["parts"]["attn_all"]["share"]),
            **s4_page,
        },
        "models": [
            {
                "name": m["model"],
                "layout": m["layout"]["style"],
                "layers": str(m["layout"]["n_layers"]),
                "heads": str(m["layout"]["n_heads"]),
                "kv": (
                    "one per head"
                    if m["layout"]["n_kv_heads"] == m["layout"]["n_heads"]
                    else f"{m['layout']['n_kv_heads']} shared by {m['layout']['n_heads']} heads"
                ),
                "params": (
                    f"{m['n_parameters'] / 1e9:.1f}B"
                    if m["n_parameters"] >= 1e9
                    else f"{round(m['n_parameters'] / 1e6):,}M"
                ),
                "passed": m["passed"],
            }
            for m in models
        ],
        "n_studies": "4",
        # One in the first study (the most-changed heads) and each rule of the fourth that holds.
        "n_established": str(1 + sum(verdicts)),
        "n_established_pairs": "two",
        "n_questions": f"{s1['n_items'] + s2_items:,}",
        "n_models": str(sum(m["passed"] for m in models)),
        "n_layouts": str(len(layouts)),
    }
    out["garage_data.html"] = (
        "{#- GENERATED by scripts/build_site_figures.py. Do not edit. -#}\n"
        + "".join(f"{{%- set {k} = {v!r} -%}}\n" for k, v in data.items())
    )
    out.update(render_pages(data))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if a partial is out of date")
    args = ap.parse_args()
    stale = []
    for rel, text in build().items():
        path = ROOT / rel[1:] if rel.startswith("@") else OUT / rel
        if args.check:
            if not path.exists() or path.read_text() != text:
                stale.append(rel)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        print("out of date: " + ", ".join(stale), file=sys.stderr)
        print("run: python scripts/build_site_figures.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
