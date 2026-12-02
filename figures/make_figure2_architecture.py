#!/usr/bin/env python3
"""Figure 2: the architecture of the pipeline.

One persistence diagram per nucleus is read in three views, put through five tiers of questions, and gated by what each
archive can answer. The figure is a schematic and contains no data.

Run:  python make_figure2_architecture.py [--out out/figure2_architecture.png]
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Polygon
from matplotlib.font_manager import FontProperties

import figure_style as S
from figure_style import DPI, SPINE_COLOR, TICK_COLOR, report_text_size, tint

YX = 1.0  # figure width / height: converts a length along x into the same physical length along y in axes coordinates
PALETTE = {"view1": S.SAGE, "view2": S.LILAC, "view3": S.ROSE, "ink": S.INK, "violet": S.VIOLET}
TEXT_COLOR = S.INK
FONT_SANS_SERIF = ["IBM Plex Sans", "DejaVu Sans"]

VIEW_COLOR = {
    1: PALETTE["view1"],
    2: PALETTE["view2"],
    3: PALETTE["view3"],
}
TIER_COLOR = PALETTE["ink"]
GATE_COLOR = PALETTE["ink"]
H1_COLOR = S.ROSE  # H1 markers in the Stage-0 diagram (not tied to View 1 or the gate)
STAGE0_COLOR = S.INK
STAGE0_BORDER = S.VIOLET
BOX_FACE = "#FFFFFF"

FONT = {"family": "sans-serif"}
plt.rcParams["font.sans-serif"] = FONT_SANS_SERIF


def box(
    ax,
    xy,
    w,
    h,
    text,
    edgecolor,
    facecolor=BOX_FACE,
    fontsize=19,
    fontweight="bold",
    textcolor=None,
    lw=1.8,
    boxstyle="round,pad=0.004,rounding_size=0.014",
    zorder=3,
):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=boxstyle, linewidth=lw, edgecolor=edgecolor, facecolor=facecolor, zorder=zorder, mutation_aspect=1 / YX
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=textcolor or edgecolor,
        zorder=zorder + 1,
        linespacing=1.25,
    )
    return patch


def wrap_to_width(fig, text, fontsize, max_width_in, fontweight="normal", style="normal"):
    """Word-wrap `text` so every line actually measures <= max_width_in at
    the given fontsize, using matplotlib's own renderer -- not a guessed
    characters-per-line heuristic. A characters-per-line guess, or
    ax.text(..., wrap=True) (which wraps against the whole FIGURE width,
    not a local column/cell width), both let long questions run past the
    cell boundary; measuring real glyph widths is what makes wrapping
    actually respect the cell.
    """
    renderer = fig.canvas.get_renderer()
    fp = FontProperties(family=FONT_SANS_SERIF, size=fontsize, weight=fontweight, style=style)
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        width_px, _, _ = renderer.get_text_width_height_descent(trial, fp, ismath=False)
        if width_px / fig.dpi <= max_width_in or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def box_with_question(
    ax,
    fig,
    fig_w,
    fig_h,
    xy,
    w,
    h,
    label,
    question,
    edgecolor,
    label_fontsize,
    q_fontsize,
    facecolor=BOX_FACE,
    lw=1.8,
    boxstyle="round,pad=0.004,rounding_size=0.014",
    zorder=3,
    label_linespacing=1.18,
    q_linespacing=1.22,
    h_pad=0.010,
    top_pad=0.013,
    gap=0.012,
    textcolor=None,
):
    """Draw a box whose bold, centered name/label sits in the upper portion
    and whose motivating question sits left-aligned and wrapped below it in
    italic -- the same question text and style the old reading key carried,
    now attached to the cell it belongs to. Returns the number of wrapped
    question lines actually used, so callers can size a uniform row height
    from real content rather than a guess.
    """
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=boxstyle, linewidth=lw, edgecolor=edgecolor, facecolor=facecolor, zorder=zorder, mutation_aspect=1 / YX
    )
    ax.add_patch(patch)
    color = textcolor or edgecolor

    n_label_lines = label.count("\n") + 1
    label_line_h = (label_fontsize / 72 * label_linespacing) / fig_h
    label_top_y = y + h - top_pad
    ax.text(
        x + w / 2,
        label_top_y,
        label,
        ha="center",
        va="top",
        fontsize=label_fontsize,
        fontweight="bold",
        color=color,
        zorder=zorder + 1,
        linespacing=label_linespacing,
    )

    avail_w_in = (w - 2 * h_pad) * fig_w
    q_lines = wrap_to_width(fig, question.replace("\n", " "), q_fontsize, avail_w_in, style="italic")
    q_top_y = label_top_y - n_label_lines * label_line_h - gap
    ax.text(
        x + h_pad,
        q_top_y,
        "\n".join(q_lines),
        ha="left",
        va="top",
        fontsize=q_fontsize,
        color=TICK_COLOR,
        style="italic",
        zorder=zorder + 1,
        linespacing=q_linespacing,
    )
    return patch, len(q_lines)


def measure_question_lines(fig, fig_w, w, question, q_fontsize, h_pad=0.010):
    """Dry-run wrap of `question` against box width `w` (figure-fraction),
    without drawing anything -- used to size a uniform row height from the
    worst-case (most-wrapped) question in a row before any box in that row
    is actually drawn.
    """
    avail_w_in = (w - 2 * h_pad) * fig_w
    return len(wrap_to_width(fig, question.replace("\n", " "), q_fontsize, avail_w_in, style="italic"))


def arrow(
    ax, start, end, color=SPINE_COLOR, lw=1.6, style="-|>", connectionstyle=None, zorder=6, mutation_scale=16
):
    fa = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=mutation_scale,
        linewidth=lw,
        color=color,
        shrinkA=2,
        shrinkB=2,
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(fa)
    return fa


def gate_marker(ax, xy, size=0.016, color=GATE_COLOR, label=None):
    """Small diamond -- the dual-gate checkpoint (capability manifest)."""
    x, y = xy
    diamond = Polygon(
        [(x, y + size * YX), (x + size, y), (x, y - size * YX), (x - size, y)],
        closed=True,
        facecolor=color,
        edgecolor=color,
        zorder=4,
    )
    ax.add_patch(diamond)
    if label:
        ax.text(
            x,
            y - size * 2.4,
            label,
            ha="center",
            va="top",
            fontsize=15,
            color=color,
            fontweight="bold",
            zorder=4,
        )


def draw_stage0(ax, x0, y0, w, h, fig_h):
    """`fig_h` sizes this panel's internal bands (title/caption/padding) from
    fixed ABSOLUTE INCH constants, not fixed canvas-fraction constants --
    those inch values are what was actually visually tuned (at the figure's
    original fig_h=20), so dividing by the CURRENT fig_h here is what keeps
    this panel's proportions correct if the overall canvas height is ever
    trimmed, instead of silently shrinking relative to its own fixed-point
    text as fig_h changes.
    """
    box(ax, (x0, y0), w, h, "", edgecolor=STAGE0_BORDER, facecolor="#FFFFFF", lw=2.0, zorder=2)
    title_h = 0.76 / fig_h
    caption_h = 0.60 / fig_h
    top_pad = 0.28 / fig_h
    bottom_pad = 0.20 / fig_h
    ax.text(
        x0 + 0.014,
        y0 + h - top_pad,
        "One object, cached once",
        fontsize=21,
        fontweight="bold",
        color=STAGE0_COLOR,
        ha="left",
        va="top",
        zorder=5,
    )

    pad = 0.40 / fig_h
    inner_w = (w - 4 * pad) / 3
    content_top = y0 + h - top_pad - title_h
    content_bottom = y0 + bottom_pad + caption_h
    inner_h = content_top - content_bottom
    inner_y = content_bottom
    caption_y = inner_y - 0.008

    cluster_centers = [(0.14, 0.62), (0.30, 0.30), (0.50, 0.72), (0.68, 0.28), (0.86, 0.58)]
    rng = np.random.default_rng(7)
    pts = []
    for cxp, cyp in cluster_centers:
        n = 3
        jitter = rng.normal(scale=0.055, size=(n, 2))
        pts.extend(np.column_stack([cxp + jitter[:, 0], cyp + jitter[:, 1]]))
    pts = np.clip(np.array(pts), 0.04, 0.96)

    # --- panel A: raw point cloud ---
    ax0 = x0 + pad
    for px, py in pts:
        ax.add_patch(
            Ellipse(
                (ax0 + px * inner_w, inner_y + py * inner_h),
                0.0120,
                0.0120 * YX,
                facecolor=STAGE0_COLOR,
                edgecolor="none",
                zorder=4,
            )
        )
    ax.text(
        ax0 + inner_w / 2,
        caption_y,
        "localizations",
        fontsize=16,
        color=TEXT_COLOR,
        ha="center",
        va="top",
        zorder=5,
    )

    # --- panel B: filtration snapshot (growing radii, some merged, one loop) ---
    bx0 = ax0 + inner_w + pad
    for px, py in pts:
        ax.add_patch(
            Ellipse(
                (bx0 + px * inner_w, inner_y + py * inner_h),
                0.052,
                0.052 * YX,
                facecolor=S.LILAC,
                alpha=0.35,
                edgecolor=STAGE0_COLOR,
                linewidth=0.6,
                zorder=3,
            )
        )
    for px, py in pts:
        ax.add_patch(
            Ellipse(
                (bx0 + px * inner_w, inner_y + py * inner_h),
                0.0120,
                0.0120 * YX,
                facecolor=STAGE0_COLOR,
                edgecolor="none",
                zorder=4,
            )
        )
    ax.text(
        bx0 + inner_w / 2,
        caption_y,
        "growing filtration",
        fontsize=16,
        color=TEXT_COLOR,
        ha="center",
        va="top",
        zorder=5,
    )

    cx0 = bx0 + inner_w + pad
    ax_pad_left = inner_w * 0.16
    ax_pad_bottom = inner_h * 0.16
    ax_pad_top = inner_h * 0.10
    ax_pad_right = inner_w * 0.08
    dx0, dy0 = cx0 + ax_pad_left, inner_y + ax_pad_bottom
    dw = inner_w - ax_pad_left - ax_pad_right
    dh = inner_h - ax_pad_bottom - ax_pad_top
    diag_len = min(dw, dh)

    # axes (birth = x, death = y)
    arrow(ax, (dx0, dy0), (dx0 + dw, dy0), color=TICK_COLOR, lw=1.0)
    arrow(ax, (dx0, dy0), (dx0, dy0 + dh), color=TICK_COLOR, lw=1.0)
    ax.text(
        dx0 + dw * 0.5,
        dy0 - inner_h * 0.075,
        "birth",
        fontsize=15,
        color=TICK_COLOR,
        ha="center",
        va="top",
        zorder=5,
    )
    ax.text(
        dx0 - inner_w * 0.10,
        dy0 + dh * 0.5,
        "death",
        fontsize=15,
        color=TICK_COLOR,
        ha="center",
        va="center",
        rotation=90,
        zorder=5,
    )
    # y = x reference: a feature born and dying together is noise, sitting
    # on this line; real structure sits well above it.
    ax.plot([dx0, dx0 + diag_len], [dy0, dy0 + diag_len], color=SPINE_COLOR, lw=1.1, zorder=3, linestyle="--")

    bd_rng = np.random.default_rng(3)
    # H0 (connected components): several short-lived points, close to the
    # diagonal -- this is what "noise" looks like in a persistence diagram.
    h0_births = bd_rng.uniform(0.06, 0.75, 7) * dw
    h0_persist = bd_rng.uniform(0.04, 0.12, 7) * dh
    h0_deaths = h0_births * (dh / dw) + h0_persist
    ax.scatter(
        dx0 + h0_births,
        dy0 + h0_deaths,
        s=46,
        marker="o",
        facecolor=STAGE0_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
    )
    h1_births = np.array([0.58, 0.68, 0.14]) * dw
    h1_persist = np.array([0.07, 0.10, 0.62]) * dh
    h1_deaths = h1_births * (dh / dw) + h1_persist
    ax.scatter(
        dx0 + h1_births,
        dy0 + h1_deaths,
        s=58,
        marker="^",
        facecolor=H1_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=4,
    )

    leg_y = dy0 + dh * 0.90
    ax.scatter(
        [dx0 + dw * 0.60],
        [leg_y],
        s=46,
        marker="o",
        facecolor=STAGE0_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=5,
    )
    ax.text(dx0 + dw * 0.63, leg_y, "$H_0$", fontsize=15, color=TEXT_COLOR, ha="left", va="center", zorder=5)
    ax.scatter(
        [dx0 + dw * 0.76],
        [leg_y],
        s=58,
        marker="^",
        facecolor=H1_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=5,
    )
    ax.text(dx0 + dw * 0.79, leg_y, "$H_1$", fontsize=15, color=TEXT_COLOR, ha="left", va="center", zorder=5)
    ax.text(
        cx0 + inner_w / 2,
        caption_y,
        "persistence diagram",
        fontsize=16,
        color=TEXT_COLOR,
        ha="center",
        va="top",
        zorder=5,
    )

    for sep_x in (bx0 - pad / 2, cx0 - pad / 2):
        ax.plot([sep_x, sep_x], [inner_y - 0.004, inner_y + inner_h], color=SPINE_COLOR, lw=0.8, zorder=2)


TABLE1 = [
    (
        1,
        "View 1",
        "Betti-curve descriptors,\npersistent entropy,\nlandscape scalars",
        "Scalar",
        "Is a reorganization detectable at all, and which shape\nproperty carries the signal?",
    ),
    (
        2,
        "View 2",
        "Persistence landscape\n+ sparse smooth-lasso\nregression",
        "Functional",
        "At what spatial scale does a detected reorganization\nconcentrate?",
    ),
    (
        3,
        "View 3",
        "Wasserstein distance;\nFréchet mean, medoid,\nand variance",
        "Metric",
        "How does damage state move through time, and do two\nmarkers' trajectories couple?",
    ),
]

TIER_TABLE = [
    (
        "T1",
        "Existence",
        "Classification BA (V1, V2);\nFréchet-medoid permutation (V3)",
        "Is a difference detectable at all?",
    ),
    (
        "T2",
        "Robustness",
        "Residualization against localization\ncount; resampling",
        "Does a detected difference survive scrutiny?",
    ),
    (
        "T3",
        "Structure",
        "Each view's own T1 statistic,\nnow stratified by covariate",
        "How does a difference factor across dose, timepoint,\ncell type, marker?",
    ),
    (
        "T4",
        "Trajectory",
        "Distance-to-control over time (T4a);\ncross-marker time-shift alignment (T4b)",
        "Does a population return to baseline, and do markers'\ntrajectories move together?",
    ),
    (
        "T5",
        "Coupling",
        "Paired per-nucleus scalar,\nSpearman rank correlation",
        "Within one co-stained nucleus, does one marker's local\nsignature correlate with the other's?",
    ),
]


def main():
    parser = argparse.ArgumentParser(description="Figure 2: View x Tier architecture.")
    parser.add_argument("--out", type=str, default="out/figure2_architecture.png")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig_w = 12.7
    label_fontsize = 16
    q_fontsize = 15

    OLD_FIG_H = 20.0

    def legacy(frac_at_20, fig_h):
        return frac_at_20 * OLD_FIG_H / fig_h

    probe_fig = plt.figure(figsize=(fig_w, OLD_FIG_H))
    probe_fig.add_axes([0, 0, 1, 1]).axis("off")
    probe_fig.canvas.draw()

    view_w, tier_w = 0.285, 0.18
    view_box_pad, tier_box_pad = 0.012, 0.010
    view_top_pad_in, view_gap_after_label_in, view_bottom_pad_in = 0.20, 0.16, 0.20
    tier_top_pad_in, tier_gap_after_label_in, tier_bottom_pad_in = 0.18, 0.16, 0.20
    label_line_h_in = label_fontsize / 72 * 1.18
    q_line_h_in = q_fontsize / 72 * 1.22

    view_max_q_lines = max(
        measure_question_lines(probe_fig, fig_w, view_w, q, q_fontsize, h_pad=view_box_pad)
        for (_v, _n, _t, _k, q) in TABLE1
    )
    tier_max_q_lines = max(
        measure_question_lines(probe_fig, fig_w, tier_w, q, q_fontsize, h_pad=tier_box_pad)
        for (_tid, _tn, _t, q) in TIER_TABLE
    )
    view_n_label_lines = max(1 + tag.count("\n") + 1 for (_v, _n, tag, _k, _q) in TABLE1)
    tier_n_label_lines = 2  # "T1\nExistence" is always two lines; no tag rendered
    views_h_in = (
        view_top_pad_in
        + view_n_label_lines * label_line_h_in
        + view_gap_after_label_in
        + view_max_q_lines * q_line_h_in
        + view_bottom_pad_in
    )
    tier_h_in = (
        tier_top_pad_in
        + tier_n_label_lines * label_line_h_in
        + tier_gap_after_label_in
        + tier_max_q_lines * q_line_h_in
        + tier_bottom_pad_in
    )
    plt.close(probe_fig)

    # Everything else in the vertical budget is a fixed absolute size,
    # recovered from its original fig_h=20.0-tuned fraction.
    top_gap_in = 0.20
    stage0_h_in = 3.0
    trunk_gap_in = 0.95
    gate_gap_in = 1.70
    t4_sub_gap_in = 0.25
    t4_sub_h_in = 0.92
    bottom_margin_in = 0.30  # new: a clean, modest close below T4a/T4b

    fig_h = (
        top_gap_in
        + stage0_h_in
        + trunk_gap_in
        + views_h_in
        + gate_gap_in
        + tier_h_in
        + t4_sub_gap_in
        + t4_sub_h_in
        + bottom_margin_in
    )

    global YX
    YX = fig_w / fig_h
    # ---- Pass 2: draw at the now-known, content-fitted fig_h ----
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.canvas.draw()

    top_margin = 1 - top_gap_in / fig_h
    stage0_h = stage0_h_in / fig_h
    stage0_y = top_margin - stage0_h

    trunk_gap = trunk_gap_in / fig_h  # clear gap below stage0 for the connecting arrow + its label

    # ================= Three Views =================
    view_gap = 0.016
    total_views_w = 3 * view_w + 2 * view_gap
    views_x0 = 0.5 - total_views_w / 2

    view_top_pad = view_top_pad_in / fig_h
    view_gap_after_label = view_gap_after_label_in / fig_h
    views_h = views_h_in / fig_h
    views_y = stage0_y - trunk_gap - views_h

    gate_gap = gate_gap_in / fig_h  # clear gap for the gate diamond + its label, above the tier row

    tier_gap = 0.20 / fig_w
    n_tiers = 5
    total_tier_w = n_tiers * tier_w + (n_tiers - 1) * tier_gap
    tiers_x0 = 0.5 - total_tier_w / 2

    tier_top_pad = tier_top_pad_in / fig_h
    tier_gap_after_label = tier_gap_after_label_in / fig_h
    tier_h = tier_h_in / fig_h
    tier_y = views_y - gate_gap - tier_h
    gate1_y = (views_y + tier_y + tier_h) / 2 + legacy(0.006, fig_h)

    t4_sub_h = t4_sub_h_in / fig_h
    t4_sub_gap = t4_sub_gap_in / fig_h
    t4_sub_y = tier_y - t4_sub_gap - t4_sub_h

    # ================= Stage 0 =================
    draw_stage0(ax, 0.06, stage0_y, 0.88, stage0_h, fig_h)
    stage0_cx = 0.06 + 0.88 / 2
    trunk_top = stage0_y - legacy(0.006, fig_h)
    trunk_bottom = views_y + views_h + legacy(0.008, fig_h)
    trunk_label = ax.text(
        stage0_cx,
        (trunk_top + trunk_bottom) / 2,
        "read three structurally distinct ways",
        fontsize=16,
        style="italic",
        color=TEXT_COLOR,
        ha="center",
        va="center",
        zorder=5,
    )
    renderer = fig.canvas.get_renderer()
    label_bbox = trunk_label.get_window_extent(renderer=renderer)
    inv = ax.transData.inverted()
    label_x0, label_y0 = inv.transform((label_bbox.x0, label_bbox.y0))
    label_x1, label_y1 = inv.transform((label_bbox.x1, label_bbox.y1))
    label_pad = legacy(0.006, fig_h)
    gap_top, gap_bottom = label_y1 + label_pad, label_y0 - label_pad
    text_cy = (trunk_top + trunk_bottom) / 2
    arrow(ax, (stage0_cx, trunk_top), (stage0_cx, gap_top), color=STAGE0_COLOR, lw=2.0, style="-")
    arrow(ax, (stage0_cx, gap_bottom), (stage0_cx, trunk_bottom), color=STAGE0_COLOR, lw=2.0, style="-")

    # ================= Three Views =================
    view_centers = []
    for i, (vnum, vname, tag, kind, question) in enumerate(TABLE1):
        vx = views_x0 + i * (view_w + view_gap)
        col = VIEW_COLOR[vnum]
        box_with_question(
            ax,
            fig,
            fig_w,
            fig_h,
            (vx, views_y),
            view_w,
            views_h,
            label=f"{vname}  —  {kind}\n{tag}",
            question=question,
            edgecolor=col,
            facecolor=tint(col, 0.72),
            textcolor=S.INK,
            label_fontsize=label_fontsize,
            q_fontsize=q_fontsize,
            h_pad=view_box_pad,
            top_pad=view_top_pad,
            gap=view_gap_after_label,
        )
        view_centers.append(vx + view_w / 2)
        text_x_pad = 0.010
        if i == 0:
            fan_start = (label_x0 - text_x_pad, text_cy)
            fanout_rad = 0.14
        elif i == 2:
            fan_start = (label_x1 + text_x_pad, text_cy)
            fanout_rad = -0.14
        else:
            fan_start = (stage0_cx, gap_bottom)
            fanout_rad = 0.0
        arrow(
            ax,
            fan_start,
            (vx + view_w / 2, views_y + views_h),
            color=col,
            lw=1.6,
            connectionstyle=f"arc3,rad={fanout_rad}",
            mutation_scale=13,
        )

    # ================= Gate 1 (feeds tier ladder) =================
    gate1_x = 0.5
    gate_size = 0.012
    gate_clear = legacy(0.004, fig_h)
    gate_targets = [
        (gate1_x - gate_size - gate_clear, gate1_y),
        (gate1_x, gate1_y + gate_size + gate_clear),
        (gate1_x + gate_size + gate_clear, gate1_y),
    ]
    conv_start_y = views_y - 0.05 / fig_h
    conv_rads = [0.30, 0.0, -0.30]
    for vc, target, rad in zip(view_centers, gate_targets, conv_rads):
        arrow(
            ax,
            (vc, conv_start_y),
            target,
            color=TIER_COLOR,
            lw=1.3,
            connectionstyle=f"arc3,rad={rad}",
            mutation_scale=11,
        )
    gate_marker(ax, (gate1_x, gate1_y), size=gate_size)

    gate_fs = 15
    gate_fp = FontProperties(family=FONT_SANS_SERIF, size=gate_fs, weight="bold")
    line1 = "dual gate: structural and"
    gap_below_diamond_in = 0.30
    line1_y = gate1_y - gate_size - gap_below_diamond_in / fig_h
    ax.text(
        gate1_x,
        line1_y,
        line1,
        fontsize=gate_fs,
        color=GATE_COLOR,
        fontweight="bold",
        ha="center",
        va="top",
        zorder=5,
    )
    line1_h_in = renderer.get_text_width_height_descent(line1, gate_fp, ismath=False)[1] / fig.dpi
    inter_line_gap_in = 0.045
    line2_y = line1_y - line1_h_in / fig_h - inter_line_gap_in / fig_h
    word_gap_in = 0.055
    word_gap = word_gap_in / fig_w
    biological = ax.text(
        gate1_x - word_gap / 2,
        line2_y,
        "biological",
        fontsize=gate_fs,
        color=GATE_COLOR,
        fontweight="bold",
        ha="right",
        va="top",
        zorder=5,
    )
    ax.text(
        gate1_x + word_gap / 2,
        line2_y,
        "motivation",
        fontsize=gate_fs,
        color=GATE_COLOR,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=5,
    )
    line2_h_in = renderer.get_text_width_height_descent("biological", gate_fp, ismath=False)[1] / fig.dpi
    line2_cy = line2_y - (line2_h_in / fig_h) / 2

    bio_bbox = biological.get_window_extent(renderer=renderer)
    bio_x0, _ = inv.transform((bio_bbox.x0, bio_bbox.y0))
    t1_text_x_pad = 0.010
    gate_exit_x = bio_x0 - t1_text_x_pad
    gate_exit_y = line2_cy

    tier_centers = []
    for i, (tid, tname, tag, question) in enumerate(TIER_TABLE):
        tx = tiers_x0 + i * (tier_w + tier_gap)
        box_with_question(
            ax,
            fig,
            fig_w,
            fig_h,
            (tx, tier_y),
            tier_w,
            tier_h,
            label=f"{tid}\n{tname}",
            question=question,
            edgecolor=TIER_COLOR,
            facecolor=S.ICE,
            label_fontsize=label_fontsize,
            q_fontsize=q_fontsize,
            h_pad=tier_box_pad,
            top_pad=tier_top_pad,
            gap=tier_gap_after_label,
        )
        tier_centers.append(tx + tier_w / 2)
        if i == 0:
            arrow(
                ax,
                (gate_exit_x, gate_exit_y),
                (tx + tier_w / 2, tier_y + tier_h),
                color=TIER_COLOR,
                lw=1.6,
                connectionstyle="arc3,rad=0.16",
                mutation_scale=13,
            )
        if i > 0:
            prev_right = tiers_x0 + (i - 1) * (tier_w + tier_gap) + tier_w
            arrow(ax, (prev_right, tier_y + tier_h / 2), (tx, tier_y + tier_h / 2), color=TIER_COLOR, lw=1.4)

    # T4 -> T4a / T4b split, then both feed T5
    t4_idx = 3
    t4_cx = tier_centers[t4_idx]
    sub_w = 0.125
    sub_gap = 0.012
    t4a_x = t4_cx - sub_w - sub_gap / 2
    t4b_x = t4_cx + sub_gap / 2
    box(
        ax,
        (t4a_x, t4_sub_y),
        sub_w,
        t4_sub_h,
        "T4a\nbaseline\nreturn",
        edgecolor=TIER_COLOR,
        fontsize=15,
        fontweight="bold",
    )
    box(
        ax,
        (t4b_x, t4_sub_y),
        sub_w,
        t4_sub_h,
        "T4b\ncross-marker\ntime-shift",
        edgecolor=TIER_COLOR,
        fontsize=15,
        fontweight="bold",
    )
    arrow(ax, (t4a_x + sub_w / 2, tier_y), (t4a_x + sub_w / 2, t4_sub_y + t4_sub_h), color=TIER_COLOR, lw=1.3)
    arrow(ax, (t4b_x + sub_w / 2, tier_y), (t4b_x + sub_w / 2, t4_sub_y + t4_sub_h), color=TIER_COLOR, lw=1.3)

    fig.patch.set_edgecolor("black")  # thin frame, as for every figure
    fig.patch.set_linewidth(0.8)
    png_path = out_path.with_suffix(".png")
    report_text_size(fig, png_path.name, print_w_cm=13.3)
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    print(f"PNG -> {png_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
