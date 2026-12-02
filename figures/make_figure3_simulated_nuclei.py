#!/usr/bin/env python3
"""Figure 3 of the paper: what the three signatures look like in the raw point clouds (simulated nuclei, no data).

Each row is a succession of snapshots joined by arrows:
  (a) coupling: nuclei with two markers; the shift of marker 1 from the control pattern is matched by marker 2 (strong coupling)
      or is unrelated to it (weak coupling);
  (b) return to baseline: one marker after irradiation; the pattern of a normal nucleus relaxes back toward the control,
      that of a cancer nucleus stays away from it;
  (c) spatial scale: the scale of the damaged structure (ring) stays put at early times and grows at late times.
A damage state s between 0 (control pattern) and 1 (strongest damage pattern) sets the number of foci, the points per focus and their width.
The clouds are simulated for illustration only; they are not drawn from either archive.

Run: python make_figures_3_to_9.py --only figure3
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch

import figure_style as S

W = 8.6  # canvas inches; prints at 15.05 cm, the scale of the 7.6 in canvases that print at 13.3 cm, so 12 pt canvas text prints at 8.3 pt
FS = S.TICK_SIZE
A_NUC, B_NUC = 5.0, 3.4  # semi-axes of the simulated nucleus (um)
SW = 0.88  # snapshot width (in)
SH = SW * (B_NUC * 1.08) / (A_NUC * 1.04)  # snapshot height (in), equal scale in x and y
GAP = 0.20
X0 = 0.14
LABEL_H = 0.20
BAR_H = 0.30  # strip of bars under each snapshot of row (a): the shift of each marker from its control pattern
N_FOCI_MAX = 18


def foci_layout(rng, n=N_FOCI_MAX, min_d=1.05):
    pts = []
    while len(pts) < n:
        c = rng.uniform([-0.9 * A_NUC, -0.9 * B_NUC], [0.9 * A_NUC, 0.9 * B_NUC])
        if (c[0] / (0.9 * A_NUC)) ** 2 + (c[1] / (0.9 * B_NUC)) ** 2 > 1:
            continue
        if all(np.hypot(*(c - p)) >= min_d for p in pts):
            pts.append(c)
    return np.array(pts)


def inside(p):
    return (p[:, 0] / A_NUC) ** 2 + (p[:, 1] / B_NUC) ** 2 <= 0.97


def cloud(rng, centers, n_foci, per_focus, sigma, offset=(0.0, 0.0), n_bg=130):
    """Uniform background plus Gaussian foci at the first n_foci centres (the same sites in every snapshot of a row)."""
    bg = rng.uniform([-A_NUC, -B_NUC], [A_NUC, B_NUC], size=(int(n_bg * 2.2), 2))
    bg = bg[inside(bg)][:n_bg]
    foc = [c + np.asarray(offset) + rng.normal(0, sigma, size=(per_focus, 2)) for c in centers[:n_foci]]
    pts = np.vstack([bg] + foc) if foc else bg
    return pts[inside(pts)]


def state_params(s):
    """Damage state s in [0, 1]: more, denser and tighter foci as s grows."""
    return int(round(3 + 13 * s)), int(round(8 + 26 * s)), 0.34 - 0.22 * s


def nucleus(ax, groups, label=None, ring=None):
    """groups: list of (points, colour, size). Draws the nucleus outline and the points."""
    ax.add_patch(Ellipse((0, 0), 2 * A_NUC, 2 * B_NUC, fc=S.ICE, ec=S.SPINE_COLOR, lw=0.8, zorder=1))
    for pts, color, size in groups:
        ax.scatter(pts[:, 0], pts[:, 1], s=size, color=color, lw=0, zorder=3)
    if ring is not None:
        x, y, r = ring
        ax.add_patch(plt.Circle((x, y), r, fill=False, ec=S.INK, lw=1.4, ls=(0, (3, 2)), zorder=5))
        ax.plot([x, x + r], [y, y], color=S.INK, lw=1.2, zorder=5)
        ax.text(x, y + r + 0.12, "r*", fontsize=FS, color=S.INK, ha="center", va="bottom", zorder=6, bbox=dict(fc=S.ICE, ec="none", pad=0.5))
    ax.set_xlim(-A_NUC * 1.04, A_NUC * 1.04)
    ax.set_ylim(-B_NUC * 1.08, B_NUC * 1.08)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_snapshots(finish_native, print_cm, stem="figure3_simulated_nuclei"):
    SUB = LABEL_H + SH  # one sub-row: a label line above the snapshots
    HEAD = 0.29
    heights = [HEAD + 2 * (SUB + BAR_H) + 0.50, HEAD + 2 * SUB + 0.44, HEAD + SH + 0.52]
    LEG = 0.64
    H = 0.06 + sum(heights) + LEG
    fig = plt.figure(figsize=(W, H))
    class Overlay:
        """Text and arrows placed in canvas inches (origin bottom left) as figure artists, so that no full-page axes is added."""

        def text(self, x, y, txt, **kw):
            return fig.text(x / W, y / H, txt, **kw)

        def annotate(self, _txt, xy, xytext, arrowprops):
            fig.add_artist(FancyArrowPatch(posA=(xytext[0] / W, xytext[1] / H), posB=(xy[0] / W, xy[1] / H), transform=fig.transFigure,
                                           arrowstyle=arrowprops["arrowstyle"], color=arrowprops["color"], lw=arrowprops["lw"],
                                           mutation_scale=arrowprops["mutation_scale"], shrinkA=0, shrinkB=0))

    ov = Overlay()

    def add_ax(x, ytop, w, h):
        return fig.add_axes([x / W, (H - ytop - h) / H, w / W, h / H])

    def xs(k):
        return X0 + k * (SW + GAP)

    def arrow(k, ytop):
        y = H - (ytop + SH / 2)
        ov.annotate("", xy=(xs(k + 1) - 0.02, y), xytext=(xs(k) + SW + 0.02, y),
                    arrowprops=dict(arrowstyle="-|>", color=S.INK, lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=11))

    def header(ytop, letter, text):
        ov.text(0.05, H - ytop - 0.02, f"({letter})", fontsize=FS, fontweight="bold", color=S.INK, ha="left", va="top")
        ov.text(0.46, H - ytop - 0.02, text, fontsize=FS, color=S.INK, ha="left", va="top")

    def sub_label(k_ytop, text, color=S.INK):
        ov.text(xs(0) + 0.02, H - k_ytop, text, fontsize=FS, color=color, ha="left", va="bottom", fontweight="bold")

    def mini(x, ytop, w, h, xlabel=None, ylabel=None):
        ax = add_ax(x, ytop, w, h)
        S.style_ax(ax)
        ax.set_xticks([])
        ax.set_yticks([])
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=FS, labelpad=3)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=FS, labelpad=3)
        return ax

    notes = ["Simulated point clouds: nothing in this figure is drawn from the archives (see make_figure3_simulated_nuclei.py)."]
    rose, sage = S.ROSE, S.SAGE
    MX = xs(3) + SW + 0.70  # left edge of the plots on the right
    MW = W - MX - 0.10

    # ------------------------------------------------------------------------------------------------ (a) coupling
    y = 0.06
    header(y, "a", "Coupling: the two markers of a nucleus change together")
    centers = foci_layout(np.random.default_rng(11))
    s1 = [0.08, 0.38, 0.68, 1.00]
    rows = {
        "Strong coupling": [0.12, 0.36, 0.72, 0.96],
        "Weak coupling": [0.85, 0.10, 0.55, 0.28],
    }
    ytop = y + HEAD
    for r_i, (name, s2) in enumerate(rows.items()):
        sub_label(ytop + LABEL_H, name)
        if r_i == 0:
            ov.text(xs(1) + 0.30, H - (ytop + LABEL_H), "bars: shift of each marker from its control pattern", fontsize=FS, color=S.INK, ha="left", va="bottom")
        ya = ytop + LABEL_H
        for k in range(4):
            rng = np.random.default_rng(100 + 10 * r_i + k)
            nf1, pf1, sg1 = state_params(s1[k])
            nf2, pf2, sg2 = state_params(s2[k])
            p2 = cloud(rng, centers, nf2, pf2, sg2, offset=(0.22, -0.14))
            p1 = cloud(rng, centers, nf1, pf1, sg1)
            ax = add_ax(xs(k), ya, SW, SH)
            nucleus(ax, [(p1, rose, 5.5), (p2, sage, 5.5)])
            bx = add_ax(xs(k) + 0.30 * SW, ya + SH + 0.04, 0.40 * SW, BAR_H - 0.06)
            bx.bar([0, 1], [max(s1[k], 0.03), max(s2[k], 0.03)], width=0.8, color=[rose, sage], lw=0)
            bx.axhline(0, color=S.SPINE_COLOR, lw=0.9)
            bx.set_xlim(-0.6, 1.6)
            bx.set_ylim(0, 1.05)
            bx.axis("off")
            if k < 3:
                arrow(k, ya)
        # small scatter of the shift of marker 2 against the shift of marker 1 over many simulated nuclei
        rng = np.random.default_rng(500 + r_i)
        a = rng.uniform(0.02, 1.0, 40)
        b = np.clip(a + rng.normal(0, 0.10, 40), 0, 1.05) if r_i == 0 else rng.uniform(0.02, 1.0, 40)
        ax = mini(MX, ya, MW, SH + BAR_H, xlabel="marker 1" if r_i == 1 else None, ylabel="marker 2")
        ax.scatter(a, b, s=11, color=S.INK, lw=0, zorder=3)
        ax.set_xlim(-0.05, 1.1)
        ax.set_ylim(-0.05, 1.1)
        ytop = ya + SH + BAR_H
        notes.append(f"{name}: shifts of marker 1 {s1}, of marker 2 {s2}; scatter of 40 simulated nuclei")
    y_arrow = ytop + 0.20
    ov.annotate("", xy=(xs(3) + SW, H - y_arrow), xytext=(xs(0), H - y_arrow),
                arrowprops=dict(arrowstyle="-|>", color=S.SPINE_COLOR, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=10))
    ov.text((xs(0) + xs(3) + SW) / 2, H - (y_arrow + 0.05), "marker 1 shifts further from its control pattern", fontsize=FS,
            color=S.INK, ha="center", va="top")

    # -------------------------------------------------------------------------------------- (b) return to baseline
    y = 0.06 + heights[0]
    header(y, "b", "Return to baseline: the pattern is back at the control, or stays away")
    centers_b = foci_layout(np.random.default_rng(23))
    times = ["control", "0.5 h", "4 h", "24 h"]
    # Cancer: the count-removed distances of the heavy-ion 53BP1 stratum (figure7_persistence_notes.txt), divided by the largest U87 distance (666 nm):
    # U87 stays above its control at all six timepoints, with a peak at 0.5 h and a second rise at 4 h.
    # Normal: a schematic of a repairing nucleus, which responds to the damage and returns toward its control within hours, below the cancer curve
    # at every time (its count-removed distances in the data never rise above the control).
    t_h = np.array([0.08, 0.5, 1.0, 4.0, 8.0, 24.0])
    d_cancer = np.array([371, 666, 298, 456, 303, 129]) / 666.0
    d_normal = np.array([0.15, 0.38, 0.30, 0.18, 0.08, 0.03])
    states = {"Normal": ([0.0, 0.38, 0.18, 0.03], S.BLUE), "Cancer": ([0.0, 1.0, 0.68, 0.19], S.VIOLET)}
    ytop = y + HEAD
    ys = []
    for r_i, (name, (ss, col)) in enumerate(states.items()):
        sub_label(ytop + LABEL_H, name, color=col)
        ya = ytop + LABEL_H
        ys.append(ya)
        for k in range(4):
            rng = np.random.default_rng(300 + 10 * r_i + k)
            nf, pf, sg = state_params(ss[k])
            p = cloud(rng, centers_b, nf, pf, sg)
            ax = add_ax(xs(k), ya, SW, SH)
            nucleus(ax, [(p, col, 5.5)])
            if k < 3:
                arrow(k, ya)
        ytop = ya + SH
    for k, t in enumerate(times):
        ov.text(xs(k) + SW / 2, H - (ytop + 0.04), t, fontsize=FS, color=S.INK, ha="center", va="top")
    ax = mini(MX, ys[0], MW, 2 * SH + LABEL_H, ylabel="distance from control")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 4, 24])
    ax.set_xticklabels(["0.5", "4", "24"])
    ax.set_xticks([0.1, 1, 10], minor=True)
    ax.tick_params(axis="x", which="minor", length=2.5, width=0.8, color=S.SPINE_COLOR, labelbottom=False)
    ax.set_xlabel("time (h)", fontsize=FS, labelpad=3)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.tick_params(axis="both", labelsize=FS)
    ax.plot(t_h, d_cancer, color=S.VIOLET, lw=S.LW_OBS, zorder=3)
    ax.plot(t_h, d_normal, color=S.BLUE, lw=S.LW_OBS + 0.4, zorder=4)
    ax.text(28, 0.86, "Cancer", fontsize=FS, color=S.VIOLET, ha="right", va="bottom", fontweight="bold")
    ax.text(28, -0.05, "Normal", fontsize=FS, color=S.BLUE, ha="right", va="top", fontweight="bold")
    ax.set_xlim(0.06, 30)
    ax.set_ylim(-0.30, 1.12)
    notes.append("Return to baseline: damage states " + "; ".join(f"{k} {v[0]}" for k, v in states.items()))

    # ------------------------------------------------------------------------------------------ (c) spatial scale
    y = 0.06 + heights[0] + heights[1]
    header(y, "c", "Spatial scale: the scale of the damaged structure grows at late times")
    centers_c = foci_layout(np.random.default_rng(37))
    # (foci, points per focus, width in um) per snapshot; the ring radius r* is twice the width of a focus
    scale = [(8, 38, 0.40), (8, 38, 0.38), (8, 38, 0.41), (5, 56, 0.62)]
    ya = y + HEAD
    for k, (nf, pf, sg) in enumerate(scale):
        rng = np.random.default_rng(700 + k)
        p = cloud(rng, centers_c, nf, pf, sg)
        c = centers_c[:6][np.argmin(np.hypot(centers_c[:6, 0], centers_c[:6, 1]))]
        ax = add_ax(xs(k), ya, SW, SH)
        nucleus(ax, [(p, S.ROSE, 5.5)], ring=(c[0], c[1], 2.0 * sg))
        if k < 3:
            arrow(k, ya)
    for k, t in enumerate(["0.5 h", "1 h", "4 h", "24 h"]):
        ov.text(xs(k) + SW / 2, H - (ya + SH + 0.04), t, fontsize=FS, color=S.INK, ha="center", va="top")
    ax = mini(MX, ya, MW, SH, ylabel="scale r*")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 4, 24])
    ax.set_xticklabels(["0.5", "4", "24"])
    ax.set_xticks([0.1, 1, 10], minor=True)
    ax.tick_params(axis="x", which="minor", length=2.5, width=0.8, color=S.SPINE_COLOR, labelbottom=False)
    ax.set_xlabel("time (h)", fontsize=FS, labelpad=3)
    ax.tick_params(axis="x", labelsize=FS)
    ax.plot([0.5, 1.0, 4.0, 24.0], [2 * s_[2] for s_ in scale], color=S.ROSE, lw=S.LW_OBS, marker="o", ms=4.6, mec="white", mew=0.6, zorder=3)
    ax.set_xlim(0.06, 30)
    ax.set_ylim(0.0, 1.5)
    notes.append("Spatial scale: focus width (um) " + ", ".join(str(s[2]) for s in scale) + "; ring radius r* = twice the width")

    # ---------------------------------------------------------------------------------------------------- legend
    handles = [
        plt.Line2D([], [], ls="none", marker="o", ms=5.5, color=rose, label="marker 1"),
        plt.Line2D([], [], ls="none", marker="o", ms=5.5, color=sage, label="marker 2"),
        plt.Line2D([], [], ls="none", marker="o", ms=5.5, color=S.BLUE, label="normal"),
        plt.Line2D([], [], ls="none", marker="o", ms=5.5, color=S.VIOLET, label="cancer"),
        plt.Line2D([], [], color=S.INK, lw=1.3, ls=(0, (3, 2)), label="scale r*"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.05 / H), ncol=5, framealpha=1.0, edgecolor="#C9C2D8",
               fontsize=FS, columnspacing=1.0, handletextpad=0.35, borderpad=0.4)
    finish_native(fig, stem, notes, print_cm)
    return fig
