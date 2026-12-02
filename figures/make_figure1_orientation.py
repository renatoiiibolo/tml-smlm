#!/usr/bin/env python3
"""Figure 1 of the paper (two example nuclei with their persistence diagrams), drawn from the stored results of the pipeline. The module also holds
the plotting helpers that make_figures_3_to_9.py imports; the other `fig_*` functions in it are earlier layouts and are not used for the paper.

Run:  python make_figure1_orientation.py [--results DIR]
Every number drawn is read from a result file (steps 5, 6, 7, 11, 14 and 20) and printed. The figures are
written to out/ as PNG at 600 dpi with one notes file each.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import figure_style as S

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

NORMAL, CANCER = S.NAVY, S.RUST
GROUP_COLOR = {"normal": NORMAL, "cancer": CANCER}
CELL_GROUP = {"NHDF": "normal", "U87": "cancer", "HGF": "normal", "MCF7": "cancer"}
CELL_LABEL = {"NHDF": "NHDF", "U87": "U87", "HGF": "CCD-1059SK", "MCF7": "MCF-7"}
MARKER_COLOR = {"yH2AX": S.LILAC, "53BP1": S.SAGE, "Mre11": S.ROSE}
MARKER_LABEL = {"yH2AX": "γH2AX", "53BP1": "53BP1", "Mre11": "MRE11"}
ARCHIVE_SHAPE = {"kuentzelmann": "o", "hahn": "o"}  # the archive is named in every panel title; the marker shape carries significance instead
RADIATION = {"kuentzelmann": "heavy-ion", "hahn": "photon"}
ARCHIVE_LABEL = {"kuentzelmann": "Küntzelmann et al. (2026), heavy-ion", "hahn": "Hahn et al. (2021), photon"}
ARCHIVE_SHORT = {"kuentzelmann": "Küntzelmann et al. (2026)", "hahn": "Hahn et al. (2021)"}
PANELS = [
    ("kuentzelmann", "53BP1", ["NHDF", "U87"]),
    ("kuentzelmann", "yH2AX", ["NHDF", "U87"]),
    ("hahn", "Mre11", ["HGF", "MCF7"]),
    ("hahn", "yH2AX", ["HGF", "MCF7"]),
]
LEADING_FEATURE = {
    ("kuentzelmann", "53BP1"): "scaleC_h1_betti_mean",
    ("kuentzelmann", "yH2AX"): "scaleC_h1_betti_var",
    ("hahn", "Mre11"): "scaleC_h1_landscape_peak_t",
    ("hahn", "yH2AX"): "scaleC_h0_betti_var",
}
HOMOLOGY_NAME = {"h0": "connected pieces", "h1": "loops"}


def load(res: Path, name: str):
    with open(res / name) as fh:
        return json.load(fh)


def tp_value(label: str) -> float:
    return float(label.rstrip("h"))


def marker_kwargs(shape: str, color: str, filled: bool, size: float = 6.2, other: str = "^"):
    """Archive shapes (circle, square) mark the main state; the other state (not significant, unirradiated, seeds disagree) is a
    triangle. Every symbol is solid: APS asks authors to avoid small open symbols, which fill in at print size."""
    return dict(
        marker=shape if filled else other,
        ms=size if (filled or other != "^") else size + 1.2,
        mfc=color,
        mec="white",
        mew=0.9,
    )


def logtime_axis(ax):
    ax.set_xscale("log")
    ax.set_xlabel("Time after irradiation (h)")


def panel_title(src, marker, extra=""):
    """Archive and radiation quality in the title of every panel (the legend no longer repeats them)."""
    return f"{ARCHIVE_SHORT[src]}\n{RADIATION[src]}, {MARKER_LABEL[marker]}{extra}"


def subheading(ax, text):
    ax.set_title(text, fontsize=S.TICK_SIZE, color=S.CHARCOAL, pad=7)


def bottom_legend(fig, handles, ncol, y=0.0, compact=False):
    extra = dict(columnspacing=0.9, handlelength=1.5, handletextpad=0.4, borderpad=0.35, labelspacing=0.3) if compact else {}
    return fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        framealpha=1.0,
        edgecolor="#C9C2D8",
        **extra,
    )


def key_marker(label, shape="o", filled=True, color=S.CHARCOAL, other="^"):
    return Line2D(
        [0],
        [0],
        marker=shape if filled else other,
        color="w",
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.9,
        ms=7 if (filled or other != "^") else 8.2,
        label=label,
    )


def key_line(label, color, ls="-", lw=S.LW_OBS):
    return Line2D([0], [0], color=color, lw=lw, ls=ls, label=label)


def archive_keys():
    return [key_marker(ARCHIVE_LABEL[a], ARCHIVE_SHAPE[a]) for a in ("kuentzelmann", "hahn")]


def check_ylabels(fig, stem):
    """A y-axis label must not run above its axes, where the panel letter sits."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bad = []
    for k, ax in enumerate(fig.axes):
        lab = ax.yaxis.label
        if lab.get_text():
            over = (lab.get_window_extent(rend).y1 - ax.get_window_extent(rend).y1) / fig.dpi * 72
            if over > 1.0:
                bad.append(f"axes {k}: label ends {over:.1f} pt above its axes")
    print(f"  y labels {stem}: {'inside their axes' if not bad else 'OVERFLOW ' + '; '.join(bad)}")


def finish(fig, rows, stem, notes):
    check_ylabels(fig, stem)
    fig.canvas.draw()
    S.align_panel_labels(fig, rows)
    S.savefig(fig, OUT / stem)
    pt, width = S.text_size_at_width(OUT / f"{stem}.png")
    notes += (
        f"\nPrinted at 15 cm the figure is {width:.1f} in wide as drawn; tick labels print at {pt:.1f} pt."
    )
    S.write_notes(OUT, stem, notes)


# population shape (View 3, tier T1)
def fig_population_shape(res: Path, stem="figure3_population_shape"):
    section = load(res, "step7_population_geometry.json")["section_A_population_geometry"]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0), gridspec_kw={"hspace": 0.62, "wspace": 0.42})
    notes = [
        "Source: step7_population_geometry.json, section A, t3_structure_by_timepoint (permutation p, 1,000 permutations)."
    ]
    for ax, (src, marker, _cells) in zip(axes.flat, PANELS):
        t3 = section[src][marker]["t3_structure_by_timepoint"]
        tps = sorted(t3, key=tp_value)
        x = [tp_value(t) for t in tps]
        n_sig = 0
        for tier, color, ls, lw in (
            ("raw", S.CHARCOAL, "--", S.LW),
            ("residualized_against_n_localisations", S.CHARCOAL, "-", S.LW_OBS),
        ):
            y = [t3[t][tier]["observed_w2_medoid_to_medoid"] for t in tps]
            sig = [t3[t][tier]["p_value_floor_corrected"] < 0.05 for t in tps]
            ax.plot(x, y, color=color, ls=ls, lw=lw, zorder=2)
            for xi, yi, si in zip(x, y, sig):
                ax.plot([xi], [yi], ls="none", zorder=4, **marker_kwargs(ARCHIVE_SHAPE[src], color, si))
            if tier != "raw":
                n_sig = sum(sig)
            notes.append(
                f"{src}/{marker} {tier}: "
                + ", ".join(f"{t}={v:.1f}" for t, v in zip(tps, y))
                + f"; significant {sum(sig)} of {len(sig)}"
            )
        ax.axhline(0, color=S.LIGHT, lw=0.8, zorder=1)
        logtime_axis(ax)
        ax.set_ylabel("Distance between\ngroup medoids (nm)")
        subheading(ax, panel_title(src, marker))
        print(f"  {src}/{marker}: residualized significant at {n_sig} of {len(tps)} timepoints")
    handles = [
        key_line("Raw", S.CHARCOAL, "--", S.LW),
        key_line("Count removed", S.CHARCOAL),
        key_marker("significant (permutation p < 0.05)"),
        key_marker("not significant", filled=False),
    ]
    bottom_legend(fig, handles, ncol=4, y=0.005)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.93, bottom=0.17)
    finish(fig, [list(axes[0]), list(axes[1])], stem, "\n".join(notes))


# leading descriptor by stratum (View 1, tier T3)
def feature_title(feat: str) -> str:
    hom = HOMOLOGY_NAME["h1" if "_h1_" in feat else "h0"]
    stat = (
        "Betti curve variance"
        if feat.endswith("betti_var")
        else (
            "Betti curve mean"
            if feat.endswith("betti_mean")
            else "landscape peak time" if "landscape_peak_t" in feat else feat
        )
    )
    hsym = "H_1" if "_h1_" in feat else "H_0"
    return f"${hsym}$ {stat} ({hom})"


def feature_ylabel(feat: str) -> str:
    if feat.endswith("betti_var"):
        return "Betti curve variance"
    if feat.endswith("betti_mean"):
        return "Betti curve mean"
    if "landscape_peak_t" in feat:
        return "Landscape\npeak time (nm)"
    return feat


def fig_dynamics(res: Path, stem="figure6_leading_descriptor"):
    probe = load(res, "step5_temporal_probes.json")["probe1_leading_feature_temporal"]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.1), gridspec_kw={"hspace": 0.62, "wspace": 0.46})
    notes = [
        "Source: step5_temporal_probes.json, probe 1; residualized layer re-centred on each panel's raw grand mean (shape and spread unshifted)."
    ]
    for ax, (src, marker, cells) in zip(axes.flat, PANELS):
        feat = LEADING_FEATURE[(src, marker)]
        res_f = probe[src][marker]["results"][feat]
        raw_rows = res_f["trajectory_raw"]
        grand = float(np.average([r["mean"] for r in raw_rows], weights=[r["n"] for r in raw_rows]))
        sig = bool(res_f.get("interaction_f_test", {}).get("significant_at_0.05_holm", False))
        for tier, ls, lw, shift in (
            ("trajectory_raw", "--", S.LW, 0.0),
            ("trajectory_residualised", "-", S.LW_OBS, grand),
        ):
            resid = tier == "trajectory_residualised"
            for ct in cells:
                rows = sorted(
                    (r for r in res_f[tier] if r["cell_type"] == ct), key=lambda r: r["timepoint_h"]
                )
                x = [r["timepoint_h"] for r in rows]
                y = [r["mean"] + shift for r in rows]
                se = [r["se"] for r in rows]
                color = S.tint(GROUP_COLOR[CELL_GROUP[ct]], 0.0)
                ax.errorbar(
                    x,
                    y,
                    yerr=se,
                    ls=ls,
                    lw=lw,
                    color=color,
                    elinewidth=0.9,
                    capsize=2.4,
                    capthick=0.9,
                    zorder=3 if resid else 2,
                    **marker_kwargs(ARCHIVE_SHAPE[src], color, sig or not resid, 5.4),
                )
                notes.append(
                    f"{src}/{marker} {ct} {tier}: " + ", ".join(f"{a:g}h={b:.3f}" for a, b in zip(x, y))
                )
        logtime_axis(ax)
        ax.set_ylabel(feature_ylabel(feat))
        subheading(ax, panel_title(src, marker, f": {feature_title(feat)}"))
        notes.append(f"{src}/{marker}: cell type by timepoint interaction Holm-significant: {sig}")
        print(f"  {src}/{marker} {feat}: interaction Holm-significant {sig}")
    handles = [
        key_line("Normal", NORMAL),
        key_line("Cancer", CANCER),
        key_line("Raw", S.CHARCOAL, "--", S.LW),
        key_line("Count removed", S.CHARCOAL),
        key_marker("significant interaction (Holm-corrected p < 0.05)"),
        key_marker("not significant", filled=False),
    ]
    bottom_legend(fig, handles, ncol=3, y=0.005)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.87, bottom=0.17)
    finish(fig, [list(axes[0]), list(axes[1])], stem, "\n".join(notes))


# discriminative spatial scale against time (View 2, tier T3)
HEADLINE = [
    ("hahn", "Mre11", "scaleC_h0", "lambda1"),
    ("kuentzelmann", "yH2AX", "scaleC_h1", "lambda1"),
    ("hahn", "yH2AX", "noise_h1", "lambda2"),
]
N_GRID = 300


def grid_to_nm(index, g_max):
    return index / (N_GRID - 1) * g_max


def fig_spatial_scale(res: Path, stem="figure7_spatial_scale"):
    s11 = load(res, "step11_temporal_position.json")
    grids = {
        row["label"]: (row["grid_min_nm"], row["grid_max_nm"]) for row in load(res, "step6_fl_results.json")
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.45), gridspec_kw={"wspace": 0.42})
    notes = [
        "Source: step11_temporal_position.json (seed-stable cores, six seeds) and step6_fl_results.json (grid limits)."
    ]
    for ax, (src, marker, scale, lam) in zip(axes, HEADLINE):
        key = f"{src}/{marker}/{scale}/{lam}"
        g_min, g_max = grids[key]
        color, shape = MARKER_COLOR[marker], ARCHIVE_SHAPE[src]
        resolved, contested, silent = [], [], []
        for row in s11[key]["trajectory"]:
            if row["timepoint"] == "control":
                continue
            tp = tp_value(row["timepoint"])
            core = row.get("seed_stable_core", [])
            if core:
                resolved.append(
                    (
                        tp,
                        grid_to_nm(np.mean(core), g_max),
                        grid_to_nm(min(core), g_max),
                        grid_to_nm(max(core), g_max),
                    )
                )
            elif row.get("all_seeds_selected_zero", False):
                silent.append(tp)
            else:
                picks = [
                    i
                    for ps in row.get("per_seed", [])
                    if ps.get("n_nz", 0) > 0
                    for i in ps.get("selected_indices", [])
                ]
                if picks:
                    contested.append(
                        (
                            tp,
                            grid_to_nm(np.mean(picks), g_max),
                            grid_to_nm(min(picks), g_max),
                            grid_to_nm(max(picks), g_max),
                        )
                    )
                else:
                    silent.append(tp)
        pts = sorted(resolved + contested)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=S.LW_OBS, zorder=3)
        for kind, rows_ in (("resolved", resolved), ("contested", contested)):
            for tp, pos, lo, hi in rows_:
                if hi > lo:
                    ax.errorbar(
                        [tp],
                        [pos],
                        yerr=[[pos - lo], [hi - pos]],
                        fmt="none",
                        ecolor=color,
                        elinewidth=0.9,
                        capsize=2.4,
                        capthick=0.9,
                        zorder=4,
                    )
                ax.plot(
                    [tp], [pos], ls="none", zorder=5, **marker_kwargs(shape, color, kind == "resolved", 6.0)
                )
        vals = [v for p in pts for v in p[1:]]
        lo_v, hi_v = min(vals), max(vals)
        span = max(hi_v - lo_v, 1.0)
        if marker == "Mre11":
            ax.axhline(g_max, color=S.CTRL, lw=0.8, ls=":", zorder=1)
            ax.annotate(
                "upper search limit",
                xy=(0.97, g_max),
                xycoords=("axes fraction", "data"),
                xytext=(0, 4),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=S.TICK_SIZE,
                style="italic",
                color=S.GRAY,
            )
            ax.set_ylim(lo_v - 0.15 * span, g_max + 0.30 * span)
        if silent:
            floor = lo_v - 0.10 * span
            ax.axhline(floor, color=S.LIGHT, lw=0.8, ls=":", zorder=1)
            for tp in silent:
                ax.plot(
                    [tp], [lo_v - 0.30 * span], marker="x", ms=7, mew=1.4, color=S.GRAY, ls="none", zorder=5
                )
                ax.annotate(
                    "no signal",
                    xy=(tp, lo_v - 0.30 * span),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=S.TICK_SIZE,
                    style="italic",
                    color=S.GRAY,
                )
            ax.set_ylim(lo_v - 0.45 * span, hi_v + 0.20 * span)
        logtime_axis(ax)
        ax.set_ylabel("Discriminative\nspatial scale (nm)")
        subheading(ax, panel_title(src, marker))
        notes.append(
            f"{key}: grid 0 to {g_max:.1f} nm; resolved {[(p[0], round(p[1], 1)) for p in resolved]}; contested {[(p[0], round(p[1], 1)) for p in contested]}; silent {silent}"
        )
        print(
            f"  {key}: grid maximum {g_max:.1f} nm; resolved at {len(resolved)}, contested at {len(contested)}, silent at {len(silent)} timepoints"
        )
    handles = (
        [key_line(MARKER_LABEL[m], MARKER_COLOR[m], lw=2.2) for m in ("Mre11", "yH2AX")]
        + [
            key_marker("scale resolved (seeds agree)"),
            key_marker("contested (seeds disagree)", filled=False),
        ]
    )
    bottom_legend(fig, handles, ncol=2, y=0.0)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.30)
    finish(fig, [list(axes)], stem, "\n".join(notes))


# persistence above the control baseline (View 3, tier T4a)
def fig_persistence(res: Path, stem="figure5_persistence"):
    sec = load(res, "step7_population_geometry.json")["section_B_baseline_return"]
    holm = load(res, "step14_holm_t4a.json")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.4), gridspec_kw={"hspace": 0.62, "wspace": 0.46})
    notes = [
        "Source: step7 section B (medoid-to-medoid Wasserstein distance of each timepoint to its own control) and step14 (Holm correction within stratum)."
    ]
    for ax, (src, marker, cells) in zip(axes.flat, PANELS):
        for ct in cells:
            entry = sec[src][f"{ct}/{marker}"]["tests_vs_control"]
            h = holm[src][f"{ct}/{marker}"]
            tps = sorted(entry, key=tp_value)
            x = [tp_value(t) for t in tps]
            color = GROUP_COLOR[CELL_GROUP[ct]]
            for tier, hkey, ls, lw, tint in (
                ("raw", "raw_holm", "--", S.LW, 0.0),
                ("residualized_against_n_localisations", "residualized_holm", "-", S.LW_OBS, 0.0),
            ):
                y = [entry[t][tier]["observed_w2_medoid_to_medoid"] for t in tps]
                sig = [h[hkey][t]["significant_at_0.05"] for t in tps]
                c = S.tint(color, tint)
                ax.plot(x, y, ls=ls, lw=lw, color=c, zorder=2 if tier == "raw" else 3)
                for xi, yi, si in zip(x, y, sig):
                    if tier != "raw":
                        ax.plot(
                            [xi], [yi], ls="none", zorder=5, **marker_kwargs(ARCHIVE_SHAPE[src], c, si, 5.4)
                        )
                    else:
                        ax.plot(
                            [xi], [yi], ls="none", marker=ARCHIVE_SHAPE[src], ms=3.4, mfc=c, mec=c, zorder=4
                        )
                notes.append(
                    f"{src}/{ct}/{marker} {tier}: "
                    + ", ".join(f"{t}={v:.0f}{'*' if s else ''}" for t, v, s in zip(tps, y, sig))
                )
        ax.axhline(0, color=S.LIGHT, lw=0.8, zorder=1)
        logtime_axis(ax)
        ax.set_ylabel("Distance from the\ncontrol medoid (nm)")
        subheading(ax, panel_title(src, marker))
        survivors = {
            ct: h_
            for ct, h_ in (
                (ct, holm[src][f"{ct}/{marker}"]["timepoints_surviving_residualized"]) for ct in cells
            )
        }
        print(f"  {src}/{marker}: residualized timepoints surviving Holm {survivors}")
    handles = [
        key_line("Normal", NORMAL),
        key_line("Cancer", CANCER),
        key_line("Raw", S.CHARCOAL, "--", S.LW),
        key_line("Count removed", S.CHARCOAL),
        key_marker("significant (Holm-corrected p < 0.05)"),
        key_marker("not significant", filled=False),
    ]
    bottom_legend(fig, handles, ncol=3, y=0.005)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.17)
    finish(fig, [list(axes[0]), list(axes[1])], stem, "\n".join(notes))


# orientation on real nuclei, and the architecture (Figure 1)
LOOP_COLOR = S.ROSE
ZOOM_WIDTH = 1600.0
ZOOM_OFFSET = (0.0, -1900.0)


def discs(points, window, radius, pix=8.0):
    """Union of discs of the given radius around the points, as a boolean image over the window."""
    from scipy.ndimage import distance_transform_edt

    x0, y0, x1, y1 = window
    pad = radius + pix
    nx, ny = int((x1 - x0 + 2 * pad) / pix), int((y1 - y0 + 2 * pad) / pix)
    grid = np.zeros((ny, nx), bool)
    ix = ((points[:, 0] - (x0 - pad)) / pix).astype(int)
    iy = ((points[:, 1] - (y0 - pad)) / pix).astype(int)
    keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    grid[iy[keep], ix[keep]] = True
    union = distance_transform_edt(~grid) * pix <= radius
    cut = int(pad / pix)
    return (
        union[cut : cut + int((y1 - y0) / pix), cut : cut + int((x1 - x0) / pix)],
        grid[cut : cut + int((y1 - y0) / pix), cut : cut + int((x1 - x0) / pix)],
    )


def classify(union, pix=8.0, min_loop_nm2=1500.0):
    """Components and loops of the union of discs that do not touch the window edge."""
    from scipy.ndimage import label

    def inner(mask):
        lab, n = label(mask)
        border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
        keep = np.zeros_like(mask)
        for k in range(1, n + 1):
            if k not in border and (lab == k).sum() * pix * pix >= min_loop_nm2:
                keep |= lab == k
        return keep

    return inner(union), inner(~union)


def draw_nucleus(ax, points, color, title):
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    ring = points[hull.vertices]
    ax.fill(ring[:, 0], ring[:, 1], color=S.CREAM, zorder=1, lw=0)
    ax.plot(*np.vstack([ring, ring[:1]]).T, color=S.LIGHT, lw=0.6, zorder=2)
    ax.scatter(points[:, 0], points[:, 1], s=1.4, color=color, lw=0, zorder=3)
    ax.set_aspect("equal")
    ax.axis("off")
    x0, y0 = points[:, 0].min(), points[:, 1].min()
    ax.plot([x0, x0 + 2000], [y0 - 600, y0 - 600], color=S.CHARCOAL, lw=1.2, clip_on=False)
    ax.text(x0 + 1000, y0 - 900, "2 \u00b5m", ha="center", va="top", fontsize=S.TICK_SIZE, color=S.CHARCOAL)
    ax.set_title(title, fontsize=S.TICK_SIZE, color=S.CHARCOAL, pad=4)


def fig_orientation(res: Path, stem="figure1_orientation"):
    example = HERE / "data" / "orientation_example.npz"
    if not example.exists():
        print(
            "  data/orientation_example.npz is missing; run prepare_orientation_example.py first. Skipping figure 1."
        )
        return
    data = np.load(example)
    fig = plt.figure(figsize=(10.2, 7.0))
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[3.0, 3.1],
        hspace=0.42,
        wspace=0.18,
        left=0.055,
        right=0.985,
        top=0.95,
        bottom=0.10,
    )
    ax_n, ax_c, ax_d = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    notes = [
        "Real nuclei: K\u00fcntzelmann et al. archive, gamma-H2AX, 4 h after irradiation; one nucleus per cell line, chosen as the one whose localization count is closest to the pooled median (see prepare_orientation_example.py).",
        "Clouds are the uniform random subsample of 2,000 localizations used by the pipeline; diagrams equal the cached diagrams.",
    ]
    for ax, ct, color, name in ((ax_n, "NHDF", NORMAL, "NHDF, normal"), (ax_c, "U87", CANCER, "U87, cancer")):
        pts = data[f"{ct}_points"]
        draw_nucleus(ax, pts, color, f"{name}: {int(data[f'{ct}_n'][0]):,} localizations")
        notes.append(
            f"{ct}: {int(data[f'{ct}_n'][0])} localizations, 2000 drawn; H0 bars {len(data[f'{ct}_h0'])}, H1 bars {len(data[f'{ct}_h1'])}"
        )
    for ct, color, shape in (("NHDF", NORMAL, "o"), ("U87", CANCER, "^")):
        h0 = data[f"{ct}_h0"]
        h0 = h0[np.isfinite(h0[:, 1])]
        h1 = data[f"{ct}_h1"]
        ax_d.plot(
            h0[:, 0], h0[:, 1], ls="none", marker="o", ms=2.0, mfc=S.tint(color, 0.35), mec="none", zorder=3
        )
        ax_d.plot(
            h1[:, 0], h1[:, 1], ls="none", marker="^", ms=3.6, mfc=color, mec="white", mew=0.3, zorder=4
        )
    lim = 1200
    ax_d.plot([0, lim], [0, lim], color=S.LIGHT, lw=0.8, ls="--", zorder=1)
    ax_d.set_xlim(-30, lim)
    ax_d.set_ylim(-30, lim)
    ax_d.set_aspect("equal")
    ax_d.set_xlabel("Birth radius (nm)")
    ax_d.set_ylabel("Death radius (nm)")
    ax_d.set_title("Persistence diagrams", fontsize=S.TICK_SIZE, pad=4)
    handles = [
        key_marker("connected piece", "o", color=S.GRAY),
        key_marker("loop", "^", color=S.GRAY),
    ]
    # in the empty region under the diagonal (death is never smaller than birth), where it covers no point
    ax_d.legend(handles=handles, loc="lower right", ncol=1, framealpha=1.0, edgecolor="#C9C2D8", fontsize=S.LEGEND_SIZE, borderaxespad=0.3, handletextpad=0.4)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    pts = data["U87_points"]
    # a 1.6 um window of the U87 nucleus chosen so that the three radii show what a point cloud, a connected piece and a single loop look like:
    # separate pieces at 250 nm, one clear piece at 450 nm, one clear loop at 600 nm (found by a grid search over window positions, offsets in nm)
    cx, cy = np.median(pts[:, 0]), np.median(pts[:, 1])
    cx, cy = cx + ZOOM_OFFSET[0], cy + ZOOM_OFFSET[1]
    half = ZOOM_WIDTH / 2.0
    window = (cx - half, cy - half, cx + half, cy + half)
    ax_c.add_patch(plt.Rectangle((window[0], window[1]), ZOOM_WIDTH, ZOOM_WIDTH, fill=False, ec=S.CHARCOAL, lw=0.9, zorder=5))
    radii = (250, 450, 600)
    row2 = []
    for j, r in enumerate(radii):
        ax = fig.add_subplot(gs[1, j])
        union, grid = discs(pts, window, r / 2.0, pix=4.0)
        comp, loop = classify(union, pix=4.0)
        rgb = np.ones(union.shape + (3,))
        rgb[union] = np.array([int(S.tint(CANCER, 0.78)[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        rgb[comp] = np.array([int(S.tint(CANCER, 0.15)[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        rgb[loop] = np.array([int(LOOP_COLOR[i : i + 2], 16) for i in (1, 3, 5)]) / 255
        ax.imshow(
            rgb, origin="lower", extent=(window[0], window[2], window[1], window[3]), interpolation="nearest"
        )
        sel = (
            (pts[:, 0] > window[0])
            & (pts[:, 0] < window[2])
            & (pts[:, 1] > window[1])
            & (pts[:, 1] < window[3])
        )
        ax.scatter(pts[sel, 0], pts[sel, 1], s=7.0, color=S.CHARCOAL, lw=0, zorder=3)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.plot(
            [window[0] + 120, window[0] + 620], [window[1] + 130, window[1] + 130], color=S.CHARCOAL, lw=1.2
        )
        ax.text(
            window[0] + 370,
            window[1] + 190,
            "0.5 \u00b5m",
            ha="center",
            va="bottom",
            fontsize=S.TICK_SIZE,
            bbox=dict(fc="white", ec="none", pad=1.2),
            zorder=6,
        )
        ax.set_title(f"Radius r = {r} nm", fontsize=S.TICK_SIZE, pad=4)
        for sp in ax.spines.values():
            sp.set_color(S.LIGHT)
            sp.set_linewidth(0.6)
        ax.grid(False)
        row2.append(ax)
        notes.append(
            f"r = {r} nm: discs of radius r/2 around the points of the U87 nucleus inside the boxed {ZOOM_WIDTH / 1000:.1f} um window of panel (b)"
        )
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis("off")
    handles = [
        key_marker("point", "o", color=S.CHARCOAL),
        plt.Rectangle((0, 0), 1, 1, fc=S.tint(CANCER, 0.78), ec="none", label="disc of radius r/2"),
        plt.Rectangle((0, 0), 1, 1, fc=S.tint(CANCER, 0.15), ec="none", label="connected piece"),
        plt.Rectangle((0, 0), 1, 1, fc=LOOP_COLOR, ec="none", label="loop (hole)"),
    ]
    legend_ax.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.22),
        framealpha=1.0,
        edgecolor="#C9C2D8",
    )
    fig.canvas.draw()
    S.align_panel_labels(fig, [[ax_n, ax_c, ax_d], row2], labels=["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"])
    check_ylabels(fig, stem)
    S.savefig(fig, OUT / stem, print_w_cm=13.3)
    pt, width = S.text_size_at_width(OUT / f"{stem}.png", width_cm=13.3)
    S.write_notes(
        OUT,
        stem,
        "\n".join(notes)
        + f"\nPrinted at 13.3 cm the figure is {width:.1f} in wide as drawn; tick labels print at {pt:.1f} pt.",
    )


ORDER = [("kuentzelmann", "NHDF"), ("kuentzelmann", "U87"), ("hahn", "HGF"), ("hahn", "MCF7")]


def interval(ax, x, lo, hi, color, cap=0.07, lw=S.LW_OBS):
    ax.plot([x, x], [lo, hi], color=color, lw=lw, zorder=3)
    for v in (lo, hi):
        ax.plot([x - cap, x + cap], [v, v], color=color, lw=lw, zorder=3)


def estimate(est, view, archive, group, subset, level, panel=""):
    for r in est:
        key = (r["view"], r["archive"], r["group"], r["subset"], r["level"], r["panel"])
        if key == (view, archive, group, subset, level, panel):
            return r
    raise KeyError((view, archive, group, subset, level, panel))


def fmt_p(p):
    return f"p = {p:.1e}".replace("e-0", "e-") if p < 0.001 else f"p = {p:.3f}"


LEVELS3 = (("raw", -0.27, 0.62, "////"), ("timepoint", 0.0, 0.35, None), ("timepoint_count", 0.27, 0.0, None))
STRATA_VIEW2 = [
    ("hahn/Mre11-yH2AX/scaleC_h0", "hahn", "MRE11\u2013\u03b3H2AX\nnuclear-field\nscale"),
    ("kuentzelmann/yH2AX-53BP1/scaleC_h1", "kuentzelmann", "\u03b3H2AX\u201353BP1\nnuclear-field\nscale"),
    ("hahn/yH2AX-Mre11/noise_h1", "hahn", "\u03b3H2AX\u2013MRE11\nnoise\nscale"),
]


def level_bars(ax, x, items, view, notes):
    """Three bars (raw, timepoint removed, audited) at position x; the audited bar carries its interval and annotation."""
    for archive, group, color, panel in items:
        for level, dx, tint, hatch in LEVELS3:
            r = estimate_cache[(view, archive, group, "all", level, panel)]
            c = S.tint(color, tint)
            ax.bar(
                x + dx,
                r["rho"],
                width=0.24,
                color=c,
                edgecolor=S.tint(color, 0.3) if hatch else c,
                hatch=hatch,
                lw=0.5,
                zorder=2,
            )
            if level == "timepoint_count":
                interval(ax, x + dx, r["ci_lo"], r["ci_hi"], S.CHARCOAL, cap=0.06, lw=S.LW)
                top = max(
                    r["ci_hi"],
                    estimate_cache[(view, archive, group, "all", "raw", panel)]["rho"],
                    estimate_cache[(view, archive, group, "all", "timepoint", panel)]["rho"],
                )
                ax.text(
                    x,
                    top + 0.02,
                    f"\u03c1 = {r['rho']:.3f}\n{fmt_p(r['p'])}",
                    ha="center",
                    va="bottom",
                    fontsize=S.TICK_SIZE,
                    color=S.CHARCOAL,
                )
                notes.append(
                    f"{view} {archive}/{group} {panel}: n={r['n']} rho={r['rho']} CI [{r['ci_lo']}, {r['ci_hi']}] {fmt_p(r['p'])}"
                )
        x += 1.0


estimate_cache = {}


def fig_coupling(res: Path, stem="figure4_coupling"):
    st = load(res, "step20_coupling_controls.json")
    est, diff = st["estimates"], st["cancer_minus_normal"]
    estimate_cache.clear()
    estimate_cache.update(
        {(r["view"], r["archive"], r["group"], r["subset"], r["level"], r["panel"]): r for r in est}
    )
    fig = plt.figure(figsize=(10.1, 9.0))
    gs = fig.add_gridspec(
        2,
        2,
        hspace=0.62,
        wspace=0.40,
        left=0.09,
        right=0.985,
        top=0.95,
        bottom=0.17,
        width_ratios=[1.12, 1.0],
    )
    ax_a, ax_b, ax_c, ax_d = (
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    )
    notes = [
        "Source: step20_coupling_controls.json (95% percentile bootstrap over nuclei, 2,000 draws, residualization refit in every draw). Levels: raw, timepoint removed, timepoint and count removed (audited)."
    ]
    # (a) View 3 by cell line
    x_of = {"NHDF": 0.0, "U87": 1.0, "HGF": 2.6, "MCF7": 3.6}
    for archive, ct in ORDER:
        level_bars(ax_a, x_of[ct], [(archive, ct, GROUP_COLOR[CELL_GROUP[ct]], "")], "view3", notes)
    ax_a.axhline(0, color=S.LIGHT, lw=0.8)
    ax_a.set_xticks([x_of[c] for _, c in ORDER])
    ax_a.set_xticklabels([CELL_LABEL[c] for _, c in ORDER])
    for centre, label in (
        (0.5, "K\u00fcntzelmann et al. (2026)\nheavy-ion: 53BP1 \u2194 \u03b3H2AX"),
        (3.1, "Hahn et al. (2021)\nphoton: MRE11 \u2194 \u03b3H2AX"),
    ):
        ax_a.text(
            centre,
            -0.27,
            label,
            transform=ax_a.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=S.TICK_SIZE,
        )
    ax_a.set_ylabel("Coupling strength\n(Spearman \u03c1)")
    ax_a.set_ylim(0, 1.0)
    subheading(ax_a, "Whole-diagram distance (View 3)")
    # (b) View 2 pooled
    for k, (panel, archive, label) in enumerate(STRATA_VIEW2):
        level_bars(ax_b, k * 1.5, [(archive, "pooled", S.GRAY, panel)], "view2", notes)
    ax_b.axhline(0, color=S.LIGHT, lw=0.8)
    ax_b.set_xticks([k * 1.5 for k in range(3)])
    ax_b.set_xticklabels([s[2] for s in STRATA_VIEW2])
    ax_b.set_ylabel("Coupling at the confirmed\nscale (Spearman \u03c1)")
    ax_b.set_ylim(0, 0.6)
    subheading(ax_b, "Persistence landscape (View 2)")
    # (c) cancer minus normal
    rows = [
        ("view3", "kuentzelmann", "", "Distance, K\u00fcntzelmann et al."),
        ("view3", "hahn", "", "Distance, Hahn et al."),
    ]
    short = {
        "hahn/Mre11-yH2AX/scaleC_h0": "Landscape, nuclear-field, Hahn et al.",
        "kuentzelmann/yH2AX-53BP1/scaleC_h1": "Landscape, nuclear-field, K\u00fcntzelmann et al.",
        "hahn/yH2AX-Mre11/noise_h1": "Landscape, noise, Hahn et al.",
    }
    rows += [("view2", a, p, short[p]) for p, a, _ in STRATA_VIEW2]
    for i, (view, archive, panel, label) in enumerate(rows):
        y = len(rows) - 1 - i
        d = next(
            e
            for e in diff
            if (e["view"], e["archive"], e["subset"], e["level"], e["panel"])
            == (view, archive, "all", "timepoint_count", panel)
        )
        ax_c.plot([d["boot_ci_lo"], d["boot_ci_hi"]], [y, y], color=S.CHARCOAL, lw=S.LW_OBS, zorder=3)
        for v in (d["boot_ci_lo"], d["boot_ci_hi"]):
            ax_c.plot([v, v], [y - 0.09, y + 0.09], color=S.CHARCOAL, lw=S.LW_OBS, zorder=3)
        ax_c.plot(
            [d["difference"]],
            [y],
            ls="none",
            zorder=4,
            **marker_kwargs(ARCHIVE_SHAPE[archive], S.CHARCOAL, True, 6.4),
        )
        ax_c.text(
            -0.33,
            y + 0.3,
            label,
            ha="left",
            va="center",
            fontsize=S.TICK_SIZE,
            bbox=dict(fc="white", ec="none", pad=1.5),
            zorder=6,
        )
        notes.append(
            f"difference {view} {archive} {panel}: {d['difference']} CI [{d['boot_ci_lo']}, {d['boot_ci_hi']}]"
        )
    ax_c.axvline(0, color=S.GRAY, lw=0.8, zorder=1)
    ax_c.set_yticks([])
    ax_c.set_ylim(-0.6, len(rows) - 0.3)
    ax_c.set_xlim(-0.35, 0.7)
    ax_c.set_xlabel("Cancer minus normal (difference of \u03c1)")
    ax_c.grid(axis="y", visible=False)
    subheading(ax_c, "Difference between cell lines")
    # (d) unirradiated and irradiated
    for archive, ct in ORDER:
        color = GROUP_COLOR[CELL_GROUP[ct]]
        for subset, dx, filled in (("sham", -0.12, False), ("irradiated", 0.12, True)):
            r = estimate_cache[("view3", archive, ct, subset, "timepoint_count", "")]
            interval(ax_d, x_of[ct] + dx, r["ci_lo"], r["ci_hi"], color)
            ax_d.plot(
                [x_of[ct] + dx],
                [r["rho"]],
                ls="none",
                zorder=4,
                **marker_kwargs(ARCHIVE_SHAPE[archive], color, filled, 6.4, other="s"),
            )
            notes.append(
                f"View 3 {archive}/{ct} {subset}: n={r['n']} rho={r['rho']} CI [{r['ci_lo']}, {r['ci_hi']}]"
            )
    ax_d.axhline(0, color=S.LIGHT, lw=0.8)
    ax_d.set_xticks([x_of[c] for _, c in ORDER])
    ax_d.set_xticklabels([CELL_LABEL[c] for _, c in ORDER])
    ax_d.set_ylabel("Coupling strength\n(Spearman \u03c1)")
    ax_d.set_ylim(-0.6, 0.9)
    subheading(ax_d, "Unirradiated and irradiated nuclei")
    grey = S.GRAY
    handles = [
        key_line("Normal line", NORMAL, lw=6),
        key_line("Cancer line", CANCER, lw=6),
        Patch(fc=S.tint(grey, 0.62), ec=S.tint(grey, 0.3), hatch="////", label="raw (descriptive)"),
        Patch(fc=S.tint(grey, 0.35), ec="none", label="timepoint removed"),
        Patch(fc=grey, ec="none", label="timepoint and count removed (audited)"),
        key_marker("irradiated (d)"),
        key_marker("unirradiated (d)", filled=False, other="s"),
    ]
    bottom_legend(fig, handles, ncol=3, y=0.005)
    finish(fig, [[ax_a, ax_b], [ax_c, ax_d]], stem, "\n".join(notes))


# Figures 3 to 8 are drawn by make_figures_3_to_9.py (PRE layouts); the functions above for them are the earlier
# full-width 2 x 2 versions, kept for reference. Figure 2 is drawn by make_figure2_architecture.py.
FIGURES = {"figure1": fig_orientation}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results", type=Path, default=HERE.parent / "results", help="folder with the step outputs"
    )
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for name, fn in FIGURES.items():
        if args.only and name not in args.only:
            continue
        print(name)
        fn(args.results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
