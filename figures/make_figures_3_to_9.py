#!/usr/bin/env python3
"""Figures 3 to 9 of the paper, in the layouts that Physical Review E publishes (one column, 1.5 or 2 columns): single-column figures are
stacks of panels, wide figures one row of two or three panels. Layouts:

  Figure 3  1.5 columns, three rows of snapshots of simulated nuclei    (coupling, return to baseline, spatial scale; make_figure3_simulated_nuclei.py)
  Figure 4  single column, four stacked panels sharing one time axis     (population shape)
  Figure 5  1.5 columns, one row of two panels                           (coupling by correction level, views 3 and 2)
  Figure 6  1.5 columns, one row of two panels                           (cancer minus normal; irradiated and unirradiated)
  Figure 7  single column, four stacked panels                          (persistence above the control baseline)
  Figure 8  single column, four stacked panels                          (leading discriminative descriptor)
  Figure 9  1.5 columns, one row of three panels                         (discriminative spatial scale), one color

Layouts are drawn in "canvas inches": a canvas of 4.9 in prints at 8.6 cm (column) and one of 7.6 in at 13.3 cm (1.5 columns), so the
12 pt canvas text prints at 8.3 pt, above the 8.2 pt floor (capitals 2 mm). figure_layout_check.audit checks every figure for overflow.

Run:  python make_figures_3_to_9.py [--results DIR] [--only figure3 ...]
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import figure_style as S
import make_figure1_orientation as M

OUT = M.OUT
COL_W, FULL_W = 4.9, 10.2  # canvas widths (inches) that print at 8.6 cm (one column) and 18.0 cm (full width); wide figures are set 1.5 columns (13.3 cm) wide in LaTeX
COL_CM, FULL_CM = 8.6, 13.3
FS = S.TICK_SIZE  # 12 pt canvas text
LINE = 0.24  # canvas inches per text line at 12 pt


# ---------------------------------------------------------------------------------------------------------------------
# layout helpers
# ---------------------------------------------------------------------------------------------------------------------
def panel_header(fig, ax, letter, text, letter_in, W, H):
    """Panel letter and title above an axes, both placed from absolute positions (nothing depends on the title width).
    letter_in is where the letter starts; the title starts 0.38 in to its right."""
    pos = ax.get_position()
    y = pos.y1 + 0.13 / H
    fig.text(letter_in / W, y, f"({letter})", fontsize=FS, fontweight="bold", color=S.CHARCOAL, ha="left", va="bottom")
    fig.text((letter_in + 0.40) / W, y, text, fontsize=FS, color=S.CHARCOAL, ha="left", va="bottom", linespacing=1.15)


def stack_axes(n, panel_h, title_lines=1, left=1.25, right=0.12, gap=0.16, legend_rows=3, title_x=0.42):
    """n panels in one column sharing the (bottom) time axis, with a figure legend underneath. All sizes in canvas inches."""
    W = COL_W
    th = LINE * title_lines + 0.18
    bottom = 0.75 + legend_rows * 0.27 + 0.22
    top = 0.04
    H = top + n * (th + panel_h) + (n - 1) * gap + bottom
    fig = plt.figure(figsize=(W, H))
    axes, y = [], H - top
    for i in range(n):
        y -= th
        ybot = y - panel_h
        ax = fig.add_axes([left / W, ybot / H, (W - left - right) / W, panel_h / H], sharex=axes[0] if axes else None)
        S.style_ax(ax)
        ax.set_xscale("log")
        axes.append(ax)
        y = ybot - gap
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time after irradiation (h)")
    axes[0].set_xlim(0.055, 70)
    return fig, axes, W, H


def stack_legend(fig, handles, ncol=2, y_in=0.05, H=None, columnspacing=1.2):
    return fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, y_in / H),
        ncol=ncol,
        framealpha=1.0,
        edgecolor="#C9C2D8",
        fontsize=FS,
        columnspacing=columnspacing,
        handletextpad=0.5,
    )


def finish_native(fig, stem, notes, print_cm):
    fig.canvas.draw()
    S.savefig(fig, OUT / stem, print_w_cm=print_cm)
    S.write_notes(OUT, stem, "\n".join(notes) if isinstance(notes, list) else notes)


def try_legend(ax, handles, locs, ncol=1):
    """Place an inside legend at the first corner that covers no data point, curve, bar or text (figure_layout_check logic)."""
    import figure_layout_check

    fig = ax.figure
    for loc in locs:
        lg = ax.legend(handles=handles, loc=loc, ncol=ncol, framealpha=1.0, edgecolor="#C9C2D8", fontsize=FS, borderaxespad=0.4, handletextpad=0.4)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        b = lg.get_window_extent(r)
        pts, bars = figure_layout_check._data_boxes(ax)
        hit = len(pts) and ((pts[:, 0] > b.x0) & (pts[:, 0] < b.x1) & (pts[:, 1] > b.y0) & (pts[:, 1] < b.y1)).any()
        hit = hit or any(figure_layout_check._overlap(b, bb) for bb in bars)
        for t in ax.texts:
            if t.get_visible() and figure_layout_check._overlap(b, t.get_window_extent(r)):
                hit = True
        if not hit:
            return lg
        lg.remove()
    print(f"  no clean corner for the legend of {ax.get_title() or ax.get_ylabel()!r}; using {locs[0]}")
    return ax.legend(handles=handles, loc=locs[0], ncol=ncol, framealpha=1.0, edgecolor="#C9C2D8", fontsize=FS)


def ylabel_two_lines(feat: str) -> str:
    if feat.endswith("betti_var"):
        return "Betti curve\nvariance"
    if feat.endswith("betti_mean"):
        return "Betti curve\nmean"
    if "landscape_peak_t" in feat:
        return "Landscape\npeak time (nm)"
    return feat


def title_of(src, marker):
    return f"{M.ARCHIVE_SHORT[src]}, {M.RADIATION[src]}, {M.MARKER_LABEL[marker]}"


# ---------------------------------------------------------------------------------------------------------------------
# Figure 3: population shape (single column, four rows)
# ---------------------------------------------------------------------------------------------------------------------
def draw_figure4_population_shape(res: Path, stem="figure4_population_shape"):
    section = M.load(res, "step7_population_geometry.json")["section_A_population_geometry"]
    fig, axes, W, H = stack_axes(4, 1.70, legend_rows=2)
    notes = ["Source: step7_population_geometry.json, section A, t3_structure_by_timepoint (permutation p, 1,000 permutations)."]
    for ax, (src, marker, _c), letter in zip(axes, M.PANELS, "abcd"):
        t3 = section[src][marker]["t3_structure_by_timepoint"]
        tps = sorted(t3, key=M.tp_value)
        x = [M.tp_value(t) for t in tps]
        n_sig = 0
        for tier, ls, lw in (("raw", "--", S.LW), ("residualized_against_n_localisations", "-", S.LW_OBS)):
            y = [t3[t][tier]["observed_w2_medoid_to_medoid"] for t in tps]
            sig = [t3[t][tier]["p_value_floor_corrected"] < 0.05 for t in tps]
            ax.plot(x, y, color=S.FOCUS, ls=ls, lw=lw, zorder=2)
            for xi, yi, si in zip(x, y, sig):
                ax.plot([xi], [yi], ls="none", zorder=4, **M.marker_kwargs("o", S.FOCUS, si, 5.4))
            if tier != "raw":
                n_sig = sum(sig)
            notes.append(f"{src}/{marker} {tier}: " + ", ".join(f"{t}={v:.1f}" for t, v in zip(tps, y)) + f"; significant {sum(sig)} of {len(sig)}")
        ax.axhline(0, color=S.LIGHT, lw=0.8, zorder=1).set_gid("ref")
        ax.set_ylabel("Distance\nbetween group\nmedoids (nm)")
        panel_header(fig, ax, letter, title_of(src, marker), 0.05, W, H)
        print(f"  {src}/{marker}: residualized significant at {n_sig} of {len(tps)} timepoints")
    handles = [
        M.key_line("Raw", S.FOCUS, "--", S.LW),
        M.key_line("Count removed", S.FOCUS),
        M.key_marker("p < 0.05 (permutation)"),
        M.key_marker("not significant", filled=False),
    ]
    stack_legend(fig, handles, 2, H=H)
    finish_native(fig, stem, notes, COL_CM)


# ---------------------------------------------------------------------------------------------------------------------
# Figure 6: persistence above the control baseline (single column, four rows)
# ---------------------------------------------------------------------------------------------------------------------
def draw_figure7_persistence(res: Path, stem="figure7_persistence"):
    sec = M.load(res, "step7_population_geometry.json")["section_B_baseline_return"]
    holm = M.load(res, "step14_holm_t4a.json")
    fig, axes, W, H = stack_axes(4, 1.70, legend_rows=3)
    notes = ["Source: step7 section B (medoid-to-medoid Wasserstein distance of each timepoint to its own control) and step14 (Holm correction within stratum)."]
    for ax, (src, marker, cells), letter in zip(axes, M.PANELS, "abcd"):
        for ct in cells:
            entry = sec[src][f"{ct}/{marker}"]["tests_vs_control"]
            h = holm[src][f"{ct}/{marker}"]
            tps = sorted(entry, key=M.tp_value)
            x = [M.tp_value(t) for t in tps]
            color = M.GROUP_COLOR[M.CELL_GROUP[ct]]
            for tier, hkey, ls, lw in (("raw", "raw_holm", "--", S.LW), ("residualized_against_n_localisations", "residualized_holm", "-", S.LW_OBS)):
                y = [entry[t][tier]["observed_w2_medoid_to_medoid"] for t in tps]
                sig = [h[hkey][t]["significant_at_0.05"] for t in tps]
                ax.plot(x, y, ls=ls, lw=lw, color=color, zorder=2 if tier == "raw" else 3)
                for xi, yi, si in zip(x, y, sig):
                    if tier != "raw":
                        ax.plot([xi], [yi], ls="none", zorder=5, **M.marker_kwargs("o", color, si, 5.4))
                    else:
                        ax.plot([xi], [yi], ls="none", marker="o", ms=3.4, mfc=color, mec=color, zorder=4)
                notes.append(f"{src}/{ct}/{marker} {tier}: " + ", ".join(f"{t}={v:.0f}{'*' if s else ''}" for t, v, s in zip(tps, y, sig)))
        ax.axhline(0, color=S.LIGHT, lw=0.8, zorder=1).set_gid("ref")
        ax.set_ylabel("Distance from\ncontrol medoid\n(nm)")
        panel_header(fig, ax, letter, title_of(src, marker), 0.05, W, H)
        survivors = {ct: holm[src][f"{ct}/{marker}"]["timepoints_surviving_residualized"] for ct in cells}
        print(f"  {src}/{marker}: residualized timepoints surviving Holm {survivors}")
    handles = [
        M.key_line("Normal", M.NORMAL),
        M.key_line("Cancer", M.CANCER),
        M.key_line("Raw", S.CHARCOAL, "--", S.LW),
        M.key_line("Count removed", S.CHARCOAL),
        M.key_marker("p < 0.05 (Holm)"),
        M.key_marker("not significant", filled=False),
    ]
    stack_legend(fig, handles, 2, H=H)
    finish_native(fig, stem, notes, COL_CM)


# ---------------------------------------------------------------------------------------------------------------------
# Figure 7: leading discriminative descriptor (single column, four rows)
# ---------------------------------------------------------------------------------------------------------------------
def draw_figure8_leading_descriptor(res: Path, stem="figure8_leading_descriptor"):
    probe = M.load(res, "step5_temporal_probes.json")["probe1_leading_feature_temporal"]
    fig, axes, W, H = stack_axes(4, 1.45, title_lines=2, legend_rows=3)
    notes = ["Source: step5_temporal_probes.json, probe 1; residualized layer re-centred on each panel's raw grand mean (shape and spread unshifted)."]
    for ax, (src, marker, cells), letter in zip(axes, M.PANELS, "abcd"):
        feat = M.LEADING_FEATURE[(src, marker)]
        res_f = probe[src][marker]["results"][feat]
        raw_rows = res_f["trajectory_raw"]
        grand = float(np.average([r["mean"] for r in raw_rows], weights=[r["n"] for r in raw_rows]))
        sig = bool(res_f.get("interaction_f_test", {}).get("significant_at_0.05_holm", False))
        for tier, ls, lw, shift in (("trajectory_raw", "--", S.LW, 0.0), ("trajectory_residualised", "-", S.LW_OBS, grand)):
            resid = tier == "trajectory_residualised"
            for ct in cells:
                rows = sorted((r for r in res_f[tier] if r["cell_type"] == ct), key=lambda r: r["timepoint_h"])
                x = [r["timepoint_h"] for r in rows]
                y = [r["mean"] + shift for r in rows]
                se = [r["se"] for r in rows]
                color = M.GROUP_COLOR[M.CELL_GROUP[ct]]
                ax.errorbar(x, y, yerr=se, ls=ls, lw=lw, color=color, elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=3 if resid else 2, **M.marker_kwargs("o", color, sig or not resid, 5.4))
                notes.append(f"{src}/{marker} {ct} {tier}: " + ", ".join(f"{a:g}h={b:.3f}" for a, b in zip(x, y)))
        ax.set_ylabel(ylabel_two_lines(feat))
        panel_header(fig, ax, letter, f"{title_of(src, marker)}\n{M.feature_title(feat)}", 0.05, W, H)
        notes.append(f"{src}/{marker}: cell type by timepoint interaction Holm-significant: {sig}")
        print(f"  {src}/{marker} {feat}: interaction Holm-significant {sig}")
    handles = [
        M.key_line("Normal", M.NORMAL),
        M.key_line("Cancer", M.CANCER),
        M.key_line("Raw", S.CHARCOAL, "--", S.LW),
        M.key_line("Count removed", S.CHARCOAL),
        M.key_marker("interaction p < 0.05 (Holm)"),
        M.key_marker("not significant", filled=False),
    ]
    stack_legend(fig, handles, 2, H=H)
    finish_native(fig, stem, notes, COL_CM)


# ---------------------------------------------------------------------------------------------------------------------
# Figures 4 and 5: coupling (full width, one row of two panels each)
# ---------------------------------------------------------------------------------------------------------------------
def _coupling_state(res: Path):
    st = M.load(res, "step20_coupling_controls.json")
    M.estimate_cache.clear()
    M.estimate_cache.update({(r["view"], r["archive"], r["group"], r["subset"], r["level"], r["panel"]): r for r in st["estimates"]})
    return st


def _row_figure(panels_in, height_in, title_lines, legend_rows=0, bottom=None):
    """One row of panels at absolute positions; panels_in = [(left_in, width_in), ...]."""
    W = FULL_W
    th = LINE * title_lines + 0.18
    top = 0.04
    bottom = bottom if bottom is not None else 1.35 + legend_rows * 0.40
    H = top + th + height_in + bottom
    fig = plt.figure(figsize=(W, H))
    axes = []
    for left, width in panels_in:
        ax = fig.add_axes([left / W, bottom / H, width / W, height_in / H])
        S.style_ax(ax)
        axes.append(ax)
    return fig, axes, W, H


def draw_figure5_coupling_levels(res: Path, stem="figure5_coupling_levels"):
    fig, (ax_a, ax_b), W, H = _row_figure([(1.0, 4.55), (6.55, 3.5)], 3.0, 1, bottom=1.12)
    notes = ["Source: step20_coupling_controls.json (95% percentile bootstrap over nuclei, 2,000 draws, residualization refit in every draw). Levels: raw, timepoint removed, timepoint and count removed (audited)."]
    x_of = {"NHDF": 0.0, "U87": 1.0, "HGF": 2.6, "MCF7": 3.6}
    for archive, ct in M.ORDER:
        M.level_bars(ax_a, x_of[ct], [(archive, ct, M.GROUP_COLOR[M.CELL_GROUP[ct]], "")], "view3", notes)
    ax_a.axhline(0, color=S.LIGHT, lw=0.8).set_gid("ref")
    ax_a.set_xticks([x_of[c] for _, c in M.ORDER])
    ax_a.set_xticklabels([M.CELL_LABEL[c] for _, c in M.ORDER])
    # each paper's label sits directly under the cell-line labels, with a short bar above it spanning that paper's two lines
    for (x0, x1), label in (
        ((x_of["NHDF"], x_of["U87"]), "Küntzelmann et al. (2026)\nheavy-ion: 53BP1 ↔ γH2AX"),
        ((x_of["HGF"], x_of["MCF7"]), "Hahn et al. (2021)\nphoton: MRE11 ↔ γH2AX"),
    ):
        ax_a.plot([x0 - 0.38, x1 + 0.38], [-0.150, -0.150], transform=ax_a.get_xaxis_transform(), color=S.CHARCOAL, lw=1.2, clip_on=False, solid_capstyle="butt")[0].set_gid("ref")
        ax_a.text((x0 + x1) / 2, -0.172, label, transform=ax_a.get_xaxis_transform(), ha="center", va="top", fontsize=FS)
    ax_a.set_ylabel("Coupling strength\n(Spearman ρ)")
    ax_a.set_ylim(0, 1.0)
    ax_a.set_xlim(-0.6, 4.2)
    for k, (panel, archive, label) in enumerate(M.STRATA_VIEW2):
        M.level_bars(ax_b, k * 1.75, [(archive, "pooled", S.LILAC, panel)], "view2", notes)
    ax_b.axhline(0, color=S.LIGHT, lw=0.8).set_gid("ref")
    ax_b.set_xticks([k * 1.75 for k in range(3)])
    ax_b.set_xticklabels([s[2] for s in M.STRATA_VIEW2])
    ax_b.set_ylabel("Coupling at the confirmed\nscale (Spearman ρ)")
    ax_b.set_ylim(0, 0.8)
    ax_b.set_xlim(-0.8, 4.3)
    panel_header(fig, ax_a, "a", "Whole-diagram distance (View 3)", 0.05, W, H)
    panel_header(fig, ax_b, "b", "Persistence landscape (View 2)", 6.55 - 1.0, W, H)
    grey = S.LILAC
    try_legend(ax_a, [M.key_line("Normal line", M.NORMAL, lw=6), M.key_line("Cancer line", M.CANCER, lw=6)], ["upper right", "upper left"])
    try_legend(
        ax_b,
        [
            Patch(fc=S.tint(grey, 0.62), ec=S.tint(grey, 0.3), hatch="////", label="raw"),
            Patch(fc=S.tint(grey, 0.35), ec="none", label="timepoint removed"),
            Patch(fc=grey, ec="none", label="timepoint and count\nremoved (audited)"),
        ],
        ["upper right", "upper left"],
    )
    finish_native(fig, stem, notes, FULL_CM)


def draw_figure6_coupling_differences(res: Path, stem="figure6_coupling_differences"):
    st = _coupling_state(res)
    diff = st["cancer_minus_normal"]
    fig, (ax_c, ax_d), W, H = _row_figure([(0.45, 4.75), (6.1, 3.95)], 3.0, 1)
    notes = ["Source: step20_coupling_controls.json (95% percentile bootstrap over nuclei, 2,000 draws)."]
    rows = [("view3", "kuentzelmann", "", "Distance, Küntzelmann et al."), ("view3", "hahn", "", "Distance, Hahn et al.")]
    short = {
        "hahn/Mre11-yH2AX/scaleC_h0": "Landscape, nuclear-field, Hahn et al.",
        "kuentzelmann/yH2AX-53BP1/scaleC_h1": "Landscape, nuclear-field, Küntzelmann et al.",
        "hahn/yH2AX-Mre11/noise_h1": "Landscape, noise, Hahn et al.",
    }
    rows += [("view2", a, p, short[p]) for p, a, _ in M.STRATA_VIEW2]
    for i, (view, archive, panel, label) in enumerate(rows):
        y = len(rows) - 1 - i
        d = next(e for e in diff if (e["view"], e["archive"], e["subset"], e["level"], e["panel"]) == (view, archive, "all", "timepoint_count", panel))
        ax_c.plot([d["boot_ci_lo"], d["boot_ci_hi"]], [y, y], color=S.FOCUS, lw=S.LW_OBS, zorder=3)
        for v in (d["boot_ci_lo"], d["boot_ci_hi"]):
            ax_c.plot([v, v], [y - 0.09, y + 0.09], color=S.FOCUS, lw=S.LW_OBS, zorder=3)
        ax_c.plot([d["difference"]], [y], ls="none", zorder=4, **M.marker_kwargs("o", S.FOCUS, True, 6.4))
        ax_c.text(-0.33, y + 0.3, label, ha="left", va="center", fontsize=FS, zorder=6, bbox=dict(fc="white", ec="none", pad=1.5))
        notes.append(f"difference {view} {archive} {panel}: {d['difference']} CI [{d['boot_ci_lo']}, {d['boot_ci_hi']}]")
    ax_c.axvline(0, color=S.GRAY, lw=0.8, zorder=1).set_gid("ref")
    ax_c.set_yticks([])
    ax_c.set_ylim(-0.6, len(rows) - 0.3)
    ax_c.set_xlim(-0.35, 0.7)
    ax_c.set_xlabel("Cancer minus normal (difference of ρ)")
    ax_c.grid(axis="y", visible=False)
    x_of = {"NHDF": 0.0, "U87": 1.0, "HGF": 2.75, "MCF7": 4.0}
    for archive, ct in M.ORDER:
        color = M.GROUP_COLOR[M.CELL_GROUP[ct]]
        for subset, dx, filled in (("sham", -0.12, False), ("irradiated", 0.12, True)):
            r = M.estimate_cache[("view3", archive, ct, subset, "timepoint_count", "")]
            M.interval(ax_d, x_of[ct] + dx, r["ci_lo"], r["ci_hi"], color)
            ax_d.plot([x_of[ct] + dx], [r["rho"]], ls="none", zorder=4, **M.marker_kwargs("o", color, filled, 6.4, other="s"))
            notes.append(f"View 3 {archive}/{ct} {subset}: n={r['n']} rho={r['rho']} CI [{r['ci_lo']}, {r['ci_hi']}]")
    ax_d.axhline(0, color=S.LIGHT, lw=0.8).set_gid("ref")
    ax_d.set_xticks([x_of[c] for _, c in M.ORDER])
    ax_d.set_xticklabels([M.CELL_LABEL[c] for _, c in M.ORDER], rotation=0)
    ax_d.set_ylabel("Coupling strength\n(Spearman ρ)")
    ax_d.set_ylim(-0.6, 0.95)
    ax_d.set_xlim(-0.6, 4.75)
    panel_header(fig, ax_c, "a", "Difference between cell lines, audited level", 0.05, W, H)
    panel_header(fig, ax_d, "b", "Irradiated and unirradiated nuclei", 6.1 - 1.0, W, H)
    try_legend(ax_d, [M.key_marker("irradiated"), M.key_marker("unirradiated", filled=False, other="s")], ["lower right", "lower left", "upper right", "upper left"])
    finish_native(fig, stem, notes, FULL_CM)


# ---------------------------------------------------------------------------------------------------------------------
# Figure 8: discriminative spatial scale (full width, one row of three panels, one color)
# ---------------------------------------------------------------------------------------------------------------------
def draw_figure9_spatial_scale(res: Path, stem="figure9_spatial_scale"):
    s11 = M.load(res, "step11_temporal_position.json")
    grids = {row["label"]: (row["grid_min_nm"], row["grid_max_nm"]) for row in M.load(res, "step6_fl_results.json")}
    fig, axes, W, H = _row_figure([(1.0, 2.35), (4.3, 2.35), (7.6, 2.35)], 2.7, 2, bottom=1.02)
    notes = ["Source: step11_temporal_position.json (seed-stable cores, six seeds) and step6_fl_results.json (grid limits)."]
    color = S.FOCUS
    for ax, (src, marker, scale, lam), letter in zip(axes, M.HEADLINE, "abc"):
        key = f"{src}/{marker}/{scale}/{lam}"
        g_min, g_max = grids[key]
        resolved, contested, silent = [], [], []
        for row in s11[key]["trajectory"]:
            if row["timepoint"] == "control":
                continue
            tp = M.tp_value(row["timepoint"])
            core = row.get("seed_stable_core", [])
            if core:
                resolved.append((tp, M.grid_to_nm(np.mean(core), g_max), M.grid_to_nm(min(core), g_max), M.grid_to_nm(max(core), g_max)))
            elif row.get("all_seeds_selected_zero", False):
                silent.append(tp)
            else:
                picks = [i for ps in row.get("per_seed", []) if ps.get("n_nz", 0) > 0 for i in ps.get("selected_indices", [])]
                if picks:
                    contested.append((tp, M.grid_to_nm(np.mean(picks), g_max), M.grid_to_nm(min(picks), g_max), M.grid_to_nm(max(picks), g_max)))
                else:
                    silent.append(tp)
        pts = sorted(resolved + contested)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=S.LW_OBS, zorder=3)
        for kind, rows_ in (("resolved", resolved), ("contested", contested)):
            for tp, pos, lo, hi in rows_:
                if hi > lo:
                    ax.errorbar([tp], [pos], yerr=[[pos - lo], [hi - pos]], fmt="none", ecolor=color, elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
                ax.plot([tp], [pos], ls="none", zorder=5, **M.marker_kwargs("o", color, kind == "resolved", 6.0))
        vals = [v for p in pts for v in p[1:]]
        lo_v, hi_v = min(vals), max(vals)
        span = max(hi_v - lo_v, 1.0)
        if marker == "Mre11":
            ax.axhline(g_max, color=S.CTRL, lw=0.8, ls=":", zorder=1).set_gid("ref")
            ax.annotate("upper search limit", xy=(0.97, g_max), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", fontsize=FS, style="italic", color=S.GRAY)
            ax.set_ylim(lo_v - 0.15 * span, g_max + 0.30 * span)
        if silent:
            ax.axhline(lo_v - 0.10 * span, color=S.LIGHT, lw=0.8, ls=":", zorder=1).set_gid("ref")
            for tp in silent:
                ax.plot([tp], [lo_v - 0.30 * span], marker="x", ms=7, mew=1.4, color=S.GRAY, ls="none", zorder=5)
                ax.annotate("no signal", xy=(tp, lo_v - 0.30 * span), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=FS, style="italic", color=S.GRAY)
            ax.set_ylim(lo_v - 0.45 * span, hi_v + 0.20 * span)
        ax.set_xscale("log")
        ax.set_xlabel("Time after irradiation (h)")
        ax.set_ylabel("Discriminative\nspatial scale (nm)")
        left_in = ax.get_position().x0 * W
        panel_header(fig, ax, letter, f"{M.ARCHIVE_SHORT[src]}\n{M.RADIATION[src]}, {M.MARKER_LABEL[marker]}", max(0.05, left_in - 1.0), W, H)
        notes.append(f"{key}: grid 0 to {g_max:.1f} nm; resolved {[(p[0], round(p[1], 1)) for p in resolved]}; contested {[(p[0], round(p[1], 1)) for p in contested]}; silent {silent}")
        print(f"  {key}: grid maximum {g_max:.1f} nm; resolved at {len(resolved)}, contested at {len(contested)}, silent at {len(silent)} timepoints")
    # one legend, inside the panel that has an empty corner
    handles = [M.key_marker("seeds agree"), M.key_marker("seeds disagree", filled=False)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.03 / H), ncol=2, framealpha=1.0, edgecolor="#C9C2D8", fontsize=FS, columnspacing=2.0)
    finish_native(fig, stem, notes, FULL_CM)


def draw_figure3_simulated_nuclei(res):
    from make_figure3_simulated_nuclei import fig_snapshots

    fig_snapshots(finish_native, 15.05)


# figure numbers as in the paper: 3 is the simulated-nuclei schematic; the measured results are Figures 4 to 9
FIGURES = {"figure3": draw_figure3_simulated_nuclei, "figure4": draw_figure4_population_shape, "figure5": draw_figure5_coupling_levels, "figure6": draw_figure6_coupling_differences, "figure7": draw_figure7_persistence, "figure8": draw_figure8_leading_descriptor, "figure9": draw_figure9_spatial_scale}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=M.HERE.parent / "results")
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
    raise SystemExit(main())
