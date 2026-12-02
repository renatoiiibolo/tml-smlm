#!/usr/bin/env python3
"""Shared style for the figures of the paper.

Fonts: IBM Plex Sans, registered from the fonts folder beside this file.
Palette, used by role: ice #DDE6F3 background and grid; blue #669CCC primary data = normal cell line; lilac #B78CD2 secondary data (pooled strata);
  rose #D364A8 highlight (the measured contrast, loops); sage #6DB584 support (connected pieces, reference structure);
  violet #563B97 strong secondary = cancer cell line; ink #392E57 all text, axes and annotation.
  Blue and violet differ strongly in lightness, so the cancer and normal lines stay distinguishable in grayscale and under the common forms of colour-blindness.
Encoding, one meaning per colour across the paper:
  blue = normal cell line, violet = cancer cell line; rose = the single measured series of a figure that has no group split;
  marker shape: circle = significant after the stated correction, triangle = not significant, square = unirradiated;
  dashed line = raw, solid line = after removing the effect of localization count.
Helpers: per-panel legends a fixed distance below the axes, panel letters on a measured common grid,
legend clearance checks, and a report of the text size at the printed width.
"""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text, matplotlib.transforms, matplotlib.font_manager

ICE, BLUE, LILAC, ROSE, SAGE, VIOLET, INK = "#DDE6F3", "#669CCC", "#B78CD2", "#D364A8", "#6DB584", "#563B97", "#392E57"
NAVY, RUST = BLUE, VIOLET  # normal and cancer (names kept from the earlier palette; every script imports them)
TEAL, AMBER, CREAM = SAGE, ROSE, ICE
FOCUS = ROSE  # the one measured series of a figure without a group split
CHARCOAL, GRAY = INK, VIOLET
LIGHT, CTRL = "#D9CFE3", LILAC  # reference lines (a 0.55 tint of lilac), control and limit lines
GRID_COLOR, SPINE_COLOR, TICK_COLOR = "#E4EAF4", "#A79FBC", INK
FONT_SIZE, LABEL_SIZE, TICK_SIZE, LEGEND_SIZE, PANEL_LABEL_SIZE = 13, 14, 12, 12, 14
DPI = 600
# Physical Review E: figures spanning both columns are 18.0 cm wide (the REVTeX text width, 510 pt); the smallest capital
# letters and numerals must be at least 2 mm tall, which is 8.1 pt in IBM Plex Sans (cap height 0.698 em), so 8.2 pt is the floor.
PRINT_W_CM, MIN_PRINT_PT = 18.0, 8.2
# line weights: curves 1.1 pt, observed curves 1.5 pt, markers 4.6 pt with 0.9 pt edges
LW, LW_OBS, LW_REF, MK, MK_OBS, MEW = 1.1, 1.5, 0.8, 4.6, 5.0, 0.9

# static instances of IBM Plex Sans are registered here so that bold and italic render
for _f in sorted((Path(__file__).resolve().parent / "fonts").glob("IBMPlexSans-*.ttf")):
    matplotlib.font_manager.fontManager.addfont(str(_f))

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "IBM Plex Sans",
        "mathtext.it": "IBM Plex Sans:italic",
        "mathtext.bf": "IBM Plex Sans:bold",
        "mathtext.cal": "IBM Plex Sans:italic",
        "mathtext.sf": "IBM Plex Sans",
        "mathtext.tt": "IBM Plex Sans",
        "mathtext.fallback": "stix",
        "font.size": FONT_SIZE,
        "text.color": CHARCOAL,
        "axes.labelsize": LABEL_SIZE,
        "axes.labelcolor": CHARCOAL,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "xtick.color": TICK_COLOR,
        "ytick.color": TICK_COLOR,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": LEGEND_SIZE,
        "legend.framealpha": 1.0,
        "legend.edgecolor": "#C9C2D8",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.45,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.6,
        "patch.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": DPI,
    }
)


def tint(hexcolor, t):
    """Mix a colour with white (t = 0 gives the colour, t = 1 gives white); used instead of alpha."""
    h = hexcolor.lstrip("#")
    rgb = np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], float)
    out = rgb + (255 - rgb) * t
    return "#%02X%02X%02X" % tuple(int(round(v)) for v in out)


def style_ax(ax):
    ax.set_facecolor("white")
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TICK_COLOR, length=3.5, width=0.6, labelsize=TICK_SIZE)


def panel_label(ax, label, x=-0.20, y=1.05):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        color=CHARCOAL,
        va="bottom",
        ha="right",
    )


def legend_below(ax, handles=None, labels=None, ncol=2, y_offset=-0.30):
    kw = dict(
        loc="upper center",
        bbox_to_anchor=(0.5, y_offset),
        borderaxespad=0.0,
        framealpha=1.0,
        edgecolor="#C9C2D8",
        fontsize=LEGEND_SIZE,
        ncol=ncol,
    )
    if handles is not None:
        return ax.legend(handles=handles, labels=labels, **kw)
    return ax.legend(**kw)


def legend_below_pts(ax, handles, labels, ncol=1, gap_pts=52):
    """Legend centred under its own axes, a fixed number of points below the axis line (so the gap is the same in every panel,
    whatever the height of the axes). gap_pts clears the tick labels and the x-axis label."""
    tr = ax.transAxes + matplotlib.transforms.ScaledTranslation(0, -gap_pts / 72.0, ax.figure.dpi_scale_trans)
    return ax.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        bbox_transform=tr,
        borderaxespad=0.0,
        framealpha=1.0,
        edgecolor="#C9C2D8",
        fontsize=LEGEND_SIZE,
        ncol=ncol,
    )


def align_panel_labels(fig, rows, labels=None, pad_pts=4.0):
    """Panel letters on a common grid : one x per column (the left edge of the left-most y-axis label or tick label of that
    column) and one y per row (the highest axes top of that row, plus pad_pts). rows = list of rows, each a list of axes.
    Call after all axis labels, ticks and layout are final."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    ncol = max(len(r) for r in rows)
    xs = []
    for j in range(ncol):
        x0 = []
        for r in rows:
            if j < len(r):
                ax = r[j]
                x0.append(ax.get_position().x0)
                if ax.yaxis.get_visible() and ax.yaxis.get_tightbbox(rend) is not None:
                    x0.append(inv.transform((ax.yaxis.get_tightbbox(rend).x0, 0))[0])
        xs.append(min(x0))
    k = 0
    labels = labels or [f"({chr(97 + i)})" for i in range(sum(len(r) for r in rows))]
    for r in rows:
        y = max(ax.get_position().y1 for ax in r)
        for j, ax in enumerate(r):
            fig.text(
                xs[j],
                y,
                labels[k],
                fontsize=PANEL_LABEL_SIZE,
                fontweight="bold",
                color=CHARCOAL,
                ha="left",
                va="bottom",
                transform=fig.transFigure
                + matplotlib.transforms.ScaledTranslation(0, pad_pts / 72.0, fig.dpi_scale_trans),
            )
            k += 1


def report_panel_labels(fig, name="", tol_in=0.01):
    """Measure every panel letter on the canvas and report whether the letters of one row share a baseline and those of one column a left edge."""
    import re

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ts = [
        t
        for t in fig.findobj(matplotlib.text.Text)
        if re.fullmatch(r"\([a-z]\)", t.get_text() or "") and t.get_visible()
    ]
    pts = []
    if not ts:
        return True
    for t in ts:
        b = t.get_window_extent(rend)
        pts.append((t.get_text(), b.x0 / fig.dpi, b.y0 / fig.dpi))

    def clusters(vals, tol=0.5):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = [[order[0]]]
        for i in order[1:]:
            if vals[i] - vals[out[-1][-1]] < tol:
                out[-1].append(i)
            else:
                out.append([i])
        return out

    ok = True
    rowtxt = []
    coltxt = []
    for c in clusters([p[2] for p in pts]):
        sp = max(pts[i][2] for i in c) - min(pts[i][2] for i in c)
        ok &= sp <= tol_in
        rowtxt.append("".join(pts[i][0] for i in sorted(c, key=lambda i: pts[i][1])) + f" {sp:.3f} in")
    for c in clusters([p[1] for p in pts]):
        sp = max(pts[i][1] for i in c) - min(pts[i][1] for i in c)
        ok &= sp <= tol_in
        coltxt.append("".join(pts[i][0] for i in sorted(c, key=lambda i: -pts[i][2])) + f" {sp:.3f} in")
    print(
        f"  panel letters {name}: rows (baseline spread) {'; '.join(rowtxt)} | columns (left-edge spread) {'; '.join(coltxt)} -> {'ALIGNED' if ok else 'NOT ALIGNED'}"
    )
    return ok


def report_legend_clearance(fig, name=""):
    """A legend must not overlap another panel (its axes box or its letter) or another legend. Reports every overlap in pixels of the saved figure."""
    import re

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    legs = [(ax, ax.get_legend()) for ax in fig.axes if ax.get_legend() is not None]
    letters = [
        t.get_window_extent(rend)
        for t in fig.findobj(matplotlib.text.Text)
        if re.fullmatch(r"\([a-z]\)", t.get_text() or "") and t.get_visible()
    ]

    def ov(a, b):
        return a.x0 < b.x1 - 1 and b.x0 < a.x1 - 1 and a.y0 < b.y1 - 1 and b.y0 < a.y1 - 1

    bad = []
    for k, (ax, lg) in enumerate(legs):
        b = lg.get_window_extent(rend)
        for ax2 in fig.axes:
            if ax2 is not ax and ov(b, ax2.get_window_extent(rend)):
                bad.append(f"legend of axes {fig.axes.index(ax)} overlaps axes {fig.axes.index(ax2)}")
        for L in letters:
            if ov(b, L):
                bad.append(f"legend of axes {fig.axes.index(ax)} overlaps a panel letter")
        for ax3, lg3 in legs[k + 1 :]:
            if ov(b, lg3.get_window_extent(rend)):
                bad.append(
                    f"legend of axes {fig.axes.index(ax)} overlaps the legend of axes {fig.axes.index(ax3)}"
                )
    # the bottom of a legend of an upper row stays above the line of the next row's panel letters (their top edge) by at least 0.06 in
    gap = 0.06 * fig.dpi
    for ax, lg in legs:
        b = lg.get_window_extent(rend)
        axb = ax.get_window_extent(rend)
        below = [L for L in letters if L.y1 < axb.y0]
        if below:
            line = max(L.y1 for L in below)
            if b.y0 < line + gap:
                bad.append(
                    f"legend of axes {fig.axes.index(ax)} ends {(line + gap - b.y0) / fig.dpi:.2f} in too low: it must stay 0.06 in above the line of the next row's letters "
                )
    print(
        f"  legends {name}: {'clear of every other panel, letter and legend, and above the next row letters' if not bad else 'OVERLAP: ' + '; '.join(bad)}"
    )
    return not bad


def chance_label(ax, y, text="chance", fs=12):
    ax.text(
        1.0,
        y,
        text,
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=fs,
        fontstyle="italic",
        color=CTRL,
    )


def report_text_size(fig, name="", print_w_cm=None):
    """Smallest text on the canvas, as printed at PRINT_W_CM, and its capital-letter height; flags anything under the 2 mm floor."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    width_in = fig.get_tightbbox(rend).width
    pw = print_w_cm or PRINT_W_CM
    scale = (pw / 2.54) / width_in
    small = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip():
            small.append((t.get_fontsize() * scale, t.get_text().strip()[:28]))
    small.sort()
    lo, what = small[0]
    cap_mm = lo * 0.698 * 25.4 / 72
    ok = lo >= MIN_PRINT_PT - 0.05
    print(
        f"  text {name}: canvas {width_in:.2f} in, printed at {pw:.1f} cm the smallest text is {lo:.1f} pt "
        f"(capitals {cap_mm:.2f} mm) for '{what}' -> {'OK' if ok else 'BELOW 2 mm'}"
    )
    return ok


def savefig(fig, stem, save_eps=False, print_w_cm=None):
    """Thin black frame around the whole canvas; PNG at 600 dpi; EPS only on request."""
    fig.patch.set_edgecolor("black")
    fig.patch.set_linewidth(0.8)
    stem = Path(stem)
    report_panel_labels(fig, stem.name)
    report_legend_clearance(fig, stem.name)
    report_text_size(fig, stem.name, print_w_cm)
    import figure_layout_check

    figure_layout_check.audit(fig, stem.name, fig.get_figwidth())
    fig.savefig(stem.with_suffix(".png"), dpi=DPI, bbox_inches="tight", facecolor="white")
    if save_eps:
        try:
            fig.savefig(stem.with_suffix(".eps"), format="eps", bbox_inches="tight", facecolor="white")
        except Exception as e:
            print(f"  EPS save failed ({e}); PNG only")
    plt.close(fig)
    print(f"wrote {stem.name}")


def write_notes(out_dir, stem, text):
    """One companion notes file per figure."""
    p = Path(out_dir) / f"{stem}_notes.txt"
    p.write_text(text.strip() + "\n", encoding="utf8")
    print(f"  notes -> {p.name}")


def text_size_at_width(png_path, width_cm=PRINT_W_CM):
    """Tick-label size in points when the saved PNG is printed width_cm wide."""
    from PIL import Image

    width_in = Image.open(png_path).size[0] / DPI
    return TICK_SIZE * (width_cm / 2.54) / width_in, width_in
