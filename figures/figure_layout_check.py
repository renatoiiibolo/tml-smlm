#!/usr/bin/env python3
"""Layout audit for the figures of the paper: nothing may overflow or overlap.

audit(fig, name, nominal_w_in) reports, from the rendered figure:
  * text outside the canvas, and a canvas that grows beyond its nominal width when saved tight (the figure would then print smaller);
  * text that overlaps other text (tick labels, axis labels, titles, annotations, legend entries, panel letters);
  * legends and annotations that cover a data point, a curve segment, a bar or an error bar;
  * a figure-level legend that touches the tick labels or axis labels of any panel.
It prints one line per problem and returns True when the figure is clean.
"""
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection

TOL_PX = 1.5


def _texts(fig):
    out = []
    for ax in fig.axes:
        if not ax.axison:
            continue
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                t = tick.label1
                if lo - 1e-9 <= tick.get_loc() <= hi + 1e-9 and t.get_visible() and t.get_text().strip():
                    out.append((t, "tick label"))
        for t, kind in ((ax.xaxis.label, "x label"), (ax.yaxis.label, "y label"), (ax.title, "title"), (ax._left_title, "title"), (ax._right_title, "title")):
            if t.get_visible() and t.get_text().strip():
                out.append((t, kind))
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                out.append((t, "annotation"))
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                out.append((t, "legend entry"))
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            out.append((t, "figure text"))
    for lg in fig.legends:
        for t in lg.get_texts():
            out.append((t, "legend entry"))
    return out


def _overlap(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w > TOL_PX and h > TOL_PX


def _data_boxes(ax):
    """Data features of one axes in display pixels: points (curves densified), bars and error-bar segments."""
    pts = []
    boxes = []
    for ln in ax.lines:
        if ln.get_gid() == "ref":
            continue
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if len(x) == 0 or not ln.get_visible():
            continue
        xy = ax.transData.transform(np.column_stack([x, y]))
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) > 1 and ln.get_linestyle() != "None":
            dense = [np.linspace(xy[i], xy[i + 1], 12) for i in range(len(xy) - 1)]
            xy = np.vstack(dense)
        pts.append(xy)
    for coll in ax.collections:
        if isinstance(coll, LineCollection):
            for seg in coll.get_segments():
                seg = np.asarray(seg, float)
                xy = ax.transData.transform(seg)
                pts.append(np.vstack([np.linspace(xy[0], xy[-1], 12)]))
    for p in ax.patches:
        if isinstance(p, Rectangle) and p.get_visible() and p.get_width() != 0:
            b = p.get_window_extent()
            boxes.append(b)
    return (np.vstack(pts) if pts else np.empty((0, 2))), boxes


def audit(fig, name, nominal_w_in=None):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    problems = []

    tight = fig.get_tightbbox(r)
    if nominal_w_in is not None and tight.width > nominal_w_in + 0.03:
        problems.append(f"saved canvas is {tight.width:.2f} in wide but the layout is {nominal_w_in:.2f} in: something sticks out and the figure would print smaller")

    texts = _texts(fig)
    boxes = [(t, k, t.get_window_extent(r)) for t, k in texts]
    for t, k, b in boxes:
        if b.x0 < fb.x0 - 15 or b.x1 > fb.x1 + 15 or b.y0 < fb.y0 - 15 or b.y1 > fb.y1 + 15:
            problems.append(f"{k} '{t.get_text()[:30]}' is outside the canvas")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ti, ki, bi = boxes[i]
            tj, kj, bj = boxes[j]
            if _overlap(bi, bj):
                problems.append(f"{ki} '{ti.get_text()[:24]}' overlaps {kj} '{tj.get_text()[:24]}'")

    # legends and annotations against data
    for ax in fig.axes:
        pts, bars = _data_boxes(ax)
        items = []
        lg = ax.get_legend()
        if lg is not None:
            items.append(("legend", lg.get_window_extent(r)))
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                items.append((f"annotation '{t.get_text()[:20]}'", t.get_window_extent(r)))
        for label, b in items:
            if len(pts):
                inside = ((pts[:, 0] > b.x0) & (pts[:, 0] < b.x1) & (pts[:, 1] > b.y0) & (pts[:, 1] < b.y1)).sum()
                if inside:
                    problems.append(f"{label} covers {inside} data point(s) or curve samples")
            for bb in bars:
                if _overlap(b, bb):
                    problems.append(f"{label} covers a bar")
    # figure-level legends against every panel's labels
    for lg in fig.legends:
        lb = lg.get_window_extent(r)
        for ax in fig.axes:
            tb = ax.get_tightbbox(r)
            if tb is not None and _overlap(lb, tb):
                problems.append("figure legend overlaps a panel or its labels")
                break
    print(f"  audit {name}: {'clean' if not problems else 'PROBLEMS'}")
    for p in sorted(set(problems)):
        print("    -", p)
    return not problems
