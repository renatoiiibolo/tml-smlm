#!/usr/bin/env python3
"""Hole-size distribution of the intra-focus H1 features (View 1, tier T1), after Küntzelmann et al.

Supports: Table I, row 1; Sec. III A.

Küntzelmann et al. report the share of H1 holes (loops) whose birth and death radii fall in 20 nm ranges, for
each cell line, marker and timepoint of the heavy-ion archive. This step recomputes that statistic from the
archive with the per-cluster Scale A diagrams of step 1, at the level of the single nucleus, and tests it.

For every nucleus the H1 bars of all DBSCAN clusters are pooled. Births and deaths are filtration values in
nm, the scale of every other feature of the paper. Küntzelmann et al. state the radius of the discs around the
localizations, which is half a filtration value, so their 20 nm and 40 nm radii are the 40 nm and 80 nm of
this step. Each nucleus carries the share of its holes in six 40 nm ranges of birth and of death, the share
born at or beyond 40 nm (their big holes) and at or beyond 80 nm (their tail), and the median birth. Nuclei
with fewer than five holes are listed and left out of the tests.

Tests, per marker, cell line U87 against NHDF (Mann-Whitney U, raw and with the count of H1 bars removed
within each timepoint, Holm-corrected across the markers):
  - the median birth scale of the holes of a nucleus, which needs no threshold;
  - the share of holes born at or beyond 40 nm and at or beyond 80 nm;
  - a descriptive scan of the six birth ranges (Holm-corrected per marker).
The pooled share of holes per cell line, marker and timepoint, the quantity plotted by Küntzelmann et al., is
written next to the tests.

Run from the project directory (the one holding data/, diagrams/ and results/):
    python step21_hole_frequency.py --manifest data/manifest.csv --results-dir results --n-jobs 4

Outputs: data/step21_hole_frequency.csv, results/step21_hole_frequency.json, results/step21_summary.txt.
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu

from step1_topology_features import (
    SCALE_A_MAX_NM,
    SCALE_A_MIN_PTS,
    SCALE_A_SUBSAMPLE_CAP,
    SCALE_C_SUBSAMPLE_SEED,
    _compute_diagrams,
    load_nucleus,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

BIN_EDGES_NM = [0, 40, 80, 120, 160, 200, np.inf]
BIN_LABELS = ["0-40", "40-80", "80-120", "120-160", "160-200", ">200"]
LARGE_HOLE_NM = 40.0
TAIL_NM = 80.0
TAIL_LABELS = BIN_LABELS[2:]
MIN_BARS = 5
SOURCES = ("kuentzelmann",)
CANCER_LINE, NORMAL_LINE = "U87", "NHDF"


def hole_scales(nucleus) -> np.ndarray:
    """Birth and death values (nm) of the H1 bars of all clusters of a nucleus, one row per bar."""
    pts = nucleus.points
    bars = []
    for cid in sorted(int(c) for c in pts["cluster_id"].unique() if c >= 0):
        sub = pts[pts["cluster_id"] == cid]
        if len(sub) < SCALE_A_MIN_PTS:
            continue
        coords = sub[["x_nm", "y_nm"]].to_numpy()
        if len(coords) > SCALE_A_SUBSAMPLE_CAP:
            rng = np.random.default_rng(SCALE_C_SUBSAMPLE_SEED + cid)
            coords = coords[rng.choice(len(coords), size=SCALE_A_SUBSAMPLE_CAP, replace=False)]
        h1 = _compute_diagrams(coords, thresh_nm=SCALE_A_MAX_NM)["h1"]
        h1 = h1[np.isfinite(h1[:, 1])] if len(h1) else h1
        if len(h1):
            bars.append(h1)
    return np.vstack(bars) if bars else np.empty((0, 2))


def nucleus_row(row: dict) -> dict:
    """Per-nucleus hole counts by range of birth and death, for one manifest row."""
    nucleus = load_nucleus(
        source=row["source"],
        cell_type=row["cell_type"],
        marker=row["marker"],
        condition=row["condition"],
        replicate=row["replicate"],
        is_control=bool(row["is_control"]),
        timepoint_h=row["timepoint_h"] if pd.notna(row["timepoint_h"]) else None,
        dose_Gy=row["dose_Gy"] if pd.notna(row["dose_Gy"]) else None,
        nucleus_file=Path(row["nucleus_file"]),
        cluster_file=Path(row["cluster_file"]),
    )
    bars = hole_scales(nucleus)
    out = {
        "source": row["source"],
        "cell_type": row["cell_type"],
        "marker": row["marker"],
        "condition": row["condition"],
        "replicate": row["replicate"],
        "timepoint": "control" if bool(row["is_control"]) else f"{row['timepoint_h']:g}h",
        "n_bars": len(bars),
    }
    for kind, values in (("birth", bars[:, 0]), ("death", bars[:, 1])):
        counts, _ = np.histogram(values, bins=BIN_EDGES_NM)
        for label, c in zip(BIN_LABELS, counts):
            out[f"{kind}_n_{label}"] = int(c)
        out[f"{kind}_n_large"] = int((values >= LARGE_HOLE_NM).sum())
        out[f"{kind}_median_nm"] = float(np.median(values)) if len(values) else float("nan")
    return out


def holm(p_values: list) -> list:
    """Holm-adjusted p-values, in the order given."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def remove_count(df: pd.DataFrame, column: str) -> pd.Series:
    """Residual of a column after a least-squares fit on the bar count within each timepoint."""
    resid = pd.Series(np.nan, index=df.index)
    for _, grp in df.groupby("timepoint"):
        x = grp["n_bars"].to_numpy(float)
        if len(grp) < 3 or np.ptp(x) == 0:
            resid[grp.index] = grp[column] - grp[column].mean()
            continue
        slope, intercept = np.polyfit(x, grp[column].to_numpy(float), 1)
        resid[grp.index] = grp[column] - (intercept + slope * x)
    return resid


def compare(df: pd.DataFrame, column: str) -> dict:
    """Mann-Whitney comparison of a per-nucleus column between the cancer and the normal line."""
    cancer = df.loc[df["cell_type"] == CANCER_LINE, column].dropna()
    normal = df.loc[df["cell_type"] == NORMAL_LINE, column].dropna()
    u, p = mannwhitneyu(cancer, normal, alternative="two-sided")
    return {
        "n_cancer": len(cancer),
        "n_normal": len(normal),
        "median_cancer": float(cancer.median()),
        "median_normal": float(normal.median()),
        "auc_cancer_higher": float(u / (len(cancer) * len(normal))),
        "p": float(p),
    }


def analyse(table: pd.DataFrame) -> dict:
    """Large-hole tests, birth-range scan and pooled shares from the per-nucleus counts."""
    kept = table[table["n_bars"] >= MIN_BARS].copy()
    short = table[table["n_bars"] < MIN_BARS].groupby(["cell_type", "marker"]).size()
    excluded = {f"{c}/{m}": int(n) for (c, m), n in short.items()}
    for kind in ("birth", "death"):
        kept[f"{kind}_share_large"] = kept[f"{kind}_n_large"] / kept["n_bars"]
        for label in BIN_LABELS:
            kept[f"{kind}_share_{label}"] = kept[f"{kind}_n_{label}"] / kept["n_bars"]
    kept["birth_share_tail"] = sum(kept[f"birth_n_{b}"] for b in TAIL_LABELS) / kept["n_bars"]
    measures = {
        f"share born at or beyond {LARGE_HOLE_NM:g} nm": "birth_share_large",
        f"share born at or beyond {TAIL_NM:g} nm": "birth_share_tail",
        "median birth scale": "birth_median_nm",
    }
    sizes = {}
    for measure, column in measures.items():
        kept[f"{column}_resid"] = np.nan
        for marker, grp in kept.groupby("marker"):
            kept.loc[grp.index, f"{column}_resid"] = remove_count(grp, column)
        sizes[measure] = {}
        for level, col in (("raw", column), ("count removed", f"{column}_resid")):
            tests = {m: compare(g, col) for m, g in kept.groupby("marker")}
            for m, adj in zip(tests, holm([t["p"] for t in tests.values()])):
                tests[m]["holm_p"] = adj
            sizes[measure][level] = tests

    scan = {}
    for marker, grp in kept.groupby("marker"):
        res = {label: compare(grp, f"birth_share_{label}") for label in BIN_LABELS}
        for label, adj in zip(res, holm([r["p"] for r in res.values()])):
            res[label]["holm_p"] = adj
        scan[marker] = res

    pooled = []
    for (cell, marker, tp), grp in table.groupby(["cell_type", "marker", "timepoint"]):
        n_bars = int(grp["n_bars"].sum())
        pooled.append(
            {
                "cell_type": cell,
                "marker": marker,
                "timepoint": tp,
                "n_nuclei": len(grp),
                "n_bars": n_bars,
                "birth_share_large": float(grp["birth_n_large"].sum() / n_bars) if n_bars else None,
                "birth_share_tail": (
                    float(sum(grp[f"birth_n_{b}"].sum() for b in TAIL_LABELS) / n_bars) if n_bars else None
                ),
            }
        )
    return {
        "hole_size_tests": sizes,
        "birth_range_scan": scan,
        "pooled_shares": pooled,
        "excluded": excluded,
    }


def write_summary(result: dict, path: Path) -> None:
    lines = ["STEP 21: hole-size distribution of the intra-focus H1 features", "=" * 70, ""]
    for measure, levels in result["hole_size_tests"].items():
        for level, tests in levels.items():
            lines.append(f"{measure.capitalize()}, {CANCER_LINE} vs {NORMAL_LINE}, {level}")
            for marker, t in tests.items():
                lines.append(
                    f"  {marker}: median {t['median_cancer']:.3f} vs {t['median_normal']:.3f}, "
                    f"AUC {t['auc_cancer_higher']:.3f}, p={t['p']:.3g}, Holm p={t['holm_p']:.3g} "
                    f"(n={t['n_cancer']}/{t['n_normal']})"
                )
            lines.append("")
    lines.append("Birth ranges (descriptive, Holm within marker)")
    for marker, res in result["birth_range_scan"].items():
        for label, t in res.items():
            lines.append(
                f"  {marker} {label:>7} nm: {t['median_cancer']:.3f} vs {t['median_normal']:.3f}, "
                f"p={t['p']:.3g}, Holm p={t['holm_p']:.3g}"
            )
    lines += ["", "Pooled share of holes born at or beyond 40 nm and 80 nm (cell line, marker, timepoint)"]
    for r in result["pooled_shares"]:
        if r["birth_share_large"] is None:
            shares = "n/a"
        else:
            shares = f"{100 * r['birth_share_large']:.1f}% / {100 * r['birth_share_tail']:.1f}%"
        lines.append(
            f"  {r['cell_type']:>4} {r['marker']:>5} {r['timepoint']:>7}: {shares} "
            f"({r['n_bars']} holes, {r['n_nuclei']} nuclei)"
        )
    lines += ["", f"Nuclei with fewer than {MIN_BARS} holes, left out of the tests: {result['excluded']}"]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("data/step21_hole_frequency.csv"))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N nuclei (smoke test)")
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest, dtype={"replicate": str})
    manifest = manifest[manifest["source"].isin(SOURCES)]
    if args.limit:
        manifest = manifest.head(args.limit)
    logger.info("Computing hole scales for %d nuclei", len(manifest))
    rows = Parallel(n_jobs=args.n_jobs)(delayed(nucleus_row)(r) for r in manifest.to_dict("records"))
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    result = analyse(table)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    with open(args.results_dir / "step21_hole_frequency.json", "w") as fh:
        json.dump(result, fh, indent=1)
    write_summary(result, args.results_dir / "step21_summary.txt")
    logger.info("Wrote %s", args.results_dir / "step21_summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
