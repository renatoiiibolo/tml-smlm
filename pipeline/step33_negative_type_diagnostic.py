#!/usr/bin/env python3
"""Step 33: how far the Wasserstein distance matrices are from negative type.

A distance matrix D is of negative type when -J D J (J the centering matrix) is positive semidefinite. The energy
statistic of step 27e to 27g is a non-negative squared distance between distributions only for such a D (Lyons 2013).
For every cached matrix of step 26 this step reports the share of the eigenvalue mass of -J D J that is negative, for
the raw distance d, for d squared, and, for the matrices of the declared stratum analysis, for the residual matrix
after the linear count removal of the declared analysis.

Reading rule (fixed before the run): raw d is "near negative type" if the share is at most 0.01 in every matrix; the
squared and the residual matrices are "not negative type" if the share exceeds 0.01 in the median matrix. Where the
residual matrix is not negative type, the declared statistic is read as a permutation-calibrated dissimilarity: its
null mean is the reference and positivity is not invoked. The equal-count and equal-area tests use the raw matrix.

Run from the project directory:
    python step33_negative_type_diagnostic.py --project-dir .
Outputs: results/step33_negative_type.json and results/step33_summary.txt (seconds).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step26_count_adjustment_sensitivity as s26  # noqa: E402


def negative_share(M):
    n = len(M)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -J @ M @ J
    w = np.linalg.eigvalsh((B + B.T) / 2)
    return float(-w[w < 0].sum() / np.abs(w).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", default=".")
    args = ap.parse_args()
    root = Path(args.project_dir)
    cache = root / "results" / "step26_matrices"
    features = pd.read_csv(root / "data" / "feature_matrix.csv", dtype={"replicate": str})
    rows = []
    for path in sorted(glob.glob(str(cache / "[AB]_*.npy"))):
        if path.endswith("_nuclei.npy"):
            continue
        p = Path(path)
        D = np.load(p)
        row = {"matrix": p.stem, "n": int(len(D)), "raw": negative_share(D), "squared": negative_share(D ** 2), "residual": None}
        nuclei = p.with_name(p.stem + "_nuclei.csv")
        if p.name.startswith("A_") and nuclei.exists():
            nuc = pd.read_csv(nuclei, dtype=str).merge(features, on=s26.KEY_COLUMNS, how="left")
            row["residual"] = negative_share(s26.adjust(D, nuc["n_localisations"].to_numpy(float), "linear"))
        rows.append(row)
    summ = {}
    for k in ("raw", "squared", "residual"):
        v = np.array([r[k] for r in rows if r[k] is not None])
        summ[k] = {"n_matrices": int(len(v)), "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}
    verdict = {
        "raw": "near negative type" if summ["raw"]["max"] <= 0.01 else "not near negative type",
        "squared": "not negative type" if summ["squared"]["median"] > 0.01 else "near negative type",
        "residual": "not negative type" if summ["residual"]["median"] > 0.01 else "near negative type",
    }
    out = {"rule": "raw near negative type if max share <= 0.01; squared and residual not negative type if median share > 0.01", "summary": summ, "verdict": verdict, "matrices": rows}
    (root / "results" / "step33_negative_type.json").write_text(json.dumps(out, indent=2))
    lines = ["step33_negative_type_diagnostic: share of the eigenvalue mass of -JDJ that is negative", "=" * 100]
    for r in rows:
        res = "" if r["residual"] is None else f"  residual {r['residual']:.4f}"
        lines.append(f"{r['matrix']:34s} n {r['n']:4d}  raw {r['raw']:.4f}  squared {r['squared']:.4f}{res}")
    lines.append("")
    for k, s in summ.items():
        lines.append(f"{k:9s} {s['n_matrices']:3d} matrices: min {s['min']:.4f}, median {s['median']:.4f}, max {s['max']:.4f}  -> {verdict[k]}")
    (root / "results" / "step33_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-4:]))


if __name__ == "__main__":
    main()
