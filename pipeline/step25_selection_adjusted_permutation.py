#!/usr/bin/env python3
"""Permutation test of the smooth-lasso panels that repeats the selection of the strength (View 2, tier T1).

Supports: Appendix A; Supplemental Material S3.
Supplementary Section S3.

Step 6 scans 40 regularization strengths, keeps the one with the highest five-fold balanced accuracy, and reports
that maximum. The permutations of step 6 hold the selected strength fixed, so the observed value is a maximum over
strengths and the permuted values are not. Here the whole label-dependent procedure is repeated in every
permutation: the labels are shuffled within each timepoint stratum, the grid of strengths is rebuilt from the
shuffled labels (--grid rebuilt), the five-fold balanced accuracy is computed along the whole grid, and its maximum
is recorded. With --grid observed the permuted maxima are taken over the 40 strengths of the observed grid
instead, which gives the null of the maximum over one fixed set of strengths at a fraction of the cost.
The p-value is (N + 1) / (B + 1), with N the number of permuted maxima at or above the observed maximum, and the
three panels are Holm-corrected as one family. The step also places the nested balanced accuracy of step 23 against
the permuted maxima.

The permutations are computed in chunks that are written to disk as they finish, so an interrupted run resumes
where it stopped. The seeds are the first B entries of one fixed stream, so a run with more permutations extends a
run with fewer.

Run from the project directory (the one holding data/, landscapes/ and results/), with OMP_NUM_THREADS=1:
    python step25_selection_adjusted_permutation.py --project-dir . --results-dir results --n-perm 2000 --n-jobs 3

Outputs: results/step25_selection_adjusted_permutation.json and results/step25_summary.txt; the chunks are in
results/step25_chunks/.
"""

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import step6_sparse_localization as s6
import step23_strength_selection_diagnostic as s23

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_PERM = 2000
CHUNK = 100
SEED_STREAM = 25
STREAM_LENGTH = 20000
PERM_TOL = 1e-4


def strength_grid(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The 40 strengths of step 6: from the smallest strength that zeroes every coefficient, down by two decades."""
    lam_max = float(np.abs(X.T @ y.astype(float)).max() / len(y)) or 1.0
    return np.geomspace(lam_max, lam_max / 100, s6.N_LAMBDA_GRID)


def path_ba(X: np.ndarray, y: np.ndarray, tol: float, grid: np.ndarray) -> np.ndarray:
    """Five-fold balanced accuracy at every strength of the grid."""
    folds = StratifiedKFold(5, shuffle=True, random_state=s6.CV_SEED)
    total = np.zeros(len(grid))
    for train, test in folds.split(X, y):
        beta = None
        for i, lam in enumerate(grid):
            beta = s6._fl_fit(X[train], y[train].astype(float), lam, warm_start_coef=beta, tol=tol)
            cutoff = float(np.median(X[train] @ beta))
            total[i] += balanced_accuracy_score(y[test], (X[test] @ beta >= cutoff).astype(int))
    return total / folds.get_n_splits()


def permuted_maximum(X: np.ndarray, y: np.ndarray, strata: np.ndarray, seed: int, grid=None) -> float:
    """Maximum over strengths of the balanced accuracy for labels shuffled within each timepoint stratum.

    The grid is rebuilt from the shuffled labels unless a fixed grid is given."""
    rng = np.random.default_rng(seed)
    shuffled = y.copy()
    for value in np.unique(strata):
        mask = strata == value
        shuffled[mask] = rng.permutation(y[mask])
    return float(path_ba(X, shuffled, PERM_TOL, strength_grid(X, shuffled) if grid is None else grid).max())


def strata_of(record: dict, features: pd.DataFrame) -> np.ndarray:
    sub = features[features["source"] == record["source"]]
    if record["marker"]:
        sub = sub[sub["marker"] == record["marker"]]
    return sub["timepoint_h"].apply(s6._tp_label).to_numpy()


def run_panel(label: str, X, y, strata, grid, n_perm: int, chunk: int, n_jobs: int, chunk_dir: Path) -> np.ndarray:
    """Permuted maxima of one panel, read from the chunks on disk and computed where a chunk is missing."""
    seeds = np.random.default_rng(SEED_STREAM).integers(0, 2**31, STREAM_LENGTH)[:n_perm]
    slug = label.replace("/", "_")
    values = []
    started = time.time()
    for k, lo in enumerate(range(0, n_perm, chunk)):
        path = chunk_dir / f"{slug}_{k:03d}.json"
        hi = min(lo + chunk, n_perm)
        if path.exists():
            stored = json.loads(path.read_text())
            if stored["seeds"] == seeds[lo:hi].tolist():
                values += stored["values"]
                continue
        out = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(permuted_maximum)(X, y, strata, int(s), grid) for s in seeds[lo:hi]
        )
        path.write_text(json.dumps({"label": label, "seeds": seeds[lo:hi].tolist(), "values": out}))
        values += out
        logger.info(f"  {label}: {hi}/{n_perm} permutations, {time.time() - started:.0f} s")
    return np.asarray(values)


def holm(p: dict) -> dict:
    ordered = sorted(p, key=p.get)
    adjusted, running = {}, 0.0
    for i, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * p[name]))
        adjusted[name] = running
    return adjusted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--grid", choices=("rebuilt", "observed"), default="rebuilt")
    ap.add_argument("--tag", default="", help="suffix of the chunk folder and of the outputs")
    args = ap.parse_args()
    project, results = args.project_dir, args.results_dir

    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    with open(results / "step6_fl_results.json") as fh:
        step6 = json.load(fh)
    with open(results / "step11_temporal_position.json") as fh:
        labels = list(json.load(fh))
    with open(results / "step23_strength_selection.json") as fh:
        nested = json.load(fh)
    chunk_dir = results / f"step25_chunks{args.tag}"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    panels = {}
    for label in labels:
        X, y, record = s23.panel_inputs(label, step6, features, project / "landscapes")
        panels[label] = (X, y, record, strata_of(record, features))
        logger.info(f"{label}: n={len(y)}, {int(y.sum())} cancer nuclei")

    result = {}
    for label, (X, y, record, strata) in panels.items():
        observed_grid = strength_grid(X, y)
        fixed = observed_grid if args.grid == "observed" else None
        null = run_panel(label, X, y, strata, fixed, args.n_perm, args.chunk, args.n_jobs, chunk_dir)
        observed = float(path_ba(X, y, PERM_TOL, observed_grid).max())
        step6_value = record["fused_lasso"]["ba_at_lam_min"]
        exceed = int((null >= observed).sum())
        result[label] = {
            "n_nuclei": int(len(y)),
            "grid": args.grid,
            "n_permutations": int(len(null)),
            "observed_step6": step6_value,
            "observed_at_permutation_tolerance": observed,
            "null_mean": float(null.mean()),
            "null_sd": float(null.std()),
            "null_quantiles_95_99": [float(q) for q in np.percentile(null, [95, 99])],
            "null_largest": float(null.max()),
            "n_at_or_above_observed": exceed,
            "p_value": (exceed + 1) / (len(null) + 1),
            "observed_in_null_sd": (observed - float(null.mean())) / float(null.std()),
            "nested_ba": nested[label]["ba_nested"],
            "nested_in_null_sd": (nested[label]["ba_nested"] - float(null.mean())) / float(null.std()),
            "fixed_strength_null_mean": record["permutation"]["perm_mean_ba"],
            "fixed_strength_null_sd": record["permutation"]["perm_sd_ba"],
            "null_values": null.tolist(),
        }
    adjusted = holm({k: v["p_value"] for k, v in result.items()})
    for label, value in adjusted.items():
        result[label]["holm_p_over_three_panels"] = value

    with open(results / f"step25_selection_adjusted_permutation{args.tag}.json", "w") as fh:
        json.dump(result, fh, indent=1)
    lines = ["step25_selection_adjusted_permutation: summary", "=" * 70, f"grid of strengths: {args.grid}", ""]
    for label, r in result.items():
        lines.append(
            f"{label} (n={r['n_nuclei']}, {r['n_permutations']} permutations): observed {r['observed_step6']:.4f} "
            f"(recomputed {r['observed_at_permutation_tolerance']:.4f}); permuted maxima mean {r['null_mean']:.4f}, "
            f"SD {r['null_sd']:.4f}, 95th and 99th percentile {r['null_quantiles_95_99'][0]:.4f} and "
            f"{r['null_quantiles_95_99'][1]:.4f}, largest {r['null_largest']:.4f}; {r['n_at_or_above_observed']} at or "
            f"above the observed value, p = {r['p_value']:.4g} (Holm over three panels {r['holm_p_over_three_panels']:.4g}); "
            f"observed {r['observed_in_null_sd']:.1f} and nested {r['nested_ba']:.3f} ({r['nested_in_null_sd']:.1f}) "
            f"null SD above the mean; step 6 fixed-strength null {r['fixed_strength_null_mean']:.3f} +- "
            f"{r['fixed_strength_null_sd']:.3f}"
        )
    (results / f"step25_summary{args.tag}.txt").write_text("\n".join(lines) + "\n")
    logger.info("step25 complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
