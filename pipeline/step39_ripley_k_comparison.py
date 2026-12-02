#!/usr/bin/env python3
"""Step 39: do the timepoints that separate the lines under the topological test also separate under Ripley's K?

Supports: Appendix A.

The paper offers the persistence diagram as a companion to Ripley's K function and the pair-correlation function, not as a replacement.
This step asks a narrow question: when each nucleus is summarized by Ripley's K instead of its persistence diagram, do the same
timepoints separate the lines in the 82 equal-count tests of step 27g?

Per nucleus the step computes the curve L(r) - r from Ripley's K with a border correction, on the same 2,000-point subsample that gives the
published diagrams (the call of step 1, seed 42), in a window that is the convex hull of all localizations of the nucleus, at 50 radii from
20 to 1,000 nm. K is normalized by the intensity n / hull area. A centre counts at radius r only if its distance to the hull boundary is at
least r and at least five centres qualify; otherwise the value at the last valid radius is carried forward, and the share of such entries is
reported. The distance matrix of a stratum is the Euclidean distance between curves, which is of negative type. The tests are those of
step 27g, unchanged (same strata and nuclei, ten and five bins on m = min(count, 2,000), 999 permutations, the same identification and
Holm rules), on the published draw. The calls are compared with those of the Wasserstein energy test of step 27g at ten bins.

Reading: the number of tests with the same call, the rank correlation of the ten-bin p-values, and every test called under one statistic and
not the other, split into those that only the diagrams call and those that only K calls. No threshold of agreement and no ranking of
performance is claimed.

Run from the project directory, after step 27g, with OMP_NUM_THREADS=1:
    python step39_ripley_k_comparison.py --n-jobs 3
    python step39_ripley_k_comparison.py --n-perm 49 --out-dir results/step39_trial        (trial)

Outputs: results/step39_ripley_k.json, results/step39_summary.txt and results/step39_curves.npz (the curves, so that an interrupted run resumes).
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
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

import step1_topology_features as s1
import step26_count_adjustment_sensitivity as s26
import step27g_count_stratified_energy as s27g
from step26c_capped_count_adjustment import CAP as REAL_CAP
from step28d_bagged_estimates import STRATA, stratum_rows
from step38_sliced_wasserstein_replication import call_table, p_table
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RADII = np.linspace(20.0, 1000.0, 50)
MIN_CENTRES = 5


def l_curve(coords: np.ndarray, hull_points: np.ndarray, seed_cap: int = s1.SCALE_C_MAX_PTS, seed: int = s1.SCALE_C_SUBSAMPLE_SEED):
    """L(r) - r at RADII for the subsample of step 1, in the convex hull of all localizations; also the share of carried-forward entries."""
    if len(coords) > seed_cap:
        idx = np.random.default_rng(seed).choice(len(coords), size=seed_cap, replace=False)
        coords = coords[idx]
    hull = ConvexHull(hull_points)
    area = hull.volume
    n = len(coords)
    # distance of each centre to the boundary of the hull: the smallest of the distances to the facet lines (inward unit normals)
    dist_edge = np.min(-(coords @ hull.equations[:, :2].T + hull.equations[:, 2]), axis=1)
    tree = cKDTree(coords)
    k = np.full(len(RADII), np.nan)
    pair_counts = np.zeros((n, len(RADII)))
    for j, r in enumerate(RADII):
        counts = tree.query_ball_point(coords, r, return_length=True) - 1
        pair_counts[:, j] = counts
    for j, r in enumerate(RADII):
        centre = dist_edge >= r
        if centre.sum() >= MIN_CENTRES:
            k[j] = area * pair_counts[centre, j].sum() / (n * centre.sum())
    with np.errstate(invalid="ignore"):
        curve = np.sqrt(np.maximum(k, 0.0) / np.pi) - RADII
    carried = np.isnan(curve)
    for j in range(len(curve)):
        if np.isnan(curve[j]):
            curve[j] = curve[j - 1] if j > 0 and not np.isnan(curve[j - 1]) else 0.0
    return curve, float(carried.mean())


def nucleus_curve(project: Path, row: dict):
    nuc = s1.load_nucleus(row["source"], row["cell_type"], row["marker"], row["condition"], row["replicate"], bool(row["is_control"]),
                          row["timepoint_h"], row["dose_Gy"], project / row["nucleus_file"], project / row["cluster_file"])
    coords = nuc.points[["x_nm", "y_nm"]].to_numpy()
    return l_curve(coords, coords)


def all_curves(project: Path, features: pd.DataFrame, out_dir: Path, n_jobs: int) -> dict:
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    table = features.merge(manifest[s26.KEY_COLUMNS + ["nucleus_file", "cluster_file"]], on=s26.KEY_COLUMNS, how="left")
    if table["nucleus_file"].isna().any():
        raise ValueError("some nuclei of the feature matrix are not in the manifest")
    cache = out_dir / "step39_curves.npz"
    keys = ["|".join(r) for r in table[s26.KEY_COLUMNS].astype(str).to_numpy()]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == keys:
            logger.info(f"curves read from {cache.name}")
            return {k: (c, s) for k, c, s in zip(keys, z["curves"], z["carried"])}
    started = time.time()
    rows = table.to_dict("records")
    results = []
    step = max(n_jobs * 25, 1)
    for lo in range(0, len(rows), step):
        results += Parallel(n_jobs=n_jobs)(delayed(nucleus_curve)(project, r) for r in rows[lo : lo + step])
        logger.info(f"  curves {min(lo + step, len(rows))}/{len(rows)} ({time.time() - started:.0f} s)")
    curves = np.array([r[0] for r in results])
    carried = np.array([r[1] for r in results])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, keys=np.array(keys), curves=curves, carried=carried, radii=RADII)
    return {k: (c, s) for k, c, s in zip(keys, curves, carried)}


def euclid(curves: np.ndarray) -> np.ndarray:
    return squareform(pdist(curves, metric="euclidean"))


def key_of(df: pd.DataFrame) -> list:
    return ["|".join(r) for r in df[s26.KEY_COLUMNS].astype(str).to_numpy()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--n-perm", type=int, default=s27g.N_PERM_REAL)
    ap.add_argument("--n-jobs", type=int, default=3)
    args = ap.parse_args()
    project = args.project_dir.resolve()
    out_dir = args.out_dir or project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    curves = all_curves(project, features, out_dir, args.n_jobs)
    carried_share = float(np.mean([s for _, s in curves.values()]))
    ref = json.loads((project / "results/step27g_real.json").read_text())
    state = ref["validation_state_count_null_ten_bins"]
    result = {"n_permutations": args.n_perm, "radii_nm": [float(RADII[0]), float(RADII[-1]), len(RADII)], "carried_forward_share": round(carried_share, 4),
              "validation_state_count_null_ten_bins": state, "A": {}, "B": {}}
    started = time.time()
    for stratum in STRATA:
        label = "/".join(stratum)
        rows = stratum_rows(features, stratum)
        D = euclid(np.array([curves[k][0] for k in key_of(rows)]))
        m = np.minimum(rows["n_localisations"].to_numpy(float), REAL_CAP)
        control = rows["is_control"].to_numpy()
        tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
        ic = np.where(control)[0]
        tests = {t: (np.where((tp == t) & ~control)[0], ic) for t in sorted(set(tp[~control])) if ((tp == t) & ~control).sum() >= MIN_PER_GROUP_TEST}
        entry = {"nuclei": int(len(rows)), "tests": s27g.run_real_tests(tests, D, m, args.n_perm, "ripley/" + label)}
        for n_bins in (s27g.N_BINS_PRIMARY, s27g.N_BINS_REPORTED):
            entry[f"holm_survivors_bins{n_bins}"] = s26.holm_survivors({t: r[f"bins{n_bins}"]["p"] for t, r in entry["tests"].items()})
        result["B"][label] = entry
        logger.info(f"  B {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    for path in sorted((project / "results/step26_matrices").glob("A_*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        label = slug[2:].replace("_", "/", 1)
        nuclei = pd.read_csv(path, dtype=str).merge(features, on=s26.KEY_COLUMNS, how="left")
        D = euclid(np.array([curves[k][0] for k in key_of(nuclei)]))
        m = np.minimum(nuclei["n_localisations"].to_numpy(float), REAL_CAP)
        labels = nuclei["cell_type"].to_numpy()
        tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
        ct = sorted(set(labels))
        tests = {"pooled": (np.where(labels == ct[0])[0], np.where(labels == ct[1])[0])}
        for t in sorted(set(tp)):
            a, b = np.where((tp == t) & (labels == ct[0]))[0], np.where((tp == t) & (labels == ct[1]))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, b)
        entry = {"nuclei": int(len(nuclei)), "lines": ct, "tests": s27g.run_real_tests(tests, D, m, args.n_perm, "ripley/A/" + label)}
        entry["holm_survivors_bins10"] = s26.holm_survivors({t: r["bins10"]["p"] for t, r in entry["tests"].items() if t != "pooled"})
        result["A"][label] = entry
        logger.info(f"  A {label}: {len(tests)} tests ({time.time() - started:.0f} s)")

    calls_k, calls_w2 = call_table(result, state), call_table(ref, state)
    keys = sorted(set(calls_k) & set(calls_w2))
    p_k, p_w2 = p_table(result), p_table(ref)
    same = [k for k in keys if calls_k[k] == calls_w2[k]]
    only_topology = [{"test": k, "p_w2": p_w2[k], "p_k": p_k[k]} for k in keys if calls_w2[k] and not calls_k[k]]
    only_k = [{"test": k, "p_w2": p_w2[k], "p_k": p_k[k]} for k in keys if calls_k[k] and not calls_w2[k]]
    rho = float(spearmanr([p_k[k] for k in keys], [p_w2[k] for k in keys])[0])
    result["comparison"] = {"tests": len(keys), "same_call": len(same), "share_same_call": round(len(same) / len(keys), 3), "rank_correlation_of_p": round(rho, 3),
                            "called_w2": int(sum(calls_w2[k] for k in keys)), "called_k": int(sum(calls_k[k] for k in keys)),
                            "only_topology": only_topology, "only_k": only_k}
    (out_dir / "step39_ripley_k.json").write_text(json.dumps(result, indent=1))
    c = result["comparison"]
    lines = ["step39_ripley_k_comparison: the 82 tests of step 27g with the L(r) - r curve of Ripley's K in place of the persistence diagram", "=" * 100,
             f"{args.n_perm} permutations; 50 radii from 20 to 1,000 nm; border correction in the convex hull; {carried_share:.4f} of the curve entries carried forward; "
             f"ten-bin call as in step 27g (state of the count null: {state}).", "",
             f"Tests compared: {c['tests']}; same call: {c['same_call']} ({c['share_same_call']}); called with the Wasserstein energy test: {c['called_w2']}; called with K: {c['called_k']}; "
             f"rank correlation of the ten-bin p-values: {c['rank_correlation_of_p']}.", "", f"Called by the diagrams only ({len(only_topology)}):"]
    lines += [f"  {f['test']}: p diagrams {f['p_w2']:.3f}, p K {f['p_k']:.3f}" for f in only_topology] or ["  none"]
    lines += ["", f"Called by K only ({len(only_k)}):"] + ([f"  {f['test']}: p diagrams {f['p_w2']:.3f}, p K {f['p_k']:.3f}" for f in only_k] or ["  none"])
    lines += ["", "Holm survivors, section B (ten bins), K / diagrams:"] + [f"  {k}: {e['holm_survivors_bins10']} / {ref['B'][k]['holm_survivors_bins10']}" for k, e in result["B"].items()]
    lines += ["", "p < 0.05 per timepoint, section A (ten bins, identified), K / diagrams:"]
    for k, e in result["A"].items():
        kk = sorted(t for t, r in e["tests"].items() if t != "pooled" and r["bins10"]["p"] < 0.05 and r["bins10"]["identified"])
        lines.append(f"  {k}: {kk} / {ref['A'][k]['called_p05_bins10']}")
    (out_dir / "step39_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
