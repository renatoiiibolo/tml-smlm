#!/usr/bin/env python3
"""Step 38: do the equal-count calls of step 27g depend on the Wasserstein distance?

Supports: Appendix A, C.

The 82 real tests of step 27g are repeated unchanged with the sliced Wasserstein distance of Carriere, Cuturi and Oudot (2017) in place
of W2. That distance is of negative type, so the energy statistic is a squared distance between distributions for it. Definition: each
persistence diagram is augmented with the diagonal projections of the other; both augmented sets are projected on L = 100 lines at equally
spaced angles (the midpoints of 100 equal arcs of the half circle); the distance is the mean over the angles of the sum of the absolute
differences of the sorted projections (the L1 form). Same strata, same nuclei, section B on the matrix averaged over the published draw and the
three replicate draws and section A on the published draw (as in step 27g), ten and five bins on m = min(count, 2,000), 999 permutations, the
same identification and Holm rules. Matrices are cached in results/step38_matrices, so an interrupted run resumes.

Rule fixed before the run (project documentation, Section 16). The calls replicate if at least 90 per cent of the 82 tests have the same call
at ten bins as in step 27g (a test is called when it is identified and, for section B, Holm-significant within the stratum, or, for section A,
p < 0.05), and no test named in a headline claim flips; flips are named. The p-values are compared as ranks (the units of the statistics differ).

Run from the project directory, after step 27g, with OMP_NUM_THREADS=1:
    python step38_sliced_wasserstein_replication.py --n-jobs 3
    python step38_sliced_wasserstein_replication.py --n-perm 49 --out-dir results/step38_trial       (trial)

Outputs: results/step38_sliced_wasserstein.json and results/step38_summary.txt.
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
from scipy.stats import spearmanr

import step26_count_adjustment_sensitivity as s26
import step27g_count_stratified_energy as s27g
from step26c_capped_count_adjustment import CAP as REAL_CAP
from step28d_bagged_estimates import STRATA, sources, stratum_rows
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label, load_diagram

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_ANGLES = 100
ANGLES = -np.pi / 2 + np.pi * (np.arange(N_ANGLES) + 0.5) / N_ANGLES
DIRS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])  # 2 x L
DIAG_DIR = DIRS.sum(axis=0)  # projection of (s, s) on the direction is s (cos + sin)
AGREE_MIN = 0.90


def prepare(dgm: np.ndarray):
    """Sorted projections (L x n) of a diagram and of its diagonal projection."""
    d = np.asarray(dgm, float).reshape(-1, 2)
    P = np.sort((d @ DIRS).T, axis=1)
    Q = np.sort(((d.sum(axis=1) / 2)[:, None] * DIAG_DIR[None, :]).T, axis=1)
    return P, Q


def sliced_row(prep: list, i: int) -> np.ndarray:
    Pi, Qi = prep[i]
    out = np.zeros(len(prep))
    for j in range(i + 1, len(prep)):
        Pj, Qj = prep[j]
        A = np.sort(np.concatenate([Pi, Qj], axis=1), axis=1, kind="stable")
        B = np.sort(np.concatenate([Pj, Qi], axis=1), axis=1, kind="stable")
        out[j] = np.abs(A - B).sum(axis=1).mean()
    return out


def sliced_matrix(diagrams: list, n_jobs: int) -> np.ndarray:
    prep = [prepare(d) for d in diagrams]
    rows = Parallel(n_jobs=n_jobs, prefer="threads")(delayed(sliced_row)(prep, i) for i in range(len(prep)))
    D = np.array(rows)
    return D + D.T


def cached(path: Path, order_index: pd.DataFrame, build) -> np.ndarray:
    order = path.with_name(path.stem + "_nuclei.csv")
    if path.exists() and order.exists() and order_index.equals(pd.read_csv(order, dtype=str)):
        return np.load(path)
    D = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, D)
    order_index.to_csv(order, index=False)
    return D


def diagrams_of(folder: Path, rows: pd.DataFrame) -> list:
    out = []
    for _, r in rows.iterrows():
        d = load_diagram(folder, r)
        if d is None:
            raise ValueError(f"no diagram for {r['source']} {r['cell_type']} {r['marker']} {r['condition']} {r['replicate']}")
        out.append(d)
    return out


def call_table(result: dict, state: str) -> dict:
    """Call of every test at ten bins: identified and Holm-significant (B) or p < 0.05 (A)."""
    calls = {}
    for label, e in result["A"].items():
        for t, r in e["tests"].items():
            calls[f"A/{label}/{t}"] = bool(s27g.callable_test(r, state) and r["bins10"]["p"] < 0.05)
    for label, e in result["B"].items():
        for t, r in e["tests"].items():
            calls[f"B/{label}/{t}"] = bool(t in e["holm_survivors_bins10"] and s27g.callable_test(r, state))
    return calls


def p_table(result: dict) -> dict:
    p = {}
    for sec in ("A", "B"):
        for label, e in result[sec].items():
            for t, r in e["tests"].items():
                p[f"{sec}/{label}/{t}"] = r["bins10"]["p"]
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--n-perm", type=int, default=s27g.N_PERM_REAL)
    ap.add_argument("--draws", nargs="*", type=int, default=[101, 102, 103])
    ap.add_argument("--n-jobs", type=int, default=3)
    args = ap.parse_args()
    project = args.project_dir.resolve()
    out_dir = args.out_dir or project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "step38_matrices"
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(project, args.draws)
    ref = json.loads((project / "results/step27g_real.json").read_text())
    state = ref["validation_state_count_null_ten_bins"]
    result = {"n_permutations": args.n_perm, "angles": N_ANGLES, "validation_state_count_null_ten_bins": state, "A": {}, "B": {}}
    started = time.time()
    for stratum in STRATA:
        label = "/".join(stratum)
        rows = stratum_rows(features, stratum)
        index = rows[s26.KEY_COLUMNS].astype(str)
        mats = []
        for name, s in srcs.items():
            slug = f"B_{'_'.join(stratum)}_{name}"
            mats.append(cached(cache / f"{slug}.npy", index, lambda s=s: sliced_matrix(diagrams_of(s["diagrams"], rows), args.n_jobs)))
        D = np.mean(mats, axis=0)
        m = np.minimum(rows["n_localisations"].to_numpy(float), REAL_CAP)
        control = rows["is_control"].to_numpy()
        tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
        ic = np.where(control)[0]
        tests = {t: (np.where((tp == t) & ~control)[0], ic) for t in sorted(set(tp[~control])) if ((tp == t) & ~control).sum() >= MIN_PER_GROUP_TEST}
        entry = {"nuclei": int(len(rows)), "tests": s27g.run_real_tests(tests, D, m, args.n_perm, "sliced/" + label)}
        for n_bins in (s27g.N_BINS_PRIMARY, s27g.N_BINS_REPORTED):
            entry[f"holm_survivors_bins{n_bins}"] = s26.holm_survivors({t: r[f"bins{n_bins}"]["p"] for t, r in entry["tests"].items()})
        result["B"][label] = entry
        logger.info(f"  B {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    for path in sorted((project / "results/step26_matrices").glob("A_*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        label = slug[2:].replace("_", "/", 1)
        nuclei = pd.read_csv(path, dtype=str).merge(features, on=s26.KEY_COLUMNS, how="left")
        index = nuclei[s26.KEY_COLUMNS].astype(str)
        D = cached(cache / f"{slug}.npy", index, lambda: sliced_matrix(diagrams_of(srcs["published"]["diagrams"], nuclei), args.n_jobs))
        m = np.minimum(nuclei["n_localisations"].to_numpy(float), REAL_CAP)
        labels = nuclei["cell_type"].to_numpy()
        tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
        ct = sorted(set(labels))
        tests = {"pooled": (np.where(labels == ct[0])[0], np.where(labels == ct[1])[0])}
        for t in sorted(set(tp)):
            a, b = np.where((tp == t) & (labels == ct[0]))[0], np.where((tp == t) & (labels == ct[1]))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, b)
        entry = {"nuclei": int(len(nuclei)), "lines": ct, "tests": s27g.run_real_tests(tests, D, m, args.n_perm, "sliced/A/" + label)}
        per_time = {t: r["bins10"]["p"] for t, r in entry["tests"].items() if t != "pooled"}
        entry["holm_survivors_bins10"] = s26.holm_survivors(per_time)
        result["A"][label] = entry
        logger.info(f"  A {label}: {len(tests)} tests ({time.time() - started:.0f} s)")

    # comparison with step 27g (W2), same rule for both
    calls_sw, calls_w2 = call_table(result, state), call_table(ref, state)
    keys = sorted(set(calls_sw) & set(calls_w2))
    same = [k for k in keys if calls_sw[k] == calls_w2[k]]
    flips = [{"test": k, "w2_called": calls_w2[k], "sliced_called": calls_sw[k]} for k in keys if calls_sw[k] != calls_w2[k]]
    p_sw, p_w2 = p_table(result), p_table(ref)
    rho = float(spearmanr([p_sw[k] for k in keys], [p_w2[k] for k in keys])[0])
    summary = {"tests": len(keys), "same_call": len(same), "share_same_call": round(len(same) / len(keys), 3), "rank_correlation_of_p": round(rho, 3),
               "called_w2": int(sum(calls_w2[k] for k in keys)), "called_sliced": int(sum(calls_sw[k] for k in keys)), "flips": flips,
               "replicates": bool(len(same) / len(keys) >= AGREE_MIN)}
    result["comparison"] = summary
    (out_dir / "step38_sliced_wasserstein.json").write_text(json.dumps(result, indent=1))
    lines = ["step38_sliced_wasserstein_replication: the 82 tests of step 27g with the sliced Wasserstein distance (L1, 100 angles)", "=" * 100,
             f"{result['n_permutations']} permutations; ten-bin call: identified and (B) Holm-significant within the stratum or (A) p < 0.05; state of the count null in step 27g: {state}.", "",
             f"Tests compared: {summary['tests']}; same call: {summary['same_call']} ({summary['share_same_call']}); called with W2: {summary['called_w2']}, with the sliced distance: {summary['called_sliced']}; "
             f"rank correlation of the ten-bin p-values: {summary['rank_correlation_of_p']}; replicates (at least {AGREE_MIN} same call): {summary['replicates']}.", "", "Flips:"]
    lines += [f"  {f['test']}: W2 {'called' if f['w2_called'] else 'not called'}, sliced {'called' if f['sliced_called'] else 'not called'}; p W2 {p_w2[f['test']]:.3f}, sliced {p_sw[f['test']]:.3f}" for f in flips] or ["  none"]
    lines += ["", "Holm survivors, section B (ten bins), sliced / W2:"]
    lines += [f"  {k}: {e['holm_survivors_bins10']} / {ref['B'][k]['holm_survivors_bins10']}" for k, e in result["B"].items()]
    lines += ["", "p < 0.05 per timepoint, section A (ten bins, identified), sliced / W2:"]
    for k, e in result["A"].items():
        sw = sorted(t for t, r in e["tests"].items() if t != "pooled" and r["bins10"]["p"] < 0.05 and r["bins10"]["identified"])
        lines.append(f"  {k}: {sw} / {ref['A'][k]['called_p05_bins10']}")
    (out_dir / "step38_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:7]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
