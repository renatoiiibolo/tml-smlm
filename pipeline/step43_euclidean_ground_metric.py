#!/usr/bin/env python3
"""Step 43: do the calls and the coupling of the paper depend on the max-norm ground metric of the Wasserstein distance?

Supports: Appendix A, Appendix C, Sec. II B.

The distance of the paper matches the points of two scale-C H1 diagrams under the maximum norm, with the diagonal at (d - b) / 2 from a point. Here the
ground metric is the Euclidean norm of the birth-death plane and the diagonal is the Euclidean projection of a point, at (d - b) / sqrt(2) from it, the
form of Turner et al. (2014), for which their update of the mean is exact. Between the two distances, for every pair of diagrams,
W2(max norm) <= W2(Euclid) <= sqrt(2) W2(max norm).

(a) The 82 real tests of step 27g are repeated unchanged: the same strata, the same nuclei, section B on the matrix averaged over the published and
the three replicate draws and section A on the published draw, ten and five bins on m = min(count, 2,000), 999 permutations, the same identification
and Holm rules. The two ratios above are checked on every pair of the section A matrices and the run stops if one is outside its bounds.

(b) Coupling. The control reference of each (archive, line, marker) is recomputed with the Euclidean metric, by the fixed-cardinality update of step 7
started at the medoid, and the dispersion about it; the displacement of every nucleus is its distance to that reference over the square root of the
dispersion; the coupling analysis of step 20 (View 3, five levels, 2,000 bootstrap draws) runs on these displacements.

Rules fixed before the run (project documentation, Section 16).
(a) The calls replicate if at least 90 per cent of the 82 tests have the same call at ten bins as in step 27g and no test named in a headline claim
flips; flips are named; p-values are compared as ranks.
(b) The coupling replicates if each of the four audited coefficients (timepoint and count removed, all nuclei of a line) is within 0.05 of its max-norm
value and both cancer-minus-normal differences keep their sign. The step 35 shuffle is not repeated.

Run from the project directory, after steps 27g and 20, with OMP_NUM_THREADS=1:
    python step43_euclidean_ground_metric.py --n-jobs 7
    python step43_euclidean_ground_metric.py --time-only                      (timing of the pairwise matrices, nothing saved)
    python step43_euclidean_ground_metric.py --coupling-only --out-dir results/step43_coupling   (part b alone)
Matrices are cached in results/step43_matrices, so an interrupted run resumes.
Outputs: results/step43_euclidean_ground_metric.json, results/step43_summary.txt, results/step43_coupling/*.
"""
import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

import wasserstein_utils as wu
import step8_paired_cross_marker as s8
import step26_count_adjustment_sensitivity as s26
import step27g_count_stratified_energy as s27g
from step26c_capped_count_adjustment import CAP as REAL_CAP
from step28d_bagged_estimates import STRATA, sources, stratum_rows
from step38_sliced_wasserstein_replication import AGREE_MIN, cached, call_table, diagrams_of, p_table
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

MARKER_PAIRS = {"kuentzelmann": ("53BP1", "yH2AX"), "hahn": ("Mre11", "yH2AX")}
COEF_TOL = 0.05
EPS = 1e-9


def cost_l2(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Augmented squared cost matrix with the Euclidean ground metric; a point goes to the diagonal at (d - b) / sqrt(2)."""
    n, m = len(d1), len(d2)
    C = np.zeros((n + m, n + m))
    if n and m:
        C[:n, :m] = ((d1[:, None, :] - d2[None, :, :]) ** 2).sum(axis=2)
    if n:
        C[:n, m:] = (((d1[:, 1] - d1[:, 0]) ** 2) / 2.0)[:, None]
    if m:
        C[n:, :m] = (((d2[:, 1] - d2[:, 0]) ** 2) / 2.0)[None, :]
    return C


def w2_l2(d1, d2) -> float:
    d1 = np.asarray(d1, float).reshape(-1, 2) if len(d1) else np.empty((0, 2))
    d2 = np.asarray(d2, float).reshape(-1, 2) if len(d2) else np.empty((0, 2))
    if len(d1) == 0 and len(d2) == 0:
        return 0.0
    C = cost_l2(d1, d2)
    r, c = linear_sum_assignment(C)
    return float(np.sqrt(C[r, c].sum()))


def row_l2(diagrams: list, i: int) -> np.ndarray:
    out = np.zeros(len(diagrams))
    for j in range(i + 1, len(diagrams)):
        out[j] = w2_l2(diagrams[i], diagrams[j])
    return out


def matrix_l2(diagrams: list, n_jobs: int) -> np.ndarray:
    rows = Parallel(n_jobs=n_jobs, batch_size=1)(delayed(row_l2)(diagrams, i) for i in range(len(diagrams)))
    D = np.array(rows)
    return D + D.T


def time_only(project: Path, n_pairs: int = 400) -> int:
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(project, [101, 102, 103])
    total_pairs = 0
    for stratum in STRATA:
        rows = stratum_rows(features, stratum)
        total_pairs += len(rows) * (len(rows) - 1) // 2
    dg = diagrams_of(srcs["published"]["diagrams"], stratum_rows(features, STRATA[4]).head(60))
    t0 = time.time()
    k = 0
    for i in range(60):
        for j in range(i + 1, 60):
            w2_l2(dg[i], dg[j])
            k += 1
            if k >= n_pairs:
                break
        if k >= n_pairs:
            break
    per = (time.time() - t0) / k
    a_pairs = 0
    for path in sorted((project / "results/step26_matrices").glob("A_*_nuclei.csv")):
        n = len(pd.read_csv(path))
        a_pairs += n * (n - 1) // 2
    b_pairs = total_pairs * len(srcs)
    print(f"{per * 1000:.1f} ms per pair; section B {b_pairs:,} pairs, section A {a_pairs:,} pairs; one core {(b_pairs + a_pairs) * per / 3600:.1f} h; seven cores about {(b_pairs + a_pairs) * per / 3600 / 6:.1f} h")
    return 0


def l2_control_references(project: Path, features: pd.DataFrame, srcs: dict, n_jobs: int) -> dict:
    """(source, cell_type, marker) -> {frechet_mean, frechet_sigma} with the Euclidean metric, from the unirradiated nuclei."""
    wu._augmented_cost_matrix = cost_l2  # used by wasserstein_distance_2 and the update below (same module namespace)
    refs = {}
    diagrams_dir = srcs["published"]["diagrams"]
    for (source, cell_type, marker), g in features.groupby(["source", "cell_type", "marker"]):
        ctrl = g[g["is_control"]]
        if len(ctrl) < 3:
            continue
        dg = [s8.load_diagram(diagrams_dir, r) for _, r in ctrl.iterrows()]
        D = matrix_l2(dg, n_jobs)
        mean, info = wu.frechet_mean(dg, D=D, n_jobs=1)
        var = wu.frechet_variance(dg, mean)
        refs[(source, cell_type, marker)] = {"frechet_mean": mean, "frechet_sigma": float(np.sqrt(var))}
        logger.info(f"  reference {source}/{cell_type}/{marker}: {len(dg)} control nuclei, {info.get('n_iterations')} iterations, dispersion {var:.1f}")
    return refs


def coupling(project: Path, out_dir: Path, n_jobs: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(project, [101, 102, 103])
    refs = l2_control_references(project, features, srcs, n_jobs)
    frames = []
    for source, (ma, mb) in MARKER_PAIRS.items():
        for ct in sorted(features[features["source"] == source]["cell_type"].unique()):
            frames.append(s8.build_paired_dataset(manifest, features, srcs["published"]["diagrams"], refs, source, ct, ma, mb))
    paired = pd.concat(frames, ignore_index=True)
    paired.to_csv(out_dir / "step8_paired_dataset.csv", index=False)
    shutil.copy(project / "results/step20_masked_area.csv", out_dir / "step20_masked_area.csv")
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "step20_coupling_controls.py"), "--project-dir", str(project), "--results-dir", str(out_dir), "--skip-view2"], check=True)
    new = json.loads((out_dir / "step20_coupling_controls.json").read_text())
    old = json.loads((project / "results/step20_coupling_controls.json").read_text())

    def coefficients(d):
        return {(r["archive"], r["group"]): r for r in d["estimates"] if r["view"] == "view3" and r["subset"] == "all" and r["level"] == "timepoint_count"}

    def differences(d):
        return {r["archive"]: r for r in d["cancer_minus_normal"] if r["view"] == "view3" and r["subset"] == "all" and r["level"] == "timepoint_count"}

    cn, co = coefficients(new), coefficients(old)
    dn, do = differences(new), differences(old)
    rows = []
    ok = True
    for key in sorted(co):
        within = abs(cn[key]["rho"] - co[key]["rho"]) <= COEF_TOL
        ok &= within
        rows.append({"archive": key[0], "line": key[1], "n": cn[key]["n"], "rho_max_norm": co[key]["rho"], "rho_euclid": cn[key]["rho"], "ci_euclid": [cn[key]["ci_lo"], cn[key]["ci_hi"]], "within_tol": bool(within)})
    diffs = []
    for archive in sorted(do):
        same_sign = bool(np.sign(dn[archive]["difference"]) == np.sign(do[archive]["difference"]))
        ok &= same_sign
        diffs.append({"archive": archive, "difference_max_norm": do[archive]["difference"], "difference_euclid": dn[archive]["difference"],
                      "boot_ci_euclid": [dn[archive].get("boot_ci_lo"), dn[archive].get("boot_ci_hi")], "boot_ci_max_norm": [do[archive].get("boot_ci_lo"), do[archive].get("boot_ci_hi")], "same_sign": same_sign})
    return {"coefficients": rows, "differences": diffs, "replicates": bool(ok), "coef_tolerance": COEF_TOL}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--n-perm", type=int, default=s27g.N_PERM_REAL)
    ap.add_argument("--draws", nargs="*", type=int, default=[101, 102, 103])
    ap.add_argument("--n-jobs", type=int, default=7)
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--coupling-only", action="store_true")
    ap.add_argument("--skip-coupling", action="store_true")
    args = ap.parse_args()
    project = args.project_dir.resolve()
    if args.time_only:
        return time_only(project)
    out_dir = args.out_dir or project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.coupling_only:
        res = coupling(project, out_dir, args.n_jobs)
        (out_dir / "step43_coupling_comparison.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return 0
    cache = out_dir / "step43_matrices"
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(project, args.draws)
    ref = json.loads((project / "results/step27g_real.json").read_text())
    state = ref["validation_state_count_null_ten_bins"]
    result = {"n_permutations": args.n_perm, "validation_state_count_null_ten_bins": state, "A": {}, "B": {}}
    for stratum in STRATA:
        label = "/".join(stratum)
        rows = stratum_rows(features, stratum)
        index = rows[s26.KEY_COLUMNS].astype(str)
        mats = []
        for name, s in srcs.items():
            slug = f"B_{'_'.join(stratum)}_{name}"
            mats.append(cached(cache / f"{slug}.npy", index, lambda s=s: matrix_l2(diagrams_of(s["diagrams"], rows), args.n_jobs)))
            logger.info(f"  matrix {slug} ({time.time() - started:.0f} s)")
        D = np.mean(mats, axis=0)
        m = np.minimum(rows["n_localisations"].to_numpy(float), REAL_CAP)
        control = rows["is_control"].to_numpy()
        tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
        ic = np.where(control)[0]
        tests = {t: (np.where((tp == t) & ~control)[0], ic) for t in sorted(set(tp[~control])) if ((tp == t) & ~control).sum() >= MIN_PER_GROUP_TEST}
        entry = {"nuclei": int(len(rows)), "tests": s27g.run_real_tests(tests, D, m, args.n_perm, "euclid/" + label)}
        for n_bins in (s27g.N_BINS_PRIMARY, s27g.N_BINS_REPORTED):
            entry[f"holm_survivors_bins{n_bins}"] = s26.holm_survivors({t: r[f"bins{n_bins}"]["p"] for t, r in entry["tests"].items()})
        result["B"][label] = entry
        logger.info(f"  B {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    ratios = {}
    for path in sorted((project / "results/step26_matrices").glob("A_*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        label = slug[2:].replace("_", "/", 1)
        nuclei = pd.read_csv(path, dtype=str).merge(features, on=s26.KEY_COLUMNS, how="left")
        index = nuclei[s26.KEY_COLUMNS].astype(str)
        D = cached(cache / f"{slug}.npy", index, lambda: matrix_l2(diagrams_of(srcs["published"]["diagrams"], nuclei), args.n_jobs))
        D_inf = np.load(project / "results/step26_matrices" / f"{slug}.npy")
        iu = np.triu_indices_from(D, 1)
        mask = D_inf[iu] > 0
        q = D[iu][mask] / D_inf[iu][mask]
        ratios[label] = {"pairs": int(mask.sum()), "min": float(q.min()), "max": float(q.max()), "spearman_with_max_norm": float(spearmanr(D[iu], D_inf[iu])[0])}
        if q.min() < 1 - EPS or q.max() > np.sqrt(2) + EPS:
            print(f"ERROR: ratio of the Euclidean to the max-norm distance leaves [1, sqrt 2] for {label}: {q.min()}, {q.max()}")
            return 1
        m = np.minimum(nuclei["n_localisations"].to_numpy(float), REAL_CAP)
        labels = nuclei["cell_type"].to_numpy()
        tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
        ct = sorted(set(labels))
        tests = {"pooled": (np.where(labels == ct[0])[0], np.where(labels == ct[1])[0])}
        for t in sorted(set(tp)):
            a, b = np.where((tp == t) & (labels == ct[0]))[0], np.where((tp == t) & (labels == ct[1]))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, b)
        entry = {"nuclei": int(len(nuclei)), "lines": ct, "tests": s27g.run_real_tests(tests, D, m, args.n_perm, "euclid/A/" + label)}
        per_time = {t: r["bins10"]["p"] for t, r in entry["tests"].items() if t != "pooled"}
        entry["holm_survivors_bins10"] = s26.holm_survivors(per_time)
        result["A"][label] = entry
        logger.info(f"  A {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    result["distance_ratio_check"] = ratios
    calls_e, calls_inf = call_table(result, state), call_table(ref, state)
    keys = sorted(set(calls_e) & set(calls_inf))
    same = [k for k in keys if calls_e[k] == calls_inf[k]]
    flips = [{"test": k, "max_norm_called": calls_inf[k], "euclid_called": calls_e[k]} for k in keys if calls_e[k] != calls_inf[k]]
    p_e, p_inf = p_table(result), p_table(ref)
    rho = float(spearmanr([p_e[k] for k in keys], [p_inf[k] for k in keys])[0])
    summary = {"tests": len(keys), "same_call": len(same), "share_same_call": round(len(same) / len(keys), 3), "rank_correlation_of_p": round(rho, 3),
               "called_max_norm": int(sum(calls_inf[k] for k in keys)), "called_euclid": int(sum(calls_e[k] for k in keys)), "flips": flips,
               "replicates": bool(len(same) / len(keys) >= AGREE_MIN)}
    result["comparison"] = summary
    if not args.skip_coupling:
        result["coupling"] = coupling(project, out_dir / "step43_coupling", args.n_jobs)
    (out_dir / "step43_euclidean_ground_metric.json").write_text(json.dumps(result, indent=1))
    lines = ["step43_euclidean_ground_metric: the 82 tests of step 27g and the coupling with the Euclidean ground metric of the Wasserstein distance", "=" * 100,
             f"{result['n_permutations']} permutations; ten-bin call: identified and (B) Holm-significant within the stratum or (A) p < 0.05; state of the count null in step 27g: {state}.", "",
             f"Tests compared: {summary['tests']}; same call: {summary['same_call']} ({summary['share_same_call']}); called with the max norm: {summary['called_max_norm']}, with the Euclidean norm: {summary['called_euclid']}; "
             f"rank correlation of the ten-bin p-values: {summary['rank_correlation_of_p']}; replicates (at least {AGREE_MIN} same call): {summary['replicates']}.", "",
             "Ratio of the Euclidean to the max-norm distance, section A matrices (bounds 1 and sqrt 2):"]
    lines += [f"  {k}: {v['pairs']} pairs, min {v['min']:.4f}, max {v['max']:.4f}, Spearman with the max-norm distance {v['spearman_with_max_norm']:.4f}" for k, v in ratios.items()]
    lines += ["", "Flips:"] + [f"  {f['test']}: max norm {'called' if f['max_norm_called'] else 'not called'}, Euclid {'called' if f['euclid_called'] else 'not called'}; p max norm {p_inf[f['test']]:.3f}, Euclid {p_e[f['test']]:.3f}" for f in flips]
    if "coupling" in result:
        c = result["coupling"]
        lines += ["", f"Coupling (audited level, all nuclei of a line), replicates: {c['replicates']}"]
        lines += [f"  {r['archive']}/{r['line']}: max norm {r['rho_max_norm']}, Euclid {r['rho_euclid']} {r['ci_euclid']}, n {r['n']}, within {COEF_TOL}: {r['within_tol']}" for r in c["coefficients"]]
        lines += [f"  difference {r['archive']}: max norm {r['difference_max_norm']}, Euclid {r['difference_euclid']} (bootstrap {r['boot_ci_euclid']}), same sign: {r['same_sign']}" for r in c["differences"]]
    (out_dir / "step43_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
