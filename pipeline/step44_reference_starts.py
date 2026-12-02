#!/usr/bin/env python3
"""Step 44: does the reference diagram of a control group depend on the diagram from which its update starts?

Supports: Appendix A, Appendix C, Sec. II B.

The reference diagram of the controls of a line and marker is a fixed point of the fixed-cardinality update of Turner et al. (2014), started at the medoid of
the group. Under the maximum norm of the paper the update is not exact, so the fixed point need not minimize the Frechet function. The reference enters the
displacement of every nucleus, delta = W2(D, reference) / sqrt(V), and so the coupling. This step starts the same update (same code, same tolerance, at most
100 iterations) from other control diagrams and follows the objective V (the mean squared W2 of the control diagrams to the final reference), the displacement
and the coupling.

Starts: every control diagram in a group of at most 24 (the four heavy-ion groups); 12 control diagrams in the four photon groups: the declared medoid and 11
others at evenly spaced ranks of centrality (the summed squared distance to the rest of the group). A start fixes the cardinality of its reference.
The start at the medoid must reproduce the stored reference of step 7 (relative difference of V below 1e-4), or the run stops.

Readings (project documentation, Section 16, fixed before the run, the same for every group):
  R1  the update converges from every start, and the declared reference has V within 5 per cent of the lowest V found over the starts of its group;
  R2  the displacements of all nuclei of the group from the reference of lowest V, and from the reference of highest V among the starts, each correlate with
      the declared displacements at Spearman 0.95 or more;
  R3  the coupling analysis of step 20 (View 3, five levels, 2,000 bootstrap draws, unchanged) with the references of lowest V, and separately of highest V,
      in all eight groups replicates if each of the four audited coefficients is within 0.05 of its declared value and both cancer-minus-normal differences
      keep their sign, in both scenarios.

After the two prespecified scenarios had been run (the lowest and the highest V), the coupling was also run, as an exploratory addition that belongs to no
reading, with the reference of median V and of upper-quartile V in every group (the start whose V is nearest to that quantile), to see how the coefficients move
between the two extremes.

Run from the project directory, after steps 7, 8 and 20, with OMP_NUM_THREADS=1:
    python step44_reference_starts.py --n-jobs 3
    python step44_reference_starts.py --groups heavy-ion --skip-coupling --out-dir results/step44_trial        (trial)
Start results are cached in results/step44_starts, so an interrupted run resumes.
Outputs: results/step44_reference_starts.json, results/step44_summary.txt, results/step44_coupling_best and step44_coupling_worst.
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
from scipy.stats import spearmanr

import wasserstein_utils as wu
import step8_paired_cross_marker as s8
from step28d_bagged_estimates import sources

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

MARKER_PAIRS = {"kuentzelmann": ("53BP1", "yH2AX"), "hahn": ("Mre11", "yH2AX")}
ALL_STARTS_MAX = 24
PHOTON_STARTS = 12
TOL = 1e-4
MAX_ITER = 100
V_REPRODUCE = 1e-4
OBJ_GAP = 0.05
RHO_MIN = 0.95
COEF_TOL = 0.05


def update_from(diagrams: list, start: int) -> dict:
    """The update of wu.frechet_mean (same matching, same averaging, same stopping rule) from the control diagram `start`."""
    Y = np.asarray(diagrams[start], float).reshape(-1, 2).copy()
    n = len(diagrams)
    prev = np.inf
    converged = False
    it_run = 0
    for it in range(MAX_ITER):
        it_run = it + 1
        sums = np.zeros_like(Y)
        total = 0.0
        for dgm in diagrams:
            tsq, targets = wu._single_diagram_match(Y, dgm)
            total += tsq
            if len(Y):
                sums += targets
        Y_new = sums / n if len(Y) else Y
        rel = abs(prev - total) / max(prev, 1e-12) if np.isfinite(prev) else np.inf
        if rel < TOL:
            Y = Y_new
            converged = True
            break
        prev = total
        Y = Y_new
    return {"Y": Y, "iterations": it_run, "converged": converged, "cardinality": int(len(Y)), "V": wu.frechet_variance(diagrams, Y)}


def one_start(cache: Path, slug: str, diagrams: list, start: int) -> dict:
    path = cache / f"{slug}_{start}.npz"
    if path.exists():
        z = np.load(path)
        return {"Y": z["Y"], "iterations": int(z["iterations"]), "converged": bool(z["converged"]), "cardinality": int(z["cardinality"]), "V": float(z["V"]), "start": start}
    r = update_from(diagrams, start)
    np.savez(path, Y=r["Y"], iterations=r["iterations"], converged=r["converged"], cardinality=r["cardinality"], V=r["V"])
    r["start"] = start
    return r


def choose_starts(D: np.ndarray) -> list:
    n = D.shape[0]
    med = wu.medoid_index(D)
    if n <= ALL_STARTS_MAX:
        return [med] + [i for i in range(n) if i != med]
    order = np.argsort((D ** 2).sum(axis=1), kind="stable")  # most central first; order[0] is the medoid
    ranks = np.unique(np.round(np.linspace(0, n - 1, PHOTON_STARTS)).astype(int))
    return [int(order[r]) for r in ranks]


def displacements(rows: pd.DataFrame, diagrams_dir: Path, Y: np.ndarray, V: float) -> np.ndarray:
    out = []
    for _, r in rows.iterrows():
        d = s8.load_diagram(diagrams_dir, r)
        out.append(float(wu.wasserstein_distance_2(d, Y)) / np.sqrt(V))
    return np.array(out)


def coupling_run(project: Path, out_dir: Path, refs: dict, features: pd.DataFrame, manifest: pd.DataFrame, diagrams_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for source, (ma, mb) in MARKER_PAIRS.items():
        for ct in sorted(features[features["source"] == source]["cell_type"].unique()):
            frames.append(s8.build_paired_dataset(manifest, features, diagrams_dir, refs, source, ct, ma, mb))
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "step8_paired_dataset.csv", index=False)
    shutil.copy(project / "results/step20_masked_area.csv", out_dir / "step20_masked_area.csv")
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "step20_coupling_controls.py"), "--project-dir", str(project), "--results-dir", str(out_dir), "--skip-view2"], check=True)
    new = json.loads((out_dir / "step20_coupling_controls.json").read_text())
    old = json.loads((project / "results/step20_coupling_controls.json").read_text())

    def coefficients(d):
        return {(r["archive"], r["group"]): r for r in d["estimates"] if r["view"] == "view3" and r["subset"] == "all" and r["level"] == "timepoint_count"}

    def differences(d):
        return {r["archive"]: r for r in d["cancer_minus_normal"] if r["view"] == "view3" and r["subset"] == "all" and r["level"] == "timepoint_count"}

    cn, co, dn, do = coefficients(new), coefficients(old), differences(new), differences(old)
    ok = True
    rows, diffs = [], []
    for key in sorted(co):
        within = abs(cn[key]["rho"] - co[key]["rho"]) <= COEF_TOL
        ok &= bool(within)
        rows.append({"archive": key[0], "line": key[1], "n": cn[key]["n"], "rho_declared": co[key]["rho"], "rho_new": cn[key]["rho"], "ci_new": [cn[key]["ci_lo"], cn[key]["ci_hi"]], "within_tol": bool(within)})
    for archive in sorted(do):
        same = bool(np.sign(dn[archive]["difference"]) == np.sign(do[archive]["difference"]))
        ok &= same
        diffs.append({"archive": archive, "difference_declared": do[archive]["difference"], "difference_new": dn[archive]["difference"],
                      "boot_ci_new": [dn[archive].get("boot_ci_lo"), dn[archive].get("boot_ci_hi")], "boot_ci_declared": [do[archive].get("boot_ci_lo"), do[archive].get("boot_ci_hi")], "same_sign": same})
    return {"coefficients": rows, "differences": diffs, "replicates": bool(ok)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--groups", choices=["all", "heavy-ion"], default="all", help="heavy-ion: the four heavy-ion groups only (trial)")
    ap.add_argument("--skip-coupling", action="store_true")
    args = ap.parse_args()
    project = args.project_dir.resolve()
    out_dir = args.out_dir or project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "step44_starts"
    cache.mkdir(parents=True, exist_ok=True)
    started = time.time()

    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    diagrams_dir = sources(project, [101, 102, 103])["published"]["diagrams"]
    declared = s8.load_control_references(project / "results/step7_population_geometry.json")

    groups = {}
    for (source, cell_type, marker), g in features.groupby(["source", "cell_type", "marker"]):
        if args.groups == "heavy-ion" and source != "kuentzelmann":
            continue
        ctrl = g[g["is_control"]]
        if len(ctrl) < 3:
            continue
        groups[(source, cell_type, marker)] = {"slug": f"{source}_{cell_type}_{marker}", "ctrl": ctrl, "all": g}
    for key, G in groups.items():
        G["dg"] = [s8.load_diagram(diagrams_dir, r) for _, r in G["ctrl"].iterrows()]
        G["D"] = wu.pairwise_distance_matrix(G["dg"], n_jobs=args.n_jobs)
        G["starts"] = choose_starts(G["D"])
        logger.info(f"  {G['slug']}: {len(G['dg'])} control diagrams, {len(G['starts'])} starts ({time.time() - started:.0f} s)")

    tasks = [(key, s) for key, G in groups.items() for s in G["starts"]]
    results = Parallel(n_jobs=args.n_jobs, batch_size=1)(delayed(one_start)(cache, groups[k]["slug"], groups[k]["dg"], s) for k, s in tasks)
    for (key, s), r in zip(tasks, results):
        groups[key].setdefault("runs", []).append(r)
    logger.info(f"starts done ({time.time() - started:.0f} s)")

    result = {"tolerance": TOL, "max_iter": MAX_ITER, "objective_gap": OBJ_GAP, "rho_min": RHO_MIN, "coef_tol": COEF_TOL, "groups": {}}
    refs_best, refs_worst, refs_med, refs_q3, r1_ok, r2_ok = {}, {}, {}, {}, True, True
    for key, G in groups.items():
        runs = G["runs"]
        med = runs[0]  # the declared medoid is the first start
        stored_var = declared[key]["frechet_sigma"] ** 2
        rel = abs(med["V"] - stored_var) / stored_var
        if rel > V_REPRODUCE:
            print(f"ERROR: the start at the medoid does not reproduce the stored reference of step 7 for {key}: V {med['V']} against {stored_var} (relative {rel:.2e})")
            return 1
        Vs = np.array([r["V"] for r in runs])
        best, worst = runs[int(np.argmin(Vs))], runs[int(np.argmax(Vs))]
        gap = float((med["V"] - Vs.min()) / Vs.min())
        all_conv = bool(all(r["converged"] for r in runs))
        d_decl = displacements(G["all"], diagrams_dir, med["Y"], med["V"])
        d_best = displacements(G["all"], diagrams_dir, best["Y"], best["V"])
        d_worst = displacements(G["all"], diagrams_dir, worst["Y"], worst["V"])
        rho_best, rho_worst = float(spearmanr(d_decl, d_best)[0]), float(spearmanr(d_decl, d_worst)[0])
        r1 = bool(all_conv and gap <= OBJ_GAP)
        r2 = bool(rho_best >= RHO_MIN and rho_worst >= RHO_MIN)
        r1_ok &= r1
        r2_ok &= r2
        result["groups"]["/".join(key)] = {
            "control_diagrams": len(G["dg"]), "starts": len(runs), "all_converged": all_conv,
            "iterations_min_max": [min(r["iterations"] for r in runs), max(r["iterations"] for r in runs)],
            "cardinality_min_max": [min(r["cardinality"] for r in runs), max(r["cardinality"] for r in runs)], "declared_cardinality": med["cardinality"],
            "V_declared": med["V"], "V_stored_step7": stored_var, "V_min": float(Vs.min()), "V_max": float(Vs.max()),
            "declared_gap_to_lowest": gap, "highest_over_lowest": float(Vs.max() / Vs.min()), "share_of_starts_below_declared": float(np.mean(Vs < med["V"] - 1e-9)),
            "spearman_displacement_lowest_V": rho_best, "spearman_displacement_highest_V": rho_worst, "cardinality_lowest_V": best["cardinality"], "cardinality_highest_V": worst["cardinality"],
            "R1": r1, "R2": r2, "starts_detail": [{"start": r["start"], "cardinality": r["cardinality"], "iterations": r["iterations"], "converged": r["converged"], "V": r["V"]} for r in runs]}
        for quant, store in ((0.5, refs_med), (0.75, refs_q3)):
            q = runs[int(np.argmin(np.abs(Vs - np.quantile(Vs, quant))))]
            store[key] = {"frechet_mean": q["Y"], "frechet_sigma": float(np.sqrt(q["V"]))}
            result["groups"]["/".join(key)][f"V_over_lowest_at_quantile_{quant}"] = float(q["V"] / Vs.min())
            result["groups"]["/".join(key)][f"cardinality_at_quantile_{quant}"] = q["cardinality"]
        refs_best[key] = {"frechet_mean": best["Y"], "frechet_sigma": float(np.sqrt(best["V"]))}
        refs_worst[key] = {"frechet_mean": worst["Y"], "frechet_sigma": float(np.sqrt(worst["V"]))}
        logger.info(f"  {G['slug']}: V declared {med['V']:.0f}, lowest {Vs.min():.0f}, highest {Vs.max():.0f}, gap {gap:.4f}, rho {rho_best:.3f}/{rho_worst:.3f} ({time.time() - started:.0f} s)")
    result["R1_all_groups"], result["R2_all_groups"] = bool(r1_ok), bool(r2_ok)
    if not args.skip_coupling and args.groups == "all":
        result["coupling"] = {}
        folder = {"lowest_V": "best", "highest_V": "worst", "median_V": "median", "upper_quartile_V": "upper_quartile"}
        for name, refs in (("lowest_V", refs_best), ("highest_V", refs_worst), ("median_V", refs_med), ("upper_quartile_V", refs_q3)):
            result["coupling"][name] = coupling_run(project, out_dir / ("step44_coupling_" + folder[name]), refs, features, manifest, diagrams_dir)
            logger.info(f"  coupling with the references of {name}: replicates {result['coupling'][name]['replicates']} ({time.time() - started:.0f} s)")
        result["R3_both_scenarios"] = bool(all(result["coupling"][n]["replicates"] for n in ("lowest_V", "highest_V")))
    (out_dir / "step44_reference_starts.json").write_text(json.dumps(result, indent=1))

    lines = ["step44_reference_starts: the reference diagram of each control group from other starting diagrams", "=" * 100,
             f"Update of step 7 (tolerance {TOL}, at most {MAX_ITER} iterations); every control diagram as a start in a group of at most {ALL_STARTS_MAX}, otherwise {PHOTON_STARTS} starts at evenly spaced ranks of centrality.",
             f"R1 (all converge; declared V within {OBJ_GAP:.0%} of the lowest): {result['R1_all_groups']}; R2 (Spearman of displacements at least {RHO_MIN}): {result['R2_all_groups']}.", "",
             f"{'group':34s} {'n':>4s} {'starts':>6s} {'conv':>5s} {'iters':>9s} {'card':>11s} {'V decl':>10s} {'V min':>10s} {'V max':>10s} {'gap':>7s} {'max/min':>8s} {'rho lo':>7s} {'rho hi':>7s}"]
    for k, e in result["groups"].items():
        lines.append(f"{k:34s} {e['control_diagrams']:4d} {e['starts']:6d} {str(e['all_converged']):>5s} {e['iterations_min_max'][0]:4d}-{e['iterations_min_max'][1]:<4d} {e['cardinality_min_max'][0]:5d}-{e['cardinality_min_max'][1]:<5d} "
                     f"{e['V_declared']:10.0f} {e['V_min']:10.0f} {e['V_max']:10.0f} {e['declared_gap_to_lowest']:7.4f} {e['highest_over_lowest']:8.3f} {e['spearman_displacement_lowest_V']:7.3f} {e['spearman_displacement_highest_V']:7.3f}")
    if "coupling" in result:
        for name, c in result["coupling"].items():
            lines += ["", f"Coupling (audited level, all nuclei of a line) with the references of {name}{' (exploratory, no reading)' if name in ('median_V', 'upper_quartile_V') else ''}: replicates {c['replicates']}"]
            lines += [f"  {r['archive']}/{r['line']}: declared {r['rho_declared']}, new {r['rho_new']} {r['ci_new']}, n {r['n']}, within {COEF_TOL}: {r['within_tol']}" for r in c["coefficients"]]
            lines += [f"  difference {r['archive']}: declared {r['difference_declared']}, new {r['difference_new']} (bootstrap {r['boot_ci_new']}), same sign: {r['same_sign']}" for r in c["differences"]]
        lines += ["", f"R3 in both scenarios: {result['R3_both_scenarios']}"]
    (out_dir / "step44_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
