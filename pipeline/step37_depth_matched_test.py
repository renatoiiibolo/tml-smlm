#!/usr/bin/env python3
"""Step 37: the line contrasts of the Kuentzelmann archive at one common depth.

Supports: Section III D; Appendix A.

The count-stratified test of step 27g compares nuclei of equal count, which needs nuclei of both groups at the same count. For U87 it
cannot: the unirradiated U87 nuclei hold 40 to 1,500 points and nearly all other nuclei hold more, so most tests are not identified
(free share 0 to 0.48). This step brings the nuclei to the same depth by construction. Every retained nucleus of both lines, in every
condition, is thinned at random to exactly m* points, its scale-C H1 diagram is computed again with the call of step 1 (filtration
limit at the nucleus diagonal), and the groups are compared with the energy test of step 27e with labels permuted without restriction
(one bin: the depth is equal for every nucleus). Nuclear area is not adjusted (area is a biological variable; the area-stratified test is
step 27e). A non-rejection at depth m* reads "not detected at that depth" and never "equal".

Rules fixed before the runs (project documentation, Section 16).
Depth. Per marker, m* is the 20th (primary) and the 50th (secondary) percentile of the counts of the unirradiated U87 nuclei of that
marker; nuclei with fewer points are excluded and the retained numbers are reported. Five thinning draws; the matrices are averaged
(the pipeline averages its draws in the same way). Tests as in 27g: A, U87 against NHDF, pooled and per timepoint; B, each timepoint
against the unirradiated nuclei of the line; 999 permutations; B is Holm-corrected within a line and marker, and for A the Holm
survivors are reported beside p < 0.05. A call stands when it holds at both depths.
Validation (--validate) on the generator of step 27: the groups of a study are thinned to the 20th percentile of the number of points of
group 0 (the lower-count group in every scenario used), 1,000 studies (checkpoint 200), 499 permutations, one thinning draw, 50 nuclei per
group; equal_null and disjoint_null (counts 60 against 800, same process) are sizes, disjoint_shape (clustered share 0.3 against 0.7) is power.
States as in step 27f against the zone 0.025 to 0.075. If disjoint_null is LIBERAL the real calls are descriptive.
The paper that this one precedes studies thinning in its own right; nothing from it is used here.

Run from the project directory, with OMP_NUM_THREADS=1:
    python step37_depth_matched_test.py --validate --studies 200 --n-jobs 3        (checkpoint)
    python step37_depth_matched_test.py --validate --studies 1000 --n-jobs 3       (the run; resumes the checkpoint)
    python step37_depth_matched_test.py --real --n-jobs 3
    python step37_depth_matched_test.py --validate --summary                       (summarise the studies done so far)
    python step37_depth_matched_test.py --real --n-perm 49 --draws 1 --out-dir results/step37_trial        (trial)

Outputs: results/step37_validation.json, step37_validation_summary.txt (one file per study in results/step37_chunks) and
results/step37_real.json, step37_real_summary.txt (matrices cached in results/step37_matrices, so an interrupted run resumes).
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

import step1_topology_features as s1
import step26_count_adjustment_sensitivity as s26
import step27_count_adjustment_simulation as s27
import step27f_energy_size_power as s27f
from wasserstein_utils import pairwise_distance_matrix
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

DEPTHS = (20, 50)  # percentiles of the unirradiated U87 counts
N_DRAWS = 5
N_PERM_REAL = 999
N_PER_GROUP = 50
SIM_SCENARIOS = ("equal_null", "disjoint_null", "disjoint_shape")
MARKERS = ("53BP1", "yH2AX")


def thin_diagram(coords: np.ndarray, diagonal: float, m: int, seed: int) -> np.ndarray:
    idx = np.random.default_rng(seed).choice(len(coords), size=m, replace=False)
    return np.asarray(s1._compute_diagrams(coords[idx], thresh_nm=diagonal)["h1"], dtype=float).reshape(-1, 2)


def energy_test(D: np.ndarray, a: np.ndarray, b: np.ndarray, n_perm: int, seed: int) -> dict:
    """Energy test of 27e with one bin (labels permuted without restriction)."""
    return s27f.conditional(D, a, b, np.zeros(len(D)), n_perm, seed)


# ------------------------------------------------------------------------------------------------- validation
def validate_chunk(scenario: str, study: int, n_perm: int, chunk_dir: Path) -> dict:
    path = chunk_dir / f"{scenario}_{study:04d}.json"
    try:
        stored = json.loads(path.read_text())
        if stored.get("n_perm") == n_perm and stored.get("n_per_group") == N_PER_GROUP:
            return stored
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    spec = s27.SCENARIOS[scenario]
    rng = np.random.default_rng(s27.stable_seed("step37", scenario, study))
    clouds, side_of, group, m_of = [], [], [], []
    for g in (0, 1):
        side = s27.WINDOW_NM * spec["side"][g]
        for _ in range(N_PER_GROUP):
            c = int(max(30, round(spec["median"][g] * np.exp(rng.normal(0, s27.COUNT_LOG_SD)))))
            m = min(c, s27.CAP)
            clouds.append(s27.draw_points(rng, m, spec["share"][g], side))
            side_of.append(side)
            group.append(g)
            m_of.append(m)
    group, m_of = np.array(group), np.array(m_of)
    mstar = int(np.percentile(m_of[group == 0], DEPTHS[0], method="lower"))
    keep = np.where(m_of >= mstar)[0]
    diagrams = [s27.diagram_of(clouds[i][rng.choice(len(clouds[i]), mstar, replace=False)], side_of[i]) for i in keep]
    D = pairwise_distance_matrix(diagrams, n_jobs=1)
    lab = group[keep]
    test = energy_test(D, np.where(lab == 0)[0], np.where(lab == 1)[0], n_perm, s27.stable_seed("step37test", scenario, study))
    result = {"scenario": scenario, "study": study, "n_perm": n_perm, "n_per_group": N_PER_GROUP, "mstar": mstar, "kept": [int((lab == 0).sum()), int((lab == 1).sum())], "test": test}
    path.write_text(json.dumps(result))
    return result


def summarise_validation(chunk_dir: Path) -> dict:
    out = {}
    for scenario in SIM_SCENARIOS:
        rows = [json.loads(p.read_text()) for p in sorted(chunk_dir.glob(f"{scenario}_*.json"))]
        if not rows:
            continue
        cell = s27f.rate_of([r["test"]["p"] for r in rows])
        shares = [r["test"]["share_remaining"] for r in rows if r["test"]["share_remaining"] is not None]
        out[scenario] = {"studies": len(rows), "rate": cell, "state": s27f.classify(cell) if scenario != "disjoint_shape" else "power",
                         "mstar_median": float(np.median([r["mstar"] for r in rows])),
                         "kept_median": [float(np.median([r["kept"][g] for r in rows])) for g in (0, 1)],
                         "share_remaining_median": round(float(np.median(shares)), 3) if shares else None}
    return out


def write_validation(summary: dict, out_dir: Path) -> None:
    (out_dir / "step37_validation.json").write_text(json.dumps(summary, indent=1))
    lines = ["step37_depth_matched_test (validation): size and power of the depth-matched energy test on simulated nuclei", "=" * 100,
             "Groups thinned to the 20th percentile of the number of points of group 0; labels permuted without restriction; 499 permutations; rate of p < 0.05 with its Monte Carlo SE.", "",
             f"{'scenario':18s}{'studies':>8s}{'rate':>9s}{'SE':>7s}{'state':>9s}{'m* (median)':>13s}{'kept g0/g1 (median)':>22s}{'share remaining':>17s}"]
    for s, e in summary.items():
        lines.append(f"{s:18s}{e['studies']:8d}{e['rate']['rate']:9.3f}{e['rate']['mc_se']:7.3f}{e['state']:>9s}{e['mstar_median']:13.0f}{str(e['kept_median']):>22s}{str(e['share_remaining_median']):>17s}")
    lines += ["", "States against the zone 0.025 to 0.075 (IN = inside with the upper 95% limit at or below 0.075; IN* = inside, upper limit above 0.075); equal_null and disjoint_null are sizes, disjoint_shape is power."]
    (out_dir / "step37_validation_summary.txt").write_text("\n".join(lines) + "\n")


def validation(args, out_dir: Path) -> None:
    chunk_dir = out_dir / "step37_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if not args.summary:
        for scenario in SIM_SCENARIOS:
            jobs = [(scenario, k, args.n_perm_sim, chunk_dir) for k in range(args.studies)]
            step = max(args.n_jobs * 8, 1)
            for lo in range(0, len(jobs), step):
                Parallel(n_jobs=args.n_jobs, backend="loky")(delayed(validate_chunk)(*j) for j in jobs[lo : lo + step])
                logger.info(f"  {scenario}: {min(lo + step, len(jobs))}/{len(jobs)} studies, {time.time() - started:.0f} s")
    write_validation(summarise_validation(chunk_dir), out_dir)
    logger.info("wrote step37_validation.json and step37_validation_summary.txt")


# ------------------------------------------------------------------------------------------------- real tests
def load_points(project: Path, rows: pd.DataFrame) -> list:
    """Coordinates and filtration limit of every nucleus of the table, read as step 1 reads them."""
    out = []
    for _, r in rows.iterrows():
        nuc = s1.load_nucleus(r["source"], r["cell_type"], r["marker"], r["condition"], r["replicate"], bool(r["is_control"]), r["timepoint_h"],
                              r["dose_Gy"], project / r["nucleus_file"], project / r["cluster_file"])
        if nuc.n_localisations != int(r["n_localisations"]):
            raise ValueError(f"{r['condition']} {r['replicate']}: {nuc.n_localisations} points read, {r['n_localisations']} in the feature matrix")
        out.append((nuc.points[["x_nm", "y_nm"]].to_numpy(), nuc.diagonal_nm))
    return out


def depth_matrix(points: list, rows: pd.DataFrame, marker: str, pct: int, mstar: int, draw: int, cache: Path, n_jobs: int) -> np.ndarray:
    slug = f"{marker}_p{pct}_d{draw}"
    path, order = cache / f"{slug}.npy", cache / f"{slug}_nuclei.csv"
    index = rows[s26.KEY_COLUMNS].astype(str)
    if path.exists() and order.exists() and index.equals(pd.read_csv(order, dtype=str)) and np.load(path).shape[0] == len(rows):
        return np.load(path)
    seeds = [s27.stable_seed("step37real", marker, pct, draw, *rows.iloc[i][s26.KEY_COLUMNS].astype(str).tolist()) for i in range(len(rows))]
    diagrams = Parallel(n_jobs=n_jobs)(delayed(thin_diagram)(c, d, mstar, s) for (c, d), s in zip(points, seeds))
    D = pairwise_distance_matrix(diagrams, n_jobs=1)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, D)
    index.to_csv(order, index=False)
    return D


def tests_of(rows: pd.DataFrame, section: str, line: str = None) -> dict:
    ct = rows["cell_type"].to_numpy()
    control = rows["is_control"].to_numpy().astype(bool)
    tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
    tests = {}
    if section == "A":
        lines = sorted(set(ct))
        tests["pooled"] = (np.where(~control & (ct == lines[0]))[0], np.where(~control & (ct == lines[1]))[0])
        for t in sorted(set(tp[~control])):
            a, b = np.where(~control & (tp == t) & (ct == lines[0]))[0], np.where(~control & (tp == t) & (ct == lines[1]))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, b)
    else:
        ic = np.where(control & (ct == line))[0]
        for t in sorted(set(tp[~control])):
            a = np.where(~control & (tp == t) & (ct == line))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(ic) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, ic)
    return tests


def real(args, out_dir: Path) -> None:
    project = args.project_dir.resolve()
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    k = features[features["source"] == "kuentzelmann"].merge(manifest[s26.KEY_COLUMNS + ["nucleus_file", "cluster_file"]], on=s26.KEY_COLUMNS, how="left")
    if k["nucleus_file"].isna().any() or len(k) != 652:
        raise ValueError("the Kuentzelmann nuclei do not match the manifest")
    cache = out_dir / "step37_matrices"
    state_path = out_dir / "step37_validation.json"
    state = json.loads(state_path.read_text())["disjoint_null"]["state"] if state_path.exists() else "not measured"
    result = {"validation_state_disjoint_null": state, "n_permutations": args.n_perm, "draws": args.draws, "depths_percentile": list(DEPTHS), "markers": {}}
    started = time.time()
    for marker in MARKERS:
        km = k[k["marker"] == marker].reset_index(drop=True)
        u87_sham = km[(km["cell_type"] == "U87") & km["is_control"]]["n_localisations"].to_numpy()
        result["markers"][marker] = {}
        for pct in DEPTHS:
            mstar = int(np.percentile(u87_sham, pct, method="lower"))
            rows = km[km["n_localisations"] >= mstar].reset_index(drop=True)
            points = load_points(project, rows)
            D = np.mean([depth_matrix(points, rows, marker, pct, mstar, d, cache, args.n_jobs) for d in range(args.draws)], axis=0)
            entry = {"mstar": mstar, "retained": {f"{c}/{'sham' if s else 'irradiated'}": int(n) for (c, s), n in rows.groupby(["cell_type", "is_control"]).size().items()},
                     "excluded": int(len(km) - len(rows)), "A": {}, "B": {}}
            for section, line in (("A", None), ("B", "NHDF"), ("B", "U87")):
                tests = tests_of(rows, section, line)
                res = {t: {"n_first": int(len(a)), "n_second": int(len(b)),
                           **energy_test(D, a, b, args.n_perm, s27.stable_seed("step37", marker, pct, section, line, t))} for t, (a, b) in tests.items()}
                if section == "A":
                    entry["A"] = {"tests": res, "p05": [t for t, r in res.items() if t != "pooled" and r["p"] < 0.05],
                                  "holm_survivors": s26.holm_survivors({t: r["p"] for t, r in res.items() if t != "pooled"})}
                else:
                    entry["B"][line] = {"tests": res, "holm_survivors": s26.holm_survivors({t: r["p"] for t, r in res.items()})}
            result["markers"][marker][f"p{pct}"] = entry
            logger.info(f"  {marker} depth {pct}th percentile (m* = {mstar}): {len(rows)} nuclei ({time.time() - started:.0f} s)")
    for marker in MARKERS:  # a call stands when it holds at both depths
        e = result["markers"][marker]
        stand = {"A": sorted(set(e["p20"]["A"]["p05"]) & set(e["p50"]["A"]["p05"])), "A_holm": sorted(set(e["p20"]["A"]["holm_survivors"]) & set(e["p50"]["A"]["holm_survivors"]))}
        for line in ("NHDF", "U87"):
            stand[f"B_{line}"] = sorted(set(e["p20"]["B"][line]["holm_survivors"]) & set(e["p50"]["B"][line]["holm_survivors"]))
        e["stand_at_both_depths"] = stand
    (out_dir / "step37_real.json").write_text(json.dumps(result, indent=1))
    write_real_summary(result, project, out_dir)
    logger.info("wrote step37_real.json and step37_real_summary.txt")


def write_real_summary(result: dict, project: Path, out_dir: Path) -> None:
    try:
        g27 = json.loads((project / "results/step27g_real.json").read_text())
    except FileNotFoundError:
        g27 = None
    lines = ["step37_depth_matched_test (real tests): the line contrasts of the Kuentzelmann archive at one common depth", "=" * 100,
             f"Nuclei thinned to m* points; {result['draws']} thinning draws averaged; labels permuted without restriction; {result['n_permutations']} permutations. State of disjoint_null in the validation: {result['validation_state_disjoint_null']}.",
             "p(27g) is the ten-bin p of the count-stratified test with its free share; NOT = not identified.", ""]
    for marker, depths in result["markers"].items():
        for dk, e in depths.items():
            if dk == "stand_at_both_depths":
                continue
            lines.append(f"{marker}, depth {dk[1:]}th percentile of the U87 unirradiated counts, m* = {e['mstar']}; retained {e['retained']}; excluded {e['excluded']}")
            a = e["A"]
            lines.append(f"  A (U87 against NHDF): p < 0.05 at {a['p05']}; Holm survivors {a['holm_survivors']}")
            for t, r in a["tests"].items():
                ref = ""
                if g27:
                    q = g27["A"][f"kuentzelmann/{marker}"]["tests"][t]["bins10"]
                    ref = f"   p(27g) {q['p']:.3f} free {q['free_share']:.2f} {'ID' if q['identified'] else 'NOT'}"
                lines.append(f"     {t:>6s} n {r['n_first']:3d}/{r['n_second']:3d}  observed {r['observed']:8.1f}  null mean {r['null_mean']:7.1f}  excess {r['excess']:8.1f}  p {r['p']:.4f}{ref}")
            for line in ("NHDF", "U87"):
                b = e["B"][line]
                lines.append(f"  B ({line}, against the unirradiated nuclei): Holm survivors {b['holm_survivors']}")
                for t, r in b["tests"].items():
                    ref = ""
                    if g27:
                        q = g27["B"][f"kuentzelmann/{line}/{marker}"]["tests"][t]["bins10"]
                        ref = f"   p(27g) {q['p']:.3f} free {q['free_share']:.2f} {'ID' if q['identified'] else 'NOT'}"
                    lines.append(f"     {t:>6s} n {r['n_first']:3d}/{r['n_second']:3d}  observed {r['observed']:8.1f}  null mean {r['null_mean']:7.1f}  excess {r['excess']:8.1f}  p {r['p']:.4f}{ref}")
        lines.append(f"{marker}: calls that stand at both depths: {depths['stand_at_both_depths']}")
        lines.append("")
    (out_dir / "step37_real_summary.txt").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--studies", type=int, default=1000)
    ap.add_argument("--n-perm-sim", type=int, default=s27.SIM_PERM)
    ap.add_argument("--n-perm", type=int, default=N_PERM_REAL)
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--summary", action="store_true", help="summarise the validation studies done so far and stop")
    args = ap.parse_args()
    out_dir = (args.out_dir or args.project_dir / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (args.validate or args.real):
        ap.error("choose --validate and/or --real")
    if args.validate:
        validation(args, out_dir)
    if args.real:
        real(args, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
