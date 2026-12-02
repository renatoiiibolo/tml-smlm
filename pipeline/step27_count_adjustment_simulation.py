#!/usr/bin/env python3
"""Size and power of the Wasserstein population test with and without the count adjustment, on simulated nuclei.

Supports: Appendix A; Supplemental Material S4.

Step 7 tests whether two groups of nuclei differ in the shape of their persistence diagrams by the medoid-to-medoid
permutation test on the pairwise Wasserstein matrix, after a linear regression of the distances on the absolute
difference in the localization count. Steps 26, 26c and 26d ask how the real calls move under other adjustments. This
step asks the converse on data with known truth: nuclei are drawn from one clustered point process, the counts and
the shape are set by the design, and the test is run on every simulated study under each adjustment, so that the
rate of rejection is a size when the groups share the process and a power when they do not.

Process. A nucleus is a square window with the median extent of the data (17,440 nm); a share f of its m points falls
into K Gaussian clusters (centres uniform in the window, standard deviation s) and the rest is uniform. The diagram
is the H1 diagram of the Vietoris-Rips filtration of those m points, computed with the call of step 1
(filtration limit at the window diagonal). The localization count c enters the pipeline in two ways: it is the
covariate of the adjustment, and the cloud has m = min(c, cap) points. The cap is scaled to 400 points (2,000 in
the data) so that a study of 50 nuclei is computed in minutes; counts are scaled by the same factor, which keeps the
share of nuclei at the cap and the ratio of count to cap of the real archives.

Adjustments (each applied to the same matrix of a study): none; stratified (no regression: the raw matrix, with the
labels permuted only within five quantile bins of m, the number of points that enters the diagram); linear in |c_i - c_j| (step 7); linear in
|log c_i - log c_j|; linear in |m_i - m_j| (step 26c); and, where the windows differ, linear in |sqrt A_i - sqrt A_j|
(step 26d). The p-value is that of step 7 (labels permuted, B permutations, corrected for the floor).

Scenarios (n nuclei per group):
  equal_null          same process, same count distribution: the size of the test at the nominal level
  count_null          same process, counts 120 vs 240 (below the cap): a count difference with no shape difference
  straddle_null       same process, counts 200 vs 800: the second group is mostly at the cap
  above_cap_null      same process, counts 600 vs 1200: every nucleus has m = cap, raw counts still differ
  shape_equal         clustered share 0.3 vs 0.7, same counts: power with no count difference
  shape_aligned       as shape_equal, and the more clustered group has the larger counts (120 vs 240)
  shape_opposed       as shape_equal, and the more clustered group has the smaller counts (240 vs 120)
  disjoint_null       same process, counts 60 vs 800 (m 60 vs 400): the groups do not overlap in the number of points, the
                      design of U87 (sham 244 and 354 points, irradiated 2,000; ratios 8 and 6 with the cap scaled).
                      A rejection is a difference in amount and arrangement of the points, not a false positive for that claim;
                      for the claim 'shape beyond amount' it is the false-positive rate
  disjoint_shape      as disjoint_null, and the larger-count group is the more clustered one (0.3 vs 0.7): amount and shape together
  area_shift          same process, window side 1.0 vs 1.3, same counts above the cap: a difference in nuclear area.
                      Not a null: at a common cap the spacing follows the area, so the diagrams differ for a
                      real reason (nuclear size is biology, P1); a rejection is power, and the area adjustment
                      (sqrt_area, step 26d) is the sensitivity analysis that removes it

Run from the project directory, with OMP_NUM_THREADS=1:
    python step27_count_adjustment_simulation.py --project-dir . --studies 200 --n-jobs 2
    python step27_count_adjustment_simulation.py --scenarios count_null --studies 3 --out-dir results/step27_trial

Outputs: results/step27_count_adjustment_simulation.json and results/step27_summary.txt; the studies are cached one
file each in results/step27_chunks/, so an interrupted run resumes.
"""

import argparse
import hashlib
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr

import step26_count_adjustment_sensitivity as s26
import step1_topology_features as s1
from wasserstein_utils import medoid_distance_statistic, pairwise_distance_matrix

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

WINDOW_NM = 17440.0
CAP = 400
N_CLUSTERS = 15
CLUSTER_SD_NM = 400.0
BASE_SHARE = 0.4
SIM_PERM = 499
ADJUSTMENTS = ("none", "linear", "log", "capped", "sqrt_area", "stratified")
N_BINS = 5

# name: (counts of group 1 and 2 as median, share of clustered points, window side factors)
SCENARIOS = {
    "equal_null": dict(median=(120, 120), share=(0.4, 0.4), side=(1.0, 1.0)),
    "count_null": dict(median=(120, 240), share=(0.4, 0.4), side=(1.0, 1.0)),
    "straddle_null": dict(median=(200, 800), share=(0.4, 0.4), side=(1.0, 1.0)),
    "above_cap_null": dict(median=(600, 1200), share=(0.4, 0.4), side=(1.0, 1.0)),
    "shape_equal": dict(median=(120, 120), share=(0.3, 0.7), side=(1.0, 1.0)),
    "shape_aligned": dict(median=(120, 240), share=(0.3, 0.7), side=(1.0, 1.0)),
    "shape_opposed": dict(median=(240, 120), share=(0.3, 0.7), side=(1.0, 1.0)),
    "area_shift": dict(median=(1200, 1200), share=(0.4, 0.4), side=(1.0, 1.3)),
    "disjoint_null": dict(median=(60, 800), share=(0.4, 0.4), side=(1.0, 1.0)),
    "disjoint_shape": dict(median=(60, 800), share=(0.3, 0.7), side=(1.0, 1.0)),
}
ORIGINAL_SCENARIOS = ("equal_null", "count_null", "straddle_null", "above_cap_null", "shape_equal", "shape_aligned", "shape_opposed", "area_shift")
COUNT_LOG_SD = 0.35
CONSTANTS = [WINDOW_NM, CAP, N_CLUSTERS, CLUSTER_SD_NM, COUNT_LOG_SD, N_BINS]


def design_of(scenario: str):
    """What a cached study must match: the constants and the specification of its own scenario. The eight scenarios of the
    first run keep the signature that the first run stored (the constants and the eight specifications), so that its
    studies stay valid when scenarios are added."""
    if scenario in ORIGINAL_SCENARIOS:
        return json.loads(json.dumps(CONSTANTS + [{k: SCENARIOS[k] for k in ORIGINAL_SCENARIOS}]))
    return json.loads(json.dumps(CONSTANTS + [SCENARIOS[scenario]]))


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def draw_points(rng, m: int, share: float, side: float) -> np.ndarray:
    """m points in a square window of the given side: a share in K Gaussian clusters, the rest uniform."""
    centres = rng.uniform(0, side, size=(N_CLUSTERS, 2))
    n_cluster = int(round(share * m))
    which = rng.integers(0, N_CLUSTERS, size=n_cluster)
    pts = centres[which] + rng.normal(0, CLUSTER_SD_NM, size=(n_cluster, 2))
    pts = np.clip(pts, 0, side)
    pts = np.vstack([pts, rng.uniform(0, side, size=(m - n_cluster, 2))])
    return pts


def diagram_of(pts: np.ndarray, side: float) -> np.ndarray:
    dgm = s1._compute_diagrams(pts, thresh_nm=side * np.sqrt(2))["h1"]
    return np.asarray(dgm, dtype=float).reshape(-1, 2)


def one_study(scenario: str, study: int, n_per_group: int, n_perm: int) -> dict:
    spec = scenario if isinstance(scenario, dict) else SCENARIOS[scenario]
    rng = np.random.default_rng(stable_seed("step27", scenario, study))
    diagrams, counts, area, label = [], [], [], []
    for g in (0, 1):
        side = WINDOW_NM * spec["side"][g]
        for _ in range(n_per_group):
            c = int(max(30, round(spec["median"][g] * np.exp(rng.normal(0, COUNT_LOG_SD)))))
            m = min(c, CAP)
            diagrams.append(diagram_of(draw_points(rng, m, spec["share"][g], side), side))
            counts.append(c)
            area.append(side * side)
            label.append(g)
    count, area, label = np.array(counts, float), np.array(area), np.array(label)
    D = pairwise_distance_matrix(diagrams, n_jobs=1)
    idx = [np.where(label == 0)[0], np.where(label == 1)[0]]
    iu = np.triu_indices(len(count), k=1)
    m = np.minimum(count, CAP)
    out = {"scenario": scenario, "study": study, "n_per_group": n_per_group, "n_perm": n_perm, "design": design_of(scenario), "p": {}, "rho": {}}
    matrices = {
        "none": D,
        "linear": s26.adjust(D, count, "linear"),
        "log": s26.adjust(D, count, "log"),
        "capped": adjust_on(D, np.abs(m[iu[0]] - m[iu[1]])),
        "sqrt_area": adjust_on(D, np.abs(np.sqrt(area[iu[0]]) - np.sqrt(area[iu[1]]))),
    }
    for name, R in matrices.items():
        if name == "sqrt_area" and spec["side"][0] == spec["side"][1]:
            continue
        out["p"][name] = s26.permutation_p(R, idx[0], idx[1], n_perm)["p"]
        out["rho"][name] = round(float(spearmanr(R[iu], np.abs(count[iu[0]] - count[iu[1]]))[0]), 4)
    out["p"]["stratified"], out["strat_free_share"] = stratified_p(D, label, m, n_perm, stable_seed("step27-strat", scenario, study))
    out["median_count"] = [float(np.median(count[label == g])) for g in (0, 1)]
    out["share_at_cap"] = [float(np.mean(count[label == g] >= CAP)) for g in (0, 1)]
    return out


def stratified_p(D: np.ndarray, label: np.ndarray, count: np.ndarray, n_perm: int, seed: int) -> tuple:
    """Medoid-distance test on the raw matrix, with labels permuted only within bins of the count (no regression)."""
    edges = np.quantile(count, np.linspace(0, 1, N_BINS + 1)[1:-1])
    bins = np.searchsorted(edges, count, side="right")
    members = [np.where(bins == b)[0] for b in range(N_BINS)]
    # share of nuclei in a bin that holds both labels: the only ones whose label the permutation can move
    free_share = float(sum(len(ix) for ix in members if len(np.unique(label[ix])) > 1) / len(label))
    rng = np.random.default_rng(seed)
    observed = medoid_distance_statistic(D, np.where(label == 0)[0], np.where(label == 1)[0])
    exceed = 0
    for _ in range(n_perm):
        perm = label.copy()
        for idx in members:
            perm[idx] = rng.permutation(label[idx])
        exceed += medoid_distance_statistic(D, np.where(perm == 0)[0], np.where(perm == 1)[0]) >= observed
    return float((exceed + 1) / (n_perm + 1)), round(free_share, 3)


def adjust_on(D: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(len(D), k=1)
    if np.std(covariate) < 1e-9:
        return D.copy()
    design = np.column_stack([np.ones(len(covariate)), covariate])
    beta, *_ = np.linalg.lstsq(design, D[iu], rcond=None)
    out = np.zeros_like(D)
    out[iu] = D[iu] - design @ beta
    out[(iu[1], iu[0])] = out[iu]
    return out


def run_chunk(scenario, study, n_per_group, n_perm, chunk_dir: Path) -> dict:
    path = chunk_dir / f"{scenario}_{study:03d}.json"
    try:
        stored = json.loads(path.read_text())
        # a cached study is reused only if it was made with the same design (the file name does not carry it)
        if stored.get("n_per_group") == n_per_group and stored.get("n_perm") == n_perm and stored.get("design") == design_of(scenario):
            return stored
        raise ValueError(f"{path.name} was made with another design (n per group, permutations or constants); use a new --out-dir")
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    result = one_study(scenario, study, n_per_group, n_perm)
    path.write_text(json.dumps(result))
    return result


def summarise(studies: list) -> dict:
    out = {}
    for scenario in SCENARIOS:
        rows = [s for s in studies if s["scenario"] == scenario]
        if not rows:
            continue
        entry = {"studies": len(rows), "median_count": rows[0]["median_count"], "share_at_cap": np.mean([r["share_at_cap"] for r in rows], axis=0).round(3).tolist(), "stratified_free_share": round(float(np.mean([r["strat_free_share"] for r in rows])), 3), "rejection": {}, "mean_rho_with_count": {}}
        for name in ADJUSTMENTS:
            ps = [r["p"][name] for r in rows if name in r["p"]]
            if ps:
                rate = float(np.mean(np.array(ps) < 0.05))
                entry["rejection"][name] = {"rate": round(rate, 3), "mc_se": round(float(np.sqrt(rate * (1 - rate) / len(ps))), 3)}
                rhos = [r["rho"][name] for r in rows if name in r["rho"]]
                if rhos:
                    entry["mean_rho_with_count"][name] = round(float(np.mean(rhos)), 3)
        out[scenario] = entry
    return out


def write_outputs(summary: dict, out_dir: Path, prefix: str) -> None:
    (out_dir / f"{prefix}_count_adjustment_simulation.json").write_text(json.dumps(summary, indent=1))
    lines = ["step27_count_adjustment_simulation: rejection rate at p < 0.05 (Monte Carlo SE in brackets)", "=" * 78, ""]
    header = f"{'scenario':16s}{'studies':>8s}  " + "".join(f"{a:>16s}" for a in ADJUSTMENTS)
    lines.append(header)
    for scenario, e in summary.items():
        cells = "".join(
            f"{(str(e['rejection'][a]['rate']) + ' (' + str(e['rejection'][a]['mc_se']) + ')') if a in e['rejection'] else '-':>16s}"
            for a in ADJUSTMENTS
        )
        lines.append(f"{scenario:16s}{e['studies']:>8d}  {cells}")
    lines += ["", "Median count of the two groups, and share of nuclei at the cap"]
    for scenario, e in summary.items():
        lines.append(f"  {scenario}: {e['median_count']}; {e['share_at_cap']}")
    lines += ["", "Share of nuclei whose label the stratified permutation can move (mean over studies; 1 = every nucleus shares a bin with the other group)"]
    for scenario, e in summary.items():
        lines.append(f"  {scenario}: {e['stratified_free_share']}")
    lines += ["", "Mean rank correlation of the (adjusted) distances with |c_i - c_j|"]
    for scenario, e in summary.items():
        lines.append(f"  {scenario}: {e['mean_rho_with_count']}")
    (out_dir / f"{prefix}_summary.txt").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--studies", type=int, default=100)
    ap.add_argument("--n-per-group", type=int, default=50)
    ap.add_argument("--n-perm", type=int, default=SIM_PERM)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    out_dir = args.out_dir or args.project_dir / "results"
    chunk_dir = out_dir / "step27_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = []
    for scenario in args.scenarios:
        jobs = [(scenario, k, args.n_per_group, args.n_perm, chunk_dir) for k in range(args.studies)]
        for lo in range(0, len(jobs), max(args.n_jobs * 2, 1)):
            done += Parallel(n_jobs=args.n_jobs, backend="loky")(delayed(run_chunk)(*j) for j in jobs[lo : lo + args.n_jobs * 2])
            logger.info(f"  {scenario}: {min(lo + args.n_jobs * 2, len(jobs))}/{len(jobs)} studies, {time.time() - started:.0f} s")
    studies = [r for r in (run_chunk(sc, k, args.n_per_group, args.n_perm, chunk_dir) for sc in args.scenarios for k in range(args.studies))]
    write_outputs(summarise(studies), out_dir, "step27")
    logger.info("wrote step27_count_adjustment_simulation.json and step27_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
