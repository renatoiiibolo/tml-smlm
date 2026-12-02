#!/usr/bin/env python3
"""Size and power of the energy-statistic tests of steps 27e, 28d and 28e on simulated nuclei.

Supports: Appendix A; Supplemental Material S4.

Step 27 simulated the medoid-to-medoid test of step 7. The read-outs added later rest on another statistic, the
energy statistic of two groups of diagrams (2 E|XY| - E|XX'| - E|YY'| in W2 units, step 28d and 28e), tested by
permutation of the labels, and on its conditional versions (labels permuted within bins of a covariate: the count
of points in the diagram, step 27b; the nuclear area, step 27e). Each is exact for the null that the labels are
exchangeable (within bins, for the conditional versions; Hothorn et al. 2006), whatever the statistic. What
remains to be measured is how close they come to the narrower null that is actually asked ("no difference beyond
count", "no difference beyond area"), when the bins are coarse, and how often the bootstrap interval of the
departure (28e) excludes zero when it should not. This step measures that on nuclei with known truth, with the same
generator, the same constants and the same seeds as step 27 for the scenarios they share, and with the code of 27e
and 28e themselves (imported, not re-written).

Variants (each applied to the matrix of the same study; 499 permutations, p = (1 + #{null >= observed}) / (B + 1)):
  none         energy statistic on the raw matrix, labels permuted freely (the complete null)
  linear       energy statistic on the matrix after the declared linear count removal (28d all-pairs test), labels free
  count_strat  raw matrix, labels permuted within five quantile bins of m = min(count, cap) (27b logic, energy statistic)
  area_strat   matrix after the declared removal, labels permuted within five quantile bins of the area (27e)
  area_strat10 the same with ten bins: a diagnostic of residual confounding inside a bin (area scenarios only)
A conditional test is called only when the share of nuclei whose label it can move (the free share) is at least 0.5
(27b, 27e). The rate is reported over the studies that are called, with their number.

Bootstrap of the departure (28e): the departure after the declared removal, 1,000 resamples of the nuclei of each group
(copies of one nucleus left out of the within-group means), 95% percentile interval. Reported: the share of studies whose
interval excludes zero (a false exclusion where the populations are identical, power where they differ) and, for pairs of
independent studies of one scenario (the true difference of their departures is zero by design), the share of pairs whose
interval for the difference of the two departures excludes zero (the form in which 28e reads the gap between two lines).

Scenarios (n nuclei per group; those of step 27 keep its specification and seeds):
  equal_null, above_cap_null, count_null, disjoint_null, shape_equal      as in step 27
  area_overlap_null   same process, one nucleus per window, window side drawn per nucleus as 17,440 nm x (1.0 or 1.2) x
                      exp(N(0, 0.12)), all nuclei above the cap: the groups differ in area (a real difference, P1) and in
                      nothing else. The spread 0.12 is the median within-group log-SD of the side (square root of the masked
                      area) in the archives (0.113; 0.099 to 0.131 between quartiles, step 20), the ratio 1.2 is at the largest
                      irradiated-to-sham ratio of the archives (1.18; the median is 1.04 and the 90th percentile 1.12), so the
                      overlap in area is the realistic one and the imbalance is the largest observed. The null that the
                      area-conditional tests address is "no difference beyond area".
  area_overlap_shape  as area_overlap_null, with the clustered share 0.3 against 0.7: area and shape together (power).

Number of studies (same rule as step 27): every scenario runs to the same number of studies, 1,000; nothing is extended
according to what the first studies show. The run at 200 studies is a checkpoint of the same run (its studies are the first
200 of the 1,000, the run resumes with --studies 1000), not a decision point. Reading rules, fixed before the run (same as
step 27): the size zone is 0.025 to 0.075 (Bradley 1978); for the cells that are nulls of their own variant (the table NULL_OF)
a rate above 0.075 is LIBERAL, below 0.025 is SILENT (a test that cannot reject does not veto), inside is IN, and IN* where the
point estimate is inside and the upper 95% limit (1.96 Monte Carlo SE) exceeds 0.075: inside the zone and not distinguishable
from its edge at that number of studies (at 200 studies a correct test at 0.05 is IN*, at 1,000 it is IN; the verdict is read
on the 1,000). Power cells are compared, not judged. Audit before drawing: for two studies of each scenario shared
with step 27, the medoid p-values (none, linear, stratified) recomputed here are asserted equal to those in
results/step27_chunks, which shows that the generator and the seeds are those of step 27.

Run from the project directory, with OMP_NUM_THREADS=1:
    python step27f_energy_size_power.py --project-dir . --studies 3 --out-dir results/step27f_trial     (trial)
    python step27f_energy_size_power.py --project-dir . --studies 200 --n-jobs 2                        (checkpoint)
    python step27f_energy_size_power.py --project-dir . --studies 1000 --n-jobs 2                       (the run; resumes the checkpoint)

Outputs: results/step27f_energy_size_power.json, results/step27f_summary.txt; one file per study in results/step27f_chunks/, and its
matrix, counts, areas and labels in results/step27f_matrices/ (npz, float32 matrix, about 40 kB each).
"""

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import step26_count_adjustment_sensitivity as s26
import step27_count_adjustment_simulation as s27
import step27e_area_stratified_energy as s27e
from wasserstein_utils import pairwise_distance_matrix
from step28d_bagged_estimates import energy_statistic
from step28e_effect_size_trajectories import energy_distinct

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

AREA_LOG_SD = 0.12
N_BOOT = 1000
N_BINS_FINE = 10
ZONE = (0.025, 0.075)
SHARED = ("equal_null", "above_cap_null", "count_null", "disjoint_null", "shape_equal")
AREA_SPECS = {
    "area_overlap_null": dict(median=(1200, 1200), share=(0.4, 0.4), side=(1.0, 1.2)),
    "area_overlap_shape": dict(median=(1200, 1200), share=(0.3, 0.7), side=(1.0, 1.2)),
}
SPECS = {k: s27.SCENARIOS[k] for k in SHARED} | AREA_SPECS
VARIANTS = ("none", "linear", "count_strat", "area_strat", "area_strat10")
# the cells that are nulls of their own variant's hypothesis (rejection = size); every other cell is power or a comparison
NULL_OF = {
    "equal_null": ("none", "linear", "count_strat"),
    "above_cap_null": ("none", "linear", "count_strat"),
    "count_null": ("linear", "count_strat"),
    "disjoint_null": ("linear", "count_strat"),
    "area_overlap_null": ("area_strat", "area_strat10"),
}
DESIGN = json.loads(json.dumps([s27.CONSTANTS, AREA_LOG_SD, N_BOOT, N_BINS_FINE, s27e.N_BINS, {k: SPECS[k] for k in SPECS}]))


def generate(scenario: str, study: int, n_per_group: int):
    """Nuclei of one study. The shared scenarios draw exactly as step 27 does (same seed, same order of draws)."""
    spec = SPECS[scenario]
    varying = scenario in AREA_SPECS
    rng = np.random.default_rng(s27.stable_seed("step27f" if varying else "step27", scenario, study))
    diagrams, counts, area, label = [], [], [], []
    for g in (0, 1):
        for _ in range(n_per_group):
            c = int(max(30, round(spec["median"][g] * np.exp(rng.normal(0, s27.COUNT_LOG_SD)))))
            side = s27.WINDOW_NM * spec["side"][g] * (np.exp(rng.normal(0, AREA_LOG_SD)) if varying else 1.0)
            m = min(c, s27.CAP)
            diagrams.append(s27.diagram_of(s27.draw_points(rng, m, spec["share"][g], side), side))
            counts.append(c)
            area.append(side * side)
            label.append(g)
    D = pairwise_distance_matrix(diagrams, n_jobs=1)
    return D, np.array(counts, float), np.array(area, float), np.array(label)


def conditional(R, idx0, idx1, covariate, n_perm, seed, n_bins=None) -> dict:
    """The conditional energy test of 27e (labels permuted within quantile bins of the covariate); one bin when the covariate is constant."""
    keep = s27e.N_BINS
    if n_bins is not None:
        s27e.N_BINS = n_bins
    try:
        return s27e.conditional_energy(R, idx0, idx1, covariate, n_perm, seed)
    finally:
        s27e.N_BINS = keep


def one_study(scenario: str, study: int, n_per_group: int, n_perm: int, n_boot: int) -> dict:
    D, count, area, label = generate(scenario, study, n_per_group)
    idx0, idx1 = np.where(label == 0)[0], np.where(label == 1)[0]
    m = np.minimum(count, s27.CAP)
    declared = s26.adjust(D, count, "linear")
    flat = np.zeros(len(label))
    seed = lambda tag: s27.stable_seed("step27f", scenario, study, tag)
    tests = {
        "none": conditional(D, idx0, idx1, flat, n_perm, seed("none")),
        "linear": conditional(declared, idx0, idx1, flat, n_perm, seed("linear")),
        "count_strat": conditional(D, idx0, idx1, m, n_perm, seed("count_strat")),
    }
    if scenario in AREA_SPECS:
        tests["area_strat"] = conditional(declared, idx0, idx1, area, n_perm, seed("area_strat"))
        tests["area_strat10"] = conditional(declared, idx0, idx1, area, n_perm, seed("area_strat10"), n_bins=N_BINS_FINE)
    rng = np.random.default_rng(seed("bootstrap"))
    boot = np.empty(n_boot)
    for k in range(n_boot):
        boot[k] = energy_distinct(declared, rng.choice(idx0, size=len(idx0)), rng.choice(idx1, size=len(idx1)))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    result = {
        "scenario": scenario, "study": study, "n_per_group": n_per_group, "n_perm": n_perm, "n_boot": n_boot, "design": DESIGN,
        "tests": tests,
        "departure": round(float(energy_statistic(declared, idx0, idx1)), 3),
        "departure_raw": round(float(energy_statistic(D, idx0, idx1)), 3),
        "interval": [round(float(lo), 3), round(float(hi), 3)],
        "boot": [round(float(x), 3) for x in boot],
        "median_count": [float(np.median(count[label == g])) for g in (0, 1)],
        "median_side_ratio": round(float(np.sqrt(np.median(area[label == 1]) / np.median(area[label == 0]))), 3),
    }
    return result, {"D": D.astype(np.float32), "count": count, "area": area, "label": label}


def run_chunk(scenario, study, n_per_group, n_perm, n_boot, chunk_dir: Path) -> dict:
    path = chunk_dir / f"{scenario}_{study:04d}.json"
    try:
        stored = json.loads(path.read_text())
        if (stored.get("n_per_group"), stored.get("n_perm"), stored.get("n_boot"), stored.get("design")) == (n_per_group, n_perm, n_boot, DESIGN):
            return stored
        raise ValueError(f"{path.name} was made with another design; use a new --out-dir")
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    result, arrays = one_study(scenario, study, n_per_group, n_perm, n_boot)
    # the matrix of the study is kept (about 40 kB), so that a further statistic or a larger test is computed without the diagrams
    matrix_dir = chunk_dir.parent / "step27f_matrices"
    matrix_dir.mkdir(exist_ok=True)
    np.savez_compressed(matrix_dir / f"{scenario}_{study:04d}.npz", **arrays)
    path.write_text(json.dumps(result))
    return result


def audit(project: Path, n_per_group: int) -> list:
    """Two studies of each scenario shared with step 27: medoid p-values recomputed here equal the cached ones of step 27;
    and the energy statistic with distinct indices equals the one of 28d on index sets without repeats."""
    lines = []
    chunks = project / "results" / "step27_chunks"
    for scenario in SHARED:
        for study in (0, 1):
            cached = json.loads((chunks / f"{scenario}_{study:03d}.json").read_text())
            D, count, area, label = generate(scenario, study, n_per_group)
            idx0, idx1 = np.where(label == 0)[0], np.where(label == 1)[0]
            m = np.minimum(count, s27.CAP)
            got = {
                "none": s26.permutation_p(D, idx0, idx1, cached["n_perm"])["p"],
                "linear": s26.permutation_p(s26.adjust(D, count, "linear"), idx0, idx1, cached["n_perm"])["p"],
                "stratified": s27.stratified_p(D, label, m, cached["n_perm"], s27.stable_seed("step27-strat", scenario, study))[0],
            }
            for name, value in got.items():
                assert abs(value - cached["p"][name]) < 1e-12, f"audit failed: {scenario} {study} {name}: {value} against {cached['p'][name]}"
            assert [float(np.median(count[label == g])) for g in (0, 1)] == cached["median_count"], f"audit failed: counts of {scenario} {study}"
            assert abs(energy_statistic(D, idx0, idx1) - energy_distinct(D, idx0, idx1)) < 1e-9, "audit failed: energy statistic and its bootstrap version differ"
            lines.append(f"  {scenario} study {study}: medoid p none {got['none']:.4f}, linear {got['linear']:.4f}, stratified {got['stratified']:.4f} equal to step 27")
    return lines


def rate_of(ps):
    ps = np.asarray(ps, float)
    if len(ps) == 0:
        return None
    rate = float(np.mean(ps < 0.05))
    return {"rate": round(rate, 3), "mc_se": round(float(np.sqrt(rate * (1 - rate) / len(ps))), 3), "n": int(len(ps))}


def classify(cell) -> str:
    if cell is None:
        return "not called"
    r, se = cell["rate"], cell["mc_se"]
    if r > ZONE[1]:
        return "LIBERAL"
    if r < ZONE[0]:
        return "SILENT"
    return "IN" if r + 1.96 * se <= ZONE[1] else "IN*"


def summarise(studies: list) -> dict:
    out = {}
    for scenario in SPECS:
        rows = sorted((s for s in studies if s["scenario"] == scenario), key=lambda s: s["study"])
        if not rows:
            continue
        entry = {"studies": len(rows), "median_count": rows[0]["median_count"], "median_side_ratio": round(float(np.mean([r["median_side_ratio"] for r in rows])), 3), "variants": {}}
        for v in VARIANTS:
            t = [r["tests"][v] for r in rows if v in r["tests"]]
            if not t:
                continue
            called = [x for x in t if x["identified"]]
            shares = [x["share_remaining"] for x in called if x["share_remaining"] is not None]
            entry["variants"][v] = {
                "all": rate_of([x["p"] for x in t]),
                "called": rate_of([x["p"] for x in called]),
                "share_called": round(len(called) / len(t), 3),
                "free_share": round(float(np.mean([x["free_share"] for x in t])), 3),
                "share_remaining": {"mean": round(float(np.mean(shares)), 3), "median": round(float(np.median(shares)), 3), "q25_q75": [round(float(q), 3) for q in np.percentile(shares, [25, 75])]} if shares else None,
                "observed_mean": round(float(np.mean([x["observed"] for x in t])), 1),
                "null_mean_mean": round(float(np.mean([x["null_mean"] for x in t])), 1),
            }
        excl = [(r["interval"][0] > 0) or (r["interval"][1] < 0) for r in rows]
        entry["departure"] = {"mean": round(float(np.mean([r["departure"] for r in rows])), 1), "raw_mean": round(float(np.mean([r["departure_raw"] for r in rows])), 1)}
        entry["interval_excludes_zero"] = {"rate": round(float(np.mean(excl)), 3), "mc_se": round(float(np.sqrt(np.mean(excl) * (1 - np.mean(excl)) / len(excl))), 3), "n": len(excl)}
        pairs = []
        for j in range(0, len(rows) - 1, 2):
            a, b = np.array(rows[j]["boot"]), np.array(rows[j + 1]["boot"])
            lo, hi = np.percentile(a - b, [2.5, 97.5])
            pairs.append((lo > 0) or (hi < 0))
        if pairs:
            entry["gap_interval_excludes_zero"] = {"rate": round(float(np.mean(pairs)), 3), "mc_se": round(float(np.sqrt(np.mean(pairs) * (1 - np.mean(pairs)) / len(pairs))), 3), "n": len(pairs)}
        entry["null_cells"] = {v: classify(entry["variants"][v]["called"]) for v in NULL_OF.get(scenario, ()) if v in entry["variants"]}
        out[scenario] = entry
    return out


def write_outputs(summary: dict, audit_lines: list, out_dir: Path) -> None:
    (out_dir / "step27f_energy_size_power.json").write_text(json.dumps(summary, indent=1))
    fmt = lambda c: "-" if c is None else f"{c['rate']:.3f} ({c['mc_se']:.3f})"
    lines = ["step27f_energy_size_power: rejection rate of the energy tests at p < 0.05 (Monte Carlo SE in brackets; over the studies called)", "=" * 100, ""]
    lines.append(f"{'scenario':20s}{'studies':>8s}  " + "".join(f"{v:>18s}" for v in VARIANTS) + f"{'bootstrap':>16s}{'gap bootstrap':>16s}")
    for scenario, e in summary.items():
        cells = "".join(f"{fmt(e['variants'][v]['called']) if v in e['variants'] else '-':>18s}" for v in VARIANTS)
        gap = e.get("gap_interval_excludes_zero")
        lines.append(f"{scenario:20s}{e['studies']:>8d}  {cells}{fmt(e['interval_excludes_zero']):>16s}{(fmt(gap) + ' n=' + str(gap['n'])) if gap else '-':>16s}")
    lines += ["", "bootstrap: share of studies whose 95% interval of the departure excludes zero; gap bootstrap: share of pairs of independent studies of the same scenario whose interval for the difference of the two departures excludes zero (true difference zero)."]
    lines += ["", "Cells that are nulls of their own variant (zone 0.025 to 0.075; IN* = inside, with the upper 95% limit above 0.075; the verdict is read at 1,000 studies)"]
    for scenario, e in summary.items():
        if e["null_cells"]:
            lines.append(f"  {scenario}: " + ", ".join(f"{v} {c}" for v, c in e["null_cells"].items()))
    lines += ["", "Share of studies called (free share at least 0.5) and mean free share of the conditional variants"]
    for scenario, e in summary.items():
        lines.append(f"  {scenario}: " + ", ".join(f"{v} {e['variants'][v]['share_called']} ({e['variants'][v]['free_share']})" for v in VARIANTS if v in e["variants"] and v not in ("none", "linear")))
    lines += ["", "Share remaining of the departure after conditioning (excess over the within-bin null mean, divided by the observed; mean, median and quartiles over the studies called)"]
    for scenario, e in summary.items():
        for v in ("count_strat", "area_strat", "area_strat10"):
            if v in e["variants"] and e["variants"][v]["share_remaining"]:
                s = e["variants"][v]["share_remaining"]
                lines.append(f"  {scenario} {v}: mean {s['mean']}, median {s['median']}, quartiles {s['q25_q75']}; observed {e['variants'][v]['observed_mean']}, within-bin null mean {e['variants'][v]['null_mean_mean']}")
    lines += ["", "Median count of the two groups; median side ratio (second over first group); mean departure after the declared removal and on the raw matrix (W2 units)"]
    for scenario, e in summary.items():
        lines.append(f"  {scenario}: {e['median_count']}; {e['median_side_ratio']}; {e['departure']['mean']}; {e['departure']['raw_mean']}")
    lines += ["", "Audit against step 27 (assertions passed):"] + audit_lines
    (out_dir / "step27f_summary.txt").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--scenarios", nargs="*", default=list(SPECS))
    ap.add_argument("--studies", type=int, default=200)
    ap.add_argument("--n-per-group", type=int, default=50)
    ap.add_argument("--n-perm", type=int, default=s27.SIM_PERM)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--summary", action="store_true", help="summarise the studies already run and stop")
    ap.add_argument("--no-audit", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir or args.project_dir / "results"
    chunk_dir = out_dir / "step27f_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    audit_lines = ["  skipped (--no-audit)"]
    if not args.no_audit:
        audit_lines = audit(args.project_dir, args.n_per_group)
        logger.info("audit against step 27 passed (%d studies)", len(audit_lines))
    started = time.time()
    if args.summary:
        studies = []
        for sc in args.scenarios:
            for path in sorted(chunk_dir.glob(f"{sc}_*.json")):
                studies.append(json.loads(path.read_text()))
    else:
        studies = []
        for scenario in args.scenarios:
            jobs = [(scenario, k, args.n_per_group, args.n_perm, args.n_boot, chunk_dir) for k in range(args.studies)]
            step = max(args.n_jobs * 2, 1)
            for lo in range(0, len(jobs), step):
                studies += Parallel(n_jobs=args.n_jobs, backend="loky")(delayed(run_chunk)(*j) for j in jobs[lo : lo + step])
                logger.info(f"  {scenario}: {min(lo + step, len(jobs))}/{len(jobs)} studies, {time.time() - started:.0f} s")
    write_outputs(summarise(studies), audit_lines, out_dir)
    logger.info("wrote step27f_energy_size_power.json and step27f_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
