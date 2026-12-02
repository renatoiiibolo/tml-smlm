#!/usr/bin/env python3
"""Does the departure remain among nuclei of equal count? The count-stratified energy test, validated on simulated nuclei and applied to the 82 real tests.

Supports: Appendix A; Supplemental Material S4.

Step 27e asks, for nuclear area, a conditional question that needs no regression: labels are permuted only within quantile
bins of the covariate, the statistic is the energy statistic of step 28e, and the excess of the observed departure over the
mean of the within-bin null is the departure that remains among nuclei of equal size. This step asks the same question for the
number of points that enters the diagram, m = min(n_localisations, 2,000), on the raw distance matrix. The stratification does
the removal of the count, so no regression is fitted (the declared linear removal is not applied on top of it: step 27f validated
the count-stratified test on the raw matrix, not on the adjusted one).

Two parts, both with rules fixed in the project documentation before the runs ("Steps 28f, 27g and the --n-bins option of 27e").

--validate   The size and power of the test with ten bins on the 7,000 matrices that step 27f cached (seven scenarios, 1,000 studies
             each, 499 permutations, the generator and seeds of steps 27 and 27f). Step 27f measured five bins: 0.047 at equal counts and
             0.042 above the cap (inside the zone 0.025 to 0.075) and 0.180 at a count ratio of two (liberal, with a free share of 0.78),
             so the free-share rule identifies the test and does not certify its size when the bins are coarse. Ten bins are measured on
             every scenario at the same number of studies, as every other cell of step 27f. States as in step 27f: IN, IN*, LIBERAL,
             SILENT, not called (free share below 0.5 in every study). The conditional null holds in equal_null, above_cap_null and
             count_null (the same process given the count), so a rejection there is size.

--real       The 82 real tests of step 27e (section A: the two cell lines of an archive, pooled and per timepoint, on the cached matrix
             of the published draw; section B: each timepoint of a line against its sham, on the matrix averaged over the published
             draw and the replicate draws), 999 permutations, ten bins (primary) and five bins (reported). Free share at least 0.5 is
             identified; the call "beyond count" is made when the test is identified and Holm-significant within the stratum
             (section B) or p < 0.05 (section A, with the Holm count over the timepoints reported beside it, because the inventory of
             step 30 showed that the per-timepoint series carry no correction). A call stands when it holds at ten and at five bins.
             If the validation finds the ten-bin test LIBERAL at a count ratio of two, calls are made only in the matched regime
             (both medians at the cap, or the ratio of the medians of m between 0.8 and 1.25); the other tests are descriptive.
             The share remaining, excess / observed, is reported and not thresholded; a non-rejection with a free share of at least
             0.5 reads "carried by count".

Run from the project directory, after steps 26, 27f and 28d, with OMP_NUM_THREADS=1:
    python step27g_count_stratified_energy.py --validate --studies 1000 --n-jobs 3
    python step27g_count_stratified_energy.py --real
    python step27g_count_stratified_energy.py --validate --summary         (summarise the studies done so far)
    python step27g_count_stratified_energy.py --real --n-perm 49 --out-dir results/step27g_trial

Outputs: results/step27g_validation.json and step27g_validation_summary.txt (with --validate; one file per study in
results/step27g_chunks, resumable) and results/step27g_real.json and step27g_real_summary.txt (with --real).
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

import step26_count_adjustment_sensitivity as s26
import step27_count_adjustment_simulation as s27
import step27e_area_stratified_energy as s27e
import step27f_energy_size_power as s27f
from step26c_capped_count_adjustment import CAP as REAL_CAP
from step28d_bagged_estimates import STRATA, load_matrix, sources, stratum_rows
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_BINS_PRIMARY = 10
N_BINS_REPORTED = 5
N_PERM_REAL = 999
FREE_SHARE_MIN = s27e.FREE_SHARE_MIN
CONDITIONAL_NULLS = ("equal_null", "above_cap_null", "count_null")  # the process is the same in both groups given the count
MATCHED_RATIO = (0.8, 1.25)


def effective_bins(m: np.ndarray, n_bins: int) -> int:
    """Non-empty bins of the pooled covariate (many nuclei at the cap share one value, so fewer bins than asked can remain)."""
    edges = np.quantile(m, np.linspace(0, 1, n_bins + 1)[1:-1])
    return int(len(np.unique(np.searchsorted(edges, m, side="right"))))


def run_with_bins(R, a, b, covariate, n_perm, seed, n_bins) -> dict:
    keep = s27e.N_BINS
    s27e.N_BINS = n_bins
    try:
        out = s27e.conditional_energy(R, a, b, covariate, n_perm, seed)
    finally:
        s27e.N_BINS = keep
    out["bins_asked"] = n_bins
    out["bins_nonempty"] = effective_bins(covariate[np.concatenate([a, b])], n_bins)
    return out


# ------------------------------------------------------------------------------------------------- validation
def validate_chunk(project: Path, scenario: str, study: int, n_perm: int, chunk_dir: Path) -> dict:
    path = chunk_dir / f"{scenario}_{study:04d}.json"
    try:
        stored = json.loads(path.read_text())
        if stored.get("n_perm") == n_perm and stored.get("bins") == N_BINS_PRIMARY:
            return stored
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    z = np.load(project / "results" / "step27f_matrices" / f"{scenario}_{study:04d}.npz")
    D, count, label = z["D"].astype(float), z["count"], z["label"]
    idx0, idx1 = np.where(label == 0)[0], np.where(label == 1)[0]
    m = np.minimum(count, s27.CAP)
    test = run_with_bins(D, idx0, idx1, m, n_perm, s27.stable_seed("step27g", scenario, study, N_BINS_PRIMARY), N_BINS_PRIMARY)
    result = {"scenario": scenario, "study": study, "n_perm": n_perm, "bins": N_BINS_PRIMARY, "test": test}
    path.write_text(json.dumps(result))
    return result


def summarise_validation(project: Path, chunk_dir: Path, scenarios: list) -> dict:
    out = {}
    for scenario in scenarios:
        rows = [json.loads(p.read_text()) for p in sorted(chunk_dir.glob(f"{scenario}_*.json"))]
        if not rows:
            continue
        tests = [r["test"] for r in rows]
        called = [t for t in tests if t["identified"]]
        shares = [t["share_remaining"] for t in called if t["share_remaining"] is not None]
        five = []
        for r in rows:  # five bins, from step 27f (same matrices, same permutations count)
            f5 = json.loads((project / "results" / "step27f_chunks" / f"{scenario}_{r['study']:04d}.json").read_text())["tests"]["count_strat"]
            five.append(f5)
        called5 = [t for t in five if t["identified"]]
        out[scenario] = {
            "studies": len(rows),
            "ten_bins": {
                "all": s27f.rate_of([t["p"] for t in tests]),
                "called": s27f.rate_of([t["p"] for t in called]),
                "share_called": round(len(called) / len(tests), 3),
                "free_share": round(float(np.mean([t["free_share"] for t in tests])), 3),
                "bins_nonempty_mean": round(float(np.mean([t["bins_nonempty"] for t in tests])), 2),
                "share_remaining": {"median": round(float(np.median(shares)), 3), "q25_q75": [round(float(q), 3) for q in np.percentile(shares, [25, 75])]} if shares else None,
            },
            "five_bins_step27f": {"called": s27f.rate_of([t["p"] for t in called5]), "share_called": round(len(called5) / len(five), 3), "free_share": round(float(np.mean([t["free_share"] for t in five])), 3)},
        }
        cell = out[scenario]["ten_bins"]["called"]
        out[scenario]["state_ten_bins"] = s27f.classify(cell) if scenario in CONDITIONAL_NULLS or scenario == "disjoint_null" else "power"
        cell5 = out[scenario]["five_bins_step27f"]["called"]
        out[scenario]["state_five_bins"] = s27f.classify(cell5) if scenario in CONDITIONAL_NULLS or scenario == "disjoint_null" else "power"
    return out


def write_validation(summary: dict, out_dir: Path) -> None:
    (out_dir / "step27g_validation.json").write_text(json.dumps(summary, indent=1))
    fmt = lambda c: "-" if c is None else f"{c['rate']:.3f} ({c['mc_se']:.3f})"  # noqa: E731
    lines = ["step27g_count_stratified_energy (validation): rejection rate of the count-stratified energy test at p < 0.05 on simulated nuclei",
             "=" * 100,
             "Raw matrix; labels permuted within quantile bins of m = min(count, cap); 499 permutations; rate over the studies called (free share at least 0.5), Monte Carlo SE in brackets.", "",
             f"{'scenario':20s}{'studies':>8s}{'ten bins':>18s}{'five bins (27f)':>18s}{'called 10/5':>14s}{'free share 10/5':>17s}{'state 10 bins':>15s}{'state 5 bins':>14s}"]
    for scenario, e in summary.items():
        lines.append(f"{scenario:20s}{e['studies']:>8d}{fmt(e['ten_bins']['called']):>18s}{fmt(e['five_bins_step27f']['called']):>18s}"
                     f"{str(e['ten_bins']['share_called']) + '/' + str(e['five_bins_step27f']['share_called']):>14s}"
                     f"{str(e['ten_bins']['free_share']) + '/' + str(e['five_bins_step27f']['free_share']):>17s}{e['state_ten_bins']:>15s}{e['state_five_bins']:>14s}")
    lines += ["", "States against the zone 0.025 to 0.075 (IN = inside with the upper 95% limit at or below 0.075; IN* = inside, upper limit above 0.075); 'power' = a scenario in which the populations differ.",
              "Share remaining (excess over the within-bin null mean divided by the observed departure; median and quartiles over the studies called), ten bins:"]
    for scenario, e in summary.items():
        s = e["ten_bins"]["share_remaining"]
        lines.append(f"  {scenario}: {s['median'] if s else None}, quartiles {s['q25_q75'] if s else None}; non-empty bins on average {e['ten_bins']['bins_nonempty_mean']}")
    (out_dir / "step27g_validation_summary.txt").write_text("\n".join(lines) + "\n")


def validation(args, out_dir: Path) -> None:
    chunk_dir = out_dir / "step27g_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    scenarios = args.scenarios
    started = time.time()
    if not args.summary:
        for scenario in scenarios:
            jobs = [(args.project_dir, scenario, k, args.n_perm_sim, chunk_dir) for k in range(args.studies)]
            step = max(args.n_jobs * 8, 1)
            for lo in range(0, len(jobs), step):
                Parallel(n_jobs=args.n_jobs, backend="loky")(delayed(validate_chunk)(*j) for j in jobs[lo : lo + step])
                logger.info(f"  {scenario}: {min(lo + step, len(jobs))}/{len(jobs)} studies, {time.time() - started:.0f} s")
    write_validation(summarise_validation(args.project_dir, chunk_dir, scenarios), out_dir)
    logger.info("wrote step27g_validation.json and step27g_validation_summary.txt")


# ------------------------------------------------------------------------------------------------- real tests
def regime(m: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    ma, mb = float(np.median(m[a])), float(np.median(m[b]))
    ratio = mb / ma if ma > 0 else float("nan")
    at_cap = ma >= REAL_CAP and mb >= REAL_CAP
    matched = bool(at_cap or (MATCHED_RATIO[0] <= ratio <= MATCHED_RATIO[1]))
    return {"median_m_first": ma, "median_m_second": mb, "ratio": round(ratio, 3), "both_at_cap": bool(at_cap), "matched": matched}


def run_real_tests(tests: dict, R: np.ndarray, m: np.ndarray, n_perm: int, key: str) -> dict:
    out = {}
    for name, (a, b) in tests.items():
        entry = {"n_first": int(len(a)), "n_second": int(len(b)), **regime(m, a, b)}
        for n_bins in (N_BINS_PRIMARY, N_BINS_REPORTED):
            entry[f"bins{n_bins}"] = run_with_bins(R, a, b, m, n_perm, s27.stable_seed("step27g", key, name, n_bins), n_bins)
        out[name] = entry
    return out


def validation_state(out_dir: Path) -> str:
    path = out_dir / "step27g_validation.json"
    if not path.exists():
        return "not measured"
    cell = json.loads(path.read_text()).get("count_null")
    return cell["state_ten_bins"] if cell else "not measured"


def callable_test(entry: dict, state: str, key: str = "bins10") -> bool:
    """Calls are made wherever the test is identified, unless the validation found the ten-bin test LIBERAL at a count ratio of two, and then only in the matched regime."""
    return bool(entry[key]["identified"]) and (state != "LIBERAL" or entry["matched"])


def real(args, out_dir: Path) -> None:
    project = args.project_dir
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(project, args.draws)
    cache = project / "results/step26_matrices"
    state = validation_state(out_dir)
    result = {"validation_state_count_null_ten_bins": state, "n_permutations": args.n_perm, "A": {}, "B": {}}
    started = time.time()
    for stratum in STRATA:
        label = "/".join(stratum)
        rows = stratum_rows(features, stratum)
        m = np.minimum(rows["n_localisations"].to_numpy(float), REAL_CAP)
        control = rows["is_control"].to_numpy()
        tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
        D = np.mean([load_matrix(s["matrices"], stratum, rows) for s in srcs.values()], axis=0)
        ic = np.where(control)[0]
        tests = {t: (np.where((tp == t) & ~control)[0], ic) for t in sorted(set(tp[~control])) if ((tp == t) & ~control).sum() >= MIN_PER_GROUP_TEST}
        entry = {"nuclei": int(len(rows)), "tests": run_real_tests(tests, D, m, args.n_perm, label)}
        for n_bins in (N_BINS_PRIMARY, N_BINS_REPORTED):
            fam = {t: r[f"bins{n_bins}"]["p"] for t, r in entry["tests"].items()}
            survivors = s26.holm_survivors(fam)
            entry[f"holm_survivors_bins{n_bins}"] = survivors
            entry[f"beyond_count_called_bins{n_bins}"] = [t for t in survivors if callable_test(entry["tests"][t], state, f"bins{n_bins}")]
        entry["beyond_count_holds_at_both"] = [t for t in entry["beyond_count_called_bins10"] if t in entry["beyond_count_called_bins5"]]
        result["B"][label] = entry
        logger.info(f"  B {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    for path in sorted(cache.glob("A_*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        label = slug[2:].replace("_", "/", 1)
        nuclei = pd.read_csv(path, dtype=str).merge(features, on=s26.KEY_COLUMNS, how="left")
        D = np.load(cache / f"{slug}.npy")
        m = np.minimum(nuclei["n_localisations"].to_numpy(float), REAL_CAP)
        labels = nuclei["cell_type"].to_numpy()
        tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
        ct = sorted(set(labels))
        tests = {"pooled": (np.where(labels == ct[0])[0], np.where(labels == ct[1])[0])}
        for t in sorted(set(tp)):
            a, b = np.where((tp == t) & (labels == ct[0]))[0], np.where((tp == t) & (labels == ct[1]))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, b)
        entry = {"nuclei": int(len(nuclei)), "lines": ct, "tests": run_real_tests(tests, D, m, args.n_perm, "A/" + label)}
        per_time = {t: r["bins10"]["p"] for t, r in entry["tests"].items() if t != "pooled"}
        per_time_p5 = {t: r["bins5"]["p"] for t, r in entry["tests"].items() if t != "pooled"}
        entry["holm_survivors_bins10"] = s26.holm_survivors(per_time)
        entry["called_p05_bins10"] = [t for t in per_time if per_time[t] < 0.05 and callable_test(entry["tests"][t], state)]
        entry["called_p05_bins5"] = [t for t in per_time if per_time_p5[t] < 0.05 and callable_test(entry["tests"][t], state, "bins5")]
        entry["holds_at_both"] = [t for t in entry["called_p05_bins10"] if t in entry["called_p05_bins5"]]
        result["A"][label] = entry
        logger.info(f"  A {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    (out_dir / "step27g_real.json").write_text(json.dumps(result, indent=1))
    write_real_summary(result, out_dir)
    logger.info("wrote step27g_real.json and step27g_real_summary.txt")


def write_real_summary(result: dict, out_dir: Path) -> None:
    lines = ["step27g_count_stratified_energy (real tests): the departure among nuclei of equal count", "=" * 100, "",
             f"Raw matrix; labels permuted within quantile bins of m = min(n_localisations, {REAL_CAP}); {result['n_permutations']} permutations; energy statistic in W2 units.",
             "observed = departure; null mean = what the composition of the counts alone gives; excess = observed - null mean; share = excess / observed;",
             f"free = share of the nuclei in a bin that holds both groups (identified from {FREE_SHARE_MIN}); regime: AT-CAP = both medians at the cap, MATCHED = at the cap or the ratio of the medians of m within {MATCHED_RATIO}, ELSE = other.",
             f"State of the ten-bin test at a count ratio of two in the validation: {result['validation_state_count_null_ten_bins']}.", "", "Section B (timepoints against the unirradiated nuclei)"]

    def row(t, r):
        e, f = r["bins10"], r["bins5"]
        reg = "AT-CAP" if r["both_at_cap"] else ("MATCHED" if r["matched"] else "ELSE")
        return (f"     {t:>6s} median m {r['median_m_first']:6.0f} vs {r['median_m_second']:6.0f} {reg:8s} observed {e['observed']:8.1f}  null mean {e['null_mean']:7.1f}  excess {e['excess']:8.1f}"
                f" (share {e['share_remaining']})  p {e['p']:.4f}  free {e['free_share']:.2f} {'ID ' if e['identified'] else 'NOT'} bins {e['bins_nonempty']}"
                f"   | 5 bins: excess {f['excess']:8.1f} p {f['p']:.4f} free {f['free_share']:.2f} {'ID ' if f['identified'] else 'NOT'}")

    for label, e in result["B"].items():
        lines.append(f"  {label}: beyond count at ten bins {e['beyond_count_called_bins10']}; at five bins {e['beyond_count_called_bins5']}; holds at both {e['beyond_count_holds_at_both']};"
                     f" Holm survivors ten bins {e['holm_survivors_bins10']}, five bins {e['holm_survivors_bins5']}")
        lines += [row(t, r) for t, r in e["tests"].items()]
    lines += ["", "Section A (two cell lines; p < 0.05 as in Table I, Holm over the timepoints beside it)"]
    for label, e in result["A"].items():
        lines.append(f"  {label} ({e['lines'][0]} against {e['lines'][1]}): p < 0.05, identified, ten bins {e['called_p05_bins10']}; five bins {e['called_p05_bins5']}; holds at both {e['holds_at_both']}; Holm survivors (ten bins) {e['holm_survivors_bins10']}")
        lines += [row(t, r) for t, r in e["tests"].items()]
    (out_dir / "step27g_real_summary.txt").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--scenarios", nargs="*", default=list(s27f.SPECS))
    ap.add_argument("--studies", type=int, default=1000)
    ap.add_argument("--n-perm-sim", type=int, default=s27.SIM_PERM)
    ap.add_argument("--n-perm", type=int, default=N_PERM_REAL)
    ap.add_argument("--draws", nargs="*", type=int, default=[101, 102, 103])
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--summary", action="store_true", help="with --validate: summarise the studies already run and stop")
    args = ap.parse_args()
    if not (args.validate or args.real):
        ap.error("choose --validate, --real or both")
    out_dir = args.out_dir or args.project_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.validate:
        validation(args, out_dir)
    if args.real:
        real(args, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
