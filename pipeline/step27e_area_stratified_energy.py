#!/usr/bin/env python3
"""Does the departure from the sham remain among nuclei of equal size? Area-stratified energy tests.

Supports: Appendix A; Supplemental Material S4.

At a common cap the distances between diagrams follow the nuclear area (step 26d), and nuclear size is biology that
can also be part of the response (the nuclei of irradiated cells enlarge). Step 26d asked whether the calls survive a
regression on the area, a test of low power. This step asks it as a conditional question that needs no regression:
within a test, the pooled nuclei fall into five quantile bins of the masked area (step 20), the labels are permuted
only within bins, and the statistic is the energy statistic of step 28e, the departure of the irradiated nuclei from
the unirradiated ones in the unit of the Wasserstein distance. A permutation within bins keeps the size of the test
whatever the statistic (the labels are exchangeable within a bin under the null of no difference given the area),
and the power is set by the free share, the share of nuclei in a bin that holds both groups.

For every test it reports the observed energy statistic, the mean of the statistic under the within-bin permutations
(the departure that the composition of the areas alone produces, to first order), the excess over it (the departure
that remains among nuclei of equal size), the standard deviation of the null, the p-value (N + 1) / (B + 1) and the free
share. Section B (each timepoint against the unirradiated nuclei) is run on the matrix averaged over the published
draw and the replicate draws, as in step 28e; section A (the two cell lines of an archive, pooled and by timepoint) on
the cached matrix of the published draw. Two matrices: after the declared linear adjustment for the localization
count (the matrix the paper tests, primary) and raw.

Rules fixed before the run (project documentation, "Step 27d and 27e"): identified when the free share is at least 0.5;
the departure is "beyond size" at a timepoint when the test is identified and the Holm-corrected conditional p-value
within the stratum is below 0.05 (section B) or the p-value is below 0.05 (section A, as in Table I); the share of
the departure that remains is excess / observed, reported and not thresholded; "carried by size" is read where the
test is identified and the excess is not distinguishable from zero while the observed departure is. Nothing declared
is replaced; area is biology (P1), so "carried by size" is a statement about what the pipeline sees, not an artifact.

Run from the project directory, after steps 26, 26c, 28 and 28d, with OMP_NUM_THREADS=1:
    python step27e_area_stratified_energy.py --project-dir . --draws 101 102 103
    python step27e_area_stratified_energy.py --n-bins 10 --out-dir results/step27e_10bins
    python step27e_area_stratified_energy.py --only kuentzelmann/U87 --n-perm 49 --out-dir results/step27e_trial

The default is five bins (the published run). Step 27f measured the size of the area-stratified test at five bins (0.169, liberal) and at
ten bins (0.065, inside the zone at its edge) on simulated nuclei whose areas overlap, so the calls of the paper are those that hold at both
numbers of bins; the seeds of the permutations do not depend on the number of bins.

Outputs: results/step27e_area_stratified_energy.json and results/step27e_summary.txt.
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

import step26_count_adjustment_sensitivity as s26
import step27_count_adjustment_simulation as s27
from step28d_bagged_estimates import STRATA, energy_statistic, load_matrix, sources, stratum_rows
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

FREE_SHARE_MIN = 0.5
N_PERM = 999
N_BINS = 5


def conditional_energy(R: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray, area: np.ndarray, n_perm: int, seed: int) -> dict:
    idx = np.concatenate([idx_a, idx_b])
    sub = R[np.ix_(idx, idx)]
    label = np.concatenate([np.zeros(len(idx_a), int), np.ones(len(idx_b), int)])
    a = area[idx]
    edges = np.quantile(a, np.linspace(0, 1, N_BINS + 1)[1:-1])
    bins = np.searchsorted(edges, a, side="right")
    members = [np.where(bins == b)[0] for b in range(N_BINS)]
    free_share = float(sum(len(m) for m in members if len(np.unique(label[m])) > 1) / len(label))
    first, second = np.where(label == 0)[0], np.where(label == 1)[0]
    observed = energy_statistic(sub, first, second)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        perm = label.copy()
        for m in members:
            perm[m] = rng.permutation(label[m])
        null[k] = energy_statistic(sub, np.where(perm == 0)[0], np.where(perm == 1)[0])
    return {
        "observed": round(float(observed), 2),
        "null_mean": round(float(null.mean()), 2),
        "null_sd": round(float(null.std()), 2),
        "excess": round(float(observed - null.mean()), 2),
        "share_remaining": round(float((observed - null.mean()) / observed), 3) if observed > 0 else None,
        "p": float((1 + (null >= observed).sum()) / (n_perm + 1)),
        "free_share": round(free_share, 3),
        "identified": bool(free_share >= FREE_SHARE_MIN),
    }


def run_tests(tests: dict, matrices: dict, area, n_perm, seed_key) -> dict:
    out = {}
    for name, (a, b) in tests.items():
        entry = {"n_first": int(len(a)), "n_second": int(len(b)), "median_area_um2_first": round(float(np.median(area[a])) / 1e6, 1), "median_area_um2_second": round(float(np.median(area[b])) / 1e6, 1)}
        for v, R in matrices.items():
            entry[v] = conditional_energy(R, a, b, area, n_perm, s27.stable_seed("step27e", seed_key, name, v))
        out[name] = entry
    return out


def main() -> int:
    global N_BINS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--draws", nargs="*", type=int, default=[101, 102, 103])
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--only", default=None)
    ap.add_argument("--n-bins", type=int, default=N_BINS, help="quantile bins of the area (default 5, the published run)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    args = ap.parse_args()
    N_BINS = args.n_bins
    project = args.project_dir
    out_dir = args.out_dir or project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    areas = pd.read_csv(project / "results/step20_masked_area.csv")
    manifest = manifest.merge(areas, on="nucleus_file", how="left")[s26.KEY_COLUMNS + ["masked_area_nm2"]]
    srcs = sources(project, args.draws)
    cache = project / "results/step26_matrices"
    result = {"A": {}, "B": {}, "n_permutations": args.n_perm, "free_share_minimum": FREE_SHARE_MIN, "bins": N_BINS}
    started = time.time()
    for stratum in STRATA:
        label = "/".join(stratum)
        if args.only and args.only not in label:
            continue
        rows = stratum_rows(features, stratum)
        area = rows.merge(manifest, on=s26.KEY_COLUMNS, how="left")["masked_area_nm2"].to_numpy(float)
        count = rows["n_localisations"].to_numpy(float)
        control = rows["is_control"].to_numpy()
        tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
        D = np.mean([load_matrix(s["matrices"], stratum, rows) for s in srcs.values()], axis=0)
        matrices = {"declared": s26.adjust(D, count, "linear"), "raw": D}
        ic = np.where(control)[0]
        tests = {t: (np.where((tp == t) & ~control)[0], ic) for t in sorted(set(tp[~control])) if ((tp == t) & ~control).sum() >= MIN_PER_GROUP_TEST}
        entry = {"nuclei": int(len(rows)), "tests": run_tests(tests, matrices, area, args.n_perm, label)}
        fam = {t: r["declared"]["p"] for t, r in entry["tests"].items()}
        entry["holm_survivors_declared_matrix"] = s26.holm_survivors(fam)
        entry["beyond_size_called"] = [t for t in entry["holm_survivors_declared_matrix"] if entry["tests"][t]["declared"]["identified"]]
        result["B"][label] = entry
        logger.info(f"  B {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    for path in sorted(cache.glob("A_*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        label = slug[2:].replace("_", "/", 1)
        if args.only and args.only not in label:
            continue
        nuclei = pd.read_csv(path, dtype=str).merge(features, on=s26.KEY_COLUMNS, how="left").merge(manifest, on=s26.KEY_COLUMNS, how="left")
        D = np.load(cache / f"{slug}.npy")
        count = nuclei["n_localisations"].to_numpy(float)
        area = nuclei["masked_area_nm2"].to_numpy(float)
        labels = nuclei["cell_type"].to_numpy()
        tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
        ct = sorted(set(labels))
        tests = {"pooled": (np.where(labels == ct[0])[0], np.where(labels == ct[1])[0])}
        for t in sorted(set(tp)):
            a, b = np.where((tp == t) & (labels == ct[0]))[0], np.where((tp == t) & (labels == ct[1]))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, b)
        matrices = {"declared": s26.adjust(D, count, "linear"), "raw": D}
        result["A"][label] = {"nuclei": int(len(nuclei)), "tests": run_tests(tests, matrices, area, args.n_perm, "A/" + label)}
        logger.info(f"  A {label}: {len(tests)} tests ({time.time() - started:.0f} s)")
    (out_dir / "step27e_area_stratified_energy.json").write_text(json.dumps(result, indent=1))
    lines = ["step27e_area_stratified_energy: summary", "=" * 78, "",
             f"Within-bin permutations over {N_BINS} quantile bins of the masked area, {args.n_perm} permutations; energy statistic in W2 units.",
             "observed = departure of the irradiated (or first) group; null mean = what the area composition alone gives; excess = observed - null mean;",
             f"free share = nuclei in a bin with both groups (identified from {FREE_SHARE_MIN}). Primary matrix: after the declared linear count adjustment.", ""]
    lines.append("Section B (timepoints against the unirradiated nuclei)")
    for label, e in result["B"].items():
        lines.append(f"  {label}: beyond size (Holm survivors, identified) {e['beyond_size_called']}; all Holm survivors {e['holm_survivors_declared_matrix']}")
        for t, r in e["tests"].items():
            d, w = r["declared"], r["raw"]
            lines.append(
                f"     {t:>6s} area {r['median_area_um2_first']:6.1f} vs {r['median_area_um2_second']:6.1f} um2  observed {d['observed']:8.1f}  null mean {d['null_mean']:7.1f}  excess {d['excess']:8.1f}"
                f" (share {d['share_remaining']})  p {d['p']:.4f}  free {d['free_share']:.2f} {'ID ' if d['identified'] else 'NOT'}   raw: observed {w['observed']:8.1f} excess {w['excess']:8.1f} p {w['p']:.4f}"
            )
    lines += ["", "Section A (two cell lines; p < 0.05 as in Table I)"]
    for label, e in result["A"].items():
        lines.append(f"  {label}")
        for t, r in e["tests"].items():
            d = r["declared"]
            lines.append(
                f"     {t:>6s} observed {d['observed']:8.1f}  null mean {d['null_mean']:7.1f}  excess {d['excess']:8.1f}  p {d['p']:.4f}  free {d['free_share']:.2f} {'ID ' if d['identified'] else 'NOT'}"
            )
    (out_dir / "step27e_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("wrote step27e_area_stratified_energy.json and step27e_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
