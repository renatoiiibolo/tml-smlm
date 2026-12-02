#!/usr/bin/env python3
"""Step 35: does the cancer-minus-normal difference of the coupling coefficient survive a covariate-matched shuffle?

Supports: Section III C; Appendix A; Supplemental Material S5 (Table S10).

Step 20 tests the difference of the audited coefficient with a bootstrap interval and a Fisher z check, both of which rest on
the residualization that removes timepoint and count. This step asks the question with a null that holds the covariate structure
fixed and breaks only the cell-line label. The statistic is the difference of the two Spearman coefficients exactly as in step 20
(View 3 pairs of step 8, residualization on timepoint dummies and the count of each marker's own nucleus file, refit for each line
and in every permutation). The null permutes the cell-line label of the pairs within cells of timepoint (the unirradiated pairs form
one cell) by three quantile bins of the sum of the within-timepoint ranks of the two counts. The pairing of the two markers within
a nucleus is never broken, so a rejection says that the lines differ in coupling among pairs with matched timepoint and counts.
A test is identified if the share of pairs that sit in a cell holding both lines (the free share) is at least 0.5.

Rule fixed before the run (project documentation, Section 16): the headline difference stands if it is identified and p < 0.05 at the
audited level (timepoint and count removed) in the Kuentzelmann archive; the level that adds the masked area is reported beside it.
Hahn is reported and not claimed. p is two-sided, (1 + number of permuted |differences| at or above the observed) / (B + 1).
The null is not centred at zero once the counts are matched: the number of pairs of each line in a cell is fixed, so the null mean is the
difference that the composition of the lines over the cells alone produces, and the excess (observed minus null mean) is what remains.
Declared sensitivity (rule written before its run, project documentation Section 16): the removal by a polynomial of degree 1, 2 and 3 in the
standardized log count of each marker's own nucleus file (with timepoint dummies) in place of the linear removal, same shuffle (three bins,
1,999 permutations) and a 95% percentile bootstrap interval of the difference over pairs (1,000 resamples, removal refit in every resample);
both archives, subsets all and irradiated. The difference is "robust to the form of the count removal" if the interval excludes zero at all three
degrees; the shuffle p is reported at every degree and is not thresholded for that statement.
After the first run, the number of bins was varied (1, 2, 3, 5) for the Kuentzelmann audited level; this variation was not fixed before the
first run and is reported as a sensitivity analysis beside the declared three bins (one bin is the timepoint alone).

Run from the project directory, after step 20, with OMP_NUM_THREADS=1:
    python step35_coupling_matched_shuffle.py --project-dir .
Outputs: results/step35_coupling_matched_shuffle.json and results/step35_summary.txt (seconds).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import step20_coupling_controls as s20

N_PERM = 4999
N_BINS = 3
FREE_SHARE_MIN = 0.5
LEVELS = ("timepoint_count", "timepoint_count_area")


def poly_cov(count: np.ndarray, degree: int) -> list:
    """Powers 1 to `degree` of the standardized log count."""
    z = np.log(count)
    z = (z - z.mean()) / z.std()
    return [z**k for k in range(1, degree + 1)]


def rho_of(arr: dict, idx: np.ndarray, level: str, degree=None) -> float:
    """Spearman coefficient of the residuals; the removal is that of step 20 at `level`, or, with `degree`, a polynomial of the log count of each marker's own nucleus file."""
    sub = s20._subset(arr, idx)
    if degree is None:
        cov_a, cov_b = s20._covariates(sub, level)
    else:
        cov_a, cov_b = poly_cov(sub["count_a"], degree), poly_cov(sub["count_b"], degree)
    return s20._spearman_fast(s20._residuals(sub["value_a"], sub["codes"], cov_a), s20._residuals(sub["value_b"], sub["codes"], cov_b))


def cells_of(t: pd.DataFrame) -> np.ndarray:
    """Cell index per pair: timepoint (the unirradiated pairs form one cell) by quantile bin of the summed count ranks."""
    cell = np.zeros(len(t), int)
    next_id = 0
    for _, g in t.groupby(np.where(t["is_control"], "sham", t["timepoint_label"].astype(str))):
        idx = g.index.to_numpy()
        s = rankdata(g["count_a"].to_numpy()) + rankdata(g["count_b"].to_numpy())
        edges = np.quantile(s, np.linspace(0, 1, N_BINS + 1)[1:-1])
        b = np.searchsorted(edges, s, side="right")
        for k in np.unique(b):
            cell[idx[b == k]] = next_id
            next_id += 1
    return cell


def test_difference(t: pd.DataFrame, cancer: str, level: str, seed: int, stored, n_perm: int = N_PERM, degree=None, n_boot: int = 0) -> dict:
    t = t.reset_index(drop=True)
    arr = s20._arrays(t)
    is_cancer = (t["cell_type"] == cancer).to_numpy()
    ic, inn = np.where(is_cancer)[0], np.where(~is_cancer)[0]
    observed = rho_of(arr, ic, level, degree) - rho_of(arr, inn, level, degree)
    if stored is not None and abs(observed - stored) > 0.0006:
        raise ValueError(f"difference {observed:.4f} differs from step 20 ({stored:.4f}); the pair table is not the one of step 20")
    cell = cells_of(t)
    members = [np.where(cell == c)[0] for c in np.unique(cell)]
    free = sum(len(m) for m in members if 0 < is_cancer[m].sum() < len(m)) / len(t)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        lab = is_cancer.copy()
        for m in members:
            lab[m] = rng.permutation(lab[m])
        null[k] = rho_of(arr, np.where(lab)[0], level, degree) - rho_of(arr, np.where(~lab)[0], level, degree)
    boot = None
    if n_boot:
        rb = np.random.default_rng(seed + 1)
        draws = np.array([rho_of(arr, rb.choice(ic, len(ic)), level, degree) - rho_of(arr, rb.choice(inn, len(inn)), level, degree) for _ in range(n_boot)])
        boot = [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]
    return {"boot_interval": boot,
        "n_cancer": int(len(ic)), "n_normal": int(len(inn)), "difference": round(float(observed), 4), "null_mean": round(float(null.mean()), 4),
        "null_sd": round(float(null.std()), 4), "p": float((1 + (np.abs(null) >= abs(observed)).sum()) / (n_perm + 1)),
        "p_one_sided_up": float((1 + (null >= observed).sum()) / (n_perm + 1)),
        "free_share": round(float(free), 3), "identified": bool(free >= FREE_SHARE_MIN), "cells": int(len(members)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    project, res = args.project_dir.resolve(), args.results_dir
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    step8 = pd.read_csv(res / "step8_paired_dataset.csv", dtype={"53BP1_replicate": str, "yH2AX_replicate": str, "Mre11_replicate": str})
    areas = s20.load_masked_areas(project, manifest, res / "step20_masked_area.csv", features, None)
    diffs = json.load(open(res / "step20_coupling_controls.json"))["cancer_minus_normal"]
    out = {"n_permutations": N_PERM, "bins": N_BINS, "tests": []}
    for source in s20.MARKER_PAIRS:
        tables = {ct: s20.view3_pairs(manifest, features, step8, areas, source, ct) for ct in sorted(features[features["source"] == source]["cell_type"].unique())}
        pooled = pd.concat(tables.values(), ignore_index=True)
        cancer = next(ct for ct in tables if s20.CANCER[ct] == "cancer")
        for subset in ("all", "irradiated"):
            t = pooled if subset == "all" else pooled[~pooled["is_control"]].reset_index(drop=True)
            for level in LEVELS:
                d = next(x for x in diffs if (x["view"], x["archive"], x["subset"], x["level"]) == ("view3", source, subset, level))
                r = test_difference(t, cancer, level, s20.stable_seed("step35", source, subset, level), d["difference"])
                r.update({"archive": source, "subset": subset, "level": level, "cancer": cancer, "fisher_p_step20": d["fisher_z"]["p"]})
                out["tests"].append(r)
                print(f"{source:13s} {subset:10s} {level:22s} diff {r['difference']:7.4f}  null sd {r['null_sd']:.4f}  p {r['p']:.4f}  free {r['free_share']:.2f}  {'ID' if r['identified'] else 'NOT'}  (Fisher p of step 20: {r['fisher_p_step20']})")
    me = sys.modules[__name__]
    out["bins_sensitivity"] = []
    pooled_k = pd.concat([s20.view3_pairs(manifest, features, step8, areas, "kuentzelmann", ct) for ct in ("NHDF", "U87")], ignore_index=True)
    d_k = {s: next(x for x in diffs if (x["view"], x["archive"], x["subset"], x["level"]) == ("view3", "kuentzelmann", s, "timepoint_count"))["difference"] for s in ("all", "irradiated")}
    for subset in ("all", "irradiated"):
        tk = pooled_k if subset == "all" else pooled_k[~pooled_k["is_control"]].reset_index(drop=True)
        for nb in (1, 2, 5):
            me.N_BINS = nb
            r = test_difference(tk, "U87", "timepoint_count", s20.stable_seed("step35", "bins", subset, nb), d_k[subset], n_perm=1999)
            me.N_BINS = 3
            r.update({"subset": subset, "bins": nb})
            out["bins_sensitivity"].append(r)
            print(f"  bins {nb} {subset:10s}: difference {r['difference']:.4f}, null mean {r['null_mean']:.3f}, p one-sided {r['p_one_sided_up']:.4f}, free {r['free_share']:.2f}")
    out["polynomial_removal"] = []
    for source in s20.MARKER_PAIRS:
        tables = {ct: s20.view3_pairs(manifest, features, step8, areas, source, ct) for ct in sorted(features[features["source"] == source]["cell_type"].unique())}
        pooled_s = pd.concat(tables.values(), ignore_index=True)
        cancer_s = next(ct for ct in tables if s20.CANCER[ct] == "cancer")
        for subset in ("all", "irradiated"):
            ts = pooled_s if subset == "all" else pooled_s[~pooled_s["is_control"]].reset_index(drop=True)
            for degree in (1, 2, 3):
                r = test_difference(ts, cancer_s, "timepoint_count", s20.stable_seed("step35poly", source, subset, degree), None, n_perm=1999, degree=degree, n_boot=1000)
                r.update({"archive": source, "subset": subset, "degree": degree, "cancer": cancer_s})
                out["polynomial_removal"].append(r)
                print(f"  polynomial {degree} {source:13s} {subset:10s}: difference {r['difference']:.3f} interval {r['boot_interval']}, null mean {r['null_mean']:.3f}, p {r['p']:.4f}")
    (res / "step35_coupling_matched_shuffle.json").write_text(json.dumps(out, indent=1))
    lines = ["step35_coupling_matched_shuffle: cancer-minus-normal difference of the coupling coefficient, label permuted within cells of timepoint by count rank",
             "=" * 110, f"{N_PERM} permutations; {N_BINS} bins; identified from a free share of {FREE_SHARE_MIN}; p two-sided.", ""]
    for r in out["tests"]:
        lines.append(f"{r['archive']:13s} {r['subset']:10s} {r['level']:22s} {r['cancer']} minus normal: difference {r['difference']:.4f}, null sd {r['null_sd']:.4f}, p {r['p']:.4f}, "
                     f"free share {r['free_share']:.2f} ({'identified' if r['identified'] else 'not identified'}), cells {r['cells']}, n {r['n_cancer']}+{r['n_normal']}; Fisher p of step 20 {r['fisher_p_step20']}")
    lines += ["", "Sensitivity to the number of bins, Kuentzelmann, audited level (1999 permutations; one bin is the timepoint alone; added after the first run):"]
    for r in out["bins_sensitivity"]:
        lines.append(f"  {r['subset']:10s} bins {r['bins']}: difference {r['difference']:.4f}, null mean {r['null_mean']:.3f}, null sd {r['null_sd']:.3f}, p (one-sided, up) {r['p_one_sided_up']:.4f}, free share {r['free_share']:.2f}")
    lines += ["", "Declared sensitivity: removal by a polynomial of the standardized log count (degree 1 to 3) in place of the linear removal; 1,999 permutations, 1,000 bootstrap resamples:"]
    for r in out["polynomial_removal"]:
        lines.append(f"  {r['archive']:13s} {r['subset']:10s} degree {r['degree']}: difference {r['difference']:.4f}, 95% interval {r['boot_interval']}, null mean {r['null_mean']:.3f}, p (two-sided) {r['p']:.4f}, p (one-sided, up) {r['p_one_sided_up']:.4f}")
    for source in s20.MARKER_PAIRS:
        for subset in ("all", "irradiated"):
            rr = [r for r in out["polynomial_removal"] if r["archive"] == source and r["subset"] == subset]
            robust = all(r["boot_interval"][0] > 0 or r["boot_interval"][1] < 0 for r in rr)
            lines.append(f"  {source} {subset}: robust to the form of the count removal (interval excludes zero at degrees 1 to 3): {robust}")
    (res / "step35_summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
