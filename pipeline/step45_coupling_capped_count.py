#!/usr/bin/env python3
"""Step 45: the coupling difference when count is the number of points that enters the diagram.

Supports: Section III C; Appendix A; Supplemental Material S5 (Table S10).

Steps 20 and 35 remove and match the raw number of localizations of each marker's nucleus file. A diagram is built from at most 2,000
points, so above the cap a larger raw count changes no depth: it is a difference in the amount of labeled repair protein. This step
repeats the matched shuffle of step 35 with c* = min(n_localisations, 2,000), the number of points that enters the diagram.

T1  Shuffle of the cell-line label of the pairs within cells of timepoint (the unirradiated pairs form one cell) by class (both markers at
    c* = 2,000, or otherwise); removal of timepoint and c* (and, beside it, the masked area) refit for each line in every permutation; 4,999
    permutations; two-sided p; 95% percentile bootstrap interval of the difference (1,000 resamples, removal refit); both archives, subsets
    all and irradiated; identified if the free share (pairs in a cell that holds both lines) is at least 0.5.
T2  The same shuffle with the cell dummies added to the removal, so that each coefficient is a within-cell coupling. Read only if the absolute
    mean of its null is below 0.05.
T3  Size and power on the Kuentzelmann design: for each true difference D in 0, 0.15, 0.25, 0.37, 200 simulated studies in which the observed
    values of the two markers are re-paired within each line and cell (timepoint by class) through a Gaussian copula with the rank correlation of
    the line (0.16 for NHDF, 0.16 + D for U87), which keeps every marginal. Each study runs the declared test of step 35 (cells by three bins of
    the summed ranks of the raw counts, raw-count removal), T1 and T2 with 499 permutations. A test is calibrated if its rejection rate at
    D = 0 lies in 0.025 to 0.075.

Readings (project documentation, Section 16): the heavy-ion difference stands at matched depth if T1 is identified and p < 0.05 for all pairs at the
audited level; Hahn is reported and not claimed; power is reported without a threshold.

Run from the project directory, after steps 20 and 35, with OMP_NUM_THREADS=1:
    python step45_coupling_capped_count.py --project-dir . [--processes 3] [--studies 200] [--power-permutations 499] [--skip-power]
Outputs: results/step45_coupling_capped_count.json and results/step45_summary.txt.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import step20_coupling_controls as s20
import step35_coupling_matched_shuffle as s35

CAP = 2000.0
N_PERM = 4999
N_BOOT = 1000
FREE_SHARE_MIN = 0.5
LEVELS = ("timepoint_count", "timepoint_count_area")
D_GRID = (0.0, 0.15, 0.25, 0.37)
RHO_NORMAL = 0.16


def capped(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["count_a"] = np.minimum(t["count_a"], CAP)
    t["count_b"] = np.minimum(t["count_b"], CAP)
    return t


def class_cells(t: pd.DataFrame) -> np.ndarray:
    """Cell per pair: timepoint (the unirradiated pairs one cell) by class (both markers at the cap, or otherwise)."""
    key = np.where(t["is_control"], "sham", t["timepoint_label"].astype(str))
    at_cap = ((t["count_a"] >= CAP) & (t["count_b"] >= CAP)).to_numpy()
    labels = pd.Series([f"{k}|{int(c)}" for k, c in zip(key, at_cap)])
    return pd.factorize(labels)[0]


def shuffle_test(arr: dict, is_cancer: np.ndarray, cell: np.ndarray, level: str, seed: int, n_perm: int, n_boot: int = 0, within_cell: bool = False) -> dict:
    """Difference of the two coefficients, label permuted within cells, the removal refit for each group in every permutation."""
    a = dict(arr)
    if within_cell:
        a["codes"] = cell  # the cell dummies replace the timepoint dummies, so the coupling is a within-cell coupling
    ic, inn = np.where(is_cancer)[0], np.where(~is_cancer)[0]
    observed = s35.rho_of(a, ic, level) - s35.rho_of(a, inn, level)
    members = [np.where(cell == c)[0] for c in np.unique(cell)]
    free = sum(len(m) for m in members if 0 < is_cancer[m].sum() < len(m)) / len(cell)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for k in range(n_perm):
        lab = is_cancer.copy()
        for m in members:
            lab[m] = rng.permutation(lab[m])
        null[k] = s35.rho_of(a, np.where(lab)[0], level) - s35.rho_of(a, np.where(~lab)[0], level)
    boot = None
    if n_boot:
        rb = np.random.default_rng(seed + 1)
        draws = np.array([s35.rho_of(a, rb.choice(ic, len(ic)), level) - s35.rho_of(a, rb.choice(inn, len(inn)), level) for _ in range(n_boot)])
        boot = [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]
    return {
        "difference": round(float(observed), 4), "boot_interval": boot, "null_mean": round(float(null.mean()), 4), "null_sd": round(float(null.std()), 4),
        "p": float((1 + (np.abs(null) >= abs(observed)).sum()) / (n_perm + 1)), "free_share": round(float(free), 3), "identified": bool(free >= FREE_SHARE_MIN),
        "cells": int(len(members)), "n_cancer": int(len(ic)), "n_normal": int(len(inn)),
    }


# ------------------------------------------------------------------------------------------------------------------------ power


def repair(va: np.ndarray, vb: np.ndarray, rho: float, rng) -> tuple:
    """Re-pair the values of two markers through a Gaussian copula with Spearman correlation rho; the marginals are kept."""
    n = len(va)
    if n < 2:
        return va, vb
    r = 2 * np.sin(np.pi * rho / 6)
    z1 = rng.standard_normal(n)
    z2 = r * z1 + np.sqrt(max(1 - r * r, 0.0)) * rng.standard_normal(n)
    sa, sb = np.sort(va), np.sort(vb)
    return sa[rankdata(z1, method="ordinal").astype(int) - 1], sb[rankdata(z2, method="ordinal").astype(int) - 1]


def simulate(t: pd.DataFrame, cancer: str, d: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cell = class_cells(capped(t))
    out = t.copy()
    for line, rho in ((cancer, RHO_NORMAL + d), (None, RHO_NORMAL)):
        for c in np.unique(cell):
            m = np.where((cell == c) & ((t["cell_type"] == cancer).to_numpy() if line else (t["cell_type"] != cancer).to_numpy()))[0]
            if len(m) == 0:
                continue
            va, vb = repair(t["value_a"].to_numpy()[m], t["value_b"].to_numpy()[m], rho, rng)
            out.iloc[m, out.columns.get_loc("value_a")] = va
            out.iloc[m, out.columns.get_loc("value_b")] = vb
    return out


def one_study(args) -> dict:
    t, cancer, d, k, n_perm = args
    s = simulate(t, cancer, d, s20.stable_seed("step45sim", d, k))
    seed = s20.stable_seed("step45run", d, k)
    res = {}
    # declared test of step 35: raw-count cells by three bins of the summed ranks, raw-count removal
    r = s35.test_difference(s, cancer, "timepoint_count", seed, None, n_perm=n_perm)
    res["declared"] = r["p"]
    # T1 and T2 on the capped count with the class cells
    sc = capped(s)
    arr = s20._arrays(sc)
    is_cancer = (sc["cell_type"] == cancer).to_numpy()
    cell = class_cells(sc)
    res["T1"] = shuffle_test(arr, is_cancer, cell, "timepoint_count", seed + 2, n_perm)["p"]
    r2 = shuffle_test(arr, is_cancer, cell, "timepoint_count", seed + 3, n_perm, within_cell=True)
    res["T2"] = r2["p"]
    res["T2_null_mean"] = r2["null_mean"]
    return {"D": d, **res}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--processes", type=int, default=3)
    ap.add_argument("--studies", type=int, default=200)
    ap.add_argument("--power-permutations", type=int, default=499)
    ap.add_argument("--skip-power", action="store_true")
    args = ap.parse_args()
    project, res = args.project_dir.resolve(), args.results_dir
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    step8 = pd.read_csv(res / "step8_paired_dataset.csv", dtype={"53BP1_replicate": str, "yH2AX_replicate": str, "Mre11_replicate": str})
    areas = s20.load_masked_areas(project, manifest, res / "step20_masked_area.csv", features, None)
    out = {"cap": CAP, "n_permutations": N_PERM, "tests": [], "power": []}
    lines = ["step45_coupling_capped_count: the coupling difference with the count that enters the diagram (c* = min(n_localisations, 2,000))", "=" * 110, ""]
    tables = {}
    for source in s20.MARKER_PAIRS:
        tabs = {ct: s20.view3_pairs(manifest, features, step8, areas, source, ct) for ct in sorted(features[features["source"] == source]["cell_type"].unique())}
        pooled = pd.concat(tabs.values(), ignore_index=True)
        cancer = next(ct for ct in tabs if s20.CANCER[ct] == "cancer")
        tables[source] = (pooled, cancer)
        for subset in ("all", "irradiated"):
            t = pooled if subset == "all" else pooled[~pooled["is_control"]].reset_index(drop=True)
            tc = capped(t)
            arr = s20._arrays(tc)
            is_cancer = (tc["cell_type"] == cancer).to_numpy()
            cell = class_cells(tc)
            share_cap = {ct: float(((tc[tc["cell_type"] == ct]["count_a"] >= CAP) & (tc[tc["cell_type"] == ct]["count_b"] >= CAP)).mean()) for ct in sorted(tc["cell_type"].unique())}
            for level in LEVELS:
                for name, wc in (("T1", False), ("T2", True)):
                    r = shuffle_test(arr, is_cancer, cell, level, s20.stable_seed("step45", source, subset, level, name), N_PERM, N_BOOT, within_cell=wc)
                    r.update({"test": name, "archive": source, "subset": subset, "level": level, "cancer": cancer, "share_both_at_cap": {k: round(v, 3) for k, v in share_cap.items()}})
                    out["tests"].append(r)
                    flag = "read" if (name == "T1" or abs(r["null_mean"]) < 0.05) else "NOT read (null mean not near zero)"
                    lines.append(f"{name} {source:13s} {subset:10s} {level:22s} {cancer} minus normal: difference {r['difference']:.4f} interval {r['boot_interval']}, null mean {r['null_mean']:.3f}, null sd {r['null_sd']:.3f}, "
                                 f"p {r['p']:.4f}, free share {r['free_share']:.2f} ({'identified' if r['identified'] else 'not identified'}), cells {r['cells']}, n {r['n_cancer']}+{r['n_normal']}; {flag}")
                    print(lines[-1], flush=True)
    if not args.skip_power:
        pooled, cancer = tables["kuentzelmann"]
        tasks = [(pooled, cancer, d, k, args.power_permutations) for d in D_GRID for k in range(args.studies)]
        with Pool(args.processes) as pool:
            rows = pool.map(one_study, tasks, chunksize=4)
        df = pd.DataFrame(rows)
        lines += ["", f"Size and power on the Kuentzelmann design: {args.studies} studies per D, {args.power_permutations} permutations, rho of NHDF {RHO_NORMAL}, rho of U87 {RHO_NORMAL} + D; rejection rate at p < 0.05 (two-sided)"]
        for d, g in df.groupby("D"):
            rec = {"D": float(d), "studies": int(len(g)), "declared": float((g["declared"] < 0.05).mean()), "T1": float((g["T1"] < 0.05).mean()), "T2": float((g["T2"] < 0.05).mean()), "T2_null_mean_median": float(g["T2_null_mean"].median())}
            out["power"].append(rec)
            lines.append(f"  D {d:.2f}: declared {rec['declared']:.3f}, T1 {rec['T1']:.3f}, T2 {rec['T2']:.3f} (median null mean of T2 {rec['T2_null_mean_median']:.3f})")
            print(lines[-1], flush=True)
        d0 = next(r for r in out["power"] if r["D"] == 0.0)
        for name in ("declared", "T1", "T2"):
            lines.append(f"  {name}: {'calibrated' if 0.025 <= d0[name] <= 0.075 else 'outside the zone 0.025 to 0.075'} at D = 0 (rate {d0[name]:.3f})")
    (res / "step45_coupling_capped_count.json").write_text(json.dumps(out, indent=1))
    (res / "step45_summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
