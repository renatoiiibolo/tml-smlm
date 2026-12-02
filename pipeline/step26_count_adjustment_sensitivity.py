#!/usr/bin/env python3
"""Sensitivity of the Wasserstein tests to the adjustment for localization count (View 3, tiers T1, T3 and T4a).

Supports: Appendix A; Supplemental Material S4.

Step 7 removes the count from a pairwise distance matrix by regressing the distances on |c_i - c_j|, the absolute
difference of the two localization counts, and testing on the residual matrix. This step asks whether that choice
matters. It recomputes the pooled matrices of the population-shape tests (the irradiated nuclei of each marker) and
of the baseline-return tests (all nuclei of each cell line and marker), caches them, and repeats every test of
steps 7A and 7B with four adjustments: linear in |c_i - c_j| (step 7), linear in |log c_i - log c_j|, linear in
|sqrt c_i - sqrt c_j|, and linear in |c_i - c_j| with a quadratic term. For every matrix it reports the rank
correlation of the distances with the count difference before and after each adjustment, and it lists the tests
whose call (p below 0.05, Holm-corrected within a cell line and marker for T4a) differs from the linear adjustment.
The linear variant reproduces step 7 to the last digit; the run stops if it does not.

A second part addresses the baseline-return tests, which compare every timepoint of a cell line with one pooled
group of unirradiated nuclei. It draws random subsets of 80% of the unirradiated nuclei (--sham-draws draws),
repeats the tests of T4a on each subset with the linear adjustment, and reports in how many draws each timepoint
survives the Holm correction.

Run from the project directory (the one holding data/, diagrams/ and results/), with OMP_NUM_THREADS=1:
    python step26_count_adjustment_sensitivity.py --project-dir . --results-dir results --n-jobs 3

Outputs: results/step26_count_adjustment_sensitivity.json and results/step26_summary.txt; the matrices are cached in
results/step26_matrices/, so an interrupted run resumes after the last finished matrix.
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
from scipy.stats import spearmanr

from wasserstein_utils import (
    medoid_distance_statistic,
    pairwise_distance_matrix,
    permutation_group_test_wasserstein,
)
from step7_population_geometry import (
    MIN_PER_GROUP_TEST,
    SOURCES,
    _tp_label,
    correct_pvalue_floor,
    holm_bonferroni,
    load_diagram,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_PERM = 1000
VARIANTS = ("linear", "log", "sqrt", "quadratic")
SHAM_FRACTION = 0.8
SHAM_PERM = 199
KEY_COLUMNS = ["source", "cell_type", "marker", "condition", "replicate"]


def count_terms(count: np.ndarray, variant: str):
    """Pairwise covariate columns of one adjustment, over the upper triangle, and the pair index."""
    count = np.maximum(count, 1.0)
    iu = np.triu_indices(len(count), k=1)
    diff = np.abs(count[iu[0]] - count[iu[1]])
    if variant == "linear":
        return iu, [diff]
    if variant == "log":
        return iu, [np.abs(np.log(count[iu[0]]) - np.log(count[iu[1]]))]
    if variant == "sqrt":
        return iu, [np.abs(np.sqrt(count[iu[0]]) - np.sqrt(count[iu[1]]))]
    if variant == "quadratic":
        return iu, [diff, diff**2]
    raise ValueError(variant)


def adjust(D: np.ndarray, count: np.ndarray, variant: str) -> np.ndarray:
    """Residual matrix after regressing the pairwise distances on the covariate columns of the variant."""
    iu, columns = count_terms(count, variant)
    design = np.column_stack([np.ones(len(iu[0]))] + columns)
    beta, *_ = np.linalg.lstsq(design, D[iu], rcond=None)
    out = np.zeros_like(D)
    out[iu] = D[iu] - design @ beta
    out[(iu[1], iu[0])] = out[iu]
    return out


def rank_correlations(D: np.ndarray, count: np.ndarray) -> dict:
    """Spearman correlation of the matrix entries with the three count differences."""
    result = {}
    for name in ("linear", "log", "sqrt"):
        iu, columns = count_terms(count, name)
        result[name] = round(float(spearmanr(D[iu], columns[0])[0]), 4)
    return result


def load_stratum(df: pd.DataFrame, mask: pd.Series, diagrams_dir: Path, limit):
    sub = df[mask].reset_index(drop=True)
    if limit:
        sub = sub.iloc[np.unique(np.linspace(0, len(sub) - 1, limit).astype(int))].reset_index(drop=True)
    diagrams, keep = [], []
    for i, row in sub.iterrows():
        dgm = load_diagram(diagrams_dir, row)
        if dgm is not None:
            diagrams.append(dgm)
            keep.append(i)
    return sub.iloc[keep].reset_index(drop=True), diagrams


def matrix_of(sub, diagrams, slug: str, cache_dir: Path, n_jobs: int) -> np.ndarray:
    """Pooled distance matrix of one stratum; the cache is used when it holds the same nuclei in order."""
    path, order = cache_dir / f"{slug}.npy", cache_dir / f"{slug}_nuclei.csv"
    index = sub[KEY_COLUMNS].astype(str)
    if path.exists() and order.exists() and index.equals(pd.read_csv(order, dtype=str)):
        return np.load(path)
    started = time.time()
    D = pairwise_distance_matrix(diagrams, n_jobs=n_jobs)
    np.save(path, D)
    index.to_csv(order, index=False)
    logger.info(f"  matrix {slug}: {len(diagrams)} nuclei, {time.time() - started:.0f} s")
    return D


def permutation_p(D: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray, n_perm: int) -> dict:
    """The test of step 7 for two index sets: medoid-to-medoid distance, labels shuffled in the pooled set."""
    combined = np.concatenate([idx_a, idx_b])
    observed = medoid_distance_statistic(D, idx_a, idx_b)
    rng = np.random.default_rng(0)
    null = np.empty(n_perm)
    for k in range(n_perm):
        perm = rng.permutation(combined)
        null[k] = medoid_distance_statistic(D, perm[: len(idx_a)], perm[len(idx_a) :])
    p_raw = float((null >= observed).mean())
    return {"observed": round(float(observed), 6), "p": correct_pvalue_floor(p_raw, n_perm)}


def section_a(df, source, marker, diagrams_dir, cache_dir, n_jobs, limit):
    sub, diagrams = load_stratum(
        df, (df["source"] == source) & (df["marker"] == marker) & (~df["is_control"]), diagrams_dir, limit
    )
    cell_types = sorted(sub["cell_type"].unique())
    ct_a, ct_b = cell_types
    D = matrix_of(sub, diagrams, f"A_{source}_{marker}", cache_dir, n_jobs)
    count = sub["n_localisations"].to_numpy(dtype=float)
    labels = sub["cell_type"].to_numpy()
    tp = sub["timepoint_h"].apply(_tp_label).to_numpy()
    out = {
        "n": len(sub),
        "cell_types": [ct_a, ct_b],
        "rank_correlation_raw": rank_correlations(D, count),
        "variants": {},
    }
    for variant in VARIANTS:
        R = adjust(D, count, variant)
        t1 = permutation_group_test_wasserstein(R, labels, ct_a, ct_b, "medoid_distance", N_PERM, rng_seed=0)
        entry = {
            "rank_correlation_after": rank_correlations(R, count),
            "t1": {
                "observed": round(float(t1["observed"]), 6),
                "p": correct_pvalue_floor(t1["p_value"], N_PERM),
            },
            "t3": {},
        }
        for t in sorted(set(tp)):
            a, b = np.where((tp == t) & (labels == ct_a))[0], np.where((tp == t) & (labels == ct_b))[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                entry["t3"][t] = permutation_p(R, a, b, N_PERM)
        out["variants"][variant] = entry
        logger.info(f"  A {source}/{marker} {variant}: T1 p={entry['t1']['p']:.4g}")
    return out


def holm_survivors(p_by_timepoint: dict) -> list:
    adjusted = holm_bonferroni(p_by_timepoint)
    return sorted(t for t, v in adjusted.items() if v["significant_at_0.05"])


def section_b(df, source, cell_type, marker, diagrams_dir, cache_dir, n_jobs, limit, sham_draws, rng):
    sub, diagrams = load_stratum(
        df,
        (df["source"] == source) & (df["cell_type"] == cell_type) & (df["marker"] == marker),
        diagrams_dir,
        limit,
    )
    is_ctrl = sub["is_control"].to_numpy()
    tp = sub["timepoint_h"].apply(_tp_label).to_numpy()
    D = matrix_of(sub, diagrams, f"B_{source}_{cell_type}_{marker}", cache_dir, n_jobs)
    count = sub["n_localisations"].to_numpy(dtype=float)
    idx_ctrl = np.where(is_ctrl)[0]
    timepoints = [t for t in sorted(set(tp[~is_ctrl])) if ((tp == t) & ~is_ctrl).sum() >= MIN_PER_GROUP_TEST]
    out = {
        "n": len(sub),
        "n_control": int(len(idx_ctrl)),
        "rank_correlation_raw": rank_correlations(D, count),
        "variants": {},
    }
    adjusted = {}
    for variant in VARIANTS:
        R = adjust(D, count, variant)
        adjusted[variant] = R
        tests = {}
        for t in timepoints:
            tests[t] = permutation_p(R, np.where((tp == t) & (~is_ctrl))[0], idx_ctrl, N_PERM)
        out["variants"][variant] = {
            "rank_correlation_after": rank_correlations(R, count),
            "tests": tests,
            "holm_survivors": holm_survivors({t: v["p"] for t, v in tests.items()}),
        }
        survivors = out["variants"][variant]["holm_survivors"]
        logger.info(f"  B {source}/{cell_type}/{marker} {variant}: Holm survivors {survivors}")
    if sham_draws:
        R = adjusted["linear"]
        hits = {t: 0 for t in timepoints}
        draws = 0
        k = max(MIN_PER_GROUP_TEST, int(round(SHAM_FRACTION * len(idx_ctrl))))
        for _ in range(sham_draws):
            subset = rng.choice(idx_ctrl, size=k, replace=False)
            p = {}
            for t in timepoints:
                p[t] = permutation_p(R, np.where((tp == t) & (~is_ctrl))[0], subset, SHAM_PERM)["p"]
            for t in holm_survivors(p):
                hits[t] += 1
            draws += 1
        out["sham_subsets"] = {
            "fraction": SHAM_FRACTION,
            "n_control_per_draw": k,
            "n_permutations_per_test": SHAM_PERM,
            "draws": draws,
            "share_of_draws_surviving_holm": {t: round(hits[t] / draws, 3) for t in timepoints},
        }
    return out


def reproduction_check(result: dict, step7: dict) -> dict:
    """Largest difference between the linear variant and the stored results of step 7."""
    worst_observed, worst_p = 0.0, 0.0

    def compare(mine, stored):
        nonlocal worst_observed, worst_p
        worst_observed = max(worst_observed, abs(mine["observed"] - stored["observed_w2_medoid_to_medoid"]))
        worst_p = max(worst_p, abs(mine["p"] - stored["p_value_floor_corrected"]))

    for source, markers in result["A"].items():
        for marker, r in markers.items():
            s = step7["section_A_population_geometry"][source][marker]
            lin = r["variants"]["linear"]
            stored = s["t1_existence_full_population"]["residualized_against_n_localisations"]
            worst_observed = max(worst_observed, abs(lin["t1"]["observed"] - stored["observed"]))
            worst_p = max(worst_p, abs(lin["t1"]["p"] - stored["p_value_floor_corrected"]))
            for t, mine in lin["t3"].items():
                compare(mine, s["t3_structure_by_timepoint"][t]["residualized_against_n_localisations"])
    for source, strata in result["B"].items():
        for key, r in strata.items():
            s = step7["section_B_baseline_return"][source][key]
            for t, mine in r["variants"]["linear"]["tests"].items():
                compare(mine, s["tests_vs_control"][t]["residualized_against_n_localisations"])
    return {"largest_difference_observed": worst_observed, "largest_difference_p": worst_p}


def write_summary(result: dict, path: Path) -> None:
    lines = ["step26_count_adjustment_sensitivity: summary", "=" * 70, ""]
    if "reproduction_of_step7" in result:
        lines += [f"Linear variant against step 7: {result['reproduction_of_step7']}", ""]
    lines.append("Rank correlation of the distances with the count difference, raw and after each adjustment")
    for section in ("A", "B"):
        for source, strata in result[section].items():
            for key, r in strata.items():
                own = {"linear": "linear", "log": "log", "sqrt": "sqrt", "quadratic": "linear"}
                rho = {v: r["variants"][v]["rank_correlation_after"][own[v]] for v in VARIANTS}
                after = ", ".join(f"{v} {rho[v]}" for v in VARIANTS)
                raw = r["rank_correlation_raw"]["linear"]
                lines.append(f"  {section} {source}/{key}: raw {raw}; after {after}")
    lines += ["", "Section A: T1 p-values of the population-shape test, by adjustment"]
    for source, markers in result["A"].items():
        for marker, r in markers.items():
            p1 = ", ".join(f"{v} {r['variants'][v]['t1']['p']:.4g}" for v in VARIANTS)
            lines.append(f"  {source}/{marker}: {p1}")
    lines += ["", "Section B: timepoints surviving Holm correction against the unirradiated nuclei"]
    for source, strata in result["B"].items():
        for key, r in strata.items():
            for v in VARIANTS:
                lines.append(f"  {source}/{key} {v}: {r['variants'][v]['holm_survivors']}")
            if "sham_subsets" in r:
                s = r["sham_subsets"]
                lines.append(
                    f"  {source}/{key} 80% of the unirradiated nuclei, {s['draws']} draws, "
                    f"share surviving: {s['share_of_draws_surviving_holm']}"
                )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--sham-draws", type=int, default=200)
    ap.add_argument("--sources", nargs="+", default=SOURCES)
    ap.add_argument("--trial-size", type=int, default=0, help="keep this many nuclei per matrix (trials)")
    ap.add_argument("--tag", default="", help="suffix of the cache folder and of the outputs")
    args = ap.parse_args()
    project, results = args.project_dir, args.results_dir
    df = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    cache_dir = results / f"step26_matrices{args.tag}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    diagrams_dir = project / "diagrams"
    rng = np.random.default_rng(26)

    result = {"A": {}, "B": {}}
    for source in args.sources:
        markers = sorted(df[df["source"] == source]["marker"].unique())
        cell_types = sorted(df[df["source"] == source]["cell_type"].unique())
        result["A"][source], result["B"][source] = {}, {}
        for marker in markers:
            result["A"][source][marker] = section_a(
                df, source, marker, diagrams_dir, cache_dir, args.n_jobs, args.trial_size
            )
        for cell_type in cell_types:
            for marker in markers:
                result["B"][source][f"{cell_type}/{marker}"] = section_b(
                    df, source, cell_type, marker, diagrams_dir, cache_dir, args.n_jobs, args.trial_size,
                    args.sham_draws, rng,
                )
    if not args.trial_size:
        with open(results / "step7_population_geometry.json") as fh:
            result["reproduction_of_step7"] = reproduction_check(result, json.load(fh))
        logger.info(f"linear variant against step 7: {result['reproduction_of_step7']}")
        if max(result["reproduction_of_step7"].values()) > 1e-5:
            raise ValueError("the linear variant does not reproduce step 7")
    with open(results / f"step26_count_adjustment_sensitivity{args.tag}.json", "w") as fh:
        json.dump(result, fh, indent=1)
    write_summary(result, results / f"step26_summary{args.tag}.txt")
    logger.info("step26 complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
