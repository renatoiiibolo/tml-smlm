#!/usr/bin/env python3
"""What the distances of capped clouds follow: the nuclear area, and the tests adjusted for it (View 3).

Supports: Appendix A; Supplemental Material S4.

At the cap every nucleus enters its diagram with the same number of points, so a distance between two diagrams
cannot follow the number of points, and the length that the diagram reads is the point spacing, sqrt(A / m), which
at a common m follows the nuclear area A. For the matrices cached by step 26 this step first reports, among the
nuclei at the cap (n_localisations of at least 2,000), the rank correlation of the pairwise distances with the
difference in the localization count (the covariate of step 7) and with the differences in the area and in its
square root. It then repeats the tests of steps 7A and 7B with three adjustments of the matrix: linear in
|A_i - A_j|, linear in |sqrt A_i - sqrt A_j|, and linear in |c_i - c_j| together with |sqrt A_i - sqrt A_j|. The area
is the masked area of the nucleus (step 20). Nuclear area carries biology, and these runs are a sensitivity analysis
of the calls of step 7, never a replacement for them.

Run from the project directory, after step 26:
    python step26d_area_adjustment_sensitivity.py --project-dir . --results-dir results

Outputs: results/step26d_area_adjustment_sensitivity.json and results/step26d_summary.txt.
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import step26_count_adjustment_sensitivity as s26
from wasserstein_utils import permutation_group_test_wasserstein
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label, correct_pvalue_floor

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

CAP = 2000
VARIANTS = ("area", "sqrt_area", "count_and_sqrt_area")


def adjust(D: np.ndarray, count: np.ndarray, area: np.ndarray, variant: str) -> np.ndarray:
    iu = np.triu_indices(len(count), k=1)
    d_area = np.abs(area[iu[0]] - area[iu[1]])
    d_sqrt = np.abs(np.sqrt(area[iu[0]]) - np.sqrt(area[iu[1]]))
    d_count = np.abs(count[iu[0]] - count[iu[1]])
    columns = {"area": [d_area], "sqrt_area": [d_sqrt], "count_and_sqrt_area": [d_count, d_sqrt]}[variant]
    design = np.column_stack([np.ones(len(d_area))] + columns)
    beta, *_ = np.linalg.lstsq(design, D[iu], rcond=None)
    out = np.zeros_like(D)
    out[iu] = D[iu] - design @ beta
    out[(iu[1], iu[0])] = out[iu]
    return out


def at_cap_correlations(D, count, area) -> dict:
    keep = np.where(count >= CAP)[0]
    if len(keep) < 30:
        return {"n_at_cap": int(len(keep))}
    iu = np.triu_indices(len(keep), k=1)
    d = D[np.ix_(keep, keep)][iu]

    def rho(x):
        return round(float(spearmanr(d, np.abs(x[keep][iu[0]] - x[keep][iu[1]]))[0]), 3)

    return {
        "n_at_cap": int(len(keep)),
        "count": rho(count),
        "log_count": rho(np.log(count)),
        "area": rho(area),
        "sqrt_area": rho(np.sqrt(area)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    project, results = args.project_dir, args.results_dir
    df = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    areas = pd.read_csv(results / "step20_masked_area.csv")
    manifest = manifest.merge(areas, on="nucleus_file", how="left")[s26.KEY_COLUMNS + ["masked_area_nm2"]]
    cache = results / "step26_matrices"
    result = {"A": {}, "B": {}}
    for path in sorted(cache.glob("*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        nuclei = pd.read_csv(path, dtype=str).merge(df[s26.KEY_COLUMNS + ["n_localisations"]], on=s26.KEY_COLUMNS, how="left")
        nuclei = nuclei.merge(manifest, on=s26.KEY_COLUMNS, how="left")
        meta = nuclei.merge(df[s26.KEY_COLUMNS + ["timepoint_h", "is_control"]], on=s26.KEY_COLUMNS, how="left")
        D = np.load(cache / f"{slug}.npy")
        count = nuclei["n_localisations"].to_numpy(dtype=float)
        area = nuclei["masked_area_nm2"].to_numpy(dtype=float)
        tp = meta["timepoint_h"].apply(_tp_label).to_numpy()
        entry = {"at_cap_rank_correlation": at_cap_correlations(D, count, area), "variants": {}}
        if slug.startswith("A_"):
            section, label = "A", slug[2:].replace("_", "/", 1)
            labels = nuclei["cell_type"].to_numpy()
            ct = sorted(set(labels))
            for v in VARIANTS:
                R = adjust(D, count, area, v)
                t1 = permutation_group_test_wasserstein(R, labels, ct[0], ct[1], "medoid_distance", s26.N_PERM, rng_seed=0)
                t3 = {}
                for t in sorted(set(tp)):
                    a, b = np.where((tp == t) & (labels == ct[0]))[0], np.where((tp == t) & (labels == ct[1]))[0]
                    if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                        t3[t] = s26.permutation_p(R, a, b, s26.N_PERM)
                entry["variants"][v] = {"t1_p": correct_pvalue_floor(t1["p_value"], s26.N_PERM), "t3": t3}
        else:
            section = "B"
            parts = slug[2:].split("_", 1)
            label = f"{parts[0]}/{parts[1].replace('_', '/', 1)}"
            is_ctrl = meta["is_control"].to_numpy(dtype=bool)
            idx_ctrl = np.where(is_ctrl)[0]
            timepoints = [t for t in sorted(set(tp[~is_ctrl])) if ((tp == t) & ~is_ctrl).sum() >= MIN_PER_GROUP_TEST]
            for v in VARIANTS:
                R = adjust(D, count, area, v)
                tests = {t: s26.permutation_p(R, np.where((tp == t) & ~is_ctrl)[0], idx_ctrl, s26.N_PERM) for t in timepoints}
                entry["variants"][v] = {
                    "tests": tests,
                    "holm_survivors": s26.holm_survivors({t: x["p"] for t, x in tests.items()}),
                }
        result[section][label] = entry
        logger.info(f"  {section} {label}: {entry['at_cap_rank_correlation']}")
    with open(results / "step26d_area_adjustment_sensitivity.json", "w") as fh:
        json.dump(result, fh, indent=1)
    lines = ["step26d_area_adjustment_sensitivity: summary", "=" * 70, ""]
    lines.append("Rank correlation of the distances with the difference in count, log count, area and sqrt area, at the cap")
    for section in ("A", "B"):
        for label, r in result[section].items():
            lines.append(f"  {section} {label}: {r['at_cap_rank_correlation']}")
    lines += ["", "Section A: T1 p and timepoints with p < 0.05, by adjustment"]
    for label, r in result["A"].items():
        for v in VARIANTS:
            sig = [t for t, x in r["variants"][v]["t3"].items() if x["p"] < 0.05]
            lines.append(f"  {label} {v}: T1 p {r['variants'][v]['t1_p']:.4g}; T3 {sig}")
    lines += ["", "Section B: timepoints surviving Holm correction, by adjustment"]
    for label, r in result["B"].items():
        for v in VARIANTS:
            lines.append(f"  {label} {v}: {r['variants'][v]['holm_survivors']}")
    (results / "step26d_summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
