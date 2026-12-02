#!/usr/bin/env python3
"""The count that enters a diagram: adjusting the Wasserstein tests for the number of points of the capped cloud.

Supports: Appendix A; Supplemental Material S4.

Steps 7 and 26 adjust a distance matrix for the number of localizations of the nuclei, n_localisations. The diagram
of a nucleus is built from the capped cloud, however, and a nucleus with more localizations than the cap enters with
exactly the cap, 2,000 points: of two nuclei above the cap, both have 2,000 points whatever their localization
counts. The number of points that enters the filtration is therefore min(n_localisations, 2,000). This step repeats
the tests of steps 7A and 7B on the matrices cached by step 26 with two adjustments on that number: linear in
|m_i - m_j| and linear in |log m_i - log m_j|, with m = min(n_localisations, 2,000), and without any adjustment on
the nuclei at the cap alone (m = 2,000 for all of them, so that no count remains to adjust for). It also reports, for every
matrix, how far the two groups of a test overlap in m (the share of the nuclei of each group that lie inside the
range of the other) and the AUC of the difference in m for telling pairs that cross the groups from pairs inside
one. A group contrast that the number of points follows almost completely cannot be adjusted for it without
removing the contrast.

Run from the project directory, after step 26:
    python step26c_capped_count_adjustment.py --project-dir . --results-dir results

Outputs: results/step26c_capped_count_adjustment.json and results/step26c_summary.txt.
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import step26_count_adjustment_sensitivity as s26
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label, correct_pvalue_floor
from wasserstein_utils import permutation_group_test_wasserstein

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

CAP = 2000
VARIANTS = ("capped", "capped_log")
MIN_AT_CAP = MIN_PER_GROUP_TEST


def adjust(D: np.ndarray, count: np.ndarray, variant: str) -> np.ndarray:
    m = np.minimum(count, CAP)
    iu = np.triu_indices(len(m), k=1)
    if variant == "capped":
        x = np.abs(m[iu[0]] - m[iu[1]])
    else:
        x = np.abs(np.log(m[iu[0]]) - np.log(m[iu[1]]))
    design = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(design, D[iu], rcond=None)
    out = np.zeros_like(D)
    out[iu] = D[iu] - design @ beta
    out[(iu[1], iu[0])] = out[iu]
    return out


def support(m: np.ndarray, member: np.ndarray) -> dict:
    a, b = m[member], m[~member]
    inside = lambda x, ref: float(np.mean((x >= ref.min()) & (x <= ref.max())))  # noqa: E731
    iu = np.triu_indices(len(m), k=1)
    crosses = (member[iu[0]] != member[iu[1]]).astype(int)
    return {
        "median_points_first_group": float(np.median(a)),
        "median_points_second_group": float(np.median(b)),
        "share_first_inside_second_range": round(inside(a, b), 3),
        "share_second_inside_first_range": round(inside(b, a), 3),
        "auc_difference_in_points": round(float(roc_auc_score(crosses, np.abs(m[iu[0]] - m[iu[1]]))), 3),
        "auc_difference_in_log_points": round(float(roc_auc_score(crosses, np.abs(np.log(m[iu[0]]) - np.log(m[iu[1]])))), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    df = pd.read_csv(args.project_dir / "data/feature_matrix.csv", dtype={"replicate": str})
    cache = args.results_dir / "step26_matrices"
    result = {"A": {}, "B": {}}
    for path in sorted(cache.glob("*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        nuclei = pd.read_csv(path, dtype=str).merge(df, on=s26.KEY_COLUMNS, how="left")
        D = np.load(cache / f"{slug}.npy")
        count = nuclei["n_localisations"].to_numpy(dtype=float)
        tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
        if slug.startswith("A_"):
            section, label = "A", slug[2:].replace("_", "/", 1)
            cell_types = sorted(nuclei["cell_type"].unique())
            labels = nuclei["cell_type"].to_numpy()
            member = labels == cell_types[0]
            entry = {"support": support(np.minimum(count, CAP), member), "variants": {}}
            for v in VARIANTS:
                R = adjust(D, count, v)
                t1 = permutation_group_test_wasserstein(R, labels, cell_types[0], cell_types[1], "medoid_distance", s26.N_PERM, rng_seed=0)
                t3 = {}
                for t in sorted(set(tp)):
                    a, b = np.where((tp == t) & (labels == cell_types[0]))[0], np.where((tp == t) & (labels == cell_types[1]))[0]
                    if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                        t3[t] = s26.permutation_p(R, a, b, s26.N_PERM)
                entry["variants"][v] = {"t1_p": correct_pvalue_floor(t1["p_value"], s26.N_PERM), "t3": t3}
            keep = np.where(count >= CAP)[0]
            Dk, lk, tk = D[np.ix_(keep, keep)], labels[keep], tp[keep]
            if min((lk == c).sum() for c in cell_types) >= MIN_AT_CAP:
                t1 = permutation_group_test_wasserstein(Dk, lk, cell_types[0], cell_types[1], "medoid_distance", s26.N_PERM, rng_seed=0)
                t3 = {}
                for t in sorted(set(tk)):
                    a, b = np.where((tk == t) & (lk == cell_types[0]))[0], np.where((tk == t) & (lk == cell_types[1]))[0]
                    if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                        t3[t] = s26.permutation_p(Dk, a, b, s26.N_PERM)
                entry["variants"]["at_cap_only"] = {"n": int(len(keep)), "t1_p": correct_pvalue_floor(t1["p_value"], s26.N_PERM), "t3": t3}
        else:
            section = "B"
            label = slug[2:].split("_", 1)
            label = f"{label[0]}/{label[1].replace('_', '/', 1)}"
            is_ctrl = nuclei["is_control"].to_numpy(dtype=bool)
            idx_ctrl = np.where(is_ctrl)[0]
            timepoints = [t for t in sorted(set(tp[~is_ctrl])) if ((tp == t) & ~is_ctrl).sum() >= MIN_PER_GROUP_TEST]
            entry = {"support": support(np.minimum(count, CAP), is_ctrl), "variants": {}}
            for v in VARIANTS:
                R = adjust(D, count, v)
                tests = {t: s26.permutation_p(R, np.where((tp == t) & ~is_ctrl)[0], idx_ctrl, s26.N_PERM) for t in timepoints}
                entry["variants"][v] = {"tests": tests, "holm_survivors": s26.holm_survivors({t: x["p"] for t, x in tests.items()})}
            keep = np.where(count >= CAP)[0]
            ctrl_at_cap = np.intersect1d(keep, idx_ctrl)
            if len(ctrl_at_cap) >= MIN_AT_CAP:
                tests = {}
                for t in timepoints:
                    group = np.intersect1d(keep, np.where((tp == t) & ~is_ctrl)[0])
                    if len(group) >= MIN_PER_GROUP_TEST:
                        tests[t] = s26.permutation_p(D, group, ctrl_at_cap, s26.N_PERM)
                entry["variants"]["at_cap_only"] = {
                    "n_unirradiated_at_cap": int(len(ctrl_at_cap)),
                    "tests": tests,
                    "holm_survivors": s26.holm_survivors({t: x["p"] for t, x in tests.items()}) if tests else [],
                }
            else:
                entry["variants"]["at_cap_only"] = {"n_unirradiated_at_cap": int(len(ctrl_at_cap)), "not_testable": True}
        result[section][label] = entry
        logger.info(f"  {section} {label}: {entry['support']['auc_difference_in_points']}")
    with open(args.results_dir / "step26c_capped_count_adjustment.json", "w") as fh:
        json.dump(result, fh, indent=1)
    lines = ["step26c_capped_count_adjustment: summary", "=" * 70, ""]
    lines.append("Overlap of the two groups of a test in m = min(n_localisations, 2,000), and AUC of the difference in m")
    for section in ("A", "B"):
        for label, r in result[section].items():
            s = r["support"]
            lines.append(
                f"  {section} {label}: median m {s['median_points_first_group']:.0f} and {s['median_points_second_group']:.0f}; "
                f"inside the other range {s['share_first_inside_second_range']} and {s['share_second_inside_first_range']}; "
                f"AUC {s['auc_difference_in_points']} (log {s['auc_difference_in_log_points']})"
            )
    lines += ["", "Section A: T1 p, and timepoints with p < 0.05, under the two adjustments on m"]
    for label, r in result["A"].items():
        for v in r["variants"]:
            sig = [t for t, x in r["variants"][v]["t3"].items() if x["p"] < 0.05]
            lines.append(f"  {label} {v}: T1 p {r['variants'][v]['t1_p']:.4g}; T3 {sig}")
    lines += ["", "Section B: timepoints surviving Holm correction under the two adjustments on m"]
    for label, r in result["B"].items():
        for v in r["variants"]:
            x = r["variants"][v]
            lines.append(f"  {label} {v}: " + (f"not testable, {x['n_unirradiated_at_cap']} unirradiated nuclei at the cap" if x.get("not_testable") else f"{x['holm_survivors']}"))
    (args.results_dir / "step26c_summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
