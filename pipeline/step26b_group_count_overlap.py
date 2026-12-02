#!/usr/bin/env python3
"""How closely a count difference follows the grouping of a distance matrix (View 3, tiers T1, T3 and T4a).

Supports: Appendix A; Supplemental Material S4.

An adjustment for the localization count removes the part of a distance that the count difference explains. Where
the groups that a test compares differ strongly in count, the count difference of a pair also tells whether the two
nuclei belong to the same group, and an adjustment for it removes part of the group contrast along with the count.
For every matrix cached by step 26 this step computes the area under the ROC curve (AUC) of each count difference
(|c_i - c_j|, |log c_i - log c_j|, |sqrt c_i - sqrt c_j|) for telling the pairs that cross the two groups from the
pairs inside one group: 0.5 means that the count difference carries no information on membership, 1 that it
coincides with it. The groups are the two cell types for the population-shape matrices (7A) and the irradiated and
the unirradiated nuclei for the baseline-return matrices (7B).

Run from the project directory, after step 26:
    python step26b_group_count_overlap.py --project-dir . --results-dir results

Outputs: results/step26b_group_count_overlap.json and results/step26b_summary.txt.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KEY_COLUMNS = ["source", "cell_type", "marker", "condition", "replicate"]
TRANSFORMS = {
    "linear": lambda c: c,
    "log": lambda c: np.log(np.maximum(c, 1.0)),
    "sqrt": lambda c: np.sqrt(c),
}


def overlap(counts: np.ndarray, member: np.ndarray) -> dict:
    iu = np.triu_indices(len(counts), k=1)
    crosses = (member[iu[0]] != member[iu[1]]).astype(int)
    out = {"n": int(len(counts)), "share_of_pairs_crossing": round(float(crosses.mean()), 3)}
    for name, f in TRANSFORMS.items():
        t = f(counts)
        out[f"auc_{name}"] = round(float(roc_auc_score(crosses, np.abs(t[iu[0]] - t[iu[1]]))), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    features = pd.read_csv(args.project_dir / "data/feature_matrix.csv", dtype={"replicate": str})
    cache = args.results_dir / "step26_matrices"
    result = {}
    for path in sorted(cache.glob("*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        nuclei = pd.read_csv(path, dtype=str).merge(features, on=KEY_COLUMNS, how="left")
        counts = nuclei["n_localisations"].to_numpy(dtype=float)
        if slug.startswith("A_"):
            member = (nuclei["cell_type"] == sorted(nuclei["cell_type"].unique())[0]).to_numpy()
            grouping = "cell type"
        else:
            member = nuclei["is_control"].to_numpy(dtype=bool)
            grouping = "irradiated against unirradiated"
        medians = {
            "median_count_first_group": float(np.median(counts[member])),
            "median_count_second_group": float(np.median(counts[~member])),
        }
        first = "unirradiated" if slug.startswith("B_") else sorted(nuclei["cell_type"].unique())[0]
        result[slug] = {"grouping": grouping, "first_group": first, **medians, **overlap(counts, member)}
    with open(args.results_dir / "step26b_group_count_overlap.json", "w") as fh:
        json.dump(result, fh, indent=1)
    lines = ["step26b_group_count_overlap: summary", "=" * 70, ""]
    for slug, r in result.items():
        lines.append(
            f"{slug} ({r['grouping']}, n={r['n']}): AUC of |dc| {r['auc_linear']}, of |dlog c| {r['auc_log']}, "
            f"of |dsqrt c| {r['auc_sqrt']}; median count {r['median_count_first_group']:.0f} in {r['first_group']} "
            f"and {r['median_count_second_group']:.0f} in the other group"
        )
    (args.results_dir / "step26b_summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
