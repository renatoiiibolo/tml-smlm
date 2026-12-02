#!/usr/bin/env python3
"""Selection of the smooth-lasso strength: how much of the cross-validated balanced accuracy does it supply?

Supports: Appendix A.

Step 6 chooses the regularization strength of the smooth lasso by the highest five-fold balanced accuracy on
the folds that also report it, and the permutations of step 6 hold that strength fixed. The reported value
is therefore a maximum over the strengths of the grid, which the permuted values do not share. This step
measures the size of that advantage for the panels read in the paper (the panels of step 11). It repeats the
fit in a nested scheme: on each outer training fold the strength is chosen by an inner five-fold cross-
validation, the model is refit with that strength on the whole training fold, and the held-out fold is
scored with the median-predictor rule of step 6. The nested balanced accuracy is averaged over the outer
folds and over three outer partitions.

A nested value carries no selection advantage, as a permuted value at a fixed strength does not, so its
distance from the permuted values of step 6 is a fair measure of the margin. The step reports it in permuted
standard deviations. It bounds the advantage and is not a nested permutation test, which would repeat the
selection inside every permuted draw.

Run from the project directory (the one holding data/, landscapes/ and results/):
    python step23_strength_selection_diagnostic.py --n-jobs 4

Outputs: results/step23_strength_selection.json and results/step23_summary.txt.
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import step6_sparse_localization as s6

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

OUTER_SEEDS = (1, 2, 3)
OUTER_FOLDS = 5


def outer_fold_ba(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    """Balanced accuracy of one outer fold with the strength chosen on the training fold alone."""
    lam = s6.fl_cv(X[train], y[train])["lam_min"]
    beta = s6._fl_fit(X[train], y[train].astype(float), lam)
    cutoff = float(np.median(X[train] @ beta))
    return float(balanced_accuracy_score(y[test], (X[test] @ beta >= cutoff).astype(int)))


def panel_inputs(label: str, step6: dict, features: pd.DataFrame, landscapes: Path):
    """Landscape matrix, class labels and the step 6 record of one panel."""
    record = next(r for r in step6 if r["label"] == label)
    X = np.load(landscapes / record["landscape_file"])["landscape"]
    sub = features[features["source"] == record["source"]]
    if record["marker"]:
        sub = sub[sub["marker"] == record["marker"]]
    cfg = s6.SOURCE_CFG[record["source"]]
    y = (sub[cfg["target"]] == cfg["pos"]).astype(int).to_numpy()
    if len(y) != X.shape[0]:
        raise ValueError(f"{label}: {len(y)} labels for {X.shape[0]} landscapes")
    return X, y, record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    project = args.project_dir

    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    with open(args.results_dir / "step6_fl_results.json") as fh:
        step6 = json.load(fh)
    with open(args.results_dir / "step11_temporal_position.json") as fh:
        labels = list(json.load(fh))

    inputs = {label: panel_inputs(label, step6, features, project / "landscapes") for label in labels}
    jobs = []
    for label, (X, y, _) in inputs.items():
        for seed in OUTER_SEEDS:
            folds = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y)
            jobs += [(label, seed, tr, te) for tr, te in folds]
    logger.info("Nested cross-validation of %d panels, %d outer fits", len(labels), len(jobs))
    scores = Parallel(n_jobs=args.n_jobs)(
        delayed(outer_fold_ba)(inputs[label][0], inputs[label][1], tr, te) for label, _, tr, te in jobs
    )

    result = {}
    for label, (X, y, record) in inputs.items():
        by_seed = {}
        for seed in OUTER_SEEDS:
            fold_scores = [v for (lab, sd, _, _), v in zip(jobs, scores) if lab == label and sd == seed]
            by_seed[seed] = float(np.mean(fold_scores))
        nested = float(np.mean(list(by_seed.values())))
        selected = record["fused_lasso"]["ba_at_lam_min"]
        null = record["permutation"]
        result[label] = {
            "n_nuclei": int(len(y)),
            "ba_selected_on_same_folds": selected,
            "ba_nested_by_outer_seed": by_seed,
            "ba_nested": nested,
            "selection_advantage": selected - nested,
            "permuted_mean": null["perm_mean_ba"],
            "permuted_sd": null["perm_sd_ba"],
            "nested_margin_in_permuted_sd": (nested - null["perm_mean_ba"]) / null["perm_sd_ba"],
            "n_permutations": null["n_permutations"],
            "permutations_reaching_selected": null["p_value"],
        }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    with open(args.results_dir / "step23_strength_selection.json", "w") as fh:
        json.dump(result, fh, indent=1)

    lines = ["STEP 23: selection of the smooth-lasso strength", "=" * 70, ""]
    for label, r in result.items():
        lines.append(
            f"{label} (n={r['n_nuclei']}): selected on the same folds {r['ba_selected_on_same_folds']:.3f}, "
            f"nested {r['ba_nested']:.3f} (advantage {r['selection_advantage']:.3f}); permuted mean "
            f"{r['permuted_mean']:.3f}, SD {r['permuted_sd']:.3f}; "
            f"nested value {r['nested_margin_in_permuted_sd']:.1f} permuted SD above the mean"
        )
    (args.results_dir / "step23_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("Wrote %s", args.results_dir / "step23_summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
