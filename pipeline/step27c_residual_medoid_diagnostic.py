#!/usr/bin/env python3
"""Where does the power of the linear count adjustment go? A diagnostic on the simulated nuclei of step 27.

Supports: Appendix A; Supplemental Material S4.

Step 27 shows that the medoid test of step 7, run on the matrix of distances after the linear regression on
|c_i - c_j|, loses most of its power when the groups differ in shape and not in count (0.27 against 0.81 without
the adjustment), and is protected against a count difference. The test has two parts that the adjustment touches:
the matrix in which the medoids are chosen (the medoid minimizes the sum of squared entries of its row) and the
matrix in which the distance between the two medoids is read. This step separates them on the same simulated
studies (same seeds and process as step 27), with four variants:

  A  medoids chosen on the raw matrix, distance read on the raw matrix (no adjustment)
  B  medoids chosen on the residual matrix, distance read on the residual matrix (step 7)
  C  medoids chosen on the raw matrix, distance read on the residual matrix
  D  medoids chosen on the residual matrix, distance read on the raw matrix

Labels are permuted over the pooled set (no strata). Scenarios: shape_equal (power without a count difference),
count_null and straddle_null (size under a count difference). One study is 50 nuclei per group.

Run from the project directory, with OMP_NUM_THREADS=1:
    python step27c_residual_medoid_diagnostic.py --project-dir . --studies 100 --n-jobs 3

Outputs: results/step27c_residual_medoid_diagnostic.json and results/step27c_summary.txt.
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
from wasserstein_utils import medoid_index, pairwise_distance_matrix

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

SCENARIOS = ("shape_equal", "count_null", "straddle_null")
VARIANTS = {"A_raw_raw": ("raw", "raw"), "B_res_res": ("res", "res"), "C_medoid_raw_read_res": ("raw", "res"), "D_medoid_res_read_raw": ("res", "raw")}


def one_study(scenario: str, study: int, n_per_group: int, n_perm: int) -> dict:
    spec = s27.SCENARIOS[scenario]
    rng = np.random.default_rng(s27.stable_seed("step27", scenario, study))
    diagrams, counts, label = [], [], []
    for g in (0, 1):
        side = s27.WINDOW_NM * spec["side"][g]
        for _ in range(n_per_group):
            c = int(max(30, round(spec["median"][g] * np.exp(rng.normal(0, s27.COUNT_LOG_SD)))))
            diagrams.append(s27.diagram_of(s27.draw_points(rng, min(c, s27.CAP), spec["share"][g], side), side))
            counts.append(c)
            label.append(g)
    count, label = np.array(counts, float), np.array(label)
    matrices = {"raw": pairwise_distance_matrix(diagrams, n_jobs=1)}
    matrices["res"] = s26.adjust(matrices["raw"], count, "linear")
    idx_a, idx_b = np.where(label == 0)[0], np.where(label == 1)[0]
    pooled = np.concatenate([idx_a, idx_b])

    def read(a, b, where):
        choose, show = matrices[where[0]], matrices[where[1]]
        return show[medoid_index(choose, a), medoid_index(choose, b)]

    shuffle = np.random.default_rng(0)
    perms = [shuffle.permutation(pooled) for _ in range(n_perm)]
    p = {}
    for name, where in VARIANTS.items():
        observed = read(idx_a, idx_b, where)
        exceed = sum(read(q[: len(idx_a)], q[len(idx_a):], where) >= observed for q in perms)
        p[name] = float((exceed + 1) / (n_perm + 1))
    return {"scenario": scenario, "study": study, "p": p}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--studies", type=int, default=100)
    ap.add_argument("--n-per-group", type=int, default=50)
    ap.add_argument("--n-perm", type=int, default=199)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    out_dir = args.project_dir / "results"
    out_dir.mkdir(exist_ok=True)
    started, summary = time.time(), {}
    for scenario in SCENARIOS:
        rows = Parallel(n_jobs=args.n_jobs, backend="loky")(
            delayed(one_study)(scenario, k, args.n_per_group, args.n_perm) for k in range(args.studies)
        )
        entry = {}
        for name in VARIANTS:
            rate = float(np.mean([r["p"][name] < 0.05 for r in rows]))
            entry[name] = {"rejection": round(rate, 3), "mc_se": round(float(np.sqrt(rate * (1 - rate) / len(rows))), 3)}
        summary[scenario] = {"studies": len(rows), "variants": entry}
        logger.info(f"  {scenario}: {entry} ({time.time() - started:.0f} s)")
    (out_dir / "step27c_residual_medoid_diagnostic.json").write_text(json.dumps(summary, indent=1))
    lines = ["step27c_residual_medoid_diagnostic: rejection rate at p < 0.05 (Monte Carlo SE in brackets)", "=" * 78, ""]
    lines.append(f"{'scenario':16s}{'studies':>8s}  " + "".join(f"{v:>26s}" for v in VARIANTS))
    for scenario, e in summary.items():
        lines.append(f"{scenario:16s}{e['studies']:>8d}  " + "".join(f"{str(e['variants'][v]['rejection']) + ' (' + str(e['variants'][v]['mc_se']) + ')':>26s}" for v in VARIANTS))
    (out_dir / "step27c_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("wrote step27c_residual_medoid_diagnostic.json and step27c_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
