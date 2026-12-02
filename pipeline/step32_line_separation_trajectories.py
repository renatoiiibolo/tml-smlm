#!/usr/bin/env python3
"""Separation of the cancer and the normal line at each timepoint: the energy statistic with a refit bootstrap interval.

Supports: Section III B; Figure 4; Appendix A.

Step 28f gives the departure of each line from its own control with an interval in which the count removal is refit in every resample. This step
does the same for the two-line comparison of View 3 (section A of steps 7, 26 and 27e): at each timepoint the energy statistic, in the unit of the
Wasserstein distance (nm), between the nuclei of the two lines, on the cached matrix of the published draw that holds both lines at every
timepoint of one archive and marker, after the declared linear removal of the localization count (fitted on that matrix), raw, capped and with
the removal fitted on the compared pair only. The statistic is the bias-corrected one of step 28e, so that it is the quantity whose
permutation tests are in steps 27e and 27g; the point estimates are those of step 27e (asserted).

Design (the rules of step 28f, applied to the two-line comparison). Every group of the matrix (a line at a timepoint) is resampled with
replacement within itself; the removal is refit on the distinct pairs of the resampled matrix (a pair of copies of one nucleus is left out of the
fit and of the within-group means); 1,000 resamples; 95% percentile interval. The percentile interval of an energy statistic is calibrated where the
statistic is clearly positive and has no calibrated rate near zero (step 27f), so an interval that includes zero is not read as the absence of a
separation; the tests of steps 27e and 27g decide that, and the figure marks them.

Run from the project directory, after steps 26, 27e and 28f, with OMP_NUM_THREADS=1:
    python step32_line_separation_trajectories.py --project-dir .
    python step32_line_separation_trajectories.py --n-boot 50 --out-dir results/step32_trial

Outputs: results/step32_line_separation_trajectories.json and results/step32_summary.txt.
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
from step28d_bagged_estimates import energy_statistic
from step28e_effect_size_trajectories import N_BOOT, key_of, matrix_variants
from step28f_refit_bootstrap_intervals import energy_block, residual_matrix
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

MATRICES = ("declared", "raw", "capped", "pair")


def stratum_result(slug, label, features, cache, n_boot, rng, previous) -> dict:
    nuclei = pd.read_csv(cache / f"{slug}_nuclei.csv", dtype=str).merge(features, on=s26.KEY_COLUMNS, how="left")
    D = np.load(cache / f"{slug}.npy")
    count = nuclei["n_localisations"].to_numpy(float)
    lines = nuclei["cell_type"].to_numpy()
    tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
    ct = sorted(set(lines))
    groups = {(c, t): np.where((lines == c) & (tp == t))[0] for c in ct for t in set(tp)}
    groups = {k: v for k, v in groups.items() if len(v)}
    timepoints = sorted((t for t in set(tp) if all(len(groups.get((c, t), [])) >= MIN_PER_GROUP_TEST for c in ct)), key=key_of)
    fixed = matrix_variants(D, count)
    keys = sorted(groups)
    point = {}
    for t in timepoints:
        a, b = groups[(ct[0], t)], groups[(ct[1], t)]
        ids = np.concatenate([a, b])
        pair_R = residual_matrix(D[np.ix_(ids, ids)], count, ids, "linear")
        point[t] = {**{v: energy_statistic(fixed[v], a, b) for v in ("declared", "raw", "capped")},
                    "pair": energy_statistic(pair_R, np.arange(len(a)), np.arange(len(a), len(ids)))}
        for v in ("declared", "raw"):
            published = previous["A"][label]["tests"][t][v]["observed"]
            assert abs(round(point[t][v], 2) - published) < 0.011, f"{label} {t} {v}: {point[t][v]} against {published} of step 27e"
    boot = {v: {t: np.empty(n_boot) for t in timepoints} for v in MATRICES}
    for k in range(n_boot):
        samples = {key: rng.choice(idx, size=len(idx), replace=True) for key, idx in groups.items()}
        ids = np.concatenate([samples[key] for key in keys])
        starts, cur = {}, 0
        for key in keys:
            starts[key] = (cur, cur + len(samples[key]))
            cur += len(samples[key])
        sub = D[np.ix_(ids, ids)]
        distinct = ids[:, None] != ids[None, :]
        resampled = {"declared": residual_matrix(sub, count, ids, "linear"), "raw": sub, "capped": residual_matrix(sub, count, ids, "capped")}
        for t in timepoints:
            a_block, b_block = slice(*starts[(ct[0], t)]), slice(*starts[(ct[1], t)])
            for v in ("declared", "raw", "capped"):
                boot[v][t][k] = energy_block(resampled[v], a_block, b_block, distinct)
            pair_ids = np.concatenate([samples[(ct[0], t)], samples[(ct[1], t)]])
            pair_R = residual_matrix(D[np.ix_(pair_ids, pair_ids)], count, pair_ids, "linear")
            n_a = len(samples[(ct[0], t)])
            boot["pair"][t][k] = energy_block(pair_R, slice(0, n_a), slice(n_a, len(pair_ids)), pair_ids[:, None] != pair_ids[None, :])
    out = {"lines": ct, "nuclei": int(len(nuclei)), "timepoints": {}}
    for t in timepoints:
        entry = {"n_first": int(len(groups[(ct[0], t)])), "n_second": int(len(groups[(ct[1], t)]))}
        for v in MATRICES:
            lo, hi = np.percentile(boot[v][t], [2.5, 97.5])
            entry[v] = {"effect": round(point[t][v], 2), "interval": [round(float(lo), 2), round(float(hi), 2)], "bootstrap_sd": round(float(boot[v][t].std(ddof=1)), 2)}
        out["timepoints"][t] = entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    args = ap.parse_args()
    out_dir = args.out_dir or args.project_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.project_dir / "data/feature_matrix.csv", dtype={"replicate": str})
    cache = args.project_dir / "results/step26_matrices"
    previous = json.loads((args.project_dir / "results/step27e_area_stratified_energy.json").read_text())
    rng = np.random.default_rng(20261130)
    started, result = time.time(), {}
    for path in sorted(cache.glob("A_*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        label = slug[2:].replace("_", "/", 1)
        result[label] = stratum_result(slug, label, features, cache, args.n_boot, rng, previous)
        logger.info(f"  {label}: {len(result[label]['timepoints'])} timepoints ({time.time() - started:.0f} s)")
    payload = {"n_boot": args.n_boot, "strata": result}
    (out_dir / "step32_line_separation_trajectories.json").write_text(json.dumps(payload, indent=1))
    lines = ["step32_line_separation_trajectories: separation of the two lines at each timepoint, interval with the count removal refit", "=" * 100, "",
             "Energy statistic in W2 units between the nuclei of the two lines at a timepoint, on the cached matrix of the published draw; 95% percentile bootstrap over",
             "nuclei, every group resampled and the removal refit; pair = removal fitted on the two compared groups only.", ""]
    for label, r in result.items():
        lines.append(f"{label} ({r['lines'][0]} against {r['lines'][1]}; nuclei {r['nuclei']})")
        for t, e in r["timepoints"].items():
            lines.append(f"   {t:>6s}  n {e['n_first']:3d}/{e['n_second']:3d}  declared {e['declared']['effect']:8.1f} {e['declared']['interval']}   raw {e['raw']['effect']:8.1f} {e['raw']['interval']}"
                         f"   capped {e['capped']['effect']:8.1f}   pair {e['pair']['effect']:8.1f} {e['pair']['interval']}")
        lines.append("")
    (out_dir / "step32_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("wrote step32_line_separation_trajectories.json and step32_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
