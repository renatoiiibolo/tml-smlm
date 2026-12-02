#!/usr/bin/env python3
"""Effect-size trajectories of the baseline return: how far the irradiated nuclei of each timepoint lie from the sham.

Supports: Section III D; Supplemental Material S2.

The Holm survivors of steps 7B, 26 and 28 reduce a trajectory to a list of timepoints that pass a threshold, and
with 1,999 permutations most p-values sit at the floor, so that the lists cannot tell a large departure from a small
one. This step reports the departure itself. The effect at a timepoint is the energy statistic (the bias-corrected
energy distance, 2 E|X - Y| - E|X - X'| - E|Y - Y'|, with the within-group means over distinct nuclei) between the
irradiated nuclei of that timepoint and the unirradiated ones, in the unit of the Wasserstein distance. It is computed
on the matrix averaged over the published draw and the replicate draws of step 28, after the declared linear
adjustment for the localization count (the matrix of step 7), which is the matrix the paper tests. The raw matrix and
the capped adjustment of step 26c are computed beside it. The interval is a bootstrap over nuclei (irradiated nuclei
of a timepoint and sham resampled with replacement; a pair of copies of one nucleus is left out of the within-group
means); the sham is resampled once per replicate and shared by the timepoints, so that the trajectory keeps its
dependence. The single draws give the range due to the subsample. A permutation null gives the scale (the standard
deviation of the statistic when the labels carry no information) and a z-value.

Contrasts between the cancer and the normal line (rules fixed in the project documentation, "Step 28e", before this
script was written; the motivating pattern was seen in the output of step 28d, so the rules are not blind and are
applied identically to every contrast): primary, the effect at the latest timepoint of the archive (24 h heavy-ion,
48 h photon), cancer minus normal, for each marker (four contrasts); secondary, the median effect over the timepoints
of the stratum (a median, because one timepoint can be extreme: the 0.16 h point of Hahn gamma-H2AX has 410 points
in the irradiated and 2,000 in the unirradiated nuclei). A contrast is supported when the 95% bootstrap interval of the difference excludes zero. The lines
have independent nuclei and independent shams, so their bootstraps are independent.

Run from the project directory, after steps 26 and 28, with OMP_NUM_THREADS=1:
    python step28e_effect_size_trajectories.py --project-dir . --draws 101 102 103
    python step28e_effect_size_trajectories.py --n-boot 50 --n-perm 49 --out-dir results/step28e_trial

Outputs: results/step28e_effect_size_trajectories.json and results/step28e_summary.txt.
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
import step26c_capped_count_adjustment as s26c
from step28d_bagged_estimates import STRATA, energy_statistic, load_matrix, sources, stratum_rows
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_BOOT = 1000
N_PERM = 499
MATRICES = ("declared", "raw", "capped")
LATEST = {"kuentzelmann": "24h", "hahn": "48h"}
PAIRS = {"kuentzelmann": ("U87", "NHDF"), "hahn": ("MCF7", "HGF")}


def key_of(t: str) -> float:
    return float(t.rstrip("h"))


def energy_distinct(R: np.ndarray, ia: np.ndarray, ib: np.ndarray) -> float:
    """Energy statistic for index arrays that may repeat a nucleus; pairs of copies of one nucleus are left out."""
    ab = R[np.ix_(ia, ib)].mean()

    def within(idx):
        block = R[np.ix_(idx, idx)]
        distinct = idx[:, None] != idx[None, :]
        return block[distinct].mean()

    return float(2 * ab - within(ia) - within(ib))


def matrix_variants(D: np.ndarray, count: np.ndarray) -> dict:
    return {"declared": s26.adjust(D, count, "linear"), "raw": D, "capped": s26c.adjust(D, count, "capped")}


def stratum_result(stratum, project, features, srcs, n_boot, n_perm, rng) -> dict:
    rows = stratum_rows(features, stratum)
    count = rows["n_localisations"].to_numpy(float)
    control = rows["is_control"].to_numpy()
    tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
    ic = np.where(control)[0]
    timepoints = sorted((t for t in set(tp[~control]) if ((tp == t) & ~control).sum() >= MIN_PER_GROUP_TEST), key=key_of)
    mats = {n: load_matrix(s["matrices"], stratum, rows) for n, s in srcs.items()}
    averaged = matrix_variants(np.mean(list(mats.values()), axis=0), count)
    singles = {n: matrix_variants(D, count) for n, D in mats.items()}
    groups = {t: np.where((tp == t) & ~control)[0] for t in timepoints}
    out = {"nuclei": int(len(rows)), "sham": int(len(ic)), "timepoints": {}}
    boot = {v: {t: np.empty(n_boot) for t in timepoints} for v in MATRICES}
    for k in range(n_boot):
        sham = rng.choice(ic, size=len(ic), replace=True)
        for t in timepoints:
            ig = rng.choice(groups[t], size=len(groups[t]), replace=True)
            for v in MATRICES:
                boot[v][t][k] = energy_distinct(averaged[v], ig, sham)
    for t in timepoints:
        ig = groups[t]
        entry = {"n_irradiated": int(len(ig))}
        for v in MATRICES:
            est = energy_statistic(averaged[v], ig, ic)
            lo, hi = np.percentile(boot[v][t], [2.5, 97.5])
            entry[v] = {
                "effect": round(est, 2),
                "interval": [round(float(lo), 2), round(float(hi), 2)],
                "draws": {n: round(energy_statistic(m[v], ig, ic), 2) for n, m in singles.items()},
            }
        pooled = np.concatenate([ig, ic])
        null = np.empty(n_perm)
        for k in range(n_perm):
            perm = rng.permutation(pooled)
            null[k] = energy_statistic(averaged["declared"], perm[: len(ig)], perm[len(ig):])
        entry["null_sd_declared"] = round(float(null.std()), 2)
        entry["z_declared"] = round(entry["declared"]["effect"] / float(null.std()), 2)
        out["timepoints"][t] = entry
    out["_boot"] = {v: {t: boot[v][t].tolist() for t in timepoints} for v in MATRICES}
    return out


def contrasts(result: dict) -> dict:
    out = {}
    for source, (cancer, normal) in PAIRS.items():
        for marker in sorted({m for (s, _, m) in STRATA if s == source}):
            a, b = result[f"{source}/{cancer}/{marker}"], result[f"{source}/{normal}/{marker}"]
            entry = {}
            for v in MATRICES:
                latest = LATEST[source]
                if latest not in a["timepoints"] or latest not in b["timepoints"]:
                    continue
                diff = np.array(a["_boot"][v][latest]) - np.array(b["_boot"][v][latest])
                est = a["timepoints"][latest][v]["effect"] - b["timepoints"][latest][v]["effect"]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                med_a = np.median([np.array(a["_boot"][v][t]) for t in a["timepoints"]], axis=0)
                med_b = np.median([np.array(b["_boot"][v][t]) for t in b["timepoints"]], axis=0)
                est_median = np.median([a["timepoints"][t][v]["effect"] for t in a["timepoints"]]) - np.median(
                    [b["timepoints"][t][v]["effect"] for t in b["timepoints"]]
                )
                lo_m, hi_m = np.percentile(med_a - med_b, [2.5, 97.5])
                entry[v] = {
                    "latest_timepoint": latest,
                    "primary_difference": round(float(est), 2),
                    "primary_interval": [round(float(lo), 2), round(float(hi), 2)],
                    "primary_supported": bool(lo > 0 or hi < 0),
                    "median_difference": round(float(est_median), 2),
                    "median_interval": [round(float(lo_m), 2), round(float(hi_m), 2)],
                    "median_supported": bool(lo_m > 0 or hi_m < 0),
                }
            out[f"{source}/{marker}"] = {"cancer": cancer, "normal": normal, "variants": entry}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--draws", nargs="*", type=int, default=[101, 102, 103])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    args = ap.parse_args()
    out_dir = args.out_dir or args.project_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.project_dir / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(args.project_dir, args.draws)
    rng = np.random.default_rng(20261129)
    started, result = time.time(), {}
    for stratum in STRATA:
        key = "/".join(stratum)
        result[key] = stratum_result(stratum, args.project_dir, features, srcs, args.n_boot, args.n_perm, rng)
        logger.info(f"  {key}: {len(result[key]['timepoints'])} timepoints ({time.time() - started:.0f} s)")
    cont = contrasts(result)
    for r in result.values():
        r.pop("_boot")
    payload = {"draws": ["published"] + [str(d) for d in args.draws], "n_boot": args.n_boot, "n_perm": args.n_perm, "strata": result, "contrasts": cont}
    (out_dir / "step28e_effect_size_trajectories.json").write_text(json.dumps(payload, indent=1))
    lines = ["step28e_effect_size_trajectories: energy statistic of each timepoint against the sham",
             "=" * 78, "",
             "Effect in W2 units on the draw-averaged matrix after the declared linear count adjustment; 95% bootstrap interval over nuclei;",
             "range over the single draws in brackets; z = effect / SD of the permutation null.", ""]
    for key, r in result.items():
        lines.append(f"{key} (nuclei {r['nuclei']}, sham {r['sham']})")
        for t, e in r["timepoints"].items():
            d = list(e["declared"]["draws"].values())
            lines.append(
                f"   {t:>6s}  n {e['n_irradiated']:3d}  declared {e['declared']['effect']:8.1f} {e['declared']['interval']}  draws [{min(d):.0f}, {max(d):.0f}]  z {e['z_declared']:6.1f}"
                f"   raw {e['raw']['effect']:8.1f}   capped {e['capped']['effect']:8.1f}"
            )
        lines.append("")
    lines.append("Contrasts, cancer minus normal line (primary: latest timepoint; secondary: median over timepoints); supported if the interval excludes zero")
    for key, c in cont.items():
        for v, e in c["variants"].items():
            lines.append(
                f"   {key} ({c['cancer']} minus {c['normal']}), {v}: {e['latest_timepoint']} {e['primary_difference']:8.1f} {e['primary_interval']} "
                f"{'supported' if e['primary_supported'] else 'not supported'}; median {e['median_difference']:8.1f} {e['median_interval']} {'supported' if e['median_supported'] else 'not supported'}"
            )
    (out_dir / "step28e_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("wrote step28e_effect_size_trajectories.json and step28e_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
