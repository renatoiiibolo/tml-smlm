#!/usr/bin/env python3
"""Intervals of the baseline-return departures with the count removal refit in every resample.

Supports: Section III D; Supplemental Material S4.

The departure of step 28e is an estimator with two parts: a linear removal of the localization count, fitted on the pairwise
distances of the stratum, and the energy statistic of the residual matrix between the irradiated nuclei of a timepoint and the
sham. The bootstrap of step 28e resamples the nuclei of the timepoint and the sham and keeps the fitted matrix fixed, so that the
uncertainty of the fit is left out. The coupling intervals of step 24 refit the residualization in every resample; this step does
the same for the departures (the same rule for every interval of the paper).

Design (rules fixed in the project documentation, "Steps 28f, 27g and the --n-bins option of 27e", before the run). In every
resample each group of the stratum (the sham and every timepoint, those with fewer than 20 nuclei included, because they enter the
fit) is resampled with replacement within itself; the removal is refit on the distinct pairs of the resampled stratum (a pair of
copies of one nucleus is left out of the fit, as it is left out of the within-group means); the energy statistic is the bias-corrected
one of step 28e. The sham is resampled once per replicate and shared by the timepoints, as in step 28e. Four matrices: declared (linear
in the localization count, fitted on the stratum, the matrix the paper tests), raw (nothing to refit), capped (linear in
min(count, 2,000), refit) and pair (the linear removal fitted on the compared pair only, the irradiated nuclei of the timepoint and
the sham, refit; a sensitivity that reports how far the size of the departure depends on the scope of the regression). Point estimates
are those of step 28e (asserted). Contrasts between the lines as in step 28e (the latest timepoint, and the median over the
timepoints), with independent resamples per line. The intervals of step 28e are carried beside the new ones.

Reading rule: the refit interval replaces the interval of step 28e wherever the paper quotes one; a change in whether an interval
excludes zero is reported in the text; a call stands in the sensitivity on the scope of the regression if it stands under both scopes.

Run from the project directory, after step 28e, with OMP_NUM_THREADS=1:
    python step28f_refit_bootstrap_intervals.py --project-dir . --draws 101 102 103
    python step28f_refit_bootstrap_intervals.py --n-boot 50 --out-dir results/step28f_trial

Outputs: results/step28f_refit_bootstrap_intervals.json and results/step28f_summary.txt.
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

from step26c_capped_count_adjustment import CAP
from step28d_bagged_estimates import STRATA, energy_statistic, load_matrix, sources, stratum_rows
from step28e_effect_size_trajectories import LATEST, N_BOOT, PAIRS, key_of, matrix_variants
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

MATRICES = ("declared", "raw", "capped", "pair")
FITTED = ("declared", "capped", "pair")


def residual_matrix(D: np.ndarray, count: np.ndarray, ids: np.ndarray, kind: str) -> np.ndarray:
    """Residuals of the pairwise distances after a linear fit on |count_i - count_j| over the distinct pairs of the index set."""
    c = count[ids] if kind == "linear" else np.minimum(count[ids], CAP)
    iu = np.triu_indices(len(ids), k=1)
    x = np.abs(c[iu[0]] - c[iu[1]])
    y = D[iu]
    keep = ids[iu[0]] != ids[iu[1]]
    xk, yk = x[keep], y[keep]
    slope = ((xk - xk.mean()) * (yk - yk.mean())).sum() / ((xk - xk.mean()) ** 2).sum()
    intercept = yk.mean() - slope * xk.mean()
    out = np.zeros_like(D)
    out[iu] = y - (intercept + slope * x)
    out[(iu[1], iu[0])] = out[iu]
    return out


def energy_block(R: np.ndarray, a: slice, b: slice, distinct: np.ndarray) -> float:
    """Energy statistic of two blocks of an index set that may repeat nuclei; pairs of copies of one nucleus are left out of the within means."""
    ab = R[a, b].mean()
    return float(2 * ab - R[a, a][distinct[a, a]].mean() - R[b, b][distinct[b, b]].mean())


def stratum_result(stratum, features, srcs, n_boot, rng, previous) -> dict:
    rows = stratum_rows(features, stratum)
    count = rows["n_localisations"].to_numpy(float)
    control = rows["is_control"].to_numpy()
    tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
    ic = np.where(control)[0]
    present = sorted(set(tp[~control]), key=key_of)
    timepoints = [t for t in present if ((tp == t) & ~control).sum() >= MIN_PER_GROUP_TEST]
    groups = {t: np.where((tp == t) & ~control)[0] for t in present}
    D = np.mean([load_matrix(s["matrices"], stratum, rows) for s in srcs.values()], axis=0)
    fixed = matrix_variants(D, count)
    out = {"nuclei": int(len(rows)), "sham": int(len(ic)), "timepoints": {}}
    # point estimates (the pair variant refits on the pair, so its point estimate is the fit on the pair itself)
    point = {}
    for t in timepoints:
        ig = groups[t]
        ids = np.concatenate([ig, ic])
        pair_R = residual_matrix(D[np.ix_(ids, ids)], count, ids, "linear")
        point[t] = {**{v: energy_statistic(fixed[v], ig, ic) for v in ("declared", "raw", "capped")},
                    "pair": energy_statistic(pair_R, np.arange(len(ig)), np.arange(len(ig), len(ids)))}
        for v in ("declared", "raw", "capped"):
            published = previous["strata"]["/".join(stratum)]["timepoints"][t][v]["effect"]
            assert abs(round(point[t][v], 2) - published) < 0.011, f"{stratum} {t} {v}: {point[t][v]} against {published} of step 28e"
    boot = {v: {t: np.empty(n_boot) for t in timepoints} for v in MATRICES}
    for k in range(n_boot):
        sham = rng.choice(ic, size=len(ic), replace=True)
        samples = {t: rng.choice(g, size=len(g), replace=True) for t, g in groups.items()}
        ids = np.concatenate([sham] + [samples[t] for t in present])
        n_sham = len(sham)
        starts, cur = {}, n_sham
        for t in present:
            starts[t] = (cur, cur + len(samples[t]))
            cur += len(samples[t])
        sub = D[np.ix_(ids, ids)]
        distinct = ids[:, None] != ids[None, :]
        resampled = {"declared": residual_matrix(sub, count, ids, "linear"), "raw": sub, "capped": residual_matrix(sub, count, ids, "capped")}
        sham_block = slice(0, n_sham)
        for t in timepoints:
            block = slice(*starts[t])
            for v in ("declared", "raw", "capped"):
                boot[v][t][k] = energy_block(resampled[v], block, sham_block, distinct)
            pair_ids = np.concatenate([samples[t], sham])
            pair_R = residual_matrix(D[np.ix_(pair_ids, pair_ids)], count, pair_ids, "linear")
            pair_distinct = pair_ids[:, None] != pair_ids[None, :]
            boot["pair"][t][k] = energy_block(pair_R, slice(0, len(samples[t])), slice(len(samples[t]), len(pair_ids)), pair_distinct)
    for t in timepoints:
        entry = {"n_irradiated": int(len(groups[t]))}
        for v in MATRICES:
            lo, hi = np.percentile(boot[v][t], [2.5, 97.5])
            entry[v] = {"effect": round(point[t][v], 2), "interval": [round(float(lo), 2), round(float(hi), 2)], "bootstrap_sd": round(float(boot[v][t].std(ddof=1)), 2)}
            if v in previous["strata"]["/".join(stratum)]["timepoints"][t]:
                old = previous["strata"]["/".join(stratum)]["timepoints"][t][v]["interval"]
                entry[v]["interval_step28e"] = old
                entry[v]["width_ratio_refit_over_28e"] = round(float((hi - lo) / (old[1] - old[0])), 3)
                entry[v]["call_changes"] = bool(((lo > 0) or (hi < 0)) != ((old[0] > 0) or (old[1] < 0)))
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
                est_median = np.median([a["timepoints"][t][v]["effect"] for t in a["timepoints"]]) - np.median([b["timepoints"][t][v]["effect"] for t in b["timepoints"]])
                lo_m, hi_m = np.percentile(med_a - med_b, [2.5, 97.5])
                entry[v] = {
                    "latest_timepoint": latest, "primary_difference": round(float(est), 2), "primary_interval": [round(float(lo), 2), round(float(hi), 2)],
                    "primary_supported": bool(lo > 0 or hi < 0), "median_difference": round(float(est_median), 2),
                    "median_interval": [round(float(lo_m), 2), round(float(hi_m), 2)], "median_supported": bool(lo_m > 0 or hi_m < 0),
                }
            out[f"{source}/{marker}"] = {"cancer": cancer, "normal": normal, "variants": entry}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--draws", nargs="*", type=int, default=[101, 102, 103])
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    args = ap.parse_args()
    out_dir = args.out_dir or args.project_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.project_dir / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(args.project_dir, args.draws)
    previous = json.loads((args.project_dir / "results/step28e_effect_size_trajectories.json").read_text())
    rng = np.random.default_rng(20261130)
    started, result = time.time(), {}
    for stratum in STRATA:
        key = "/".join(stratum)
        result[key] = stratum_result(stratum, features, srcs, args.n_boot, rng, previous)
        logger.info(f"  {key}: {len(result[key]['timepoints'])} timepoints ({time.time() - started:.0f} s)")
    cont = contrasts(result)
    for r in result.values():
        r.pop("_boot")
    payload = {"draws": ["published"] + [str(d) for d in args.draws], "n_boot": args.n_boot, "strata": result, "contrasts": cont}
    (out_dir / "step28f_refit_bootstrap_intervals.json").write_text(json.dumps(payload, indent=1))
    lines = ["step28f_refit_bootstrap_intervals: departures of each timepoint from the sham, interval with the count removal refit in every resample",
             "=" * 100, "",
             "Energy statistic in W2 units on the draw-averaged matrix; 95% percentile bootstrap over nuclei, every group of the stratum resampled and the removal refit;",
             "in brackets the interval of step 28e (removal held fixed); w = width of the refit interval over the width of that of step 28e; pair = removal fitted on the compared pair only.", ""]
    for key, r in result.items():
        lines.append(f"{key} (nuclei {r['nuclei']}, sham {r['sham']})")
        for t, e in r["timepoints"].items():
            d, p = e["declared"], e["pair"]
            changed = "  CALL CHANGES" if any(e[v].get("call_changes") for v in ("declared", "raw", "capped")) else ""
            lines.append(
                f"   {t:>6s}  n {e['n_irradiated']:3d}  declared {d['effect']:8.1f} {d['interval']} [{d['interval_step28e']}] w {d['width_ratio_refit_over_28e']:.2f}"
                f"   raw {e['raw']['effect']:8.1f} w {e['raw']['width_ratio_refit_over_28e']:.2f}   capped {e['capped']['effect']:8.1f} w {e['capped']['width_ratio_refit_over_28e']:.2f}"
                f"   pair {p['effect']:8.1f} {p['interval']}{changed}"
            )
        lines.append("")
    lines.append("Contrasts, cancer minus normal line (primary: latest timepoint; secondary: median over timepoints); supported if the interval excludes zero")
    for key, c in cont.items():
        for v, e in c["variants"].items():
            lines.append(
                f"   {key} ({c['cancer']} minus {c['normal']}), {v}: {e['latest_timepoint']} {e['primary_difference']:8.1f} {e['primary_interval']} "
                f"{'supported' if e['primary_supported'] else 'not supported'}; median {e['median_difference']:8.1f} {e['median_interval']} {'supported' if e['median_supported'] else 'not supported'}"
            )
    (out_dir / "step28f_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("wrote step28f_refit_bootstrap_intervals.json and step28f_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
