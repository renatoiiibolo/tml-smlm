#!/usr/bin/env python3
"""Stability of the selected spatial-scale positions under subsampling of the nuclei (the last planned step of the independent-review plan).

Supports: Section III F; Supplemental Material S3.

Steps 10 and 11 report the selected position of the smooth lasso as a seed-stable core: the same fit repeated with six cross-validation
seeds on the same nuclei. That says that the position does not move with the fold split; it does not say that it does not move with the
nuclei. This step draws, in each timepoint stratum and each class, a random subset of the nuclei without replacement (fraction 0.8),
re-residualizes the landscapes against the localization count on the subset (as step 6 does on the panel), refits the smooth lasso of step 6
with the cross-validation of step 6 (one seed, 42) at every timepoint, and records the selected positions. The grid of the panel
(step 6, 99th percentile of the deaths) is fixed on the full panel, so that the positions are comparable.

Why subsampling and not the bootstrap of the plan. The cross-validation inside the fit splits the rows into folds. A bootstrap resample repeats
nuclei, so that the same nucleus lands in a training and a test fold, the cross-validated accuracy is inflated and the strength and the
selection are biased. A subsample without replacement has no repeats. Subsampling is the standard route for the stability of a selected set
(stability selection, Meinshausen and Buhlmann 2010, subsamples of half the data; subsampling for the uncertainty of persistence diagrams,
Fasy et al. 2014; Politis and Romano 1994 for the general theory). With fraction 0.8 the subsamples hold 16 to 72 nuclei per timepoint. The
variation of a statistic under subsampling of a fraction f is larger than under resampling of the whole sample (about 1 / f in variance for a
root-n statistic), so the intervals below are conservative by a factor of about 1.1 in width.

Outputs per panel and timepoint: the share of subsamples with any signal; the selection frequency of every grid position (the stability-selection
curve) and the positions with a frequency of at least 0.6; the position of a subsample as the median of its selected positions (nm), with
the 2.5, 25, 50, 75 and 97.5 percentiles over the subsamples with signal; the share of those subsamples whose position lies within two grid steps
of the published core of step 11; the spread of the six seeds of step 11 beside it. Departure of a timepoint: its position minus the median of
the positions of the other timepoints in the same subsample (at least two other timepoints with signal), with the 95% percentile interval;
a shift is supported when the interval excludes zero. The rules were fixed in the project documentation before the run ("Step 29").

Run from the project directory, with OMP_NUM_THREADS=1 (resumable; one file per subsample in results/step29_chunks):
    python step29_position_stability.py --project-dir . --n-sub 300 --n-jobs 3
    python step29_position_stability.py --project-dir . --summary          (summarize the subsamples done so far)
    python step29_position_stability.py --n-sub 2 --out-dir results/step29_trial

Outputs: results/step29_position_stability.json and results/step29_summary.txt.
"""

import argparse
import hashlib
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import step6_sparse_localization as s6
import step10_sparse_localization_robustness as s10

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

FRACTION = 0.8
CV_SEED = 42
MIN_PER_TIMEPOINT = 20  # the gate of step 11 on the full timepoint stratum
MIN_SUB = 10  # smallest subsample that is fitted
GRID_STEPS_TOL = 2  # "within two grid steps" of the published core
FREQ_CORE = 0.6  # selection frequency from which a position is called stable (stability selection)
MIN_REPLICATES_FOR_INTERVAL = 50


def stable_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def label_of(panel: dict) -> str:
    return f"{panel['source']}/{panel['marker']}/{panel['key']}/lambda{panel['k']}"


def prepare(panel: dict, fm: pd.DataFrame, diagrams: Path) -> dict:
    """The landscapes, the grid (fixed on the full panel), the covariate, the classes and the timepoints of a panel."""
    sub = fm[(fm["source"] == panel["source"]) & (fm["marker"] == panel["marker"])].copy()
    dgms = [s6._load_dgm(diagrams, row, panel["key"]) for _, row in sub.iterrows()]
    L, grid = s6.vectorise(dgms, panel["k"])
    covar = sub[s6.SCALE_COVAR.get(panel["scale"], "n_localisations")].to_numpy(dtype=float)
    y = (sub["cell_type"] == s6.SOURCE_CFG[panel["source"]]["pos"]).astype(int).to_numpy()
    tp = sub["timepoint_h"].apply(s6._tp_label).to_numpy()
    timepoints = [t for t in sorted(set(tp)) if (tp == t).sum() >= MIN_PER_TIMEPOINT and len(set(y[tp == t])) == 2]
    return {"label": label_of(panel), "L": L, "grid": np.asarray(grid, float), "covar": covar, "y": y, "tp": tp, "timepoints": timepoints}


def one_subsample(b: int, prepared: list, fraction: float, cv_seed: int) -> dict:
    rng = np.random.default_rng(stable_seed("step29", b, fraction, cv_seed))
    s6.CV_SEED = cv_seed
    out = {"b": b, "fraction": fraction, "cv_seed": cv_seed, "panels": {}}
    for P in prepared:
        idx = []
        for t in sorted(set(P["tp"])):
            for cls in (0, 1):
                cell = np.where((P["tp"] == t) & (P["y"] == cls))[0]
                if len(cell) == 0:
                    continue
                k = max(2, int(np.floor(fraction * len(cell))))
                idx.extend(rng.choice(cell, size=min(k, len(cell)), replace=False).tolist())
        idx = np.array(sorted(idx))
        L_r = s6.residualise(P["L"][idx], P["covar"][idx])
        y, tp = P["y"][idx], P["tp"][idx]
        fits = {}
        for t in P["timepoints"]:
            mask = tp == t
            if mask.sum() < MIN_SUB or len(set(y[mask])) < 2:
                fits[t] = {"skipped": True}
                continue
            fl = s6.fl_cv(L_r[mask], y[mask])
            beta = np.asarray(fl["beta_lam_min"])
            fits[t] = {"n": int(mask.sum()), "n_nz": int(fl["n_nonzero_min"]), "ba": round(float(fl["ba_at_lam_min"]), 4), "selected": np.where(np.abs(beta) > 1e-6)[0].tolist()}
        out["panels"][P["label"]] = fits
    return out


def run_chunk(b, prepared, fraction, cv_seed, chunk_dir: Path) -> dict:
    path = chunk_dir / f"sub_{b:04d}.json"
    try:
        stored = json.loads(path.read_text())
        if stored.get("fraction") == fraction and stored.get("cv_seed") == cv_seed:
            return stored
        raise ValueError(f"{path.name} was made with another fraction or seed; use a new --out-dir")
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    result = one_subsample(b, prepared, fraction, cv_seed)
    path.write_text(json.dumps(result))
    return result


def audit_against_step11(prepared: list, step11: dict, cv_seed: int) -> None:
    """The full-sample fit of this script must reproduce the seed-42 selection of step 11 at every timepoint (same residualization, same fit, same seed)."""
    s6.CV_SEED = cv_seed
    checked = 0
    for P in prepared:
        L_r = s6.residualise(P["L"], P["covar"])
        for t in P["timepoints"]:
            mask = P["tp"] == t
            fl = s6.fl_cv(L_r[mask], P["y"][mask])
            mine = np.where(np.abs(np.asarray(fl["beta_lam_min"])) > 1e-6)[0].tolist()
            ref = next(r for r in step11[P["label"]]["trajectory"] if r.get("timepoint") == t)["per_seed"][0]
            assert ref["seed"] == cv_seed and ref["selected_indices"] == mine, f"{P['label']} {t}: {mine} against step 11 {ref['selected_indices']}"
            checked += 1
    logger.info(f"audit: the full-sample fit reproduces the seed-{cv_seed} selection of step 11 at all {checked} timepoints")


def position(grid: np.ndarray, selected: list) -> float:
    return float(np.median(grid[selected]))


def summarize(chunks: list, prepared: list, step11: dict) -> dict:
    result = {"n_subsamples": len(chunks), "fraction": FRACTION, "cv_seed": CV_SEED, "panels": {}}
    for P in prepared:
        grid, label = P["grid"], P["label"]
        step_nm = float(grid[1] - grid[0])
        per_tp = {}
        positions = {t: {} for t in P["timepoints"]}  # t -> {b: position}
        for t in P["timepoints"]:
            fits = [(c["b"], c["panels"][label][t]) for c in chunks if label in c["panels"] and not c["panels"][label][t].get("skipped")]
            informative = [(b, f) for b, f in fits if f["n_nz"] > 0]
            freq = np.zeros(len(grid))
            for _, f in fits:
                freq[f["selected"]] += 1
            freq = freq / len(fits) if fits else freq
            pos = np.array([position(grid, f["selected"]) for _, f in informative])
            for (b, f), p in zip(informative, pos):
                positions[t][b] = float(p)
            published = next((r for r in step11[label]["trajectory"] if r.get("timepoint") == t), {})
            core = published.get("seed_stable_core") or []
            seed_positions = [position(grid, s["selected_indices"]) for s in published.get("per_seed", []) if s["n_nz"] > 0]
            core_nm = float(np.median(grid[core])) if core else None
            entry = {
                "n_nuclei": int((P["tp"] == t).sum()),
                "n_fits": len(fits),
                "share_with_signal": round(len(informative) / len(fits), 3) if fits else None,
                "mean_cv_ba": round(float(np.mean([f["ba"] for _, f in fits])), 4) if fits else None,
                "stable_positions_nm": [round(float(grid[i]), 1) for i in np.where(freq >= FREQ_CORE)[0]],
                "max_selection_frequency": round(float(freq.max()), 3) if fits else None,
                "position_nm_percentiles_2.5_25_50_75_97.5": [round(float(v), 1) for v in np.percentile(pos, [2.5, 25, 50, 75, 97.5])] if len(pos) >= MIN_REPLICATES_FOR_INTERVAL else None,
                "published_core_nm": [round(float(grid[i]), 1) for i in core],
                "share_within_two_grid_steps_of_published_core": round(float(np.mean(np.abs(pos - core_nm) <= GRID_STEPS_TOL * step_nm)), 3) if (core and len(pos)) else None,
                "seed_positions_nm_step11": [round(v, 1) for v in seed_positions],
                "seed_range_nm_step11": round(float(max(seed_positions) - min(seed_positions)), 1) if seed_positions else None,
                "selection_frequency_by_grid_nm": {f"{grid[i]:.1f}": round(float(freq[i]), 3) for i in np.where(freq > 0.05)[0]},
            }
            per_tp[t] = entry
        # departure of a timepoint from the median of the other timepoints in the same subsample
        for t in P["timepoints"]:
            diffs = []
            for b, p in positions[t].items():
                others = [positions[u][b] for u in P["timepoints"] if u != t and b in positions[u]]
                if len(others) >= 2:
                    diffs.append(p - float(np.median(others)))
            if len(diffs) >= MIN_REPLICATES_FOR_INTERVAL:
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                per_tp[t]["departure_from_other_timepoints_nm"] = {"median": round(float(np.median(diffs)), 1), "interval": [round(float(lo), 1), round(float(hi), 1)], "supported": bool(lo > 0 or hi < 0), "n": len(diffs)}
            else:
                per_tp[t]["departure_from_other_timepoints_nm"] = None
        result["panels"][label] = {"grid_range_nm": [round(float(grid[0]), 1), round(float(grid[-1]), 1)], "grid_step_nm": round(step_nm, 2), "timepoints": per_tp}
    return result


def write_summary(result: dict, path: Path) -> None:
    lines = ["step29_position_stability: positions of the smooth lasso under subsampling of the nuclei", "=" * 90, "",
             f"{result['n_subsamples']} subsamples, fraction {result['fraction']} of the nuclei per timepoint and class, one cross-validation seed ({result['cv_seed']});",
             "position of a subsample = median of its selected positions (nm); departure = position minus the median of the other timepoints; shift supported when the 95% interval excludes zero.", ""]
    for label, P in result["panels"].items():
        lines.append(f"{label}  (grid {P['grid_range_nm'][0]} to {P['grid_range_nm'][1]} nm, step {P['grid_step_nm']} nm)")
        for t, e in P["timepoints"].items():
            pct = e["position_nm_percentiles_2.5_25_50_75_97.5"]
            dep = e["departure_from_other_timepoints_nm"]
            lines.append(
                f"   {t:>6s} n {e['n_nuclei']:3d}  signal in {e['share_with_signal']}  position {pct if pct else 'too few subsamples with signal'}  published core {e['published_core_nm']}  "
                f"within 2 steps {e['share_within_two_grid_steps_of_published_core']}  seeds (step 11) range {e['seed_range_nm_step11']} nm  stable (freq >= {FREQ_CORE}) {e['stable_positions_nm']}"
                + (f"  departure {dep['median']:+.0f} [{dep['interval'][0]:+.0f}, {dep['interval'][1]:+.0f}] {'SUPPORTED' if dep['supported'] else 'not supported'}" if dep else "")
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--diagrams", type=Path, default=None, help="default: diagrams of the project (the published draw)")
    ap.add_argument("--n-sub", type=int, default=300)
    ap.add_argument("--fraction", type=float, default=FRACTION)
    ap.add_argument("--cv-seed", type=int, default=CV_SEED)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--no-audit", action="store_true", help="skip the check against step 11")
    ap.add_argument("--summary", action="store_true", help="only summarize the subsamples already done")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    args = ap.parse_args()
    out_dir = args.out_dir or args.project_dir / "results"
    chunk_dir = out_dir / "step29_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    fm = pd.read_csv(args.project_dir / "data/feature_matrix.csv", dtype={"replicate": str})
    diagrams = args.diagrams or args.project_dir / "diagrams"
    step11 = json.loads((args.project_dir / "results/step11_temporal_position.json").read_text())
    prepared = [prepare(panel, fm, diagrams) for panel in s10.HEADLINE_PANELS]
    logger.info("panels: " + ", ".join(f"{P['label']} ({len(P['timepoints'])} timepoints)" for P in prepared))
    if not args.summary and not args.no_audit:
        audit_against_step11(prepared, step11, args.cv_seed)
    started = time.time()
    if not args.summary:
        step = max(args.n_jobs * 2, 1)
        for lo in range(0, args.n_sub, step):
            Parallel(n_jobs=args.n_jobs, backend="loky")(delayed(run_chunk)(b, prepared, args.fraction, args.cv_seed, chunk_dir) for b in range(lo, min(lo + step, args.n_sub)))
            logger.info(f"  {min(lo + step, args.n_sub)}/{args.n_sub} subsamples, {time.time() - started:.0f} s")
    chunks = [json.loads(p.read_text()) for p in sorted(chunk_dir.glob("sub_*.json"))]
    chunks = [c for c in chunks if c.get("fraction") == args.fraction and c.get("cv_seed") == args.cv_seed]
    result = summarize(chunks, prepared, step11)
    (out_dir / "step29_position_stability.json").write_text(json.dumps(result, indent=1))
    write_summary(result, out_dir / "step29_summary.txt")
    logger.info(f"wrote step29_position_stability.json and step29_summary.txt ({len(chunks)} subsamples)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
