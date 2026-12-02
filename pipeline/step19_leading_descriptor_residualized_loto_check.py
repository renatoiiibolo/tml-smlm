#!/usr/bin/env python3
"""The leave-one-timepoint-out stability check of step 18 on the count-residualized trajectories.

Supports Supplemental Material S3.

Run:  python step19_leading_descriptor_residualized_loto_check.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import pearsonr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# The panel and group pairing of step 18 (unchanged); the kuentzelmann/53BP1 entry of
# FIG4_FEATURE_BY_PANEL is the feature that the paper reports for that panel.
FIG4_PANELS = [
    ("kuentzelmann", "53BP1", ("NHDF", "U87")),
    ("kuentzelmann", "yH2AX", ("NHDF", "U87")),
    ("hahn", "Mre11", ("HGF", "MCF7")),
    ("hahn", "yH2AX", ("HGF", "MCF7")),
]
FIG4_FEATURE_BY_PANEL: Dict[tuple, str] = {
    ("kuentzelmann", "53BP1"): "scaleC_h1_betti_mean",  # corrected from v1's noise_h1_betti_mean
    ("kuentzelmann", "yH2AX"): "scaleC_h1_betti_var",
    ("hahn", "Mre11"): "scaleC_h1_landscape_peak_t",
    ("hahn", "yH2AX"): "scaleC_h0_betti_var",
}

# The one externally-published number that IS a residualized SNR (main
# text, Results, "Leading discriminative descriptor" subsection).
KNOWN_RESIDUALIZED_VALUES = {
    ("kuentzelmann", "53BP1", "scaleC_h1_betti_mean"): {"snr": 3.12},
}


def snr_and_monotonicity(
    rows: List[Dict], group_a: str, group_b: str, drop_timepoint: Optional[float] = None
) -> Dict:
    """Identical logic to step18's function of the same name, applied here
    to whichever trajectory block (raw or residualized) the caller passes
    in via `rows`."""
    by_tp: Dict[float, Dict[str, Dict]] = {}
    for r in rows:
        by_tp.setdefault(r["timepoint_h"], {})[r["cell_type"]] = r

    timepoints = sorted(by_tp.keys())
    if drop_timepoint is not None:
        timepoints = [t for t in timepoints if t != drop_timepoint]

    gaps, pooled_ses = [], []
    for t in timepoints:
        cell = by_tp[t]
        if group_a not in cell or group_b not in cell:
            continue
        a, b = cell[group_a], cell[group_b]
        gaps.append(a["mean"] - b["mean"])
        pooled_ses.append(float(np.hypot(a["se"], b["se"])))

    if len(gaps) < 3:
        return {"error": f"only {len(gaps)} usable timepoints after drop={drop_timepoint}, need >=3"}

    gaps_arr = np.array(gaps)
    pooled_se_mean = float(np.mean(pooled_ses))
    snr = float(np.mean(np.abs(gaps_arr))) / pooled_se_mean if pooled_se_mean > 0 else float("nan")
    rank = np.arange(1, len(gaps_arr) + 1)
    mono = float(pearsonr(gaps_arr, rank)[0])

    return {
        "n_timepoints_used": len(gaps),
        "dropped_timepoint": drop_timepoint,
        "snr": round(snr, 4),
        "monotonicity": round(mono, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe1-json", type=Path, default=Path("results/step5_temporal_probes.json"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    if not args.probe1_json.exists():
        logger.error(f"Not found: {args.probe1_json}")
        return 1
    args.results_dir.mkdir(parents=True, exist_ok=True)

    with open(args.probe1_json) as fh:
        data = json.load(fh)
    probe1 = data["probe1_leading_feature_temporal"]

    logger.info("=" * 70)
    logger.info("step19_leading_descriptor_residualized_loto_check")
    logger.info("=" * 70)

    # ---- Self-test: the one externally-published residualized value ----
    logger.info("Self-test against the manuscript's one residualized SNR value:")
    self_test_ok = True
    for (src, mk, feat), known in KNOWN_RESIDUALIZED_VALUES.items():
        group_a, group_b = next(g for s, m, g in FIG4_PANELS if s == src and m == mk)
        rows = probe1[src][mk]["results"][feat]["trajectory_residualised"]
        res = snr_and_monotonicity(rows, group_a, group_b)
        snr_ok = abs(res["snr"] - known["snr"]) < 0.02
        status = "OK" if snr_ok else "MISMATCH"
        if status == "MISMATCH":
            self_test_ok = False
        logger.info(f"  {src}/{mk}/{feat}: computed snr={res['snr']} (text snr={known['snr']})  [{status}]")
    if not self_test_ok:
        logger.error("Self-test failed. Stopping before LOTO.")
        return 1
    logger.info("Self-test passed.\n")

    # ---- Main LOTO check, all four panels of Figure 8, residualized basis ----
    results = {}
    for src, mk, (group_a, group_b) in FIG4_PANELS:
        stratum = probe1[src][mk]
        candidates = stratum["features_tested"]
        winner_feat = FIG4_FEATURE_BY_PANEL[(src, mk)]

        full = {}
        for feat in candidates:
            rows = stratum["results"][feat]["trajectory_residualised"]
            full[feat] = snr_and_monotonicity(rows, group_a, group_b)
        scoreable = {f: v for f, v in full.items() if "snr" in v}
        full_winner_by_snr = max(scoreable, key=lambda f: scoreable[f]["snr"])

        all_timepoints = sorted(
            {r["timepoint_h"] for r in stratum["results"][winner_feat]["trajectory_residualised"]}
        )

        loto = []
        for t_drop in all_timepoints:
            per_feat = {}
            for feat in candidates:
                rows = stratum["results"][feat]["trajectory_residualised"]
                per_feat[feat] = snr_and_monotonicity(rows, group_a, group_b, drop_timepoint=t_drop)
            valid = {f: v for f, v in per_feat.items() if "snr" in v}
            loto_winner = max(valid, key=lambda f: valid[f]["snr"]) if valid else None
            loto.append(
                {
                    "dropped_timepoint_h": t_drop,
                    "winner_unchanged": (loto_winner == winner_feat),
                    "loto_winner": loto_winner,
                    "winner_feature_snr_after_drop": valid.get(winner_feat, {}).get("snr"),
                    "winner_feature_mono_after_drop": valid.get(winner_feat, {}).get("monotonicity"),
                }
            )

        n_stable = sum(1 for r in loto if r["winner_unchanged"])
        results[f"{src}/{mk}"] = {
            "manuscript_winner": winner_feat,
            "full_data_snr_residualized": full[winner_feat].get("snr"),
            "full_data_monotonicity_residualized": full[winner_feat].get("monotonicity"),
            "formula_cross_check_full_data_argmax_residualized": full_winner_by_snr,
            "formula_agrees_with_manuscript_pick": (full_winner_by_snr == winner_feat),
            "n_timepoints": len(all_timepoints),
            "n_loto_drops_with_same_winner": n_stable,
            "selection_stable_under_every_drop": (n_stable == len(all_timepoints)),
            "loto_detail": loto,
        }

        logger.info(
            f"{src}/{mk}: manuscript pick = {winner_feat} "
            f"(residualized full-data SNR={full[winner_feat].get('snr')}, "
            f"mono={full[winner_feat].get('monotonicity')})"
        )
        agree = "matches" if full_winner_by_snr == winner_feat else "DIFFERS FROM"
        logger.info(
            f"  formula's own residualized full-data argmax-SNR pick: {full_winner_by_snr} ({agree} manuscript pick)"
        )
        logger.info(f"  LOTO: winner unchanged in {n_stable}/{len(all_timepoints)} drops")
        for r in loto:
            flag = "" if r["winner_unchanged"] else "  <-- SELECTION FLIPS"
            logger.info(
                f"    drop t={r['dropped_timepoint_h']}h: winner={r['loto_winner']}, snr={r['winner_feature_snr_after_drop']}{flag}"
            )

    json_path = args.results_dir / "step19_leading_descriptor_residualized_loto_check.json"
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info(f"\nJSON results -> {json_path}")

    txt_path = args.results_dir / "step19_summary.txt"
    with open(txt_path, "w") as fh:
        fh.write("step19_leading_descriptor_residualized_loto_check -- summary\n" + "=" * 70 + "\n\n")
        fh.write("Re-run of step18's LOTO check on RESIDUALIZED trajectories, with\n")
        fh.write("FIG4_FEATURE_BY_PANEL's kuentzelmann/53BP1 entry corrected to\n")
        fh.write("scaleC_h1_betti_mean (the feature the current manuscript text\n")
        fh.write("reports SNR=3.12 for; step18 tested noise_h1_betti_mean, raw).\n\n")
        for k, v in results.items():
            fh.write(
                f"{k}: pick={v['manuscript_winner']}  "
                f"stable={v['n_loto_drops_with_same_winner']}/{v['n_timepoints']}  "
                f"formula_agrees_with_manuscript={v['formula_agrees_with_manuscript_pick']}\n"
            )
    logger.info(f"Summary -> {txt_path}")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
