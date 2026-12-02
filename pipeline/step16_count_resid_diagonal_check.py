#!/usr/bin/env python3
"""Does count residualization also remove the size confound?

Correlates the features flagged by step 9 with the nucleus diagonal before and after the count residualization of
step 3. Supports Supplemental Material Table S2 (row 1) and S4.

Run:  python step16_count_resid_diagonal_check.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

from step3_primary_analysis import FoldSafeResidualiser

TARGET_FEATURES: List[Dict] = [
    # Mre11 -- 10 flagged
    {
        "source": "hahn",
        "marker": "Mre11",
        "feature": "scaleC_h1_landscape_peak_t",
        "covariate": "n_localisations",
    },
    {
        "source": "hahn",
        "marker": "Mre11",
        "feature": "scaleC_h0_landscape_integral",
        "covariate": "n_localisations",
    },
    {
        "source": "hahn",
        "marker": "Mre11",
        "feature": "scaleC_h1_persistent_entropy",
        "covariate": "n_localisations",
    },
    {
        "source": "hahn",
        "marker": "Mre11",
        "feature": "noise_h1_persistent_entropy",
        "covariate": "n_localisations",
    },
    {
        "source": "hahn",
        "marker": "Mre11",
        "feature": "scaleC_h0_landscape_peak_t",
        "covariate": "n_localisations",
    },
    {"source": "hahn", "marker": "Mre11", "feature": "noise_h1_betti_var", "covariate": "n_localisations"},
    {"source": "hahn", "marker": "Mre11", "feature": "scaleC_h0_betti_var", "covariate": "n_localisations"},
    {"source": "hahn", "marker": "Mre11", "feature": "scaleC_h1_betti_var", "covariate": "n_localisations"},
    {
        "source": "hahn",
        "marker": "Mre11",
        "feature": "noise_h1_landscape_peak_t",
        "covariate": "n_localisations",
    },
    {"source": "hahn", "marker": "Mre11", "feature": "scaleC_h0_betti_mean", "covariate": "n_localisations"},
    # yH2AX -- 6 flagged
    {
        "source": "hahn",
        "marker": "yH2AX",
        "feature": "scaleC_h0_landscape_peak_t",
        "covariate": "n_localisations",
    },
    {
        "source": "hahn",
        "marker": "yH2AX",
        "feature": "scaleC_h0_landscape_integral",
        "covariate": "n_localisations",
    },
    {"source": "hahn", "marker": "yH2AX", "feature": "noise_h1_betti_var", "covariate": "n_localisations"},
    {"source": "hahn", "marker": "yH2AX", "feature": "scaleB_h0_betti_var", "covariate": "n_localisations"},
    {"source": "hahn", "marker": "yH2AX", "feature": "scaleC_h1_betti_var", "covariate": "n_localisations"},
    {"source": "hahn", "marker": "yH2AX", "feature": "scaleC_h0_betti_var", "covariate": "n_localisations"},
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=Path("data/feature_matrix.csv"))
    ap.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    for p in [args.features, args.manifest]:
        if not p.exists():
            logger.error(f"Not found: {p}")
            return 1
    args.results_dir.mkdir(parents=True, exist_ok=True)

    fm = pd.read_csv(args.features, dtype={"replicate": str})
    mf = pd.read_csv(args.manifest, dtype={"replicate": str})
    KEY = ["source", "cell_type", "marker", "condition", "replicate"]

    logger.info("=" * 70)
    logger.info("step16_count_resid_diagonal_check")
    logger.info("=" * 70)

    results = []
    for t in TARGET_FEATURES:
        src, mk, feat, covar = t["source"], t["marker"], t["feature"], t["covariate"]
        sub = fm[(fm["source"] == src) & (fm["marker"] == mk)].copy()
        m = mf[(mf["source"] == src) & (mf["marker"] == mk)].copy()
        j = sub.merge(m[KEY + ["size_x_nm", "size_y_nm"]], on=KEY, how="left")
        j["diagonal_nm"] = np.sqrt(j["size_x_nm"] ** 2 + j["size_y_nm"] ** 2)
        d = j[[feat, covar, "diagonal_nm"]].dropna()

        rho_raw, p_raw = spearmanr(d[feat], d["diagonal_nm"])
        resid = FoldSafeResidualiser(count_cols=covar).fit(d).transform(d)[feat]
        rho_resid, p_resid = spearmanr(resid, d["diagonal_nm"])

        entry = {
            "source": src,
            "marker": mk,
            "feature": feat,
            "covariate": covar,
            "n": len(d),
            "raw_spearman_vs_diagonal": round(float(rho_raw), 4),
            "count_residualized_spearman_vs_diagonal": round(float(rho_resid), 4),
            "increased_after_residualization": bool(abs(rho_resid) > abs(rho_raw)),
        }
        results.append(entry)
        logger.info(
            f"  {src}/{mk}/{feat}: raw_rho={entry['raw_spearman_vs_diagonal']}  count_resid_rho={entry['count_residualized_spearman_vs_diagonal']}  increased={entry['increased_after_residualization']}"
        )

    json_path = args.results_dir / "step16_count_resid_diagonal_check.json"
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info(f"\nJSON results -> {json_path}")

    txt_path = args.results_dir / "step16_summary.txt"
    with open(txt_path, "w") as fh:
        fh.write("step16_count_resid_diagonal_check — summary\n" + "=" * 70 + "\n\n")
        fh.write("Does count-residualization (already applied throughout the pipeline) also reduce\n")
        fh.write("the diagonal correlation step9 found, for all 16 of step9's hahn-flagged features?\n\n")
        for e in results:
            fh.write(
                f"{e['source']}/{e['marker']}/{e['feature']}: raw={e['raw_spearman_vs_diagonal']} -> count-resid={e['count_residualized_spearman_vs_diagonal']}  (increased={e['increased_after_residualization']})\n"
            )
    logger.info(f"Summary -> {txt_path}")

    logger.info("=" * 70)
    logger.info("step16 complete.")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
