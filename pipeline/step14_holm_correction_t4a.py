#!/usr/bin/env python3
"""Holm correction of the baseline-return tests of step 7 within each stratum.

Supports Figure 7 of the paper.

Run:  python step14_holm_correction_t4a.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def holm(pvals: Dict[str, float]) -> Dict[str, Dict]:
    """Standard Holm (1979) step-down procedure. Returns raw p, Holm-adjusted p, and significance at alpha=0.05 per test."""
    items: List[Tuple[str, float]] = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Dict] = {}
    running_max = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - i))
        running_max = max(running_max, adj)
        out[name] = {
            "raw_p": round(p, 6),
            "holm_adjusted_p": round(running_max, 6),
            "significant_at_0.05": bool(running_max < 0.05),
        }
    return out


def process_stratum(source: str, stratum: str, tests: Dict) -> Dict:
    raw_p = {tp: v["raw"]["p_value_floor_corrected"] for tp, v in tests.items()}
    resid_p = {
        tp: v["residualized_against_n_localisations"]["p_value_floor_corrected"] for tp, v in tests.items()
    }
    raw_holm = holm(raw_p)
    resid_holm = holm(resid_p)

    surviving_raw = sorted([tp for tp, v in raw_holm.items() if v["significant_at_0.05"]])
    surviving_resid = sorted([tp for tp, v in resid_holm.items() if v["significant_at_0.05"]])

    logger.info(
        f"  {source}/{stratum}: {len(tests)} timepoints -- raw survives {len(surviving_raw)}: {surviving_raw}  |  residualized survives {len(surviving_resid)}: {surviving_resid}"
    )

    return {
        "source": source,
        "stratum": stratum,
        "n_timepoints": len(tests),
        "raw_holm": raw_holm,
        "residualized_holm": resid_holm,
        "timepoints_surviving_raw": surviving_raw,
        "timepoints_surviving_residualized": surviving_resid,
        "_interpretation": (
            "Family = this stratum's own set of per-timepoint tests against its own control, matching "
            "the within-stratum scope step5 and step8 already use for their own corrections. "
            "timepoints_surviving_residualized is the number to cite in the paper -- residualization "
            "against count and multiple-comparisons correction address two different concerns and both "
            "have now been applied; timepoints_surviving_raw is reported for completeness, not as an "
            "alternative headline figure."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step7-json", type=Path, default=Path("results/step7_population_geometry.json"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    if not args.step7_json.exists():
        logger.error(f"Not found: {args.step7_json}")
        return 1
    args.results_dir.mkdir(parents=True, exist_ok=True)

    with open(args.step7_json) as f:
        step7 = json.load(f)

    logger.info("=" * 70)
    logger.info("step14_holm_correction_t4a")
    logger.info("=" * 70)

    b = step7.get("section_B_baseline_return")
    if not b:
        logger.error("step7 JSON has no section_B_baseline_return -- wrong file, or an incomplete step7 run")
        return 1

    results: Dict = {}
    for source, by_stratum in b.items():
        results[source] = {}
        for stratum, r in by_stratum.items():
            tests = r.get("tests_vs_control")
            if not tests:
                logger.warning(f"  {source}/{stratum}: no tests_vs_control -- skipping")
                continue
            results[source][stratum] = process_stratum(source, stratum, tests)

    json_path = args.results_dir / "step14_holm_t4a.json"
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    logger.info(f"\nJSON results -> {json_path}")

    txt_path = args.results_dir / "step14_summary.txt"
    with open(txt_path, "w") as fh:
        fh.write("step14_holm_correction_t4a — summary\n" + "=" * 70 + "\n\n")
        fh.write(
            "Within-stratum Holm-corrected T4a (baseline-return) results, residualized column is the one to cite:\n\n"
        )
        for source, by_stratum in results.items():
            for stratum, r in by_stratum.items():
                fh.write(f"{source}/{stratum}: {r['n_timepoints']} timepoints tested\n")
                fh.write(f"  survives raw+Holm: {r['timepoints_surviving_raw']}\n")
                fh.write(f"  survives residualized+Holm: {r['timepoints_surviving_residualized']}\n\n")
    logger.info(f"Summary -> {txt_path}")

    logger.info("=" * 70)
    logger.info("step14 complete.")
    logger.info("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
