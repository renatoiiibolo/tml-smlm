#!/usr/bin/env python3
"""Baseline-return persistence on new draws, and the three signatures across all draws.

Supports: Section III D; Supplemental Material S2.

Part 1 (--persistence). For every draw of step 28a, the tests of step 7B on the diagrams of that draw: the pooled
distance matrix of each cell line and marker, the timepoint-by-timepoint comparison with the unirradiated nuclei
under the linear count adjustment of step 7, and the timepoints that survive Holm correction. The code is that of
step 26 (its matrices and its tests); the draw changes only the diagrams. The matrices are cached per draw.

Part 2 (--summary). One table per signature with the published value (steps 10, 11, 20 and 26) next to the values of
every draw (steps 28b and 28c): the audited coupling difference of each archive and of each coupling panel of View 2
with its interval over nuclei, the surviving timepoints of each baseline-return stratum, and the balanced accuracy
and the selected position (in nanometers, on the grid of the draw) at every timepoint of the three panels of
Fig. 9. Nothing is averaged: the published draw is one of the draws.

Run from the project directory, with OMP_NUM_THREADS=1:
    python step28c_persistence_and_summary.py --draws 101 102 103 --persistence --n-jobs 3
    python step28c_persistence_and_summary.py --draws 101 102 103 --summary

Outputs: results_draw<draw>/step28c_persistence.json and results/step28_summary.json and step28_summary.txt.
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import step26_count_adjustment_sensitivity as s26
import step28b_draw_signatures as s28b

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def persistence(project, features, diagrams, out_dir, cache_dir, n_jobs, only, limit) -> dict:
    path = out_dir / "step28c_persistence.json"
    result = json.loads(path.read_text()) if path.exists() else {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(28)
    for source in sorted(features["source"].unique()):
        for cell_type in sorted(features[features["source"] == source]["cell_type"].unique()):
            for marker in sorted(features[features["source"] == source]["marker"].unique()):
                key = f"{source}/{cell_type}/{marker}"
                if key in result or (only and key not in only):
                    continue
                r = s26.section_b(features, source, cell_type, marker, diagrams, cache_dir, n_jobs, limit, 0, rng)
                result[key] = {
                    "n": r["n"],
                    "n_control": r["n_control"],
                    "tests_linear": r["variants"]["linear"]["tests"],
                    "holm_survivors_linear": r["variants"]["linear"]["holm_survivors"],
                }
                path.write_text(json.dumps(result, indent=1))
                logger.info(f"  {key}: survivors {result[key]['holm_survivors_linear']}")
    return result


def published_view2(project, features, results) -> dict:
    robustness = json.loads((results / "step10_fl_robustness.json").read_text())
    temporal = json.loads((results / "step11_temporal_position.json").read_text())
    out = {}
    for panel in s28b.s10.HEADLINE_PANELS:
        name = f"{panel['source']}/{panel['marker']}/{panel['key']}/lambda{panel['k']}"
        grid = s28b.panel_grid(features, project / "diagrams", panel)
        cv = robustness["cv_seed_sensitivity"][name]
        out[name] = {
            "balanced_accuracy_seed42": cv["per_seed"][0]["resid_ba"],
            "trajectory": [
                {
                    "timepoint": p["timepoint"],
                    "seed_stable_core_nm": [round(float(grid[i]), 1) for i in (p.get("seed_stable_core") or [])],
                }
                for p in temporal[name]["trajectory"]
            ],
        }
    return out


def summary(project, features, draws, results) -> None:
    published_coupling = json.loads((results / "step20_coupling_controls.json").read_text())["cancer_minus_normal"]
    published_persistence = json.loads((results / "step26_count_adjustment_sensitivity.json").read_text())["B"]
    out = {"draws": draws, "coupling": [], "persistence": {}, "view2": {}}
    per_draw = {}
    for d in draws:
        base = project / f"results_draw{d}"
        per_draw[d] = {
            "b": json.loads((base / "step28b_summary.json").read_text()),
            "c": json.loads((base / "step28c_persistence.json").read_text()),
        }
    def coupling_items(draw: int, kind: str) -> list:
        b = per_draw[draw]["b"]
        return b["view3"] if kind == "view3" else b["view2"]["coupling"]

    for kind in ("view3", "view2"):
        for ref in coupling_items(draws[0], kind):
            pub = [
                x
                for x in published_coupling
                if (x["view"], x["archive"], x["panel"], x["subset"], x["level"])
                == (kind, ref["archive"], ref["panel"], "all", s28b.LEVEL)
            ][0]
            rows = []
            for d in draws:
                match = [x for x in coupling_items(d, kind) if (x["archive"], x["panel"]) == (ref["archive"], ref["panel"])]
                if match:
                    rows.append(
                        {"draw": d, "difference": match[0]["difference"], "ci": match[0]["bootstrap_ci_difference"]}
                    )
            diffs = [r["difference"] for r in rows]
            everything = [pub["difference"]] + diffs
            lower = [pub.get("boot_ci_lo")] + [r["ci"][0] for r in rows]
            out["coupling"].append(
                {
                    "view": kind,
                    "archive": ref["archive"],
                    "panel": ref["panel"],
                    "published_difference": pub["difference"],
                    "published_ci": [pub.get("boot_ci_lo"), pub.get("boot_ci_hi")],
                    "draws": rows,
                    "range_over_published_and_draws": [min(everything), max(everything)],
                    "intervals_excluding_zero": f"{sum(1 for v in lower if v is not None and v > 0)} of {len(lower)}",
                }
            )
    # persistence
    for source, strata in published_persistence.items():
        for key, r in strata.items():
            name = f"{source}/{key}"
            published_list = r["variants"]["linear"]["holm_survivors"]
            by_draw = {d: per_draw[d]["c"].get(name, {}).get("holm_survivors_linear") for d in draws}
            sets = [published_list] + [v for v in by_draw.values() if v is not None]
            counts = {}
            for one in sets:
                for t in one:
                    counts[t] = counts.get(t, 0) + 1
            out["persistence"][name] = {
                "published": published_list,
                "draws": by_draw,
                "number_surviving_per_draw": [len(one) for one in sets],
                "draws_surviving_by_timepoint": dict(sorted(counts.items())),
                "draws_counted": len(sets),
            }
    # view 2 panels
    published = published_view2(project, features, results)
    for name, p in published.items():
        out["view2"][name] = {
            "published": p,
            "draws": {d: per_draw[d]["b"]["view2"]["panels"][name] for d in draws},
        }
    (results / "step28_summary.json").write_text(json.dumps(out, indent=1))
    lines = ["step28: the three signatures on new draws of the capped clouds", "=" * 70, f"draws: {draws}", ""]
    lines.append(
        "Audited coupling, cancer minus normal (published; draws; range over the published value and the draws; "
        "intervals over nuclei that exclude zero; interval of the published value)"
    )
    for c in out["coupling"]:
        vals = ", ".join(f"{r['difference']}" for r in c["draws"])
        lines.append(
            f"  {c['view']} {c['archive']} {c['panel']}: {c['published_difference']}; {vals}; range {c['range_over_published_and_draws']}; "
            f"excluding zero {c['intervals_excluding_zero']}; published interval {c['published_ci']}"
        )
    lines += ["", "Baseline return, timepoints surviving Holm correction (linear adjustment)"]
    for name, r in out["persistence"].items():
        lines.append(f"  {name}: published {r['published']}")
        for d, v in r["draws"].items():
            lines.append(f"      draw {d}: {v}")
        lines.append(
            f"      number surviving (published, draws): {r['number_surviving_per_draw']}; "
            f"draws with the timepoint surviving, of {r['draws_counted']}: {r['draws_surviving_by_timepoint']}"
        )
    lines += ["", "Spatial scale (View 2): balanced accuracy (seed 42) and selected position at each timepoint"]
    for name, r in out["view2"].items():
        bas = ", ".join(f"{d}: {v['balanced_accuracy_seed42']:.3f}" for d, v in r["draws"].items())
        every = [r["published"]["balanced_accuracy_seed42"]] + [v["balanced_accuracy_seed42"] for v in r["draws"].values()]
        lines.append(
            f"  {name}: published {r['published']['balanced_accuracy_seed42']:.3f}; {bas}; "
            f"range {min(every):.3f} to {max(every):.3f}"
        )
        for i, point in enumerate(r["published"]["trajectory"]):
            cells = "; ".join(f"{d}: {v['trajectory'][i]['seed_stable_core_nm']}" for d, v in r["draws"].items())
            lines.append(f"      {point['timepoint']}: published {point['seed_stable_core_nm']}; {cells}")
    (results / "step28_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("wrote results/step28_summary.json and step28_summary.txt")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--draws", nargs="+", type=int, default=[])
    ap.add_argument("--persistence", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None, help="strata, as source/cell type/marker (trials)")
    ap.add_argument("--trial-size", type=int, default=0)
    ap.add_argument("--published", action="store_true", help="run part 1 on the published diagrams (a check of the code)")
    args = ap.parse_args()
    project = args.project_dir
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    if args.published:
        out_dir = project / "results_published_trial"
        out_dir.mkdir(exist_ok=True)
        cache = project / "results/step26_matrices"
        result = persistence(project, features, project / "diagrams", out_dir, cache, args.n_jobs, args.only, 0)
        stored = json.loads((project / "results/step26_count_adjustment_sensitivity.json").read_text())["B"]
        for key, r in result.items():
            source, rest = key.split("/", 1)
            mine, theirs = r["holm_survivors_linear"], stored[source][rest]["variants"]["linear"]["holm_survivors"]
            logger.info(f"  check {key}: {'equal' if mine == theirs else 'DIFFERENT'} to step 26 ({mine} / {theirs})")
        return 0
    if args.persistence:
        for d in args.draws:
            out_dir = project / f"results_draw{d}"
            out_dir.mkdir(exist_ok=True)
            cache = out_dir / "step28c_matrices"
            persistence(project, features, project / f"diagrams_draw{d}", out_dir, cache, args.n_jobs, args.only, args.trial_size)
    if args.summary:
        summary(project, features, args.draws, project / "results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
