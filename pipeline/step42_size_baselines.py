#!/usr/bin/env python3
"""Step 42: how much of the separation of the two lines is carried by size alone?

Supports: Appendix A (size audit), Results III A.

For the eight strata of step 3 (two archives, two markers, all nuclei and irradiated nuclei only) the class is the cancer line against the normal
line, and the classifier is that of step 3: 500 class-balanced trees, five-fold stratified cross-validation repeated ten times, seed 42, balanced
accuracy, no residualization (the quantity at issue is what size can carry). Feature sets:
  S    localization count
  A    log masked area
  CA   count, log masked area and nucleus diagonal
  T6   the six scale-C View 1 descriptors on the grids of step 1 (Betti mean and variance for H0 and H1, landscape peak and integral)
  F6   the same six on the fixed grids of step 40 (Betti curves 0 to 4,000 nm, landscape 0 to 2,000 nm)
  T    all scale-C features of step 3
  TCA  T together with CA
The balanced accuracy of T must reproduce the raw balanced accuracy of the scale_C arm of step 3 within 0.005 (the stored values differ from a rerun in the
current environment by up to 0.0018; amendment recorded in the documentation, Section 16), or the run stops.

Reading rules (project documentation, Section 16, fixed before the run; the same for every stratum):
  R1  size carries the separation where BA(CA) >= BA(T) - 0.05;
  R2  topology adds to size where BA(TCA) >= BA(CA) + 0.05;
  R3  the fixed grid changes the classification of View 1 where |BA(F6) - BA(T6)| > 0.05.
The step reports the number of strata under each rule and every balanced accuracy, with no p-value.

Run from the project directory, with OMP_NUM_THREADS=1 (the forests use their own threads):
    python step42_size_baselines.py
    python step42_size_baselines.py --repeats 1 --out-dir results/step42_trial        (trial)
Outputs: results/step42_size_baselines.json and results/step42_summary.txt.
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

import step3_primary_analysis as s3
import step40_fixed_grid_view1 as s40

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

MARGIN = 0.05
GRID = "4000/2000"
SIX = list(s40.STORED)  # names of the six descriptors


def feature_table(project: Path) -> pd.DataFrame:
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    keys = ["source", "cell_type", "marker", "condition", "replicate"]
    table = features.merge(manifest[keys + ["size_x_nm", "size_y_nm", "nucleus_file"]], on=keys, how="left")
    table = table.merge(pd.read_csv(project / "results/step20_masked_area.csv"), on="nucleus_file", how="left")
    table["diagonal"] = np.hypot(table["size_x_nm"], table["size_y_nm"])
    table["log_area"] = np.log(table["masked_area_nm2"])
    fixed = pd.DataFrame([s40.fixed_descriptors(project, r) for _, r in table.iterrows()])
    for name in SIX:
        table[f"fixed_{name}"] = fixed[f"{GRID}|{name}"].to_numpy()
        table[f"stored_{name}"] = table[s40.STORED[name]].to_numpy()
    return table


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--repeats", type=int, default=s3.N_REPEATS, help="cross-validation repeats (10 in the declared run)")
    args = ap.parse_args()
    project = args.project_dir.resolve()
    out_dir = args.out_dir or project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    s3.N_REPEATS = args.repeats
    table = feature_table(project)
    ref = json.loads((project / "results/step3_primary_analysis.json").read_text())
    c_cols = s3.scale_c_cols(table)
    sets = {
        "S": ["n_localisations"],
        "A": ["log_area"],
        "CA": ["n_localisations", "log_area", "diagonal"],
        "T6": [f"stored_{n}" for n in SIX],
        "F6": [f"fixed_{n}" for n in SIX],
        "T": c_cols,
        "TCA": c_cols + ["n_localisations", "log_area", "diagonal"],
    }
    result = {"repeats": args.repeats, "margin": MARGIN, "grid_nm": GRID, "feature_sets": {k: len(v) for k, v in sets.items()}, "strata": {}}
    started = time.time()
    for source in s3.SOURCES:
        for marker in sorted(table[table["source"] == source]["marker"].unique()):
            for irradiated_only in (False, True):
                sub, y, _, meta = s3.prepare_stratum(table, source, marker, irradiated_only=irradiated_only)
                label = f"{source}/{marker}/{'irradiated' if irradiated_only else 'all'}"
                entry = {"nuclei": meta["n_total"], "cancer": meta["n_pos"], "normal": meta["n_neg"], "sets": {}}
                raw = {}
                for name, cols in sets.items():
                    scores = s3.cv_balanced_accuracy(sub[cols].copy(), y, impute=False)
                    raw[name] = float(scores.mean())
                    entry["sets"][name] = {"ba": round(raw[name], 4), "sd_folds": round(float(scores.std()), 4)}
                ba = {k: v["ba"] for k, v in entry["sets"].items()}
                entry["R1_size_carries"] = bool(ba["CA"] >= ba["T"] - MARGIN)
                entry["R2_topology_adds"] = bool(ba["TCA"] >= ba["CA"] + MARGIN)
                entry["R3_fixed_grid_changes"] = bool(abs(ba["F6"] - ba["T6"]) > MARGIN)
                if args.repeats == 10:
                    section = "section_C_irradiated_only" if irradiated_only else "section_A"
                    step3_raw = float(ref[source][section][marker]["scale_C"]["raw_ba"])
                    entry["step3_raw_ba_scale_C"] = round(step3_raw, 6)
                    entry["T_minus_step3"] = round(raw["T"] - step3_raw, 6)
                    if abs(step3_raw - raw["T"]) > 0.005:
                        print(f"ERROR: T does not reproduce step 3 for {label}: {step3_raw} against {raw['T']}")
                        return 1
                result["strata"][label] = entry
                print(f"{label}: " + "  ".join(f"{k} {v}" for k, v in ba.items()) + f"  R1 {entry['R1_size_carries']} R2 {entry['R2_topology_adds']} R3 {entry['R3_fixed_grid_changes']}  ({time.time() - started:.0f} s)", flush=True)
    n = len(result["strata"])
    result["readings"] = {r: int(sum(e[r] for e in result["strata"].values())) for r in ("R1_size_carries", "R2_topology_adds", "R3_fixed_grid_changes")}
    result["strata_count"] = n
    (out_dir / "step42_size_baselines.json").write_text(json.dumps(result, indent=1))
    lines = ["step42_size_baselines: balanced accuracy of the line classification from size alone and from the descriptors", "=" * 110,
             f"{args.repeats} repeats of five-fold stratified cross-validation; 500 balanced trees; no residualization; margin {MARGIN}.",
             "S count | A log area | CA count, log area, diagonal | T6 six View 1 descriptors, grids of step 1 | F6 the same on fixed grids | T all scale-C features | TCA T with CA", ""]
    header = f"{'stratum':34s} " + " ".join(f"{k:>6s}" for k in sets) + "   R1    R2    R3"
    lines.append(header)
    for label, e in result["strata"].items():
        lines.append(f"{label:34s} " + " ".join(f"{e['sets'][k]['ba']:6.3f}" for k in sets) + f"   {int(e['R1_size_carries'])}     {int(e['R2_topology_adds'])}     {int(e['R3_fixed_grid_changes'])}")
    lines += ["", f"Strata under R1 (size carries the separation): {result['readings']['R1_size_carries']} of {n}; R2 (topology adds to size): {result['readings']['R2_topology_adds']} of {n}; R3 (fixed grid changes View 1): {result['readings']['R3_fixed_grid_changes']} of {n}."]
    (out_dir / "step42_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
