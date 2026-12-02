#!/usr/bin/env python3
"""Step 40: are the size correlations of the View 1 descriptors an artifact of the grids of step 1?

Supports: Appendix A (size audit), Appendix C.

In step 1 the Betti curves are sampled at 200 points from zero to the nucleus diagonal and the persistence landscape at 200 points from zero to half
of it, so that a descriptor of View 1 is a function of the scale in units of the nucleus. This step recomputes the H0 and H1 Betti mean and variance and
the H1 landscape peak position and integral from the cached scale-C diagrams on fixed physical grids (Betti curves from 0 to 4,000 nm and landscape
from 0 to 2,000 nm; and a second set from 0 to 2,000 and 0 to 1,000 nm), 200 points each. For every archive and marker it reports the Spearman
correlation of each descriptor with the log masked area, the nucleus diagonal and the localization count, on the stored and on the fixed grids, and the
number of descriptors whose correlation with the area exceeds 0.3 in absolute value (the flag threshold of the size audit).

Reading rule (fixed before the run): if the fixed grid raises the area correlations of most descriptors, the size-scaled grid of step 1 stays and is
stated; if it lowers them, the fixed grid is reported as the better-founded choice. No other result of the paper is recomputed.

Run from the project directory, with OMP_NUM_THREADS=1:
    python step40_fixed_grid_view1.py
Outputs: results/step40_fixed_grid_view1.json and results/step40_summary.txt (about one minute).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import step1_topology_features as s1
from step7_population_geometry import load_diagram

GRIDS = {"4000/2000": (4000.0, 2000.0), "2000/1000": (2000.0, 1000.0)}
STORED = {
    "h0_betti_mean": "scaleC_h0_betti_mean", "h0_betti_var": "scaleC_h0_betti_var", "h1_betti_mean": "scaleC_h1_betti_mean", "h1_betti_var": "scaleC_h1_betti_var",
    "h1_landscape_peak": "scaleC_h1_landscape_peak_t", "h1_landscape_integral": "scaleC_h1_landscape_integral",
}


def fixed_descriptors(project: Path, row: pd.Series) -> dict:
    out = {}
    for grid, (betti_max, land_max) in GRIDS.items():
        t_betti = np.linspace(0, betti_max, s1.BETTI_N_T)
        t_land = np.linspace(0, land_max, s1.LANDSCAPE_N_T)
        for dim in ("h0", "h1"):
            dgm = load_diagram(project / "diagrams", row, f"scaleC_{dim}")
            betti = s1._betti_curve(dgm, t_betti)
            out[f"{grid}|{dim}_betti_mean"] = float(betti.mean())
            out[f"{grid}|{dim}_betti_var"] = float(betti.var())
            if dim == "h1":
                top = s1._dgm_to_landscape(dgm, t_land)[0]
                out[f"{grid}|h1_landscape_peak"] = float(t_land[np.argmax(top)]) if top.max() > 0 else 0.0
                out[f"{grid}|h1_landscape_integral"] = float(np.trapezoid(top, dx=t_land[1] - t_land[0]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    project = args.project_dir.resolve()
    res = project / "results"
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    keys = ["source", "cell_type", "marker", "condition", "replicate"]
    table = features.merge(manifest[keys + ["size_x_nm", "size_y_nm", "nucleus_file"]], on=keys, how="left")
    table = table.merge(pd.read_csv(res / "step20_masked_area.csv"), on="nucleus_file", how="left")
    table["diagonal"] = np.hypot(table["size_x_nm"], table["size_y_nm"])
    table["log_area"] = np.log(table["masked_area_nm2"])
    fixed = pd.DataFrame([fixed_descriptors(project, r) for _, r in table.iterrows()])
    table = pd.concat([table.reset_index(drop=True), fixed], axis=1)
    result = {"grids_nm_betti_landscape": GRIDS, "groups": {}}
    lines = ["step40_fixed_grid_view1: Spearman correlation of View 1 descriptors with nuclear size on the grid of step 1 and on fixed grids", "=" * 100,
             "rho with the log masked area / the nucleus diagonal / the count. stored = grid of step 1 (nucleus diagonal); fixed grids in nm (Betti / landscape).", ""]
    for (source, marker), g in table.groupby(["source", "marker"]):
        entry = {"nuclei": int(len(g)), "descriptors": {}}
        lines.append(f"{source} / {marker} (n = {len(g)})")
        flagged = {"stored": 0, **{grid: 0 for grid in GRIDS}}
        higher = {grid: 0 for grid in GRIDS}
        for name, col in STORED.items():
            row = {"stored": {c: float(spearmanr(g[col], g[c], nan_policy="omit")[0]) for c in ("log_area", "diagonal", "n_localisations")}}
            flagged["stored"] += abs(row["stored"]["log_area"]) > 0.3
            text = f"  {name:24s} stored area {row['stored']['log_area']:5.2f} diag {row['stored']['diagonal']:5.2f} count {row['stored']['n_localisations']:5.2f}"
            for grid in GRIDS:
                fc = f"{grid}|{name}"
                row[grid] = {c: float(spearmanr(g[fc], g[c], nan_policy="omit")[0]) for c in ("log_area", "diagonal", "n_localisations")}
                row[grid]["with_stored"] = float(spearmanr(g[fc], g[col], nan_policy="omit")[0])
                flagged[grid] += abs(row[grid]["log_area"]) > 0.3
                higher[grid] += abs(row[grid]["log_area"]) > abs(row["stored"]["log_area"])
                text += f" | {grid}: area {row[grid]['log_area']:5.2f} diag {row[grid]['diagonal']:5.2f} count {row[grid]['n_localisations']:5.2f}"
            entry["descriptors"][name] = row
            lines.append(text)
        entry["flagged_area_above_0.3"] = {k: int(v) for k, v in flagged.items()}
        entry["fixed_grid_higher_than_stored"] = {k: int(v) for k, v in higher.items()}
        lines.append(f"  descriptors with |rho| with the area above 0.3: {entry['flagged_area_above_0.3']} of {len(STORED)}; fixed grid higher than stored: {entry['fixed_grid_higher_than_stored']}")
        lines.append("")
        result["groups"][f"{source}/{marker}"] = entry
    (res / "step40_fixed_grid_view1.json").write_text(json.dumps(result, indent=1))
    (res / "step40_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
