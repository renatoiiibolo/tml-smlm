#!/usr/bin/env python3
"""Select and store the two nuclei drawn in Figure 1, and compute their persistence diagrams.

Rule (stated in the Figure 1 caption): among the irradiated gamma-H2AX nuclei of the Kuntzelmann et al. archive at
4 h, take in each cell line the nucleus whose localization count is closest to the median count of the two lines
pooled. The cloud is the uniform random subsample of at most 2,000 localizations that the pipeline uses (seed 42),
and the diagrams come from the same ripser call as step 1. The stored diagrams are compared with the cached ones.

Run:  python prepare_orientation_example.py --project-dir <project directory of the pipeline run>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ripser import ripser

HERE = Path(__file__).resolve().parent

SOURCE, MARKER, TIMEPOINT = "kuentzelmann", "yH2AX", 4.0


def choose(features: pd.DataFrame) -> dict:
    sel = features[
        (features["source"] == SOURCE)
        & (features["marker"] == MARKER)
        & (features["timepoint_h"] == TIMEPOINT)
        & (~features["is_control"])
    ]
    median = sel["n_localisations"].median()
    return {ct: g.loc[(g["n_localisations"] - median).abs().idxmin()] for ct, g in sel.groupby("cell_type")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(HERE.parent / "pipeline"))
    import step1_topology_features as s1

    project = args.project_dir.resolve()
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    out = {}
    for cell_type, row in choose(features).items():
        m = manifest[
            (manifest["source"] == SOURCE)
            & (manifest["cell_type"] == cell_type)
            & (manifest["marker"] == MARKER)
            & (manifest["condition"] == row["condition"])
            & (manifest["replicate"] == row["replicate"])
        ].iloc[0]
        nucleus = s1.load_nucleus(
            SOURCE,
            cell_type,
            MARKER,
            m["condition"],
            row["replicate"],
            bool(row["is_control"]),
            float(row["timepoint_h"]),
            None if pd.isna(row["dose_Gy"]) else float(row["dose_Gy"]),
            (project / m["nucleus_file"]).resolve(),
            (project / m["cluster_file"]).resolve(),
        )
        coords = nucleus.points[["x_nm", "y_nm"]].to_numpy()
        n_all = len(coords)
        if n_all > s1.SCALE_C_MAX_PTS:
            idx = np.random.default_rng(s1.SCALE_C_SUBSAMPLE_SEED).choice(
                n_all, size=s1.SCALE_C_MAX_PTS, replace=False
            )
            coords = coords[idx]
        dgms = ripser(coords, maxdim=1, thresh=nucleus.diagonal_nm)["dgms"]
        stem = f"{SOURCE}__{cell_type}__{MARKER}__{m['condition']}__{row['replicate']}.npz"
        cached = np.load(project / "diagrams" / stem)
        same0 = np.allclose(np.sort(cached["scaleC_h0"], axis=0), np.sort(dgms[0], axis=0), equal_nan=True)
        same1 = np.allclose(np.sort(cached["scaleC_h1"], axis=0), np.sort(dgms[1], axis=0), equal_nan=True)
        print(
            f"{cell_type} {m['condition']} {row['replicate']}: {n_all} localizations, {len(coords)} drawn, diagrams equal to cache: H0 {same0}, H1 {same1}"
        )
        out[f"{cell_type}_points"] = coords
        out[f"{cell_type}_h0"] = dgms[0]
        out[f"{cell_type}_h1"] = dgms[1]
        out[f"{cell_type}_n"] = np.array([n_all])
        out[f"{cell_type}_area_nm2"] = np.array([nucleus.diagonal_nm])
    (HERE / "data").mkdir(exist_ok=True)
    np.savez(HERE / "data" / "orientation_example.npz", **out)
    print("wrote data/orientation_example.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
