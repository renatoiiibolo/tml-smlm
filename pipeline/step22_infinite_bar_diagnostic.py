#!/usr/bin/env python3
"""Calibration of the size-audit cutoffs: the infinite H0 bar against nucleus size.

Supports: Supplemental Material S4.

Every Vietoris-Rips H0 diagram carries one bar that never dies. If it is left in, the top layer of the
persistence landscape is the rising line t - b of that bar, so the H0 landscape integral and peak time become
functions of the filtration cap, which is the bounding diagonal of the nucleus, and nothing else. This step
rebuilds those two features from the cached diagrams of the nuclear-field (C), inter-cluster (B) and noise
clouds twice, with the infinite bar kept and with it removed as in step 1, and correlates every version with
the diagonal (Spearman) within each archive and marker.

It also reports the largest absolute correlation with the diagonal of any feature of the feature matrix, which
is what the cutoff of 0.9 of the size audit has to clear. The filtered features recomputed here are checked
against the stored feature matrix.

Run from the project directory (the one holding data/, diagrams/ and results/):
    python step22_infinite_bar_diagnostic.py --project-dir . --results-dir results

Outputs: results/step22_infinite_bar_diagnostic.json and results/step22_summary.txt.
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from step1_topology_features import LANDSCAPE_N_T, _dgm_to_landscape

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

KEY = ["source", "cell_type", "marker", "condition", "replicate"]
SCALES = {"scaleB": "inter-cluster", "scaleC": "nuclear field", "noise": "noise"}
FEATURE_PREFIXES = ("scaleA_", "scaleB_", "scaleC_", "noise_")
EXCLUDED_CUTOFF = 0.9
FLAGGED_CUTOFF = 0.3


def top_layer(dgm: np.ndarray, t_vals: np.ndarray, keep_infinite: bool) -> np.ndarray:
    """First landscape layer; with keep_infinite the unbounded bar enters as the line t - b."""
    if not keep_infinite:
        return _dgm_to_landscape(dgm, t_vals)[0]
    if len(dgm) == 0:
        return np.zeros(len(t_vals))
    tents = np.maximum(0.0, np.minimum(t_vals[None, :] - dgm[:, 0, None], dgm[:, 1, None] - t_vals[None, :]))
    return tents.max(axis=0)


def landscape_scalars(layer: np.ndarray, t_vals: np.ndarray) -> tuple:
    """Integral and peak time of a landscape layer, as in step 1."""
    peak = float(t_vals[np.argmax(layer)]) if layer.max() > 0 else 0.0
    return float(np.trapezoid(layer, dx=t_vals[1] - t_vals[0])), peak


def rebuild(manifest: pd.DataFrame, diagrams: pd.DataFrame, project: Path) -> pd.DataFrame:
    """H0 landscape scalars per nucleus and scale, with and without the infinite bar."""
    rows = []
    merged = manifest.merge(diagrams[KEY + ["npz_file"]], on=KEY)
    for r in merged.to_dict("records"):
        cap = float(np.hypot(r["size_x_nm"], r["size_y_nm"]))
        t_vals = np.linspace(0, cap / 2, LANDSCAPE_N_T)
        with np.load(project / "diagrams" / r["npz_file"]) as npz:
            for scale in SCALES:
                dgm = npz[f"{scale}_h0"]
                if len(dgm) == 0:
                    continue
                row = {k: r[k] for k in KEY}
                row.update({"scale": scale, "diagonal_nm": cap})
                for tag, keep in (("kept", True), ("removed", False)):
                    row[f"integral_{tag}"], row[f"peak_{tag}"] = landscape_scalars(
                        top_layer(dgm, t_vals, keep), t_vals
                    )
                rows.append(row)
    return pd.DataFrame(rows)


def rho(x, y) -> float:
    return float(spearmanr(x, y)[0])


def analyse(rebuilt: pd.DataFrame, features: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    """Correlations with the diagonal and the check against the stored features."""
    out = {"infinite_bar": [], "feature_ceiling": [], "recompute_check": {}}
    for (source, marker, scale), grp in rebuilt.groupby(["source", "marker", "scale"]):
        out["infinite_bar"].append(
            {
                "source": source,
                "marker": marker,
                "scale": scale,
                "n": len(grp),
                "rho_integral_kept": rho(grp["integral_kept"], grp["diagonal_nm"]),
                "rho_peak_kept": rho(grp["peak_kept"], grp["diagonal_nm"]),
                "rho_integral_removed": rho(grp["integral_removed"], grp["diagonal_nm"]),
                "rho_peak_removed": rho(grp["peak_removed"], grp["diagonal_nm"]),
            }
        )
    check = rebuilt.merge(features, on=KEY)
    worst = 0.0
    for scale in SCALES:
        sub = check[check["scale"] == scale]
        stored = sub[f"{scale}_h0_landscape_integral"]
        worst = max(worst, float((sub["integral_removed"] - stored).abs().max()))
    out["recompute_check"] = {"largest_difference_integral": worst}

    diag = manifest.assign(diagonal_nm=np.hypot(manifest["size_x_nm"], manifest["size_y_nm"]))
    both = features.merge(diag[KEY + ["diagonal_nm"]], on=KEY)
    cols = [c for c in features.columns if c.startswith(FEATURE_PREFIXES)]
    for (source, marker), grp in both.groupby(["source", "marker"]):
        rhos = {}
        for c in cols:
            ok = grp[c].notna()
            if ok.sum() > 10 and grp.loc[ok, c].nunique() > 1:
                rhos[c] = rho(grp.loc[ok, c], grp.loc[ok, "diagonal_nm"])
        top = max(rhos, key=lambda c: abs(rhos[c]))
        out["feature_ceiling"].append(
            {
                "source": source,
                "marker": marker,
                "n_features": len(rhos),
                "largest_abs_rho": abs(rhos[top]),
                "feature": top,
                "n_above_flagged_cutoff": sum(abs(v) > FLAGGED_CUTOFF for v in rhos.values()),
                "n_above_excluded_cutoff": sum(abs(v) > EXCLUDED_CUTOFF for v in rhos.values()),
            }
        )
    return out


def write_summary(result: dict, path: Path) -> None:
    lines = ["STEP 22: infinite H0 bar against nucleus size", "=" * 70, ""]
    lines.append("Spearman correlation of the H0 landscape scalars with the bounding diagonal")
    lines.append("  (kept = infinite bar left in, removed = as in step 1)")
    for r in result["infinite_bar"]:
        lines.append(
            f"  {r['source']}/{r['marker']}/{r['scale']} (n={r['n']}): "
            f"integral kept {r['rho_integral_kept']:.3f}, peak kept {r['rho_peak_kept']:.3f}; "
            f"integral removed {r['rho_integral_removed']:.3f}, peak removed {r['rho_peak_removed']:.3f}"
        )
    lines += ["", "Largest absolute correlation with the diagonal over all features of the feature matrix"]
    for r in result["feature_ceiling"]:
        lines.append(
            f"  {r['source']}/{r['marker']}: {r['largest_abs_rho']:.3f} ({r['feature']}; "
            f"{r['n_features']} features, {r['n_above_flagged_cutoff']} above {FLAGGED_CUTOFF}, "
            f"{r['n_above_excluded_cutoff']} above {EXCLUDED_CUTOFF})"
        )
    difference = result["recompute_check"]["largest_difference_integral"]
    lines += ["", f"Largest difference to the stored integral: {difference:.2e}"]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()
    project = args.project_dir
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    diagrams = pd.read_csv(project / "diagrams/diagram_manifest.csv", dtype={"replicate": str})
    logger.info("Rebuilding H0 landscape scalars from %d cached diagrams", len(diagrams))
    rebuilt = rebuild(manifest, diagrams, project)
    result = analyse(rebuilt, features, manifest)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    with open(args.results_dir / "step22_infinite_bar_diagnostic.json", "w") as fh:
        json.dump(result, fh, indent=1)
    write_summary(result, args.results_dir / "step22_summary.txt")
    logger.info("Wrote %s", args.results_dir / "step22_summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
