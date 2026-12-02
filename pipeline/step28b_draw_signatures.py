#!/usr/bin/env python3
"""The coupling and the spatial-scale signatures on one draw of the capped clouds (View 3 and View 2).

Supports: Sections III C and III F; Supplemental Material S2 and S5.

Given the diagrams of one draw (step 28a), or the published ones, this step runs the steps that the two signatures
rest on, unchanged, and collects what the paper reports from them:

  view3   The control reference of every cell line and marker (Frechet mean and variance of the unirradiated
          nuclei, as in step 7, section B), the per-nucleus displacement from it (step 8 itself), and the audited
          coupling (timepoint and count removed) of each cell line with the cancer-minus-normal difference and its
          bootstrap interval over nuclei (the functions of step 20).
  view2   Steps 10 and 11 themselves: the balanced accuracy and the selected positions of the three panels of
          Fig. 9 with six cross-validation seeds, and the selected position at every timepoint, with the positions
          converted to nanometers on the grid of the draw; then the audited coupling of the landscape value at the
          confirmed position of each coupling panel (step 20), where the diagrams of the panel are present.

Run from the project directory (the one holding data/ and the diagrams folders), with OMP_NUM_THREADS=1:
    python step28b_draw_signatures.py --draw 101 --n-jobs 3
    python step28b_draw_signatures.py --diagrams diagrams --results-dir results_published --n-jobs 3

Outputs, in the results folder of the draw (results_draw<draw> by default): the control references, the outputs of
steps 8, 10 and 11, and step28b_summary.json. Each stage is skipped when its output is present.
"""

import argparse
import json
import logging
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import wasserstein_utils as wu
import step6_sparse_localization as s6
import step7_population_geometry as s7
import step10_sparse_localization_robustness as s10
import step20_coupling_controls as s20
from step12_sparse_localization_coupling import PANEL_COUPLING

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

LEVEL = "timepoint_count"
N_BOOT = 2000


def control_references(df: pd.DataFrame, diagrams: Path, out_dir: Path, n_jobs: int) -> Path:
    """Frechet mean and variance of the unirradiated nuclei of every (source, cell type, marker), as in step 7."""
    cache = out_dir / "controls"
    cache.mkdir(exist_ok=True)
    reference = {"section_B_baseline_return": {}}
    for (source, cell_type, marker), sub in df.groupby(["source", "cell_type", "marker"]):
        control = sub[sub["is_control"].astype(bool)]
        slug = f"{source}_{cell_type}_{marker}"
        path = cache / f"{slug}.json"
        if not path.exists():
            dgms = [d for d in (s7.load_diagram(diagrams, r) for _, r in control.iterrows()) if d is not None]
            if len(dgms) < s7.MIN_PER_GROUP_TEST:
                continue
            D = wu.pairwise_distance_matrix(dgms, n_jobs=n_jobs)
            mean, _ = wu.frechet_mean(dgms, D=D, n_jobs=n_jobs)
            variance = wu.frechet_variance(dgms, mean)
            path.write_text(json.dumps({"n": len(dgms), "mean": mean.tolist(), "variance": variance}))
            logger.info(f"  control reference {slug}: {len(dgms)} nuclei")
        stored = json.loads(path.read_text())
        reference["section_B_baseline_return"].setdefault(source, {})[f"{cell_type}/{marker}"] = {
            "control_frechet_mean": stored["mean"],
            "control_frechet_variance": stored["variance"],
        }
    out = out_dir / "controls_step7_format.json"
    out.write_text(json.dumps(reference))
    return out


def run_step(script: str, args: list, log: Path) -> None:
    logger.info(f"  running {script}")
    with open(log, "w") as fh:
        result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / script), *map(str, args)], stdout=fh, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"{script} failed; see {log}")


def coupling_rows(tables: dict, view: str, archive: str, panel: str, seed_parts: tuple) -> dict:
    """Audited coefficient of each cell line, the difference and its bootstrap interval over nuclei."""
    rho, boot = {}, {}
    for ct, t in tables.items():
        t = t.reset_index(drop=True)
        rho[ct] = float(s20.correlate(t, LEVEL)[0])
        boot[ct] = s20.bootstrap_rho(t, LEVEL, s20.stable_seed("step28b", view, archive, panel, ct, *seed_parts), N_BOOT)
    cancer = [ct for ct in tables if s20.CANCER.get(ct) == "cancer"][0]
    normal = [ct for ct in tables if s20.CANCER.get(ct) == "normal"][0]
    diff = boot[cancer] - boot[normal]
    return {
        "view": view,
        "archive": archive,
        "panel": panel,
        "cancer": cancer,
        "normal": normal,
        "n": {ct: int(len(t)) for ct, t in tables.items()},
        "rho_cancer": round(rho[cancer], 4),
        "rho_normal": round(rho[normal], 4),
        "difference": round(rho[cancer] - rho[normal], 4),
        "bootstrap_ci_cancer": [round(float(v), 4) for v in np.percentile(boot[cancer], [2.5, 97.5])],
        "bootstrap_ci_normal": [round(float(v), 4) for v in np.percentile(boot[normal], [2.5, 97.5])],
        "bootstrap_ci_difference": [round(float(v), 4) for v in np.percentile(diff, [2.5, 97.5])],
    }


def view3(project, manifest, features, diagrams, out_dir, n_jobs, label) -> list:
    reference = control_references(features, diagrams, out_dir, n_jobs)
    if not (out_dir / "step8_paired_dataset.csv").exists():
        step8_args = [
            "--diagrams", diagrams,
            "--manifest", project / "data/manifest.csv",
            "--features", project / "data/feature_matrix.csv",
            "--step7-json", reference,
            "--results-dir", out_dir,
        ]
        run_step("step8_paired_cross_marker.py", step8_args, out_dir / "step8.log")
    step8 = pd.read_csv(
        out_dir / "step8_paired_dataset.csv",
        dtype={"53BP1_replicate": str, "yH2AX_replicate": str, "Mre11_replicate": str},
    )
    areas = s20.load_masked_areas(project, manifest, project / "results/step20_masked_area.csv", features)
    rows = []
    for source in s20.MARKER_PAIRS:
        tables = {
            ct: s20.view3_pairs(manifest, features, step8, areas, source, ct)
            for ct in sorted(features[features["source"] == source]["cell_type"].unique())
        }
        rows.append(coupling_rows(tables, "view3", source, "", (label,)))
        logger.info(f"  view3 {source}: difference {rows[-1]['difference']} {rows[-1]['bootstrap_ci_difference']}")
    return rows


def panel_grid(features: pd.DataFrame, diagrams: Path, panel: dict) -> np.ndarray:
    sub = features[(features["source"] == panel["source"]) & (features["marker"] == panel["marker"])]
    dgms = [s6._load_dgm(diagrams, row, panel["key"]) for _, row in sub.iterrows()]
    return s6.vectorise(dgms, panel["k"])[1]


def view2(project, manifest, features, diagrams, out_dir, label) -> dict:
    steps = [
        ("step10_sparse_localization_robustness.py", "step10_fl_robustness.json"),
        ("step11_sparse_localization_temporal.py", "step11_temporal_position.json"),
    ]
    for script, name in steps:
        if not (out_dir / name).exists():
            step_args = ["--diagrams", diagrams, "--features", project / "data/feature_matrix.csv", "--results-dir", out_dir]
            run_step(script, step_args, out_dir / ("step" + script.split("step")[1].split("_")[0] + ".log"))
    robustness = json.loads((out_dir / "step10_fl_robustness.json").read_text())
    temporal = json.loads((out_dir / "step11_temporal_position.json").read_text())
    panels = {}
    for panel in s10.HEADLINE_PANELS:
        name = f"{panel['source']}/{panel['marker']}/{panel['key']}/lambda{panel['k']}"
        grid = panel_grid(features, diagrams, panel)
        cv = robustness["cv_seed_sensitivity"][name]
        trajectory = []
        for point in temporal[name]["trajectory"]:
            core = point.get("seed_stable_core") or []
            trajectory.append(
                {
                    "timepoint": point["timepoint"],
                    "seed_stable_core_nm": [round(float(grid[i]), 1) for i in core],
                    "no_signal": bool(point.get("all_seeds_selected_zero", False)),
                    "resid_ba_mean": point.get("resid_ba_mean"),
                }
            )
        panels[name] = {
            "balanced_accuracy_seed42": cv["per_seed"][0]["resid_ba"],
            "balanced_accuracy_mean_six_seeds": cv["resid_ba_mean"],
            "mean_pairwise_jaccard": cv["mean_pairwise_jaccard"],
            "selected_positions_nm_seed42": [round(float(grid[i]), 1) for i in cv["per_seed"][0]["selected_indices"]],
            "grid_range_nm": [round(float(grid[0]), 1), round(float(grid[-1]), 1)],
            "trajectory": trajectory,
        }
    areas = s20.load_masked_areas(project, manifest, project / "results/step20_masked_area.csv", features)
    coupling = []
    for panel in PANEL_COUPLING:
        name = f"{panel['source']}/{panel['marker_a']}-{panel['marker_b']}/{panel['key']}"
        try:
            table = s20.view2_pairs(manifest, features, diagrams, areas, panel)
            tables = {ct: sub.reset_index(drop=True) for ct, sub in table.groupby("cell_type")}
            coupling.append(coupling_rows(tables, "view2", panel["source"], name, (label,)))
            if not np.isfinite(coupling[-1]["difference"]):
                raise ValueError("coupling is not finite: the diagrams of one marker are empty")
            logger.info(f"  view2 coupling {name}: difference {coupling[-1]['difference']}")
        except Exception as error:  # the diagrams of this panel are not in the folder
            logger.info(f"  view2 coupling {name}: skipped ({type(error).__name__})")
    return {"panels": panels, "coupling": coupling}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--draw", type=int, default=None)
    ap.add_argument("--diagrams", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--parts", nargs="+", default=["view3", "view2"], choices=["view3", "view2"])
    args = ap.parse_args()
    project = args.project_dir
    diagrams = args.diagrams or project / f"diagrams_draw{args.draw}"
    out_dir = args.results_dir or project / f"results_draw{args.draw}"
    out_dir.mkdir(parents=True, exist_ok=True)
    label = str(args.draw if args.draw is not None else "published")
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    summary = {"draw": label, "diagrams": str(diagrams)}
    path = out_dir / "step28b_summary.json"
    if path.exists():
        summary.update(json.loads(path.read_text()))
    if "view3" in args.parts:
        summary["view3"] = view3(project, manifest, features, diagrams, out_dir, args.n_jobs, label)
    if "view2" in args.parts:
        summary["view2"] = view2(project, manifest, features, diagrams, out_dir, label)
    path.write_text(json.dumps(summary, indent=1))
    logger.info(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
