#!/usr/bin/env python3
"""Within-nucleus coupling resampled by whole groups of nuclei (View 3 and View 2, tier T5).

Supports: Sec. II G; Supplemental Material S5.

Neither archive identifies a coverslip or a culture, but the nuclei of one cell line come in groups that were
fixed, stained and imaged together: one group per timepoint and per irradiated or unirradiated treatment. The
nucleus is the unit of every interval of step 20. This step asks how much of the audited coupling difference
(timepoint and localization count removed) depends on those groups, in three ways:

  1. A bootstrap over groups. Within each cell line the groups are drawn with replacement, all nuclei of a drawn
     group enter the resample, and the residualization is refit in every draw. The interval of the cancer-minus-
     normal difference is the 2.5 and 97.5 percentiles of the paired draws.
  2. Dropping one timepoint at a time. All nuclei of one timepoint leave both cell lines (irradiated and
     unirradiated), the residualization is refit, and the difference is recomputed.
  3. Dropping one group at a time from one cell line.

The estimates of the complete tables are checked against step 20. The groups are not independent cultures; the
three analyses show whether the result depends on any one fixation and imaging session, and they cannot show
variance between cultures, which neither archive records.

Run from the project directory (the one holding data/, diagrams/ and results/):
    python step24_group_level_resampling.py --project-dir . --results-dir results

Outputs: results/step24_group_level_resampling.json, results/step24_drop_one.csv and results/step24_summary.txt.
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import step20_coupling_controls as s20
from step12_sparse_localization_coupling import PANEL_COUPLING

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_BOOT = 2000
LEVEL = "timepoint_count"
CHECK_TOLERANCE = 6e-4


def arrays(table: pd.DataFrame) -> dict:
    """Read-outs, counts, timepoint labels and group labels of one cell line."""
    out = {k: table[k].to_numpy(dtype=float) for k in ("value_a", "value_b", "count_a", "count_b")}
    out["labels"] = table["timepoint_label"].astype(str).to_numpy()
    out["group"] = np.where(table["is_control"].to_numpy(), "unirradiated ", "irradiated ") + out["labels"]
    return out


def audited_rho(arr: dict, idx=None) -> float:
    """Spearman coefficient after removing timepoint and count (the audited level), on a subset of rows."""
    idx = np.arange(len(arr["labels"])) if idx is None else np.asarray(idx)
    codes = pd.factorize(arr["labels"][idx])[0]
    a = s20._residuals(arr["value_a"][idx], codes, [arr["count_a"][idx]])
    b = s20._residuals(arr["value_b"][idx], codes, [arr["count_b"][idx]])
    return s20._spearman_fast(a, b)


def group_draws(cancer: dict, normal: dict, n_boot: int, seed: int):
    """Paired bootstrap draws of the two coefficients, resampling whole groups within each cell line."""
    rng = np.random.default_rng(seed)
    members = [{g: np.flatnonzero(arr["group"] == g) for g in pd.unique(arr["group"])} for arr in (cancer, normal)]
    draws, failed = [], 0
    for _ in range(n_boot):
        rho = []
        for arr, groups in zip((cancer, normal), members):
            names = list(groups)
            picked = rng.choice(len(names), len(names), replace=True)
            rho.append(audited_rho(arr, np.concatenate([groups[names[i]] for i in picked])))
        if np.all(np.isfinite(rho)):
            draws.append(rho)
        else:
            failed += 1
    return np.asarray(draws), failed


def interval(x: np.ndarray) -> list:
    return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]


def drop_row(label: dict, analysis: str, dropped: str, line: str, rho_c, rho_n, n_c: int, n_n: int) -> dict:
    return {
        **label,
        "analysis": analysis,
        "dropped": dropped,
        "line": line,
        "rho_cancer": round(rho_c, 4),
        "rho_normal": round(rho_n, 4),
        "difference": round(rho_c - rho_n, 4),
        "n_cancer": n_c,
        "n_normal": n_n,
    }


def analyse(cancer: pd.DataFrame, normal: pd.DataFrame, label: dict, n_boot: int, seed: int):
    """Bootstrap over groups and both drop-one analyses for one archive and one read-out."""
    ca, na = arrays(cancer), arrays(normal)
    rho_c, rho_n = audited_rho(ca), audited_rho(na)
    draws, failed = group_draws(ca, na, n_boot, seed)
    diff = draws[:, 0] - draws[:, 1]
    summary = {
        **label,
        "n_cancer": len(cancer),
        "n_normal": len(normal),
        "groups_cancer": int(len(set(ca["group"]))),
        "groups_normal": int(len(set(na["group"]))),
        "rho_cancer": round(rho_c, 4),
        "rho_normal": round(rho_n, 4),
        "difference": round(rho_c - rho_n, 4),
        "group_bootstrap_difference_ci": interval(diff),
        "group_bootstrap_cancer_ci": interval(draws[:, 0]),
        "group_bootstrap_normal_ci": interval(draws[:, 1]),
        "group_bootstrap_share_nonpositive": round(float((np.sum(diff <= 0) + 1) / (len(diff) + 1)), 4),
        "group_bootstrap_draws": int(len(diff)),
        "group_bootstrap_failed": int(failed),
    }
    rows = []
    for tp in sorted(set(ca["labels"]) | set(na["labels"])):
        keep_c, keep_n = np.flatnonzero(ca["labels"] != tp), np.flatnonzero(na["labels"] != tp)
        rc, rn = audited_rho(ca, keep_c), audited_rho(na, keep_n)
        rows.append(drop_row(label, "drop_timepoint", tp, "both", rc, rn, len(keep_c), len(keep_n)))
    for line, arr in (("cancer", ca), ("normal", na)):
        for group in pd.unique(arr["group"]):
            keep = np.flatnonzero(arr["group"] != group)
            rho = audited_rho(arr, keep)
            if line == "cancer":
                rows.append(drop_row(label, "drop_group", group, line, rho, rho_n, len(keep), len(normal)))
            else:
                rows.append(drop_row(label, "drop_group", group, line, rho_c, rho, len(cancer), len(keep)))
    return summary, rows


def check_against_step20(summary: dict, step20: pd.DataFrame, cancer: str, normal: str) -> dict:
    """Largest difference between the coefficients recomputed here and those stored by step 20."""
    worst = 0.0
    for group, rho in ((cancer, summary["rho_cancer"]), (normal, summary["rho_normal"])):
        hit = step20[
            (step20["view"] == summary["view"])
            & (step20["archive"] == summary["archive"])
            & (step20["group"] == group)
            & (step20["subset"] == "all")
            & (step20["level"] == LEVEL)
            & (step20["panel"].fillna("") == summary["panel"])
        ]
        if len(hit) != 1:
            raise ValueError(f"step 20 holds {len(hit)} rows for {summary['view']} {summary['archive']} {group}")
        worst = max(worst, abs(float(hit["rho"].iloc[0]) - rho))
    if worst > CHECK_TOLERANCE:
        raise ValueError(f"{summary['archive']} {summary['panel']}: step 20 differs by {worst:.4f}")
    return {"largest_difference_to_step20": round(worst, 5)}


def nucleus_interval(step20_json: dict, summary: dict) -> list:
    """Bootstrap interval of the difference over nuclei, as stored by step 20."""
    for d in step20_json["cancer_minus_normal"]:
        if (d["view"], d["archive"], d["panel"], d["subset"], d["level"]) == (
            summary["view"],
            summary["archive"],
            summary["panel"],
            "all",
            LEVEL,
        ):
            return [d["boot_ci_lo"], d["boot_ci_hi"]]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--skip-view2", action="store_true", help="compute View 3 only")
    args = ap.parse_args()
    project = args.project_dir.resolve()
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    step8 = pd.read_csv(
        args.results_dir / "step8_paired_dataset.csv",
        dtype={"53BP1_replicate": str, "yH2AX_replicate": str, "Mre11_replicate": str},
    )
    step20 = pd.read_csv(args.results_dir / "step20_coupling_controls.csv")
    with open(args.results_dir / "step20_coupling_controls.json") as fh:
        step20_json = json.load(fh)
    areas = s20.load_masked_areas(project, manifest, args.results_dir / "step20_masked_area.csv", features)

    jobs = []
    for source in s20.MARKER_PAIRS:
        tables = {
            ct: s20.view3_pairs(manifest, features, step8, areas, source, ct)
            for ct in sorted(features[features["source"] == source]["cell_type"].unique())
        }
        jobs.append(({"view": "view3", "archive": source, "panel": ""}, tables))
    if not args.skip_view2:
        for panel in PANEL_COUPLING:
            label = f"{panel['source']}/{panel['marker_a']}-{panel['marker_b']}/{panel['key']}"
            table = s20.view2_pairs(manifest, features, project / "diagrams", areas, panel)
            tables = {ct: sub.reset_index(drop=True) for ct, sub in table.groupby("cell_type")}
            jobs.append(({"view": "view2", "archive": panel["source"], "panel": label}, tables))

    summaries, rows = [], []
    for label, tables in jobs:
        cancer = [ct for ct in tables if s20.CANCER.get(ct) == "cancer"][0]
        normal = [ct for ct in tables if s20.CANCER.get(ct) == "normal"][0]
        seed = s20.stable_seed("step24", label["view"], label["archive"], label["panel"])
        summary, drops = analyse(
            tables[cancer], tables[normal], {**label, "cancer": cancer, "normal": normal}, args.n_boot, seed
        )
        summary.update(check_against_step20(summary, step20, cancer, normal))
        summary["nucleus_bootstrap_difference_ci_step20"] = nucleus_interval(step20_json, summary)
        logger.info(
            f"{label['view']} {label['archive']} {label['panel']}: difference {summary['difference']}, "
            f"groups {summary['group_bootstrap_difference_ci']}, nuclei {summary['nucleus_bootstrap_difference_ci_step20']}"
        )
        summaries.append(summary)
        rows += drops

    args.results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.results_dir / "step24_drop_one.csv", index=False)
    with open(args.results_dir / "step24_group_level_resampling.json", "w") as fh:
        json.dump({"level": LEVEL, "bootstrap_draws": args.n_boot, "estimates": summaries}, fh, indent=2)
    write_summary(summaries, pd.DataFrame(rows), args.results_dir / "step24_summary.txt")
    logger.info("step24 complete")
    return 0


def write_summary(summaries: list, drops: pd.DataFrame, path: Path) -> None:
    lines = ["step24_group_level_resampling: summary", "=" * 70, ""]
    for s in summaries:
        lines.append(
            f"{s['view']} {s['archive']} {s['panel']} (audited level, {s['cancer']} minus {s['normal']}): "
            f"rho {s['rho_cancer']} and {s['rho_normal']}, difference {s['difference']}; "
            f"nucleus bootstrap {s['nucleus_bootstrap_difference_ci_step20']}; "
            f"group bootstrap {s['group_bootstrap_difference_ci']} "
            f"({s['groups_cancer']} and {s['groups_normal']} groups, {s['group_bootstrap_draws']} draws, "
            f"share of draws at or below zero {s['group_bootstrap_share_nonpositive']})"
        )
        sel = drops[
            (drops["view"] == s["view"])
            & (drops["archive"] == s["archive"])
            & (drops["panel"].fillna("") == s["panel"])
            & (drops["analysis"] == "drop_timepoint")
        ]
        lines.append(
            "  drop one timepoint: "
            + "; ".join(f"{r.dropped} {r.difference}" for r in sel.itertuples())
            + f"  (range {sel['difference'].min()} to {sel['difference'].max()})"
        )
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
