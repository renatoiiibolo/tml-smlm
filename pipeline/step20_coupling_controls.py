#!/usr/bin/env python3
"""Within-nucleus coupling under added controls, with intervals (View 3 and View 2, tier T5).

Supports: Figs. 5 and 6; Supplemental Material S5.

For each cell line the script correlates the two markers' per-nucleus read-outs (whole-diagram Wasserstein
displacement from control for View 3, persistence-landscape value at the seed-confirmed grid position for View 2)
at five levels of control: raw, timepoint removed, timepoint and localization count removed (the audited level of
steps 8 and 12), the audited level plus the masked nuclear area, and the same with logarithms of count and area.
Each correlation carries a 95% percentile bootstrap interval over nuclei, with the residualization refit in every
resample. For View 3 the script also reports the cancer-minus-normal difference of the coefficient per archive,
with a bootstrap interval and a Fisher z check (Bonett and Wright standard error for Spearman coefficients).
View 2 is computed pooled, as in step 12, and by cell line.

The masked area is read from the second header line of every nucleus file. Each marker is adjusted for the count
and the area of its own nucleus file, as in step 8.

Run from the project directory (the one holding data/, diagrams/ and results/):
    python step20_coupling_controls.py --project-dir . --results-dir results
"""

import argparse
import hashlib
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

import step6_sparse_localization as s6
from step8_paired_cross_marker import KEY_COLS, MIN_PAIRS_FOR_CORR, _round_p
from step12_sparse_localization_coupling import (
    PANEL_COUPLING,
    _load_dgm,
    _tp_label,
    build_marker_landscape,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

N_BOOT = 2000
SEED_BASE = 20
LEVELS = ["raw", "timepoint", "timepoint_count", "timepoint_count_area", "timepoint_count_area_log"]
LEVEL_LABEL = {
    "raw": "raw",
    "timepoint": "timepoint removed",
    "timepoint_count": "timepoint and count removed (audited)",
    "timepoint_count_area": "timepoint, count and area removed",
    "timepoint_count_area_log": "timepoint, log count and log area removed",
}
MARKER_PAIRS = {"kuentzelmann": ("53BP1", "yH2AX"), "hahn": ("Mre11", "yH2AX")}
CANCER = {"U87": "cancer", "MCF7": "cancer", "NHDF": "normal", "HGF": "normal"}


def read_masked_area(project_dir: Path, nucleus_file: str) -> float:
    """Masked area in nm^2: seventh value of the second header line of a nucleus file."""
    with open((project_dir / nucleus_file).resolve()) as fh:
        fh.readline()
        return float(fh.readline().strip().split(",")[6])


def areas_from_structure(structure: Path, manifest: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Masked areas from a JSON summary of the nucleus-file headers, checked against the feature matrix."""
    with open(structure) as fh:
        index = {
            x["path"]: x["tables"][1]["header"]
            for x in json.load(fh)["files"]
            if x.get("metadata", {}).get("data_type") == "nucleus"
        }
    areas, mismatched = {}, 0
    counts = features.set_index(KEY_COLS)["n_localisations"]
    for _, r in manifest.iterrows():
        header = [float(v) for v in index[r["nucleus_file"].replace("../", "", 1)]]
        areas[r["nucleus_file"]] = header[6]
        mismatched += int(header[0] != counts.loc[tuple(r[c] for c in KEY_COLS)])
    if mismatched > 0.01 * len(manifest):
        raise ValueError(f"event count of the summary differs from the feature matrix in {mismatched} nuclei")
    return areas


def load_masked_areas(
    project_dir: Path, manifest: pd.DataFrame, cache: Path, features=None, structure=None
) -> dict:
    """Masked area of every nucleus file in the manifest, from a header summary or read once and cached."""
    if structure is not None:
        return areas_from_structure(structure, manifest, features)
    if cache.exists():
        stored = pd.read_csv(cache)
        if set(stored["nucleus_file"]) == set(manifest["nucleus_file"]):
            return dict(zip(stored["nucleus_file"], stored["masked_area_nm2"]))
    logger.info(f"reading the masked area of {len(manifest)} nucleus files")
    areas = {f: read_masked_area(project_dir, f) for f in manifest["nucleus_file"]}
    pd.DataFrame({"nucleus_file": list(areas), "masked_area_nm2": list(areas.values())}).to_csv(
        cache, index=False
    )
    return areas


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(digest[:8], 16) + SEED_BASE


def _design(codes, covariates):
    """Intercept, timepoint dummies (first level dropped) and covariate columns."""
    levels = np.unique(codes)
    columns = [np.ones(len(codes))] + [(codes == lv).astype(float) for lv in levels[1:]]
    return np.column_stack(columns + [np.asarray(c, dtype=float) for c in covariates])


def _residuals(values, codes, covariates):
    design = _design(codes, covariates)
    beta, *_ = np.linalg.lstsq(design, np.asarray(values, dtype=float), rcond=None)
    return np.asarray(values, dtype=float) - design @ beta


def _covariates(arr, level):
    """Covariate columns of marker a and marker b at one level of control."""
    if level in ("raw", "timepoint"):
        return [], []
    if level == "timepoint_count":
        return [arr["count_a"]], [arr["count_b"]]
    if level == "timepoint_count_area":
        return [arr["count_a"], arr["area_a"]], [arr["count_b"], arr["area_b"]]
    return [np.log(arr["count_a"]), np.log(arr["area_a"])], [np.log(arr["count_b"]), np.log(arr["area_b"])]


def _arrays(t: pd.DataFrame) -> dict:
    keys = ["value_a", "value_b", "count_a", "count_b", "area_a", "area_b"]
    out = {k: t[k].to_numpy(dtype=float) for k in keys}
    out["codes"] = pd.factorize(t["timepoint_label"])[0]
    return out


def _subset(arr: dict, idx) -> dict:
    return {k: v[idx] for k, v in arr.items()}


def correlate_arrays(arr: dict, level: str):
    """Spearman coefficient and p of the two read-outs at one level of control."""
    if level == "raw":
        return spearmanr(arr["value_a"], arr["value_b"])
    cov_a, cov_b = _covariates(arr, level)
    return spearmanr(
        _residuals(arr["value_a"], arr["codes"], cov_a), _residuals(arr["value_b"], arr["codes"], cov_b)
    )


def correlate(t: pd.DataFrame, level: str):
    return correlate_arrays(_arrays(t), level)


def _spearman_fast(x, y) -> float:
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_rho(t: pd.DataFrame, level: str, seed: int, n_boot: int = N_BOOT) -> np.ndarray:
    """Percentile bootstrap over nuclei; the residualization is refit in every resample."""
    arr = _arrays(t)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        s = _subset(arr, rng.integers(0, len(t), len(t)))
        if level == "raw":
            out[b] = _spearman_fast(s["value_a"], s["value_b"])
        else:
            cov_a, cov_b = _covariates(s, level)
            out[b] = _spearman_fast(
                _residuals(s["value_a"], s["codes"], cov_a), _residuals(s["value_b"], s["codes"], cov_b)
            )
    return out


def fisher_difference(rho1, n1, rho2, n2):
    """Difference of two Spearman coefficients on the Fisher z scale (Bonett and Wright standard error)."""
    z1, z2 = np.arctanh(rho1), np.arctanh(rho2)
    se = np.sqrt((1 + rho1**2 / 2) / (n1 - 3) + (1 + rho2**2 / 2) / (n2 - 3))
    diff = z1 - z2
    return {
        "z_difference": float(diff),
        "se": float(se),
        "ci_lo": float(diff - 1.96 * se),
        "ci_hi": float(diff + 1.96 * se),
        "p": _round_p(2 * (1 - norm.cdf(abs(diff / se)))),
    }


def view3_pairs(manifest, features, step8_csv: pd.DataFrame, areas: dict, source: str, cell_type: str):
    """The pairs of step 8 with each nucleus file's count and masked area attached."""
    marker_a, marker_b = MARKER_PAIRS[source]
    m = manifest[(manifest["source"] == source) & (manifest["cell_type"] == cell_type)]
    cluster_to_key = {r["cluster_file"]: tuple(r[c] for c in KEY_COLS) for _, r in m.iterrows()}
    nucleus_of = {tuple(r[c] for c in KEY_COLS): r["nucleus_file"] for _, r in m.iterrows()}
    feat = {tuple(r[c] for c in KEY_COLS): r for _, r in features.iterrows()}
    rows = []
    for _, a_row in m[m["marker"] == marker_a].iterrows():
        a_key = tuple(a_row[c] for c in KEY_COLS)
        partner = a_row.get("co_stain_partner")
        if not isinstance(partner, str) or partner not in cluster_to_key:
            continue
        b_key = cluster_to_key[partner]
        if b_key[2] != marker_b or a_row.get("co_stain_size_check") not in (None, "agree"):
            continue
        if a_key not in feat or b_key not in feat:
            continue
        rows.append((a_key, b_key))
    stored = step8_csv[(step8_csv["source"] == source) & (step8_csv["cell_type"] == cell_type)].reset_index(
        drop=True
    )
    if len(stored) != len(rows):
        raise ValueError(
            f"{source}/{cell_type}: {len(rows)} pairs rebuilt but {len(stored)} stored by step 8"
        )
    table = []
    for (a_key, b_key), (_, s) in zip(rows, stored.iterrows()):
        if (a_key[4], b_key[4]) != (str(s[f"{marker_a}_replicate"]), str(s[f"{marker_b}_replicate"])):
            raise ValueError(f"{source}/{cell_type}: pair order differs from step 8")
        table.append(
            {
                "cell_type": cell_type,
                "timepoint_label": s["timepoint_label"],
                "is_control": bool(s["is_control"]),
                "value_a": float(s[f"{marker_a}_displacement"]),
                "value_b": float(s[f"{marker_b}_displacement"]),
                "count_a": float(s[f"{marker_a}_n_localisations"]),
                "count_b": float(s[f"{marker_b}_n_localisations"]),
                "area_a": areas[nucleus_of[a_key]],
                "area_b": areas[nucleus_of[b_key]],
            }
        )
    return pd.DataFrame(table)


def view2_pairs(manifest, fm, diagrams_dir: Path, areas: dict, panel: dict):
    """Landscape values of the two markers at the panel's confirmed position, as in step 12, with area attached."""
    source, marker_a, marker_b = panel["source"], panel["marker_a"], panel["marker_b"]
    scale, arr_key, k, core = panel["scale"], panel["key"], panel["k"], panel["core_a"]
    both = fm[(fm["source"] == source) & (fm["marker"].isin([marker_a, marker_b]))].reset_index(drop=True)
    pooled = [d for d in (_load_dgm(diagrams_dir, r, arr_key) for _, r in both.iterrows()) if d is not None]
    grid = s6._build_grid([s6._clean(d) for d in pooled])
    covar_col = s6.SCALE_COVAR.get(scale, "n_localisations")
    sub_a, lr_a = build_marker_landscape(fm, diagrams_dir, source, marker_a, arr_key, k, grid, covar_col)
    sub_b, lr_b = build_marker_landscape(fm, diagrams_dir, source, marker_b, arr_key, k, grid, covar_col)
    sub_a, sub_b = sub_a.copy(), sub_b.copy()
    sub_a["_value"], sub_b["_value"] = lr_a[:, core].mean(axis=1), lr_b[:, core].mean(axis=1)
    m = manifest[(manifest["source"] == source) & (manifest["marker"].isin([marker_a, marker_b]))]
    cluster_to_key = {r["cluster_file"]: tuple(r[c] for c in KEY_COLS) for _, r in m.iterrows()}
    nucleus_of = {tuple(r[c] for c in KEY_COLS): r["nucleus_file"] for _, r in m.iterrows()}
    a_lookup = {tuple(r[c] for c in KEY_COLS): r for _, r in sub_a.iterrows()}
    b_lookup = {tuple(r[c] for c in KEY_COLS): r for _, r in sub_b.iterrows()}
    table = []
    for _, a_row in m[m["marker"] == marker_a].iterrows():
        a_key = tuple(a_row[c] for c in KEY_COLS)
        partner = a_row.get("co_stain_partner")
        if not isinstance(partner, str) or partner not in cluster_to_key:
            continue
        b_key = cluster_to_key[partner]
        if b_key[2] != marker_b or a_row.get("co_stain_size_check") not in (None, "agree"):
            continue
        a_feat, b_feat = a_lookup.get(a_key), b_lookup.get(b_key)
        if a_feat is None or b_feat is None:
            continue
        table.append(
            {
                "cell_type": a_key[1],
                "timepoint_label": _tp_label(a_feat["timepoint_h"]),
                "is_control": bool(a_feat["is_control"]),
                "value_a": a_feat["_value"],
                "value_b": b_feat["_value"],
                "count_a": float(a_feat[covar_col]),
                "count_b": float(b_feat[covar_col]),
                "area_a": areas[nucleus_of[a_key]],
                "area_b": areas[nucleus_of[b_key]],
            }
        )
    return pd.DataFrame(table)


def summarise(table: pd.DataFrame, view: str, archive: str, group: str, subset: str, panel: str = ""):
    """One row per level: n, coefficient, p, bootstrap interval."""
    rows = []
    for level in LEVELS:
        if len(table) < MIN_PAIRS_FOR_CORR:
            continue
        rho, p = correlate(table, level)
        boot = bootstrap_rho(table, level, stable_seed(view, archive, group, subset, panel, level))
        rows.append(
            {
                "view": view,
                "archive": archive,
                "panel": panel,
                "group": group,
                "subset": subset,
                "level": level,
                "n": int(len(table)),
                "rho": round(float(rho), 4),
                "p": _round_p(p),
                "ci_lo": round(float(np.percentile(boot, 2.5)), 4),
                "ci_hi": round(float(np.percentile(boot, 97.5)), 4),
                "boot_draws": boot.tolist() if level in ("timepoint_count", "timepoint_count_area") else None,
            }
        )
    return rows


def difference_rows(rows, view: str, archive: str, subset: str, panel: str = ""):
    """Cancer-minus-normal difference per level from the stored bootstrap draws and the Fisher z check."""
    out = []
    for level in LEVELS:
        pick = {
            r["group"]: r
            for r in rows
            if (r["view"], r["archive"], r["subset"], r["panel"], r["level"])
            == (view, archive, subset, panel, level)
        }
        cancer = [g for g in pick if CANCER.get(g) == "cancer"]
        normal = [g for g in pick if CANCER.get(g) == "normal"]
        if not cancer or not normal:
            continue
        c, nrm = pick[cancer[0]], pick[normal[0]]
        fisher = fisher_difference(c["rho"], c["n"], nrm["rho"], nrm["n"])
        entry = {
            "view": view,
            "archive": archive,
            "panel": panel,
            "subset": subset,
            "level": level,
            "cancer": cancer[0],
            "normal": normal[0],
            "rho_cancer": c["rho"],
            "rho_normal": nrm["rho"],
            "difference": round(c["rho"] - nrm["rho"], 4),
            "fisher_z": fisher,
        }
        if c["boot_draws"] is not None and nrm["boot_draws"] is not None:
            d = np.asarray(c["boot_draws"]) - np.asarray(nrm["boot_draws"])
            entry["boot_ci_lo"] = round(float(np.percentile(d, 2.5)), 4)
            entry["boot_ci_hi"] = round(float(np.percentile(d, 97.5)), 4)
        out.append(entry)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--skip-view2", action="store_true", help="compute View 3 only")
    ap.add_argument(
        "--structure", type=Path, default=None, help="JSON summary of the nucleus-file headers (optional)"
    )
    args = ap.parse_args()
    project = args.project_dir.resolve()
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    step8 = pd.read_csv(
        args.results_dir / "step8_paired_dataset.csv",
        dtype={"53BP1_replicate": str, "yH2AX_replicate": str, "Mre11_replicate": str},
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    areas = load_masked_areas(
        project, manifest, args.results_dir / "step20_masked_area.csv", features, args.structure
    )

    rows = []
    differences = []
    for source in MARKER_PAIRS:
        tables = {
            ct: view3_pairs(manifest, features, step8, areas, source, ct)
            for ct in sorted(features[features["source"] == source]["cell_type"].unique())
        }
        for ct, t in tables.items():
            logger.info(f"View 3, {source}/{ct}: {len(t)} pairs")
            for subset, sel in (
                ("all", t),
                ("irradiated", t[~t["is_control"]]),
                ("sham", t[t["is_control"]]),
            ):
                rows += summarise(sel.reset_index(drop=True), "view3", source, ct, subset)
        for subset in ("all", "irradiated"):
            differences += difference_rows(rows, "view3", source, subset)

    if not args.skip_view2:
        diagrams = project / "diagrams"
        for panel in PANEL_COUPLING:
            label = f"{panel['source']}/{panel['marker_a']}-{panel['marker_b']}/{panel['key']}"
            t = view2_pairs(manifest, features, diagrams, areas, panel)
            logger.info(f"View 2, {label}: {len(t)} pairs")
            rows += summarise(t.assign(cell_type="pooled"), "view2", panel["source"], "pooled", "all", label)
            for ct, sub in t.groupby("cell_type"):
                for subset, sel in (("all", sub), ("irradiated", sub[~sub["is_control"]])):
                    rows += summarise(sel.reset_index(drop=True), "view2", panel["source"], ct, subset, label)
            for subset in ("all", "irradiated"):
                differences += difference_rows(rows, "view2", panel["source"], subset, label)

    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "boot_draws"} for r in rows])
    flat.to_csv(args.results_dir / "step20_coupling_controls.csv", index=False)
    with open(args.results_dir / "step20_coupling_controls.json", "w") as fh:
        json.dump(
            {
                "levels": LEVEL_LABEL,
                "bootstrap_draws": N_BOOT,
                "estimates": [{k: v for k, v in r.items() if k != "boot_draws"} for r in rows],
                "cancer_minus_normal": differences,
            },
            fh,
            indent=2,
        )
    with open(args.results_dir / "step20_summary.txt", "w") as fh:
        fh.write("step20_coupling_controls: summary\n" + "=" * 70 + "\n\n")
        for r in rows:
            if r["level"] in ("timepoint_count", "timepoint_count_area"):
                fh.write(
                    f"{r['view']} {r['archive']} {r['panel']} {r['group']} [{r['subset']}] {r['level']}: "
                    f"n={r['n']} rho={r['rho']} p={r['p']} 95% CI [{r['ci_lo']}, {r['ci_hi']}]\n"
                )
        fh.write("\nCancer minus normal\n")
        for d in differences:
            if d["level"] in ("timepoint_count", "timepoint_count_area"):
                fh.write(
                    f"{d['view']} {d['archive']} {d['panel']} [{d['subset']}] {d['level']}: diff={d['difference']} "
                    f"boot CI [{d.get('boot_ci_lo')}, {d.get('boot_ci_hi')}] "
                    f"fisher z CI [{d['fisher_z']['ci_lo']:.3f}, {d['fisher_z']['ci_hi']:.3f}] p={d['fisher_z']['p']}\n"
                )
    logger.info("step20 complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
