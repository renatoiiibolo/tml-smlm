#!/usr/bin/env python3
"""Draw-averaged estimates of the three signatures, and the noise floor of the capped subsample.

Supports: Section II A, Sections III B to III D and III F; Supplemental Material S2.

At the cap of 2,000 points a nucleus is represented by one random subsample, so its diagram, and every distance
computed from it, carries a sampling term that a nucleus below the cap does not have. Step 28 gave four diagrams of
every nucleus (the published draw and draws 101 to 103). This step uses them in the two ways that the literature on
subsampled persistent homology supports and that the single draw cannot give:

  noise    the noise floor. For every nucleus, the Wasserstein distance between its own diagrams on different draws
           (zero for a nucleus below the cap), set against the distance between nuclei. Also the mean distance of a
           pair of nuclei by the number of its members that are at the cap (0, 1 or 2), which shows how the cap
           structures the distance matrix.
  view2coupling  the coupling of View 2 on the landscape values at the position fixed on the published draw, averaged
           over the draws, with every leave-one-draw-out version.
  view3    estimates from distances averaged over the draws (the mean of metrics on one set of nuclei is a metric).
           (a) the audited coupling of View 3 on the displacements averaged over the draws, with every leave-one-draw-
           out version, so that convergence in the number of draws can be read; (b) the baseline-return tests of
           step 26 on the draw-averaged matrix, with the medoid statistic of step 7 as declared and, as a
           sensitivity analysis that does not read a medoid, an all-pairs statistic (energy distance; Rizzo and
           Szekely 2010), with the identity of the sham medoid on each draw.
  view2    bagged landscapes (Chazal et al. 2015): the landscape of every nucleus averaged over the draws on the grid
           of the published draw (persistence landscapes have unique means, Bubenik 2015), then the residualization,
           the smooth lasso, the nested balanced accuracy of step 23 and the selection-adjusted permutation null of
           step 25 on the averaged landscapes, for the three panels of step 11.

Nothing here replaces a published value: the published draw stays the declared analysis, and these are estimates of
the same quantities with the sampling term of the cap averaged out.

Run from the project directory, with OMP_NUM_THREADS=1:
    python step28d_bagged_estimates.py --parts noise view3 view2coupling --n-jobs 3
    python step28d_bagged_estimates.py --parts view2 --n-perm 1000 --panels kuentzelmann --n-jobs 3

Outputs: results/step28d_bagged_estimates.json and results/step28d_summary.txt (the parts are merged into one file).
"""

import argparse
import itertools
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

import wasserstein_utils as wu
import step1_topology_features as s1
import step6_sparse_localization as s6
import step10_sparse_localization_robustness as s10
import step20_coupling_controls as s20
import step23_strength_selection_diagnostic as s23
import step25_selection_adjusted_permutation as s25
import step26_count_adjustment_sensitivity as s26
import step28b_draw_signatures as s28b
from step12_sparse_localization_coupling import PANEL_COUPLING
from step7_population_geometry import _tp_label, load_diagram, medoid_distance_statistic

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

STRATA = [
    ("kuentzelmann", "NHDF", "53BP1"),
    ("kuentzelmann", "NHDF", "yH2AX"),
    ("kuentzelmann", "U87", "53BP1"),
    ("kuentzelmann", "U87", "yH2AX"),
    ("hahn", "HGF", "Mre11"),
    ("hahn", "HGF", "yH2AX"),
    ("hahn", "MCF7", "Mre11"),
    ("hahn", "MCF7", "yH2AX"),
]
N_PERM_TEST = 1999
DTYPES = {"53BP1_replicate": str, "yH2AX_replicate": str, "Mre11_replicate": str}


def sources(project: Path, draws: list) -> dict:
    """The published draw and the replicate draws: diagrams, cached matrices and the step 8 table of each."""
    out = {
        "published": {
            "diagrams": project / "diagrams",
            "matrices": project / "results/step26_matrices",
            "step8": project / "results/step8_paired_dataset.csv",
        }
    }
    for d in draws:
        out[str(d)] = {
            "diagrams": project / f"diagrams_draw{d}",
            "matrices": project / f"results_draw{d}/step28c_matrices",
            "step8": project / f"results_draw{d}/step8_paired_dataset.csv",
        }
    return out


def stratum_rows(features: pd.DataFrame, stratum: tuple) -> pd.DataFrame:
    source, cell_type, marker = stratum
    return features[
        (features["source"] == source) & (features["cell_type"] == cell_type) & (features["marker"] == marker)
    ].reset_index(drop=True)


def load_matrix(folder: Path, stratum: tuple, rows: pd.DataFrame) -> np.ndarray:
    slug = f"B_{stratum[0]}_{stratum[1]}_{stratum[2]}"
    order = pd.read_csv(folder / f"{slug}_nuclei.csv", dtype=str)
    if not rows[s26.KEY_COLUMNS].astype(str).equals(order):
        raise ValueError(f"{slug}: the cached matrix in {folder} holds other nuclei or another order")
    return np.load(folder / f"{slug}.npy")


# --------------------------------------------------------------------------- noise floor
def self_distance(row: pd.Series, folders: list) -> float:
    diagrams = [load_diagram(f, row) for f in folders]
    values = [
        wu.wasserstein_distance_2(a, b) if len(a) and len(b) else np.nan for a, b in itertools.combinations(diagrams, 2)
    ]
    return float(np.nanmean(values))


def part_noise(project, features, srcs, n_jobs) -> dict:
    folders = [s["diagrams"] for s in srcs.values()]
    result = {}
    for stratum in STRATA:
        rows = stratum_rows(features, stratum)
        own = Parallel(n_jobs=n_jobs)(delayed(self_distance)(r, folders) for _, r in rows.iterrows())
        own = np.asarray(own)
        at_cap = rows["n_localisations"].to_numpy() > s1.SCALE_C_MAX_PTS
        control = rows["is_control"].to_numpy()
        D = load_matrix(srcs["published"]["matrices"], stratum, rows)
        iu = np.triu_indices(len(rows), 1)
        members = at_cap[iu[0]].astype(int) + at_cap[iu[1]].astype(int)
        by_type = {
            str(k): {"pairs": int((members == k).sum()), "mean_distance": float(D[iu][members == k].mean())}
            for k in (0, 1, 2)
            if (members == k).any()
        }
        both = members == 2
        key = "/".join(stratum)
        result[key] = {
            "nuclei": int(len(rows)),
            "at_cap": int(at_cap.sum()),
            "sham": int(control.sum()),
            "sham_at_cap": int((control & at_cap).sum()),
            "median_own_distance_at_cap": float(np.median(own[at_cap])) if at_cap.any() else None,
            "own_distance_zero_below_cap": bool(np.all(own[~at_cap] < 1e-6)) if (~at_cap).any() else None,
            "median_distance_between_nuclei_at_cap": float(np.median(D[iu][both])) if both.any() else None,
            "mean_distance_by_members_at_cap": by_type,
        }
        r = result[key]
        r["own_over_between"] = (
            r["median_own_distance_at_cap"] / r["median_distance_between_nuclei_at_cap"] if both.any() else None
        )
        logger.info(f"  noise {key}: own {r['median_own_distance_at_cap']}, between {r['median_distance_between_nuclei_at_cap']}")
    return result


# --------------------------------------------------------------------------- view 3
def energy_statistic(R: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = R[np.ix_(a, b)].mean()
    saa, sbb = R[np.ix_(a, a)], R[np.ix_(b, b)]
    aa = (saa.sum() - np.trace(saa)) / (len(a) * (len(a) - 1))
    bb = (sbb.sum() - np.trace(sbb)) / (len(b) * (len(b) - 1))
    return float(2 * ab - aa - bb)


def permutation_energy(R, a, b, n_perm: int) -> dict:
    rng = np.random.default_rng(0)
    pooled = np.concatenate([a, b])
    observed = energy_statistic(R, a, b)
    null = np.empty(n_perm)
    for k in range(n_perm):
        perm = rng.permutation(pooled)
        null[k] = energy_statistic(R, perm[: len(a)], perm[len(a) :])
    return {"observed": round(observed, 4), "p": float((1 + (null >= observed).sum()) / (n_perm + 1))}


def medoid_of(R: np.ndarray, idx: np.ndarray) -> tuple:
    objective = (R[np.ix_(idx, idx)] ** 2).sum(axis=1)
    order = np.argsort(objective)
    return int(idx[order[0]]), float(objective[order[1]] / objective[order[0]] - 1)


def medoid_permutation(R, a, b, n_perm: int) -> dict:
    rng = np.random.default_rng(0)
    pooled = np.concatenate([a, b])
    observed = medoid_distance_statistic(R, a, b)
    null = np.empty(n_perm)
    for k in range(n_perm):
        perm = rng.permutation(pooled)
        null[k] = medoid_distance_statistic(R, perm[: len(a)], perm[len(a) :])
    return {"observed": round(float(observed), 4), "p": float((1 + (null >= observed).sum()) / (n_perm + 1))}


def survivors(p_by_timepoint: dict) -> list:
    return s26.holm_survivors(p_by_timepoint)


def persistence_variant(R, rows, n_perm) -> dict:
    control = rows["is_control"].to_numpy()
    tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
    ic = np.where(control)[0]
    timepoints = [t for t in sorted(set(tp[~control])) if ((tp == t) & ~control).sum() >= 5]
    medoid, energy = {}, {}
    for t in timepoints:
        ig = np.where((tp == t) & ~control)[0]
        medoid[t] = medoid_permutation(R, ig, ic, n_perm)
        energy[t] = permutation_energy(R, ig, ic, n_perm)
    return {
        "medoid_statistic": {"tests": medoid, "holm_survivors": survivors({t: v["p"] for t, v in medoid.items()})},
        "all_pairs_statistic": {"tests": energy, "holm_survivors": survivors({t: v["p"] for t, v in energy.items()})},
        "sham_medoid": medoid_of(R, ic)[0],
        "sham_medoid_next_best_objective_excess": round(medoid_of(R, ic)[1], 3),
    }


def averaged_step8(tables: dict, names: list) -> pd.DataFrame:
    base = tables[names[0]].copy()
    columns = [c for c in base.columns if c.endswith("_displacement")]
    base[columns] = np.mean([tables[n][columns].to_numpy(float) for n in names], axis=0)
    return base


def part_view3(project, manifest, features, srcs, n_perm) -> dict:
    names = list(srcs)
    areas = s20.load_masked_areas(project, manifest, project / "results/step20_masked_area.csv", features)
    tables = {n: pd.read_csv(srcs[n]["step8"], dtype=DTYPES) for n in names}
    for n in names[1:]:
        if not tables[n][["source", "cell_type", "timepoint_label"]].equals(tables[names[0]][["source", "cell_type", "timepoint_label"]]):
            raise ValueError(f"the step 8 table of {n} lists other pairs than the published one")
    variants = {n: [n] for n in names}
    variants["all_draws"] = names
    for left_out in names:
        variants[f"without_{left_out}"] = [n for n in names if n != left_out]
    coupling = {}
    for label, members in variants.items():
        table = tables[members[0]] if len(members) == 1 else averaged_step8(tables, members)
        rows = []
        for source in s20.MARKER_PAIRS:
            by_line = {
                ct: s20.view3_pairs(manifest, features, table, areas, source, ct)
                for ct in sorted(features[features["source"] == source]["cell_type"].unique())
            }
            rows.append(s28b.coupling_rows(by_line, "view3", source, "", ("step28d", label)))
        coupling[label] = rows
        logger.info(f"  coupling {label}: {[(r['archive'], r['difference']) for r in rows]}")
    persistence = {}
    for stratum in STRATA:
        rows = stratum_rows(features, stratum)
        count = rows["n_localisations"].to_numpy(float)
        matrices = {n: load_matrix(srcs[n]["matrices"], stratum, rows) for n in names}
        key = "/".join(stratum)
        persistence[key] = {}
        for label, members in variants.items():
            D = matrices[members[0]] if len(members) == 1 else np.mean([matrices[n] for n in members], axis=0)
            persistence[key][label] = persistence_variant(s26.adjust(D, count, "linear"), rows, n_perm)
        logger.info(
            f"  persistence {key}: all draws medoid {persistence[key]['all_draws']['medoid_statistic']['holm_survivors']}, "
            f"all-pairs {persistence[key]['all_draws']['all_pairs_statistic']['holm_survivors']}"
        )
    return {"coupling": coupling, "persistence": persistence}


# --------------------------------------------------------------------------- view 2 coupling
def part_view2_coupling(project, manifest, features, srcs) -> dict:
    """Coupling of View 2 on the landscape values (at the position fixed on the published draw) averaged over the draws."""
    names = list(srcs)
    areas = s20.load_masked_areas(project, manifest, project / "results/step20_masked_area.csv", features)
    variants = {n: [n] for n in names}
    variants["all_draws"] = names
    for left_out in names:
        variants[f"without_{left_out}"] = [n for n in names if n != left_out]
    result = {}
    for panel in PANEL_COUPLING:
        name = f"{panel['source']}/{panel['marker_a']}-{panel['marker_b']}/{panel['key']}"
        tables = {n: s20.view2_pairs(manifest, features, srcs[n]["diagrams"], areas, panel) for n in names}
        for n in names[1:]:
            if not tables[n][["cell_type", "timepoint_label"]].equals(tables[names[0]][["cell_type", "timepoint_label"]]):
                raise ValueError(f"{name}: the pairs of {n} differ from the published pairs")
        result[name] = {}
        for label, members in variants.items():
            table = tables[members[0]].copy()
            if len(members) > 1:
                for column in ("value_a", "value_b"):
                    table[column] = np.mean([tables[m][column].to_numpy(float) for m in members], axis=0)
            by_line = {ct: sub.reset_index(drop=True) for ct, sub in table.groupby("cell_type")}
            result[name][label] = s28b.coupling_rows(by_line, "view2", panel["source"], name, ("step28d", label))
        logger.info(f"  view2 coupling {name}: all draws {result[name]['all_draws']['difference']}")
    return result


# --------------------------------------------------------------------------- view 2
def bagged_landscapes(panel: dict, features: pd.DataFrame, srcs: dict, grid: np.ndarray) -> dict:
    sub = features[(features["source"] == panel["source"]) & (features["marker"] == panel["marker"])]
    out = {}
    for name, s in srcs.items():
        stack = []
        for _, row in sub.iterrows():
            dgm = s6._clean(s6._load_dgm(s["diagrams"], row, panel["key"]))
            stack.append(s6._landscape(dgm, grid, panel["k"]))
        out[name] = np.vstack(stack)
    return out


def best_accuracy(X: np.ndarray, y: np.ndarray) -> float:
    return float(s25.path_ba(X, y, s25.PERM_TOL, s25.strength_grid(X, y)).max())


def part_view2(project, features, srcs, n_perm, panels, n_jobs, chunk_tag) -> dict:
    step6 = json.loads((project / "results/step6_fl_results.json").read_text())
    names = list(srcs)
    result = {}
    for panel in s10.HEADLINE_PANELS:
        label = f"{panel['source']}/{panel['marker']}/{panel['key']}/lambda{panel['k']}"
        if panels and not any(p in label for p in panels):
            continue
        record = next(r for r in step6 if r["label"] == label)
        grid = np.load(project / "landscapes" / record["landscape_file"])["grid"]
        sub = features[(features["source"] == panel["source"]) & (features["marker"] == panel["marker"])]
        covar = sub[s6.SCALE_COVAR.get(panel["scale"], "n_localisations")].to_numpy(dtype=float)
        y = (sub["cell_type"] == s6.SOURCE_CFG[panel["source"]]["pos"]).astype(int).to_numpy()
        strata = sub["timepoint_h"].apply(s6._tp_label).to_numpy()
        raw = bagged_landscapes(panel, features, srcs, grid)
        residual = {n: s6.residualise(L, covar) for n, L in raw.items()}
        bag = {"all_draws": s6.residualise(np.mean([raw[n] for n in names], axis=0), covar)}
        for left_out in names:
            bag[f"without_{left_out}"] = s6.residualise(np.mean([raw[n] for n in names if n != left_out], axis=0), covar)
        accuracy = {n: best_accuracy(X, y) for n, X in {**residual, **bag}.items()}
        logger.info(f"  {label}: accuracy {({k: round(v, 3) for k, v in accuracy.items()})}")
        X = bag["all_draws"]
        jobs = []
        for seed in s23.OUTER_SEEDS:
            jobs += [
                (tr, te) for tr, te in StratifiedKFold(s23.OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y)
            ]
        nested = float(np.mean(Parallel(n_jobs=n_jobs)(delayed(s23.outer_fold_ba)(X, y, tr, te) for tr, te in jobs)))
        entry = {"nuclei": int(len(y)), "accuracy": accuracy, "nested_accuracy_all_draws": nested}
        if n_perm:
            chunk_dir = project / f"results/step28d_chunks_{chunk_tag}"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            null = s25.run_panel(label, X, y, strata, None, n_perm, 100, n_jobs, chunk_dir)
            observed = accuracy["all_draws"]
            entry["selection_adjusted_null"] = {
                "n_permutations": int(len(null)),
                "mean": float(null.mean()),
                "sd": float(null.std()),
                "largest": float(null.max()),
                "p_value": float((1 + (null >= observed).sum()) / (len(null) + 1)),
                "observed_in_null_sd": float((observed - null.mean()) / null.std()),
                "nested_in_null_sd": float((nested - null.mean()) / null.std()),
            }
        result[label] = entry
    return result


# --------------------------------------------------------------------------- summary
def jackknife_se(values: list) -> float:
    """Standard error over the draws of an estimate averaged over them, from the leave-one-draw-out versions."""
    v = np.asarray(values, float)
    return float(np.sqrt((len(v) - 1) / len(v) * ((v - v.mean()) ** 2).sum()))


def monte_carlo_se(variants: dict, getter) -> float:
    return jackknife_se([getter(v) for k, v in variants.items() if k.startswith("without_")])


def nucleus_se(row: dict) -> float:
    lo, hi = row["bootstrap_ci_difference"]
    return (hi - lo) / 3.92


def write_summary(data: dict, path: Path) -> None:
    lines = ["step28d: draw-averaged estimates and the noise floor of the capped subsample", "=" * 78, ""]
    if "noise" in data:
        lines.append("Noise floor: median own distance of a nucleus at the cap (its diagrams on different draws) against the median")
        lines.append("distance between nuclei at the cap; own distance is zero below the cap")
        for key, r in data["noise"].items():
            types = "; ".join(f"{k} at cap: {v['mean_distance']:.0f} ({v['pairs']} pairs)" for k, v in r["mean_distance_by_members_at_cap"].items())
            ratio = f"{r['own_over_between']:.2f}" if r["own_over_between"] is not None else "n/a"
            lines.append(
                f"  {key}: {r['at_cap']} of {r['nuclei']} nuclei at the cap, sham {r['sham_at_cap']} of {r['sham']}; "
                f"own {r['median_own_distance_at_cap']:.0f}, between {r['median_distance_between_nuclei_at_cap']:.0f}, "
                f"ratio {ratio}; mean distance by members at the cap: {types}"
            )
        lines.append("")
    if "view3" in data:
        lines.append("View 3 coupling on displacements averaged over the draws (cancer, normal, difference, interval of the difference)")
        for label, rows in data["view3"]["coupling"].items():
            cells = "; ".join(
                f"{r['archive']} {r['rho_cancer']}, {r['rho_normal']}, {r['difference']} {r['bootstrap_ci_difference']}" for r in rows
            )
            lines.append(f"  {label}: {cells}")
        for i, archive in enumerate([r["archive"] for r in data["view3"]["coupling"]["all_draws"]]):
            mc = jackknife_se([rows[i]["difference"] for k, rows in data["view3"]["coupling"].items() if k.startswith("without_")])
            ns = nucleus_se(data["view3"]["coupling"]["all_draws"][i])
            lines.append(f"  Monte Carlo SE over the draws, {archive}: {mc:.3f} against {ns:.3f} over nuclei (ratio {mc / ns:.2f})")
        lines += ["", "Baseline-return survivors (Holm) on the draw-averaged matrix and on each draw: medoid statistic | all-pairs statistic"]
        for key, variants in data["view3"]["persistence"].items():
            lines.append(f"  {key}")
            for label, v in variants.items():
                lines.append(
                    f"      {label}: {v['medoid_statistic']['holm_survivors']} | {v['all_pairs_statistic']['holm_survivors']}; "
                    f"sham medoid {v['sham_medoid']} (next best +{100 * v['sham_medoid_next_best_objective_excess']:.0f}%)"
                )
        lines.append("")
    if "view2_coupling" in data:
        lines.append("View 2 coupling on landscape values averaged over the draws (cancer, normal, difference, interval of the difference)")
        for name, variants in data["view2_coupling"].items():
            lines.append(f"  {name}")
            for label, r in variants.items():
                lines.append(
                    f"      {label}: {r['rho_cancer']}, {r['rho_normal']}, {r['difference']} {r['bootstrap_ci_difference']}"
                )
            mc = monte_carlo_se(variants, lambda v: v["difference"])
            ns = nucleus_se(variants["all_draws"])
            lines.append(f"      Monte Carlo SE over the draws {mc:.3f} against {ns:.3f} over nuclei (ratio {mc / ns:.2f})")
        lines.append("")
    if "view2" in data:
        lines.append("View 2 on bagged landscapes: balanced accuracy at the selected strength (singles, all draws, leave-one-out)")
        for label, r in data["view2"].items():
            acc = ", ".join(f"{k} {v:.3f}" for k, v in r["accuracy"].items())
            lines.append(f"  {label}: {acc}; nested {r['nested_accuracy_all_draws']:.3f}")
            mc = jackknife_se([v for k, v in r["accuracy"].items() if k.startswith("without_")])
            lines.append(f"      Monte Carlo SE of the accuracy over the draws {mc:.4f}")
            if "selection_adjusted_null" in r:
                n = r["selection_adjusted_null"]
                lines.append(
                    f"      null ({n['n_permutations']} permutations, grid rebuilt): mean {n['mean']:.3f}, SD {n['sd']:.3f}, "
                    f"largest {n['largest']:.3f}; p {n['p_value']:.4g}; observed {n['observed_in_null_sd']:.1f} and nested "
                    f"{n['nested_in_null_sd']:.1f} SD above the mean"
                )
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--draws", nargs="+", type=int, default=[101, 102, 103])
    ap.add_argument("--parts", nargs="+", default=["noise", "view3", "view2coupling", "view2"], choices=["noise", "view3", "view2coupling", "view2"])
    ap.add_argument("--n-perm", type=int, default=0, help="permutations of the selection-adjusted null (view2); 0 skips it")
    ap.add_argument("--n-perm-test", type=int, default=N_PERM_TEST, help="permutations of the persistence tests (view3)")
    ap.add_argument("--panels", nargs="*", default=None, help="View 2 panels, by a part of their label")
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    project = args.project_dir
    manifest = pd.read_csv(project / "data/manifest.csv", dtype={"replicate": str})
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(project, args.draws)
    path = project / "results/step28d_bagged_estimates.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data["draws"] = ["published"] + [str(d) for d in args.draws]
    started = time.time()
    if "noise" in args.parts:
        data["noise"] = part_noise(project, features, srcs, args.n_jobs)
    if "view3" in args.parts:
        data["view3"] = part_view3(project, manifest, features, srcs, args.n_perm_test)
    if "view2coupling" in args.parts:
        data["view2_coupling"] = part_view2_coupling(project, manifest, features, srcs)
    if "view2" in args.parts:
        tag = "_".join(["published"] + [str(d) for d in args.draws])
        merged = data.get("view2", {})
        merged.update(part_view2(project, features, srcs, args.n_perm, args.panels, args.n_jobs, tag))
        data["view2"] = merged
    path.write_text(json.dumps(data, indent=1))
    write_summary(data, project / "results/step28d_summary.txt")
    logger.info(f"wrote {path} and step28d_summary.txt ({time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
