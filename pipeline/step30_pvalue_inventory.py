#!/usr/bin/env python3
"""Inventory of every test that produces a p-value in the analysis, by family.

Supports: Appendix A.

Each result file of the pipeline stores its p-values next to the quantities they test. This step reads
those files, turns every stored p-value into one row (the test), assigns the row to a family (the set of
tests that are corrected together, or that would be if a correction were applied), and reports for every
family how many tests and families it holds, what correction the stored results carry, how deep the
permutation is, the smallest p-value that the family could reach, and how many tests fall below 0.05
before and after correction. Nothing is recomputed: the inventory reports what the earlier steps stored,
so a family without a stored correction is listed as such.

The families are the declared ones of Sec. II G of the paper (a stratum's tested features, or its per-
timepoint tests, form one family). Re-analyses of the same hypotheses under other adjustments (steps 26
to 28d) are counted in the last block and are not new hypotheses.

Run from the project directory:
    python step30_pvalue_inventory.py --project-dir .

Outputs: results/step30_pvalue_inventory.csv (one row per test), results/step30_pvalue_inventory.json (one
entry per family) and results/step30_summary.txt.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

RAW_KEYS = (
    "raw_p",
    "p_value_floor_corrected",
    "p_value",
    "p",
    "spearman_p",
    "wilcoxon_p",
    "perm_p",
    "fisher_p",
    "logistic_p",
    "sham_excl_p",
    "linear_residual_p",
    "quadratic_residual_p",
    "residual_spearman_p",
    "raw_pooled_spearman_p",
    "residual_with_count_spearman_p",
    "timepoint_resid_spearman_p",
    "timepoint_count_resid_spearman_p",
    "p_unadjusted",
    "p_stratified",
    "p_declared",
    "p_capped",
)
CORRECTED_KEYS = ("holm_adjusted_p", "holm_p", "holm_p_over_three_panels")
DEPTH_KEYS = ("n_permutations", "n_perm", "n_permutation")

# Each family: id, results file, pattern on "normalized parent path # key", view and tier, test, how the
# p-value is obtained, permutation depth where the file does not store it, and the rewriting of the parent
# path that gives the family (tests with the same rewritten path are corrected together).
FAMILIES = [
    (
        "cluster-presence",
        "step2_cluster_presence.json",
        "per_source/",
        "View 1, T1 baseline",
        "cluster presence by cell type: Fisher exact, logistic coefficients and likelihood-ratio tests",
        "exact or asymptotic",
        None,
        [
            (
                "^(/per_source/[^/]+)/.*$",
                "\\1",
            ),
        ],
    ),
    (
        "rf-existence",
        "step3_primary_analysis.json",
        "section_A/.*permutation#|section_E",
        "View 1, T1",
        "random-forest balanced accuracy against a label-permutation null, by scale",
        "permutation",
        None,
        [
            (
                "/(scale_[A-Za-z_]+|all_scales)/",
                "/*/",
            ),
            (
                "^(/section_E_radiation_geometry).*$",
                "\\1",
            ),
        ],
    ),
    (
        "rf-wilcoxon",
        "step3_primary_analysis.json",
        "section_A/.*#wilcoxon_p",
        "View 1, T1 (descriptive)",
        "Wilcoxon rank-sum test of the leading features, by scale",
        "asymptotic",
        None,
        [
            (
                "/(scale_[A-Za-z_]+|all_scales)$",
                "/*",
            ),
        ],
    ),
    (
        "interaction",
        "step5_temporal_probes.json",
        "probe1",
        "View 1, T3",
        "cell type by timepoint interaction of each candidate leading feature (F test)",
        "asymptotic F",
        None,
        [
            (
                "/results/[^/]+/",
                "/*/",
            ),
        ],
    ),
    (
        "lasso-existence",
        "step6_fl_results.json",
        "permutation#",
        "View 2, T1 and T3",
        "smooth-lasso balanced accuracy against a label-permutation null, by panel",
        "permutation",
        None,
        [],
    ),
    (
        "lasso-selection-adjusted",
        "step25_selection_adjusted_permutation.json",
        ".",
        "View 2, T1 (headline panels)",
        "the same, with the choice of strength repeated in every permutation",
        "permutation",
        None,
        [
            (
                "^/[^/]+/[^/]+/[^/]+/[^/]+$",
                "/panels",
            ),
        ],
    ),
    (
        "medoid-existence",
        "step7_population_geometry.json",
        "section_A.*t1_existence",
        "View 3, T1",
        "medoid-to-medoid permutation test of the two cell lines, raw and count-removed",
        "permutation",
        1000,
        [],
    ),
    (
        "medoid-timepoints",
        "step7_population_geometry.json",
        "section_A.*t3_structure",
        "View 3, T3",
        "the same, at each timepoint",
        "permutation",
        1000,
        [
            (
                "/<tp>/",
                "/*/",
            ),
        ],
    ),
    (
        "baseline-return",
        "step14_holm_t4a.json",
        "raw_holm|residualized_holm",
        "View 3, T4a",
        "medoid test of each timepoint against the unirradiated nuclei of the line, raw and count-removed",
        "permutation",
        1000,
        [
            (
                "/<tp>/",
                "/*/",
            ),
        ],
    ),
    (
        "cross-marker-shift",
        "step7_population_geometry.json",
        "section_C",
        "View 3, T4b",
        "existence of a time shift between two markers",
        "permutation",
        None,
        [],
    ),
    (
        "coupling",
        "step8_paired_cross_marker.json",
        "primary_residualized_test",
        "View 3, T5",
        "Spearman coupling of the two markers' distances to control, at three levels",
        "asymptotic t",
        None,
        [],
    ),
    (
        "coupling-timepoints",
        "step8_paired_cross_marker.json",
        "secondary_stratified_test",
        "View 3, T5 (descriptive)",
        "the same, within each timepoint",
        "asymptotic t",
        None,
        [
            (
                "/(<tp>|control)/",
                "/*/",
            ),
        ],
    ),
    (
        "coupling-landscape",
        "step12_position_coupling.json",
        ".",
        "View 2, T5",
        "Spearman coupling of the landscape values at the confirmed positions, at three levels",
        "asymptotic t",
        None,
        [],
    ),
    (
        "size-audit",
        "step9_size_confound_audit.json",
        "per_feature",
        "audit",
        "Spearman correlation of each feature with nuclear area",
        "asymptotic t",
        None,
        [
            (
                "/per_feature/[^/]+",
                "/per_feature/*",
            ),
        ],
    ),
    (
        "count-nonlinearity",
        "step13_count_nonlinearity.json",
        "per_feature",
        "audit",
        "residual correlation of each feature with the count after the linear and the quadratic term",
        "asymptotic t",
        None,
        [
            (
                "/per_feature/[^/]+",
                "/per_feature/*",
            ),
        ],
    ),
    (
        "hole-size",
        "step21_hole_frequency.json",
        "hole_size_tests",
        "View 1, T1",
        "share of holes born beyond a scale, U87 against NHDF, raw and count-removed",
        "as stored",
        None,
        [
            (
                "hole_size_tests/[^/]+/([^/]+)/[^/]+",
                "hole_size_tests/*/\\1/*",
            ),
        ],
    ),
]
RE_ANALYSES = [
    (
        "coupling at five levels of control, inference by bootstrap interval (20)",
        [
            "step20_coupling_controls.json",
        ],
    ),
    (
        "count and area adjustments of the medoid tests (26, 26c, 26d)",
        [
            "step26_count_adjustment_sensitivity.json",
            "step26c_capped_count_adjustment.json",
            "step26d_area_adjustment_sensitivity.json",
        ],
    ),
    (
        "stratified permutation on the real matrices (27b)",
        [
            "step27b_stratified_permutation.json",
        ],
    ),
    (
        "area-conditional energy test (27e)",
        [
            "step27e_area_stratified_energy.json",
        ],
    ),
    (
        "energy permutation test on draw-averaged matrices (28d)",
        [
            "step28d_bagged_estimates.json",
        ],
    ),
]


def normalize(path: str) -> str:
    path = re.sub(r"\d+(\.\d+)?h\b", "<tp>", path)
    return re.sub(r"\[\d+\]", "[]", path)


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def tests_of(node, path=""):
    """Every dictionary that holds a stored p-value, with the p-value keys it holds."""
    if isinstance(node, dict):
        keys = [k for k in node if k in RAW_KEYS and is_number(node[k])]
        if keys:
            yield path, node, keys
        for k, v in node.items():
            yield from tests_of(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from tests_of(v, f"{path}[{i}]")


def rows_of(data):
    for path, node, keys in tests_of(data):
        corrected = next((node[k] for k in CORRECTED_KEYS if isinstance(node.get(k), (int, float))), None)
        raw_keys = [k for k in keys if not (k == "p_value" and "p_value_floor_corrected" in keys)]
        depth = next((node[k] for k in DEPTH_KEYS if isinstance(node.get(k), int)), None)
        for key in raw_keys:
            yield path, key, float(node[key]), None if corrected is None else float(corrected), depth


def group_of(path: str, rewrites: list) -> str:
    out = re.sub(r"\d+(\.\d+)?h\b", "<tp>", path)
    for pattern, replacement in rewrites:
        out = re.sub(pattern, replacement, out)
    return out


def new_family(spec) -> dict:
    fam, fname, _, view, test, method, default_depth, _ = spec
    return {
        "family": fam,
        "file": fname,
        "view_tier": view,
        "test": test,
        "p_value": method,
        "tests": 0,
        "groups": {},
        "corrected_stored": False,
        "depth": set() if default_depth is None else {default_depth},
        "raw": [],
        "corrected": [],
    }


def summarise(e: dict) -> dict:
    sizes = sorted(e["groups"].values())
    depth = max(e["depth"]) if e["depth"] else None
    corrected = e["corrected_stored"]
    return {
        "family": e["family"],
        "file": e["file"],
        "view_tier": e["view_tier"],
        "test": e["test"],
        "p_value": e["p_value"],
        "tests": e["tests"],
        "families": len(sizes),
        "tests_per_family": [sizes[0], sizes[-1]] if sizes else [0, 0],
        "correction": "Holm" if corrected else "none stored",
        "permutations": depth,
        "smallest_attainable": None if depth is None else round(1 / (depth + 1), 6),
        "smallest_stored": min(e["raw"]) if e["raw"] else None,
        "below_005": sum(p < 0.05 for p in e["raw"]),
        "corrected_below_005": sum(p < 0.05 for p in e["corrected"]) if corrected else None,
    }


def inventory(results: Path) -> tuple:
    files = {spec[1]: json.loads((results / spec[1]).read_text()) for spec in FAMILIES}
    rows, families, claimed = [], {}, set()
    for spec in FAMILIES:
        fam, fname, pattern, _, _, _, _, rewrites = spec
        entry = families.setdefault(fam, new_family(spec))
        for path, key, p_raw, p_corr, depth in rows_of(files[fname]):
            ident = (fname, path, key)
            if ident in claimed or not re.search(pattern, normalize(path) + "#" + key):
                continue
            claimed.add(ident)
            group = group_of(path, rewrites)
            entry["tests"] += 1
            entry["groups"][group] = entry["groups"].get(group, 0) + 1
            entry["raw"].append(p_raw)
            if p_corr is not None:
                entry["corrected_stored"] = True
                entry["corrected"].append(p_corr)
            if depth:
                entry["depth"].add(depth)
            rows.append(
                {
                    "family": fam,
                    "file": fname,
                    "path": path,
                    "key": key,
                    "group": group,
                    "p": p_raw,
                    "p_corrected": "" if p_corr is None else p_corr,
                    "permutations": depth or "",
                }
            )
    summary = [summarise(e) for e in families.values()]
    reanalyses = []
    for label, names in RE_ANALYSES:
        count = sum(1 for name in names for _ in rows_of(json.loads((results / name).read_text())))
        reanalyses.append({"analysis": label, "files": names, "stored_p_values": count})
    return rows, summary, reanalyses


def report(summary: list, reanalyses: list) -> list:
    lines = ["step30_pvalue_inventory: tests that produce a p-value, by family", "=" * 70, ""]
    for s in summary:
        low, high = s["tests_per_family"]
        lines.append(
            f"{s['family']:26s} {s['view_tier']:30s} tests {s['tests']:4d} in {s['families']:3d} families "
            f"({low}-{high} each); {s['correction']}; B {s['permutations']}; "
            f"below 0.05: {s['below_005']}, after correction {s['corrected_below_005']}"
        )
    lines += ["", "Re-analyses of the same hypotheses (not new hypotheses)"]
    lines += [f"  {r['analysis']}: {r['stored_p_values']} stored p-values" for r in reanalyses]
    lines += ["", f"tests in the inventory: {sum(s['tests'] for s in summary)}"]
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    args = ap.parse_args()
    results = args.project_dir / "results"
    rows, summary, reanalyses = inventory(results)
    with open(results / "step30_pvalue_inventory.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    payload = {"families": summary, "reanalyses": reanalyses}
    (results / "step30_pvalue_inventory.json").write_text(json.dumps(payload, indent=1))
    lines = report(summary, reanalyses)
    (results / "step30_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
