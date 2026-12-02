#!/usr/bin/env python3
"""Evidence map: what each instrument says about the separation of the two lines at each timepoint, and the numbers behind the gates of the claim-by-gate table.

Supports: Figure 9; Appendix A.

This step computes nothing new. It reads the stored outputs of steps 5, 25, 27, 27e, 27f, 27g, 28f and 29 and writes (i) one row per timepoint of
each of the four archive-marker strata with the verdicts of the instruments side by side, which is the input of the strip under the panels of
Figure 9, and (ii) the values that the cells of the table of gates quote, so that every number of that table and of that strip traces to a script
(the same rule as the inventory of step 30).

Verdict on the separation of the two lines at a timepoint (rules fixed in the project documentation, "Steps 28f, 27g and 27e at ten bins", 30 Nov 2026):
  not identified       the count-conditioned energy test of step 27g (ten bins) has a free share below 0.5
  not separated        identified and not significant after Holm over the timepoints of the stratum
  separated, count     Holm-significant on the count-conditioned test, and the area-conditioned test of step 27e is not identified at five or at ten bins
  separated, count and area   Holm-significant on the count-conditioned test, and p < 0.05 and identified on the area-conditioned test at five and at ten bins
  carried by area      Holm-significant on the count-conditioned test, identified at five and ten bins on the area-conditioned test, and p >= 0.05 at one of them
The smooth-lasso panels of step 29 add the share of subsamples with any signal at the timepoint, the median position with the 2.5 and 97.5 percentiles over
the subsamples, the stability (share within two grid steps of the published core) and the departure from the other timepoints.

Rule for the third signature (step 29, fixed 29 Nov 2026): a panel shows a shift of the scale with time when its separation passes the selection-adjusted
null (step 25, Holm over the three panels) and at least two timepoints have a supported departure that is at least moderately stable (0.4).

Run from the project directory, after steps 5, 25, 27, 27e (five and ten bins), 27f, 27g, 28f and 29:
    python step31_evidence_assembly.py --project-dir .

Outputs: results/step31_evidence_map.json, results/step31_evidence_map.csv and results/step31_summary.txt.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

STRATA = ("kuentzelmann/53BP1", "kuentzelmann/yH2AX", "hahn/Mre11", "hahn/yH2AX")
PANEL_OF = {
    "kuentzelmann/yH2AX": "kuentzelmann/yH2AX/scaleC_h1/lambda1",
    "hahn/Mre11": "hahn/Mre11/scaleC_h0/lambda1",
    "hahn/yH2AX": "hahn/yH2AX/noise_h1/lambda2",
}
STABLE_MIN = 0.4


def load(results: Path, name: str):
    return json.loads((results / name).read_text())


def verdict(count5_holm: bool, count_identified: bool, count_significant: bool, a5: dict, a10: dict) -> str:
    if not count_identified:
        return "not identified"
    if not (count_significant and count5_holm):
        return "not separated"
    if not (a5["identified"] and a10["identified"]):
        return "separated, count"
    if a5["p"] < 0.05 and a10["p"] < 0.05:
        return "separated, count and area"
    return "carried by area"


def timepoint_map(results: Path) -> list:
    g27 = load(results, "step27g_real.json")["A"]
    e5 = load(results, "step27e_area_stratified_energy.json")["A"]
    e10 = load(results, "step27e_10bins/step27e_area_stratified_energy.json")["A"]
    s29 = load(results, "step29_position_stability.json")["panels"]
    rows = []
    for stratum in STRATA:
        holm = set(g27[stratum]["holm_survivors_bins10"])
        panel = s29.get(PANEL_OF.get(stratum, ""), {}).get("timepoints", {})
        for t, test in g27[stratum]["tests"].items():
            if t == "pooled":
                continue
            c10, c5 = test["bins10"], test["bins5"]
            a5, a10 = e5[stratum]["tests"][t]["declared"], e10[stratum]["tests"][t]["declared"]
            row = {
                "stratum": stratum, "timepoint": t, "n_first": test["n_first"], "n_second": test["n_second"],
                "median_m_first": test["median_m_first"], "median_m_second": test["median_m_second"], "matched_regime": test["matched"],
                "count10_p": c10["p"], "count10_identified": c10["identified"], "count10_free_share": c10["free_share"],
                "count10_excess": c10["excess"], "count10_holm": t in holm, "count5_p": c5["p"], "count5_identified": c5["identified"],
                "area5_p": a5["p"], "area5_identified": a5["identified"], "area10_p": a10["p"], "area10_identified": a10["identified"],
            }
            row["verdict"] = verdict(True, c10["identified"], c10["p"] < 0.05, a5, a10)
            if row["verdict"] != "not identified" and t not in holm:
                row["verdict"] = "not separated"
            p = panel.get(t)
            if p:
                pct = p["position_nm_percentiles_2.5_25_50_75_97.5"]
                dep = p["departure_from_other_timepoints_nm"]
                row.update({
                    "lasso_signal_share": p["share_with_signal"], "lasso_position_median_nm": pct[2] if pct else None,
                    "lasso_position_2_5_nm": pct[0] if pct else None, "lasso_position_97_5_nm": pct[4] if pct else None,
                    "lasso_stability": p["share_within_two_grid_steps_of_published_core"], "lasso_published_core_nm": p.get("published_core_nm"),
                    "lasso_departure_median_nm": dep.get("median") if dep else None,
                    "lasso_departure_interval_nm": dep.get("interval") if dep else None,
                    "lasso_departure_supported": bool(dep.get("supported")) if dep else None,
                })
            rows.append(row)
    return rows


def scale_rule(results: Path) -> dict:
    s29 = load(results, "step29_position_stability.json")["panels"]
    s25 = load(results, "step25_selection_adjusted_permutation.json")
    out = {}
    for stratum, panel in PANEL_OF.items():
        null = s25[panel]
        supported = []
        for t, p in s29[panel]["timepoints"].items():
            dep = p.get("departure_from_other_timepoints_nm") or {}
            stable = p.get("share_within_two_grid_steps_of_published_core")
            if dep.get("supported") and stable is not None and stable >= STABLE_MIN:
                supported.append({"timepoint": t, "departure_nm": dep["median"], "interval_nm": dep["interval"], "stability": stable})
        out[stratum] = {
            "panel": panel, "accuracy": round(null["observed_step6"], 3), "null_sd_units": round(null["observed_in_null_sd"], 2),
            "nested_accuracy": round(null["nested_ba"], 3), "holm_p_three_panels": round(null["holm_p_over_three_panels"], 4),
            "passes_null": null["holm_p_over_three_panels"] < 0.05, "supported_stable_timepoints": supported,
            "shows_shift": bool(null["holm_p_over_three_panels"] < 0.05 and len(supported) >= 2),
        }
    out["panels_showing_shift"] = sum(v["shows_shift"] for k, v in out.items() if isinstance(v, dict) and "shows_shift" in v)
    out["panels_tested"] = len(PANEL_OF)
    return out


def without_timepoint(results: Path, panel: str, targets: tuple, excluded: str) -> dict:
    """Departure of a timepoint from the other timepoints, as in step 29 (at least two other timepoints with signal in the subsample), with one timepoint left out of the reference."""
    import numpy as np

    step = load(results, "step29_position_stability.json")["panels"][panel]["grid_step_nm"]
    subsamples = [json.loads(p.read_text())["panels"][panel] for p in sorted((results / "step29_chunks").glob("sub_*.json"))]
    out = {}
    for target in targets:
        values = []
        for sub in subsamples:
            pos = {t: float(np.median(v["selected"])) * step for t, v in sub.items() if v.get("selected") and t != "control"}
            others = [x for t, x in pos.items() if t not in (target, excluded)]
            if target in pos and len(others) >= 2:
                values.append(pos[target] - float(np.median(others)))
        lo, hi = np.percentile(values, [2.5, 97.5])
        out[target] = {"median": round(float(np.median(values)), 1), "interval": [round(float(lo), 1), round(float(hi), 1)], "subsamples": len(values)}
    return out


def interaction(results: Path) -> dict:
    probe = load(results, "step5_temporal_probes.json")["probe1_leading_feature_temporal"]
    out = {}
    for stratum in STRATA:
        source, marker = stratum.split("/")
        feats = probe[source][marker]["results"]
        tested = survivors = 0
        smallest = None
        for name, r in feats.items():
            f = r.get("interaction_f_test", {})
            holm = f.get("holm_adjusted_p")
            tested += 1
            survivors += bool(f.get("significant_at_0.05_holm", False))
            if holm is not None:
                smallest = holm if smallest is None else min(smallest, holm)
        out[stratum] = {"features_tested": tested, "holm_survivors": survivors, "smallest_holm_p": smallest}
    return out


def gates(results: Path) -> dict:
    s27 = load(results, "step27_count_adjustment_simulation.json")
    s27f = load(results, "step27f_energy_size_power.json")
    v27g = load(results, "step27g_validation.json")
    r27g = load(results, "step27g_real.json")
    e28f = load(results, "step28f_refit_bootstrap_intervals.json")
    medoid = {sc: {v: s27[sc]["rejection"][v]["rate"] for v in ("none", "linear", "stratified") if v in s27[sc]["rejection"]}
              for sc in ("equal_null", "above_cap_null", "count_null", "disjoint_null", "shape_equal")}
    energy = {sc: {v: e["variants"][v]["called"]["rate"] if e["variants"][v].get("called") else None for v in e["variants"]}
              for sc, e in s27f.items()}
    energy_states = {sc: e.get("null_cells", {}) for sc, e in s27f.items()}
    ten = {sc: {"rate": (v["ten_bins"]["called"] or {}).get("rate"), "state": v["state_ten_bins"], "share_called": v["ten_bins"]["share_called"]}
           for sc, v in v27g.items()}
    tests = identified = matched = 0
    for section in ("A", "B"):
        for entry in r27g[section].values():
            for r in entry["tests"].values():
                tests += 1
                identified += bool(r["bins10"]["identified"])
                matched += bool(r["matched"])
    widths = [e[v]["width_ratio_refit_over_28e"] for s in e28f["strata"].values() for e in s["timepoints"].values() for v in ("declared",)]
    changes = [(k, t, v) for k, s in e28f["strata"].items() for t, e in s["timepoints"].items() for v in ("declared", "raw", "capped") if e[v]["call_changes"]]
    return {
        "medoid_size_step27": medoid, "energy_variants_step27f": energy, "energy_null_cells_step27f": energy_states, "count_stratified_ten_bins_step27g": ten,
        "real_tests": {"tests": tests, "identified_ten_bins": identified, "matched_or_at_cap": matched},
        "refit_bootstrap_step28f": {"width_ratio_median": sorted(widths)[len(widths) // 2], "width_ratio_min": min(widths), "width_ratio_max": max(widths),
                                    "call_changes": changes},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    args = ap.parse_args()
    results = args.project_dir / "results"
    out_dir = args.out_dir or results
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = timepoint_map(results)
    payload = {"timepoint_map": rows, "scale_rule_step29": scale_rule(results), "interaction_step5": interaction(results), "gates": gates(results),
               "scale_without_0_16h": without_timepoint(results, PANEL_OF["hahn/yH2AX"], ("24h", "48h"), "0.16h")}
    (out_dir / "step31_evidence_map.json").write_text(json.dumps(payload, indent=1))
    columns = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("stratum", "timepoint"), k))
    with open(out_dir / "step31_evidence_map.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["step31_evidence_assembly: the separation of the two lines by timepoint, by instrument", "=" * 100, ""]
    for stratum in STRATA:
        lines.append(stratum)
        for r in (x for x in rows if x["stratum"] == stratum):
            lasso = f"  lasso signal {r['lasso_signal_share']}, stability {r['lasso_stability']}" if "lasso_signal_share" in r else ""
            lines.append(f"   {r['timepoint']:>6s}  {r['verdict']:26s} count p {r['count10_p']:.3f} (free {r['count10_free_share']:.2f})  area p {r['area5_p']:.3f}/{r['area10_p']:.3f}"
                         f"  {'ID' if r['area5_identified'] and r['area10_identified'] else 'NI'}{lasso}")
        lines.append("")
    rule = payload["scale_rule_step29"]
    lines.append(f"Rule for the shift of the scale: {rule['panels_showing_shift']} of {rule['panels_tested']} panels")
    for stratum, v in rule.items():
        if isinstance(v, dict):
            lines.append(f"   {stratum}: accuracy {v['accuracy']} ({v['null_sd_units']} null SD, Holm {v['holm_p_three_panels']}); supported and stable timepoints: "
                         f"{[(s['timepoint'], s['departure_nm'], s['interval_nm']) for s in v['supported_stable_timepoints']]}")
    lines += ["", "Interaction of the cell type with the timepoint (step 5, Holm within stratum):"]
    for stratum, v in payload["interaction_step5"].items():
        lines.append(f"   {stratum}: {v['holm_survivors']} of {v['features_tested']} features, smallest Holm-adjusted p {v['smallest_holm_p']}")
    lines += ["", f"Hahn gamma-H2AX scale, departure with the 0.16 h timepoint left out of the reference: {payload['scale_without_0_16h']}"]
    g = payload["gates"]
    lines += ["", f"Real tests: {g['real_tests']}", f"Refit bootstrap (28f): {g['refit_bootstrap_step28f']}"]
    (out_dir / "step31_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
