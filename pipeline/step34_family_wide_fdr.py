#!/usr/bin/env python3
"""Step 34: do the claim-bearing tests survive one family-wide false-discovery-rate control?

The declared analysis corrects within a stratum (Holm, Sec. II G of the paper). This step reports whether the same
claims survive a correction over the whole set of tests that carry them, as a sensitivity analysis; it does not replace
the declared correction. Nothing is recomputed: the p-values are those stored by the earlier steps.

Family C (fixed in the project documentation, Section 16, before the run):
  C1 coupling, cancer minus normal, audited level (timepoint_count), subset all: View 3 with the two-sided p of the covariate-matched shuffle of
     step 35 (amended after step 35, before this rerun: the Fisher z of step 20 does not ask whether the composition of the lines over the count
     produces the difference); View 2 with the Fisher-z p of step 20 (step 35 does not cover View 2);
  C2 equal-count energy test, single timepoints, ten-bin p, tests identified at ten bins (free share at least 0.5; step 27g);
  C3 baseline return of the declared (residualized) analysis, one p per timepoint (step 14, via the step 30 inventory);
  C4 selection-adjusted existence of the smooth-lasso signal, three panels (step 25);
  C5 cell type by timepoint interaction F-test per candidate feature (step 5, via the step 30 inventory).
Procedure: Benjamini-Hochberg at q = 0.05 over C as one family, Benjamini-Yekutieli (arbitrary dependence) as the
sensitivity, and the same within each component. Global sensitivity: BH over all stored p-values of the step 30 inventory.

Run from the project directory:
    python step34_family_wide_fdr.py --project-dir .
Outputs: results/step34_family_wide_fdr.json, results/step34_family_wide_fdr.csv, results/step34_summary.txt (seconds).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

Q = 0.05


def bh_q(p, dependence="bh"):
    """BH (or BY) adjusted p-values (q-values), monotone."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    c = np.sum(1.0 / np.arange(1, m + 1)) if dependence == "by" else 1.0
    adj = p[order] * m * c / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", default=".")
    args = ap.parse_args()
    root = Path(args.project_dir)
    res = root / "results"
    inv = pd.read_csv(res / "step30_pvalue_inventory.csv")
    rows = []

    # C1 coupling difference (step 20)
    shuffle = {(x["archive"], x["subset"], x["level"]): x for x in json.load(open(res / "step35_coupling_matched_shuffle.json"))["tests"]}
    for r in json.load(open(res / "step20_coupling_controls.json"))["cancer_minus_normal"]:
        if r["level"] == "timepoint_count" and r["subset"] == "all":
            if r["view"] == "view3":
                p = shuffle[(r["archive"], "all", "timepoint_count")]["p"]
                rows.append(("C1", f"coupling {r['view']} {r['archive']} {r['cancer']} vs {r['normal']} (matched shuffle)", p))
            else:
                rows.append(("C1", f"coupling {r['view']} {r['archive']} {r['cancer']} vs {r['normal']}", r["fisher_z"]["p"]))
    # C2 equal-count energy tests (step 27g)
    g = json.load(open(res / "step27g_real.json"))
    for sec in ("A", "B"):
        for stratum, blk in g[sec].items():
            for tp, t in blk["tests"].items():
                if tp == "pooled":
                    continue
                if t["bins10"]["identified"]:
                    rows.append(("C2", f"{sec}/{stratum}/{tp}", t["bins10"]["p"]))
    # C3 baseline return, declared analysis (step 14)
    s = inv[(inv.family == "baseline-return") & inv.group.str.contains("/residualized_holm/")]
    rows += [("C3", f"{r.group} #{i}", r.p) for i, r in enumerate(s.itertuples())]
    # C4 selection-adjusted lasso (step 25)
    s = inv[inv.family == "lasso-selection-adjusted"]
    rows += [("C4", f"panel {i}", r.p) for i, r in enumerate(s.itertuples())]
    # C5 interaction (step 5)
    s = inv[inv.family == "interaction"]
    rows += [("C5", f"{r.group} #{i}", r.p) for i, r in enumerate(s.itertuples())]

    df = pd.DataFrame(rows, columns=["component", "test", "p"])
    df["q_bh"] = bh_q(df.p)
    df["q_by"] = bh_q(df.p, "by")
    df["q_bh_within"] = np.nan
    for c, idx in df.groupby("component").groups.items():
        df.loc[idx, "q_bh_within"] = bh_q(df.loc[idx, "p"])
    df["bh_pass"] = df.q_bh < Q
    df["by_pass"] = df.q_by < Q
    df["within_pass"] = df.q_bh_within < Q
    df["raw_pass"] = df.p < Q

    summary = {}
    for c, d in df.groupby("component"):
        summary[c] = {"tests": int(len(d)), "raw_p_below_0.05": int(d.raw_pass.sum()), "bh_within_component": int(d.within_pass.sum()),
                      "bh_over_C": int(d.bh_pass.sum()), "by_over_C": int(d.by_pass.sum())}
    summary["C"] = {"tests": int(len(df)), "raw_p_below_0.05": int(df.raw_pass.sum()), "bh_over_C": int(df.bh_pass.sum()), "by_over_C": int(df.by_pass.sum())}

    # global sensitivity over the whole step 30 inventory
    gq = bh_q(inv.p.to_numpy())
    summary["global_inventory"] = {"tests": int(len(inv)), "raw_p_below_0.05": int((inv.p < Q).sum()), "bh": int((gq < Q).sum())}
    # tests of C that pass raw but not BH over C
    lost = df[df.raw_pass & ~df.bh_pass]

    (res / "step34_family_wide_fdr.json").write_text(json.dumps({"q": Q, "summary": summary, "lost_under_bh_over_C": lost.to_dict("records")}, indent=2))
    df.to_csv(res / "step34_family_wide_fdr.csv", index=False)
    lines = ["step34_family_wide_fdr: Benjamini-Hochberg and Benjamini-Yekutieli over the claim-bearing tests, q = 0.05", "=" * 100,
             f"{'component':10s}{'tests':>6s}{'raw<.05':>9s}{'BH within':>11s}{'BH over C':>11s}{'BY over C':>11s}"]
    for c, v in summary.items():
        if c == "global_inventory":
            continue
        lines.append(f"{c:10s}{v['tests']:6d}{v['raw_p_below_0.05']:9d}{v.get('bh_within_component', v['bh_over_C']):11d}{v['bh_over_C']:11d}{v['by_over_C']:11d}")
    v = summary["global_inventory"]
    lines.append(f"global inventory: {v['tests']} tests, {v['raw_p_below_0.05']} with p < 0.05, {v['bh']} with BH q < 0.05")
    lines.append("")
    lines.append(f"Tests of C with p < 0.05 that do not pass BH over C ({len(lost)}):")
    for r in lost.itertuples():
        lines.append(f"  {r.component} {r.test}: p {r.p:.4g}, q_BH {r.q_bh:.4g}, q_BY {r.q_by:.4g}")
    (res / "step34_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
