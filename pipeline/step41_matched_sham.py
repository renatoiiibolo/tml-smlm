#!/usr/bin/env python3
"""Step 41: do the departures of the photon lines from their control survive a timepoint-matched sham?

Supports: Appendix A.

The departures of a line from its unirradiated control (section B of step 27g) compare every irradiated timepoint with the pooled sham of the line, that
is, the unirradiated nuclei of all timepoints together. The photon archive carries a sham for each timepoint (13 to 21 nuclei), so this step repeats the
tests of section B for the four photon strata with the control replaced by the sham of the same timepoint. The test is that of step 27g: the energy test
on the raw matrix averaged over the published and the three replicate draws, labels permuted within bins of m = min(count, 2,000), ten and five bins,
999 permutations, the same identification rule, and Holm's correction over the seven timepoints of a stratum. The heavy-ion archive has one pooled sham
and is not part of this step.

Reading: the number of the 28 departures (four strata, seven timepoints) with the same call under the two control structures, and every test called under
one structure and not the other. No threshold of agreement is claimed. The step shows whether the photon departures depend on pooling the sham across
sessions; it does not remove the entanglement of timepoint and session.

Run from the project directory, after step 27g, with OMP_NUM_THREADS=1:
    python step41_matched_sham.py
    python step41_matched_sham.py --n-perm 49 --out-dir results/step41_trial        (trial)

Outputs: results/step41_matched_sham.json and results/step41_summary.txt (seconds).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import step26_count_adjustment_sensitivity as s26
import step27g_count_stratified_energy as s27g
from step26c_capped_count_adjustment import CAP as REAL_CAP
from step28d_bagged_estimates import load_matrix, sources, stratum_rows
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

PHOTON_STRATA = [("hahn", "HGF", "Mre11"), ("hahn", "HGF", "yH2AX"), ("hahn", "MCF7", "Mre11"), ("hahn", "MCF7", "yH2AX")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: results")
    ap.add_argument("--n-perm", type=int, default=s27g.N_PERM_REAL)
    ap.add_argument("--draws", nargs="*", type=int, default=[101, 102, 103])
    args = ap.parse_args()
    project = args.project_dir.resolve()
    out_dir = args.out_dir or project / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(project / "data/feature_matrix.csv", dtype={"replicate": str})
    srcs = sources(project, args.draws)
    ref = json.loads((project / "results/step27g_real.json").read_text())
    state = ref["validation_state_count_null_ten_bins"]
    result = {"n_permutations": args.n_perm, "validation_state_count_null_ten_bins": state, "strata": {}}
    rows_out, flips = [], []
    for stratum in PHOTON_STRATA:
        label = "/".join(stratum)
        rows = stratum_rows(features, stratum)
        m = np.minimum(rows["n_localisations"].to_numpy(float), REAL_CAP)
        control = rows["is_control"].to_numpy().astype(bool)
        tp = rows["timepoint_h"].apply(_tp_label).to_numpy()
        D = np.mean([load_matrix(s["matrices"], stratum, rows) for s in srcs.values()], axis=0)
        tests, sham_n = {}, {}
        for t in sorted(set(tp[~control])):
            a = np.where((tp == t) & ~control)[0]
            ic = np.where((tp == t) & control)[0]
            if len(a) >= MIN_PER_GROUP_TEST and len(ic) >= MIN_PER_GROUP_TEST:
                tests[t] = (a, ic)
                sham_n[t] = int(len(ic))
        entry = {"nuclei": int(len(rows)), "sham_nuclei_per_timepoint": sham_n, "tests": s27g.run_real_tests(tests, D, m, args.n_perm, "matched/" + label)}
        for n_bins in (s27g.N_BINS_PRIMARY, s27g.N_BINS_REPORTED):
            entry[f"holm_survivors_bins{n_bins}"] = s26.holm_survivors({t: r[f"bins{n_bins}"]["p"] for t, r in entry["tests"].items()})
        entry["called_matched"] = [t for t in entry["holm_survivors_bins10"] if s27g.callable_test(entry["tests"][t], state)]
        pooled = ref["B"][label]
        entry["called_pooled"] = [t for t in pooled["holm_survivors_bins10"] if s27g.callable_test(pooled["tests"][t], state)]
        for t in tests:
            same = (t in entry["called_matched"]) == (t in entry["called_pooled"])
            rows_out.append(same)
            if not same:
                flips.append({"test": f"{label}/{t}", "called_matched": t in entry["called_matched"], "p_matched": entry["tests"][t]["bins10"]["p"], "p_pooled": pooled["tests"][t]["bins10"]["p"]})
        result["strata"][label] = entry
    result["comparison"] = {"tests": len(rows_out), "same_call": int(sum(rows_out)), "flips": flips}
    (out_dir / "step41_matched_sham.json").write_text(json.dumps(result, indent=1))
    lines = ["step41_matched_sham: photon departures from the control with the sham of the same timepoint instead of the pooled sham", "=" * 100,
             f"{args.n_perm} permutations; ten-bin energy test on the raw matrix; Holm over the timepoints of a stratum; state of the count null: {state}.", "",
             f"Departures compared: {len(rows_out)}; same call under the two control structures: {int(sum(rows_out))}.", ""]
    for label, e in result["strata"].items():
        lines.append(f"{label}: matched sham {e['called_matched']} | pooled sham {e['called_pooled']} | sham nuclei per timepoint {e['sham_nuclei_per_timepoint']}")
        for t, r in e["tests"].items():
            q = ref["B"][label]["tests"][t]["bins10"]
            lines.append(f"    {t:>6s} matched: p {r['bins10']['p']:.3f} free {r['bins10']['free_share']:.2f} {'ID' if r['bins10']['identified'] else 'NOT'} | pooled: p {q['p']:.3f} free {q['free_share']:.2f} {'ID' if q['identified'] else 'NOT'}")
    lines += ["", "Called under one control structure and not the other:"] + ([f"  {f['test']}: {'matched' if f['called_matched'] else 'pooled'} only (p matched {f['p_matched']:.3f}, pooled {f['p_pooled']:.3f})" for f in flips] or ["  none"])
    (out_dir / "step41_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
