#!/usr/bin/env python3
"""Count-stratified permutation tests on the cached distance matrices of step 26, beside the declared test.

Supports: Appendix A; Supplemental Material S4.

Step 27 showed on simulated nuclei that the medoid test of step 7, run after the linear regression on |c_i - c_j|,
has the nominal size where the groups overlap in the number of points and loses most of its power there, is inflated
where one group sits at the cap, and that a permutation of the labels within bins of the number of points m (no
regression, the medoid statistic on the raw matrix) keeps the size in every null scenario. This step runs that
stratified test on the real matrices cached by step 26, for the same tests as steps 7A and 7B (section A: the two cell
lines of an archive, pooled and by timepoint; section B: each timepoint against the unirradiated nuclei of one cell
line and marker), and sets the p-values beside the declared ones (step 26, linear in |c_i - c_j|), the capped ones
(step 26c, linear in |m_i - m_j|) and the unadjusted ones (labels permuted over the pooled set, raw matrix).

m = min(n_localisations, 2,000), the number of points of the capped cloud. Within a test the pooled nuclei fall into
five quantile bins of m (the rule of step 27), and the labels are permuted within bins. The free share of a test is the
share of its nuclei that sit in a bin holding both groups: only those can change label. Rules fixed before the run
(project documentation, "Decisions fixed before step 27b"): a test with a free share of at least 0.5 is called on its
stratified p-value; a test below 0.5 is reported as not identified (the p-value is shown and is not called); Holm
correction over the timepoints of a stratum as in step 7B; a call is robust if it holds under the declared and the
stratified test; a call under the stratified test only is reported as a gain in power and is not a headline. Nothing
declared is replaced.

Run from the project directory, after steps 26 and 26c, with OMP_NUM_THREADS=1:
    python step27b_stratified_permutation.py --project-dir . --results-dir results
    python step27b_stratified_permutation.py --only kuentzelmann/U87 --n-perm 49 --out-dir results/step27b_trial

Outputs: results/step27b_stratified_permutation.json and results/step27b_summary.txt.
"""

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import step26_count_adjustment_sensitivity as s26
import step27_count_adjustment_simulation as s27
from step7_population_geometry import MIN_PER_GROUP_TEST, _tp_label

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

CAP = 2000
FREE_SHARE_MIN = 0.5
N_PERM = 1000


def test_one(D, idx_a, idx_b, m, n_perm, seed) -> dict:
    """Stratified and unadjusted p-values of one two-group test on the raw matrix."""
    idx = np.concatenate([idx_a, idx_b])
    label = np.concatenate([np.zeros(len(idx_a), int), np.ones(len(idx_b), int)])
    p_stratified, free_share = s27.stratified_p(D[np.ix_(idx, idx)], label, m[idx], n_perm, seed)
    unadjusted = s26.permutation_p(D, idx_a, idx_b, n_perm)
    return {
        "n_first": int(len(idx_a)),
        "n_second": int(len(idx_b)),
        "median_m_first": float(np.median(m[idx_a])),
        "median_m_second": float(np.median(m[idx_b])),
        "free_share": free_share,
        "identified": bool(free_share >= FREE_SHARE_MIN),
        "observed_raw": unadjusted["observed"],
        "p_unadjusted": unadjusted["p"],
        "p_stratified": p_stratified,
    }


def declared_ps(step26: dict, step26c: dict, section: str, label: str, name: str) -> dict:
    """The p-values of steps 26 (linear) and 26c (capped) for the same test."""
    out = {}
    parts = label.split("/")
    if section == "A":
        source, marker = parts
        lin = step26["A"][source][marker]["variants"]["linear"]
        cap = step26c["A"][label]["variants"]["capped"]
        out["p_declared"] = lin["t1"]["p"] if name == "pooled" else lin["t3"].get(name, {}).get("p")
        out["p_capped"] = cap["t1_p"] if name == "pooled" else cap["t3"].get(name, {}).get("p")
    else:
        source, cell_type, marker = parts
        lin = step26["B"][source][f"{cell_type}/{marker}"]["variants"]["linear"]
        cap = step26c["B"][label]["variants"]["capped"]
        out["p_declared"] = lin["tests"].get(name, {}).get("p")
        out["p_capped"] = cap["tests"].get(name, {}).get("p")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the results directory")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--only", default=None, help="run the strata whose label contains this text")
    args = ap.parse_args()
    out_dir = args.out_dir or args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.project_dir / "data/feature_matrix.csv", dtype={"replicate": str})
    cache = args.results_dir / "step26_matrices"
    step26 = json.loads((args.results_dir / "step26_count_adjustment_sensitivity.json").read_text())
    step26c = json.loads((args.results_dir / "step26c_capped_count_adjustment.json").read_text())
    result = {"A": {}, "B": {}, "n_permutations": args.n_perm, "free_share_minimum": FREE_SHARE_MIN}
    started = time.time()
    for path in sorted(cache.glob("*_nuclei.csv")):
        slug = path.name[: -len("_nuclei.csv")]
        if slug.startswith("A_"):
            section, label = "A", slug[2:].replace("_", "/", 1)
        else:
            section = "B"
            source, rest = slug[2:].split("_", 1)
            label = f"{source}/{rest.replace('_', '/', 1)}"
        if args.only and args.only not in label:
            continue
        nuclei = pd.read_csv(path, dtype=str).merge(df, on=s26.KEY_COLUMNS, how="left")
        D = np.load(cache / f"{slug}.npy")
        m = np.minimum(nuclei["n_localisations"].to_numpy(dtype=float), CAP)
        tp = nuclei["timepoint_h"].apply(_tp_label).to_numpy()
        tests = {}
        if section == "A":
            labels = nuclei["cell_type"].to_numpy()
            ct = sorted(set(labels))
            a, b = np.where(labels == ct[0])[0], np.where(labels == ct[1])[0]
            tests["pooled"] = (a, b)
            for t in sorted(set(tp)):
                a, b = np.where((tp == t) & (labels == ct[0]))[0], np.where((tp == t) & (labels == ct[1]))[0]
                if len(a) >= MIN_PER_GROUP_TEST and len(b) >= MIN_PER_GROUP_TEST:
                    tests[t] = (a, b)
        else:
            is_ctrl = nuclei["is_control"].to_numpy(dtype=bool)
            ctrl = np.where(is_ctrl)[0]
            for t in sorted(set(tp[~is_ctrl])):
                a = np.where((tp == t) & ~is_ctrl)[0]
                if len(a) >= MIN_PER_GROUP_TEST:
                    tests[t] = (a, ctrl)
        entry = {"n": int(len(nuclei)), "tests": {}}
        for name, (a, b) in tests.items():
            seed = s27.stable_seed("step27b", section, label, name)
            r = test_one(D, a, b, m, args.n_perm, seed)
            r.update(declared_ps(step26, step26c, section, label, name))
            entry["tests"][name] = r
        if section == "B":
            fam = {}
            for key in ("p_declared", "p_capped", "p_unadjusted", "p_stratified"):
                p = {t: r[key] for t, r in entry["tests"].items() if r.get(key) is not None}
                fam[key] = s26.holm_survivors(p)
            called = [t for t in fam["p_stratified"] if entry["tests"][t]["identified"]]
            entry["holm_survivors"] = fam
            entry["stratified_called"] = called
            entry["stratified_not_identified_survivors"] = [t for t in fam["p_stratified"] if t not in called]
            entry["robust"] = sorted(set(fam["p_declared"]) & set(called))
            entry["declared_only"] = sorted(set(fam["p_declared"]) - set(called))
            entry["stratified_only"] = sorted(set(called) - set(fam["p_declared"]))
            entry["identified_timepoints"] = [t for t, r in entry["tests"].items() if r["identified"]]
        result[section][label] = entry
        shares = [r["free_share"] for r in entry["tests"].values()]
        logger.info(f"  {section} {label}: {len(tests)} tests, free share {min(shares):.2f} to {max(shares):.2f} ({time.time() - started:.0f} s)")
    (out_dir / "step27b_stratified_permutation.json").write_text(json.dumps(result, indent=1))
    lines = ["step27b_stratified_permutation: summary", "=" * 78, "",
             f"Stratified = labels permuted within five bins of m = min(n_localisations, {CAP}), raw matrix, {args.n_perm} permutations;",
             f"called only where the free share is at least {FREE_SHARE_MIN}; Holm over the timepoints of a stratum (section B).", ""]
    lines.append("Section B (each timepoint against the unirradiated nuclei): Holm survivors")
    for label, e in result["B"].items():
        f = e["holm_survivors"]
        shares = [r["free_share"] for r in e["tests"].values()]
        lines.append(f"  {label}: free share {min(shares):.2f} to {max(shares):.2f}, identified at {len(e['identified_timepoints'])} of {len(shares)} timepoints")
        lines.append(f"      declared {f['p_declared']}; capped {f['p_capped']}; unadjusted {f['p_unadjusted']}; stratified {f['p_stratified']}")
        lines.append(f"      stratified called {e['stratified_called']}; not identified {e['stratified_not_identified_survivors']}; robust {e['robust']}; declared only {e['declared_only']}; stratified only {e['stratified_only']}")
    lines += ["", "Section A (two cell lines): p-values; timepoints with p < 0.05 and T1"]
    for label, e in result["A"].items():
        for name, r in e["tests"].items():
            lines.append(
                f"  {label} {name}: declared {r['p_declared']}, capped {r['p_capped']}, unadjusted {r['p_unadjusted']:.4g}, stratified {r['p_stratified']:.4g}, "
                f"free share {r['free_share']} ({'called' if r['identified'] else 'not identified'}), median m {r['median_m_first']:.0f} and {r['median_m_second']:.0f}"
            )
    (out_dir / "step27b_summary.txt").write_text("\n".join(lines) + "\n")
    logger.info("wrote step27b_stratified_permutation.json and step27b_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
