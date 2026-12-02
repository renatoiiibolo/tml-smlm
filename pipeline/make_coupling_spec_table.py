#!/usr/bin/env python3
"""Write the LaTeX rows of Table S10 of the Supplemental Material: the cancer-minus-normal difference of the audited coupling coefficient under other treatments of the count and of the diagrams.

Run, from the repository root:  python pipeline/make_coupling_spec_table.py [--results-dir derived_tables/results]
Every value is read from the result files of the steps; nothing is typed by hand. Rows: step 20 (audited, area, irradiated), step 35 (polynomial of the
log count), step 45 (capped count), step 43 (Euclidean ground norm) and step 24 (whole groups).
"""
import argparse
import json
from pathlib import Path

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent.parent / "derived_tables" / "results")
R = _ap.parse_args().results_dir
ARCH = ("kuentzelmann", "hahn")


def fmt(x):
    return f"{x:.3f}".replace("-", "$-$")


def cell(d, lo, hi):
    return f"{fmt(d)} [{fmt(lo)}, {fmt(hi)}]"


def pfmt(p):
    return "--" if p is None else (f"{p:.3f}" if p >= 0.001 else "$<$0.001")


s20 = json.load(open(R / "step20_coupling_controls.json"))["cancer_minus_normal"]
s35 = json.load(open(R / "step35_coupling_matched_shuffle.json"))
s45 = json.load(open(R / "step45_coupling_capped_count.json"))
s43 = json.load(open(R / "step43_coupling" / "step20_coupling_controls.json"))["cancer_minus_normal"]
s24 = json.load(open(R / "step24_group_level_resampling.json"))["estimates"]


def d20(src, archive, subset, level):
    return next(r for r in src if (r["view"], r["archive"], r["subset"], r["level"]) == ("view3", archive, subset, level))


def p35(archive, subset, level):
    return next(r["p"] for r in s35["tests"] if (r["archive"], r["subset"], r["level"]) == (archive, subset, level))


def poly(archive, degree):
    return next(r for r in s35["polynomial_removal"] if (r["archive"], r["subset"], r["degree"]) == (archive, "all", degree))


def t45(archive, subset, level):
    return next(r for r in s45["tests"] if (r["test"], r["archive"], r["subset"], r["level"]) == ("T1", archive, subset, level))


rows = []


def add(label, cells):
    rows.append(label + " & " + " & ".join(cells) + r" \\")


def from20(src, archive, subset, level, shuffle=True):
    d = d20(src, archive, subset, level)
    return cell(d["difference"], d["boot_ci_lo"], d["boot_ci_hi"]), (pfmt(p35(archive, subset, level)) if shuffle else "--")


def pair(fk, fh):
    return [*fk, *fh]


add("Count removed, linear in the raw count (audited)", pair(from20(s20, "kuentzelmann", "all", "timepoint_count"), from20(s20, "hahn", "all", "timepoint_count")))
add("\\quad and the masked area removed", pair(from20(s20, "kuentzelmann", "all", "timepoint_count_area"), from20(s20, "hahn", "all", "timepoint_count_area")))
add("\\quad irradiated nuclei only", pair(from20(s20, "kuentzelmann", "irradiated", "timepoint_count"), from20(s20, "hahn", "irradiated", "timepoint_count")))
add("\\quad irradiated nuclei, masked area removed too", pair(from20(s20, "kuentzelmann", "irradiated", "timepoint_count_area"), from20(s20, "hahn", "irradiated", "timepoint_count_area")))
for k in (1, 2, 3):
    a, b = poly("kuentzelmann", k), poly("hahn", k)
    add(f"Polynomial of the log count, degree {k}", [cell(a["difference"], *a["boot_interval"]), pfmt(a["p"]), cell(b["difference"], *b["boot_interval"]), pfmt(b["p"])])


def from45(archive, subset, level):
    r = t45(archive, subset, level)
    return cell(r["difference"], *r["boot_interval"]), pfmt(r["p"])


add("Count that enters the diagram (capped at 2,000)", pair(from45("kuentzelmann", "all", "timepoint_count"), from45("hahn", "all", "timepoint_count")))
add("\\quad and the masked area removed", pair(from45("kuentzelmann", "all", "timepoint_count_area"), from45("hahn", "all", "timepoint_count_area")))
add("\\quad irradiated nuclei only", pair(from45("kuentzelmann", "irradiated", "timepoint_count"), from45("hahn", "irradiated", "timepoint_count")))
add("\\quad irradiated nuclei, masked area removed too", pair(from45("kuentzelmann", "irradiated", "timepoint_count_area"), from45("hahn", "irradiated", "timepoint_count_area")))
k43, h43 = d20(s43, "kuentzelmann", "all", "timepoint_count"), d20(s43, "hahn", "all", "timepoint_count")
add("Euclidean ground norm of $W_2$", [cell(k43["difference"], k43["boot_ci_lo"], k43["boot_ci_hi"]), "--", cell(h43["difference"], h43["boot_ci_lo"], h43["boot_ci_hi"]), "--"])
gk, gh = (next(r for r in s24 if r["view"] == "view3" and r["archive"] == a) for a in ARCH)
add("Interval over whole groups of nuclei", [cell(gk["difference"], *gk["group_bootstrap_difference_ci"]), "--", cell(gh["difference"], *gh["group_bootstrap_difference_ci"]), "--"])
print("\n".join(rows))
