#!/usr/bin/env python3
"""Run the analysis pipeline of the paper, step by step, and optionally rebuild its figures.

The steps read the SMLM localization archives, which are not part of this repository (see data/README.md).
Every step takes its inputs from, and writes its outputs to, the project directory: data/ (manifest and
feature matrix), diagrams/ and landscapes/ (cached per-nucleus objects) and results/ (every table, JSON file
and log that the paper quotes).

Run, from any directory:
    python pipeline/run_pipeline.py --archive-root <archive data directory> --project-dir <working directory>
        [--n-jobs 4] [--from-step 3] [--to-step 12] [--with-figures] [--dry-run]

Steps are named as in pipeline/README.md ("0" to "45", with the letters of steps 26, 27 and 28) and run in the order
in which their inputs exist, which is not always the numeric order: the draws of the subsample (28a to 28c) come before
the energy tests that read them (27e to 27g). --from-step and --to-step take two of these names. The options of each
step are those of the runs behind the paper (permutations, studies, bootstrap draws); the table of pipeline/RUNBOOK.md
lists them with the seeds and the expected running time of every step. Steps 1, 3, 6, 7, 25 and 26 are the slow ones
(hours with all cores). Set OMP_NUM_THREADS=1 so that parallel workers do not oversubscribe the cores.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAWS = ["101", "102", "103"]


def steps(archive_root: Path, n_jobs: int, structure: Path | None):
    """Ordered (name, script, arguments) of every step, in the order in which the inputs of each step exist."""
    jobs = ["--n-jobs", str(n_jobs)]
    step20 = ["--project-dir", ".", "--results-dir", "results"]
    if structure is not None:
        step20 += ["--structure", str(structure)]
    plan = [
        ("0", "step0_loader.py", ["--root", str(archive_root)]),
        (
            "1",
            "step1_topology_features.py",
            ["--manifest", "data/manifest.csv", "--out", "data/feature_matrix.csv"] + jobs,
        ),
        ("2", "step2_cluster_presence.py", []),
        ("3", "step3_primary_analysis.py", jobs),
        ("4", "step4_robustness.py", []),
        ("5", "step5_temporal_probes.py", []),
        ("6", "step6_sparse_localization.py", jobs),
        ("7", "step7_population_geometry.py", jobs),
        ("8", "step8_paired_cross_marker.py", []),
        ("9", "step9_size_confound_audit.py", []),
        ("10", "step10_sparse_localization_robustness.py", []),
        ("11", "step11_sparse_localization_temporal.py", []),
        ("12", "step12_sparse_localization_coupling.py", []),
        ("13", "step13_count_nonlinearity_diagnostic.py", []),
        ("14", "step14_holm_correction_t4a.py", []),
        ("16", "step16_count_resid_diagonal_check.py", []),
        ("17", "step17_sparse_localization_shape_diagnostic.py", []),
        ("18", "step18_leading_descriptor_loto_check.py", []),
        ("19", "step19_leading_descriptor_residualized_loto_check.py", []),
        ("20", "step20_coupling_controls.py", step20),
        ("21", "step21_hole_frequency.py", jobs),
        ("22", "step22_infinite_bar_diagnostic.py", []),
        ("23", "step23_strength_selection_diagnostic.py", jobs),
        ("24", "step24_group_level_resampling.py", []),
        ("25", "step25_selection_adjusted_permutation.py", ["--n-perm", "1000"] + jobs),
        ("26", "step26_count_adjustment_sensitivity.py", jobs),
        ("26b", "step26b_group_count_overlap.py", []),
        ("26c", "step26c_capped_count_adjustment.py", []),
        ("26d", "step26d_area_adjustment_sensitivity.py", []),
        ("27", "step27_count_adjustment_simulation.py", ["--studies", "1000"] + jobs),
        ("27b", "step27b_stratified_permutation.py", []),
        ("27c", "step27c_residual_medoid_diagnostic.py", jobs),
    ]
    for draw in DRAWS:
        plan.append((f"28a-{draw}", "step28a_subsample_draws.py", ["--draw", draw] + jobs))
    for draw in DRAWS:
        plan.append((f"28b-{draw}", "step28b_draw_signatures.py", ["--draw", draw] + jobs))
    plan += [
        ("28c", "step28c_persistence_and_summary.py", ["--draws"] + DRAWS + ["--persistence", "--summary"] + jobs),
        ("28d", "step28d_bagged_estimates.py", ["--draws"] + DRAWS + jobs),
        ("27e", "step27e_area_stratified_energy.py", []),
        ("27f", "step27f_energy_size_power.py", ["--studies", "1000"] + jobs),
        ("27g-validate", "step27g_count_stratified_energy.py", ["--validate", "--studies", "1000"] + jobs),
        ("27g-real", "step27g_count_stratified_energy.py", ["--real"] + jobs),
        ("28e", "step28e_effect_size_trajectories.py", []),
        ("28f", "step28f_refit_bootstrap_intervals.py", []),
        ("29", "step29_position_stability.py", ["--n-sub", "500"] + jobs),
        ("30", "step30_pvalue_inventory.py", []),
        ("31", "step31_evidence_assembly.py", []),
        ("32", "step32_line_separation_trajectories.py", []),
        ("33", "step33_negative_type_diagnostic.py", []),
        ("34", "step34_family_wide_fdr.py", []),
        ("35", "step35_coupling_matched_shuffle.py", []),
        ("37-validate", "step37_depth_matched_test.py", ["--validate", "--studies", "1000"] + jobs),
        ("37-real", "step37_depth_matched_test.py", ["--real"] + jobs),
        ("38", "step38_sliced_wasserstein_replication.py", jobs),
        ("39", "step39_ripley_k_comparison.py", jobs),
        ("40", "step40_fixed_grid_view1.py", []),
        ("41", "step41_matched_sham.py", []),
        ("42", "step42_size_baselines.py", []),
        ("43", "step43_euclidean_ground_metric.py", jobs),
        ("44", "step44_reference_starts.py", jobs),
        ("45", "step45_coupling_capped_count.py", []),
    ]
    return plan


def base_name(name: str) -> str:
    """The step a plan entry belongs to: '28a-101' and '27g-real' belong to '28a' and '27g'."""
    return name.split("-")[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--archive-root", type=Path, required=True, help="directory that holds the archive folders"
    )
    ap.add_argument(
        "--project-dir", type=Path, required=True, help="working directory for data/, diagrams/, results/"
    )
    ap.add_argument("--n-jobs", type=int, default=4, help="parallel workers for the slow steps")
    ap.add_argument("--from-step", default="0", help="first step to run, by its name in pipeline/README.md")
    ap.add_argument("--to-step", default="45", help="last step to run, by its name in pipeline/README.md")
    ap.add_argument(
        "--structure",
        type=Path,
        default=None,
        help="optional JSON summary of the nucleus-file headers for step 20",
    )
    ap.add_argument("--with-figures", action="store_true", help="rebuild the figures after the last step")
    ap.add_argument("--figures-only", action="store_true", help="rebuild the figures from results/ and run no step")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args = ap.parse_args()
    project = args.project_dir.resolve()
    project.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(HERE), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    plan = steps(args.archive_root.resolve(), args.n_jobs, args.structure)
    names = [base_name(n) for n, _, _ in plan]
    for wanted in (args.from_step, args.to_step):
        if wanted not in names:
            ap.error(f"unknown step {wanted!r}; the steps are {', '.join(dict.fromkeys(names))}")
    first, last = names.index(args.from_step), len(names) - 1 - names[::-1].index(args.to_step)
    commands = [
        (n, [sys.executable, "-u", str(HERE / script)] + a) for n, script, a in plan[first : last + 1]
    ]
    if args.figures_only:
        commands = []
    if args.with_figures or args.figures_only:
        figures = HERE.parent / "figures"
        (figures / "out").mkdir(exist_ok=True)
        results = str(project / "results")
        commands.append(("figures 3 to 9", [sys.executable, str(figures / "make_figures_3_to_9.py"), "--results", results]))
        commands.append(("figure 1", [sys.executable, str(figures / "make_figure1_orientation.py"), "--results", results]))
        commands.append(
            (
                "figure 2",
                [
                    sys.executable,
                    str(figures / "make_figure2_architecture.py"),
                    "--out",
                    str(figures / "out" / "figure2_architecture.png"),
                ],
            )
        )
    for n, cmd in commands:
        print(f"step {n}: {' '.join(cmd[2:] if cmd[1] == '-u' else cmd[1:])}", flush=True)
        if args.dry_run:
            continue
        done = subprocess.run(cmd, cwd=project, env=env)
        if done.returncode != 0:
            print(f"step {n} failed with exit code {done.returncode}", file=sys.stderr)
            return done.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
