# Running the pipeline: order, commands, seeds and running time

The steps in the order in which `run_pipeline.py` runs them, which is the order in which their inputs exist. The numbers are those of `README.md`; the letters mark the steps added to step 26, 27 and 28, and `-101` to `-103` the draws of the subsample. Every command is what the runner executes (`--n-jobs` is the number of parallel workers). `python pipeline/run_pipeline.py --archive-root <archive directory> --project-dir <working directory> --dry-run` prints the same list for your paths.

**Seeds.** Every random operation in the scripts takes a fixed seed, listed below. Where a step needs one seed per test, per study or per nucleus, it derives it from the labels of the unit (`stable_seed`, a hash of the step name and the labels of the test), so that a re-run reproduces every draw and adding a test never changes the seeds of the others. A step marked "none" or "none found" contains no random draw of its own (steps that import a function from another step use that step's seeds).

**Running time.** Four sources, named in each cell. "log": the span of the log of the run behind the paper. "documentation": the project notes. "measured": timed on 2 December 2026 on an eight-core Mac with four workers (`--n-jobs 4`), running the script of this repository on the stored results of the earlier steps; where a step reads a cache that an earlier step writes, the cache was removed unless the cell says that it was present. "estimated": a trial of the step (3 studies per scenario, or 2% of the nuclei), scaled linearly to the number of studies or nuclei of the paper. The estimate leaves out fixed start-up costs and the fits that depend on the machine, so read it as the order of magnitude. Set `OMP_NUM_THREADS=1` before a run.

| Step | Command | Seeds | Running time |
|---|---|---|---|
| 0 | `python pipeline/step0_loader.py --root <archive-root>` | none | 37 s (measured) |
| 1 | `python pipeline/step1_topology_features.py --manifest data/manifest.csv --out data/feature_matrix.csv --n-jobs 4` | 42 (nuclear-field cloud; 42 plus the cluster number for a single cluster), 43 (noise cloud) | 6.6 h (log) |
| 2 | `python pipeline/step2_cluster_presence.py` | none | under 1 min (log) |
| 3 | `python pipeline/step3_primary_analysis.py --n-jobs 4` | 42 (cross-validation); one seed per permutation | 8 h (log) |
| 4 | `python pipeline/step4_robustness.py` | 42, 11, 22, 33, 44, 55 (cross-validation) | 1.0 h (log) |
| 5 | `python pipeline/step5_temporal_probes.py` | none | under 1 min (log) |
| 6 | `python pipeline/step6_sparse_localization.py --n-jobs 4` | 42 (cross-validation); one seed per permutation | 1.3 h (log) |
| 7 | `python pipeline/step7_population_geometry.py --n-jobs 4` | 0 (permutations) | 2.2 h (log) |
| 8 | `python pipeline/step8_paired_cross_marker.py` | none | under 1 min (log) |
| 9 | `python pipeline/step9_size_confound_audit.py` | none | under 1 min (log) |
| 10 | `python pipeline/step10_sparse_localization_robustness.py` | 42, 11, 22, 33, 44, 55 (cross-validation) | 12 min (log) |
| 11 | `python pipeline/step11_sparse_localization_temporal.py` | 42, 11, 22, 33, 44, 55 (cross-validation, through step 10) | 2 min (log) |
| 12 | `python pipeline/step12_sparse_localization_coupling.py` | none | under 1 min (log) |
| 13 | `python pipeline/step13_count_nonlinearity_diagnostic.py` | none | under 1 min (log) |
| 14 | `python pipeline/step14_holm_correction_t4a.py` | none | under 1 min (log) |
| 16 | `python pipeline/step16_count_resid_diagonal_check.py` | none | under 1 min (log) |
| 17 | `python pipeline/step17_sparse_localization_shape_diagnostic.py` | none | 2 min (log) |
| 18 | `python pipeline/step18_leading_descriptor_loto_check.py` | none | under 1 min (log) |
| 19 | `python pipeline/step19_leading_descriptor_residualized_loto_check.py` | none | under 1 min (log) |
| 20 | `python pipeline/step20_coupling_controls.py --project-dir . --results-dir results` | derived from the labels of each estimate by `stable_seed` (base 20) | 1 min (log) |
| 21 | `python pipeline/step21_hole_frequency.py --n-jobs 4` | 42 plus the cluster number (the subsample of step 1) | 30 s (log) |
| 22 | `python pipeline/step22_infinite_bar_diagnostic.py` | none | 15 s (log) |
| 23 | `python pipeline/step23_strength_selection_diagnostic.py --n-jobs 4` | 1, 2, 3 (outer cross-validation) | 4 min (log) |
| 24 | `python pipeline/step24_group_level_resampling.py` | `stable_seed("step24", ...)` | under 1 min (log) |
| 25 | `python pipeline/step25_selection_adjusted_permutation.py --n-perm 1000 --n-jobs 4` | 25 (one fixed stream; the first B entries serve B permutations), 42 (cross-validation) | about 8 h (two parts of 500 permutations, 4 h each on three cores) (log and documentation) |
| 26 | `python pipeline/step26_count_adjustment_sensitivity.py --n-jobs 4` | 0 (permutations), 26 (draws of the sham) | 1.9 h (log) |
| 26b | `python pipeline/step26b_group_count_overlap.py` | none | 3 s (measured) |
| 26c | `python pipeline/step26c_capped_count_adjustment.py` | 0 (permutations) | 11 s (measured) |
| 26d | `python pipeline/step26d_area_adjustment_sensitivity.py` | 0 (permutations) | 12 s (measured) |
| 27 | `python pipeline/step27_count_adjustment_simulation.py --studies 1000 --n-jobs 4` | `stable_seed("step27", scenario, study)` | about 5 h for 1,000 studies (estimated from a trial of 3 studies per scenario: 51 s) |
| 27b | `python pipeline/step27b_stratified_permutation.py` | `stable_seed("step27b", ...)` | 10 s (log) |
| 27c | `python pipeline/step27c_residual_medoid_diagnostic.py --n-jobs 4` | the studies of step 27; 0 (permutations) | 5 min (log) |
| 28a-101 | `python pipeline/step28a_subsample_draws.py --draw 101 --n-jobs 4` | `nucleus_seed(draw, file, scale)`: one seed per nucleus, scale and draw (101 to 103) | about 4 h per draw (estimated from a trial on 2% of the nuclei: 271 s) |
| 28a-102 | `python pipeline/step28a_subsample_draws.py --draw 102 --n-jobs 4` | `nucleus_seed(draw, file, scale)`: one seed per nucleus, scale and draw (101 to 103) | about 4 h per draw (estimated) |
| 28a-103 | `python pipeline/step28a_subsample_draws.py --draw 103 --n-jobs 4` | `nucleus_seed(draw, file, scale)`: one seed per nucleus, scale and draw (101 to 103) | about 4 h per draw (estimated) |
| 28b-101 | `python pipeline/step28b_draw_signatures.py --draw 101 --n-jobs 4` | `stable_seed("step28b", ...)` | about 15 min per draw (steps 8, 10 and 11 on the draw) (log) |
| 28b-102 | `python pipeline/step28b_draw_signatures.py --draw 102 --n-jobs 4` | `stable_seed("step28b", ...)` | about 15 min per draw (log) |
| 28b-103 | `python pipeline/step28b_draw_signatures.py --draw 103 --n-jobs 4` | `stable_seed("step28b", ...)` | about 15 min per draw (log) |
| 28c | `python pipeline/step28c_persistence_and_summary.py --draws 101 102 103 --persistence --summary --n-jobs 4` | 28 | more than 1 h with four workers (a measured run from the first distance matrix, stopped after 1 h; it repeats the persistence tests of step 26, which took 1.9 h on the published draw, on each of three draws) |
| 28d | `python pipeline/step28d_bagged_estimates.py --draws 101 102 103 --n-jobs 4` | 0 (permutations), 1, 2, 3 (outer cross-validation of step 23) | 10 min with the matrices of the draws present (measured) |
| 27e | `python pipeline/step27e_area_stratified_energy.py` | `stable_seed("step27e", ...)`; not changed by the number of bins | 10 s (log) |
| 27f | `python pipeline/step27f_energy_size_power.py --studies 1000 --n-jobs 4` | `stable_seed("step27f", ...)`; the shared scenarios keep the seeds of step 27 | about 5 to 7 h for 1,000 studies (estimated from a trial of 3 studies per scenario: 74 s; the project notes give about 5 h) |
| 27g-validate | `python pipeline/step27g_count_stratified_energy.py --validate --studies 1000 --n-jobs 4` | `stable_seed("step27g", ...)` | about 25 min for 1,000 studies (estimated from a trial of 3 studies: 5 s; it reads the matrices of step 27f) |
| 27g-real | `python pipeline/step27g_count_stratified_energy.py --real --n-jobs 4` | `stable_seed("step27g", ...)` | 11 s (measured) |
| 28e | `python pipeline/step28e_effect_size_trajectories.py` | 20261129 | 15 s (log) |
| 28f | `python pipeline/step28f_refit_bootstrap_intervals.py` | 20261130 | 30 s (measured) |
| 29 | `python pipeline/step29_position_stability.py --n-sub 500 --n-jobs 4` | 42 (cross-validation); `stable_seed("step29", subsample, fraction, cv_seed)` | about 3 h (about 20 s per subsample, 500 subsamples) (documentation) |
| 30 | `python pipeline/step30_pvalue_inventory.py` | none | under 1 s (measured) |
| 31 | `python pipeline/step31_evidence_assembly.py` | none | under 1 s (measured) |
| 32 | `python pipeline/step32_line_separation_trajectories.py` | 20261130 | 13 s (measured) |
| 33 | `python pipeline/step33_negative_type_diagnostic.py` | none | 2 s (measured) |
| 34 | `python pipeline/step34_family_wide_fdr.py` | none | under 1 s (measured) |
| 35 | `python pipeline/step35_coupling_matched_shuffle.py` | `stable_seed("step35", ...)` | 41 s (measured) |
| 37-validate | `python pipeline/step37_depth_matched_test.py --validate --studies 1000 --n-jobs 4` | `stable_seed("step37", ...)`, `("step37test", ...)`, `("step37real", ...)` | about 25 min for 1,000 studies (estimated from a trial of 3 studies: 4.5 s) |
| 37-real | `python pipeline/step37_depth_matched_test.py --real --n-jobs 4` | `stable_seed("step37", ...)`, `("step37test", ...)`, `("step37real", ...)` | 195 s (measured) |
| 38 | `python pipeline/step38_sliced_wasserstein_replication.py --n-jobs 4` | `stable_seed` of step 27g (`"sliced/..."`) | 5 min (measured) |
| 39 | `python pipeline/step39_ripley_k_comparison.py --n-jobs 4` | 42 (subsample of step 1); permutations as step 27g | 2 min (measured) |
| 40 | `python pipeline/step40_fixed_grid_view1.py` | none | 7 s (measured) |
| 41 | `python pipeline/step41_matched_sham.py` | as step 27g | 3 s (measured) |
| 42 | `python pipeline/step42_size_baselines.py` | 42 (cross-validation, as step 3) | 15 min (measured) |
| 43 | `python pipeline/step43_euclidean_ground_metric.py --n-jobs 4` | as step 27g | more than 1 h with four workers (a measured run from the first distances, stopped after 1 h) |
| 44 | `python pipeline/step44_reference_starts.py --n-jobs 4` | none found | 11 min (measured) |
| 45 | `python pipeline/step45_coupling_capped_count.py` | `stable_seed("step45sim", ...)` and `("step45run", ...)` | 5 min (measured) |

Figures: add `--with-figures` to the runner, or run `figures/make_figures_3_to_9.py --results results` (Figures 3 to 9), `figures/make_figure3_simulated_nuclei.py` (Figure 3, no data) and `figures/make_figure2_architecture.py` (Figure 2, no data).

There is no step 15 and no step 36.
