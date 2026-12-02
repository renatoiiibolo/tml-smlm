# From the paper to the code

A reader who has only the paper can find the code behind each figure, table and section here. A **step** is one script of
[`pipeline/`](../pipeline/README.md); step `N` writes `stepN_*.json`, `.csv` or `_summary.txt` files to `results/`, which are
stored for every step in [`derived_tables/results/`](../derived_tables/README.md), so each number can be checked without the
localization archives. [`pipeline/RUNBOOK.md`](../pipeline/RUNBOOK.md) gives the command, seeds and running time of every step.

## Figures

| Figure | What it shows | Drawn by | Computed by step |
|---|---|---|---|
| 1 | two example nuclei and their persistence diagrams | [`make_figure1_orientation.py`](../figures/make_figure1_orientation.py) (needs the archive, through [`prepare_orientation_example.py`](../figures/prepare_orientation_example.py)) | 1 |
| 2 | the View x Tier architecture (schematic, no data) | [`make_figure2_architecture.py`](../figures/make_figure2_architecture.py) | none |
| 3 | simulated nuclei for the three signatures (schematic, no data) | [`make_figure3_simulated_nuclei.py`](../figures/make_figure3_simulated_nuclei.py) | none |
| 4 | population-shape separation at each timepoint | [`make_figures_3_to_9.py`](../figures/make_figures_3_to_9.py) | [7](../pipeline/step7_population_geometry.py), [32](../pipeline/step32_line_separation_trajectories.py) |
| 5 | coupling at three levels of correction, both views | `make_figures_3_to_9.py` | [8](../pipeline/step8_paired_cross_marker.py), [12](../pipeline/step12_sparse_localization_coupling.py), [20](../pipeline/step20_coupling_controls.py) |
| 6 | cancer minus normal coupling, irradiated and unirradiated | `make_figures_3_to_9.py` | [8](../pipeline/step8_paired_cross_marker.py), [20](../pipeline/step20_coupling_controls.py) |
| 7 | departure of each line from its own control | `make_figures_3_to_9.py` | [7](../pipeline/step7_population_geometry.py), [14](../pipeline/step14_holm_correction_t4a.py), [28d](../pipeline/step28d_bagged_estimates.py), [28e](../pipeline/step28e_effect_size_trajectories.py), [28f](../pipeline/step28f_refit_bootstrap_intervals.py) |
| 8 | leading discriminative descriptor of each stratum | `make_figures_3_to_9.py` | [5](../pipeline/step5_temporal_probes.py), [18](../pipeline/step18_leading_descriptor_loto_check.py), [19](../pipeline/step19_leading_descriptor_residualized_loto_check.py) |
| 9 | where the lines separate on the scale axis | `make_figures_3_to_9.py` | [11](../pipeline/step11_sparse_localization_temporal.py), [29](../pipeline/step29_position_stability.py), [31](../pipeline/step31_evidence_assembly.py) |

## Tables of the paper

| Table | Content | Steps |
|---|---|---|
| I, rows 1 to 11 | the findings of the paper classified against prior work | row 1: [21](../pipeline/step21_hole_frequency.py); row 2: [3](../pipeline/step3_primary_analysis.py); rows 3 and 4: [2](../pipeline/step2_cluster_presence.py); rows 5, 8, 9: [7](../pipeline/step7_population_geometry.py); row 6: [8](../pipeline/step8_paired_cross_marker.py); row 7: [12](../pipeline/step12_sparse_localization_coupling.py); row 10: [5](../pipeline/step5_temporal_probes.py); row 11: [11](../pipeline/step11_sparse_localization_temporal.py) |
| II | the four gates that a claim must pass | [25](../pipeline/step25_selection_adjusted_permutation.py), [27g](../pipeline/step27g_count_stratified_energy.py), [28f](../pipeline/step28f_refit_bootstrap_intervals.py), [29](../pipeline/step29_position_stability.py), [31](../pipeline/step31_evidence_assembly.py) |
| III, IV | interpretation tables of Appendix B | no code (they read the results of the steps above) |

## Sections and appendices

| Part of the paper | Steps |
|---|---|
| Sec. II A and II B (the diagram and the three views) | [1](../pipeline/step1_topology_features.py), [6](../pipeline/step6_sparse_localization.py) |
| Sec. II D and II F (gating, datasets) | [0](../pipeline/step0_loader.py) |
| Sec. II G and Appendix A (statistical procedures: permutations, cross-validation, count removal, multiple-comparison correction, size audit, equal depth and other checks) | [3](../pipeline/step3_primary_analysis.py), [7](../pipeline/step7_population_geometry.py), [9](../pipeline/step9_size_confound_audit.py), [13](../pipeline/step13_count_nonlinearity_diagnostic.py), [23](../pipeline/step23_strength_selection_diagnostic.py), [24](../pipeline/step24_group_level_resampling.py), [25](../pipeline/step25_selection_adjusted_permutation.py), [26](../pipeline/step26_count_adjustment_sensitivity.py), [27](../pipeline/step27_count_adjustment_simulation.py), [27b](../pipeline/step27b_stratified_permutation.py), [27e](../pipeline/step27e_area_stratified_energy.py), [27f](../pipeline/step27f_energy_size_power.py), [27g](../pipeline/step27g_count_stratified_energy.py), [30](../pipeline/step30_pvalue_inventory.py), [34](../pipeline/step34_family_wide_fdr.py), [37](../pipeline/step37_depth_matched_test.py), [38](../pipeline/step38_sliced_wasserstein_replication.py), [39](../pipeline/step39_ripley_k_comparison.py), [40](../pipeline/step40_fixed_grid_view1.py), [41](../pipeline/step41_matched_sham.py), [42](../pipeline/step42_size_baselines.py), [43](../pipeline/step43_euclidean_ground_metric.py), [44](../pipeline/step44_reference_starts.py), [45](../pipeline/step45_coupling_capped_count.py) |
| Sec. III A to III F (results) | III A: [21](../pipeline/step21_hole_frequency.py), [42](../pipeline/step42_size_baselines.py); III B: [7](../pipeline/step7_population_geometry.py), [32](../pipeline/step32_line_separation_trajectories.py); III C: [8](../pipeline/step8_paired_cross_marker.py), [12](../pipeline/step12_sparse_localization_coupling.py), [20](../pipeline/step20_coupling_controls.py), [28b](../pipeline/step28b_draw_signatures.py), [35](../pipeline/step35_coupling_matched_shuffle.py), [45](../pipeline/step45_coupling_capped_count.py); III D: [7](../pipeline/step7_population_geometry.py), [14](../pipeline/step14_holm_correction_t4a.py), [28c](../pipeline/step28c_persistence_and_summary.py), [28e](../pipeline/step28e_effect_size_trajectories.py), [28f](../pipeline/step28f_refit_bootstrap_intervals.py), [37](../pipeline/step37_depth_matched_test.py); III E: [5](../pipeline/step5_temporal_probes.py), [18](../pipeline/step18_leading_descriptor_loto_check.py), [19](../pipeline/step19_leading_descriptor_residualized_loto_check.py); III F: [11](../pipeline/step11_sparse_localization_temporal.py), [28b](../pipeline/step28b_draw_signatures.py), [29](../pipeline/step29_position_stability.py) |
| Appendix C (definitions) | [33](../pipeline/step33_negative_type_diagnostic.py), [38](../pipeline/step38_sliced_wasserstein_replication.py), [40](../pipeline/step40_fixed_grid_view1.py), [43](../pipeline/step43_euclidean_ground_metric.py), [44](../pipeline/step44_reference_starts.py) |

## Supplemental Material

| Section or table | Steps |
|---|---|
| S1 archives (co-staining, gating, clustering) | [0](../pipeline/step0_loader.py), [2](../pipeline/step2_cluster_presence.py) |
| S2 diagrams, subsample draws (Table S1), the infrastructure audit (Table S2) | [1](../pipeline/step1_topology_features.py), [28a](../pipeline/step28a_subsample_draws.py), [28b](../pipeline/step28b_draw_signatures.py), [28c](../pipeline/step28c_persistence_and_summary.py), [28d](../pipeline/step28d_bagged_estimates.py), [4](../pipeline/step4_robustness.py), [9](../pipeline/step9_size_confound_audit.py), [10](../pipeline/step10_sparse_localization_robustness.py), [16](../pipeline/step16_count_resid_diagonal_check.py) |
| S3 classifiers and the stability of the selected positions (Table S3) | [5](../pipeline/step5_temporal_probes.py), [10](../pipeline/step10_sparse_localization_robustness.py), [17](../pipeline/step17_sparse_localization_shape_diagnostic.py), [18](../pipeline/step18_leading_descriptor_loto_check.py), [19](../pipeline/step19_leading_descriptor_residualized_loto_check.py), [25](../pipeline/step25_selection_adjusted_permutation.py), [29](../pipeline/step29_position_stability.py) |
| S4 audits: size and power of the medoid test (Table S4) and of the energy test (Table S5), departure from the control (Table S6), claims against the gates (Table S7) | [22](../pipeline/step22_infinite_bar_diagnostic.py), [26](../pipeline/step26_count_adjustment_sensitivity.py), [26b](../pipeline/step26b_group_count_overlap.py), [26c](../pipeline/step26c_capped_count_adjustment.py), [26d](../pipeline/step26d_area_adjustment_sensitivity.py), [27](../pipeline/step27_count_adjustment_simulation.py), [27b](../pipeline/step27b_stratified_permutation.py), [27c](../pipeline/step27c_residual_medoid_diagnostic.py), [27e](../pipeline/step27e_area_stratified_energy.py), [27f](../pipeline/step27f_energy_size_power.py), [27g](../pipeline/step27g_count_stratified_energy.py), [28e](../pipeline/step28e_effect_size_trajectories.py), [28f](../pipeline/step28f_refit_bootstrap_intervals.py), [31](../pipeline/step31_evidence_assembly.py) |
| S5 coupling at every level (Tables S8 and S9), the specification table (Table S10), whole groups | [20](../pipeline/step20_coupling_controls.py), [24](../pipeline/step24_group_level_resampling.py), [35](../pipeline/step35_coupling_matched_shuffle.py), [43](../pipeline/step43_euclidean_ground_metric.py), [44](../pipeline/step44_reference_starts.py), [45](../pipeline/step45_coupling_capped_count.py); Table S10 rows: [`make_coupling_spec_table.py`](../pipeline/make_coupling_spec_table.py) |

The names `fl` and `fused_lasso` inside the code and the result files of View 2 are historical names of the smooth-lasso fit of the paper.
