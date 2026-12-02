# Changelog

Each entry says what changed and which part of the paper it keeps in step with.

## 0.3.0

Released alongside the revised manuscript.

### Added
- `pipeline/`: the executable analysis pipeline, steps 0 to 45, with `run_pipeline.py` that runs them in order from the archives and can rebuild the figures afterwards. `pipeline/README.md` maps every step to the table or figure it supports. *Paper: Data availability statement.*
- `pipeline/step20_coupling_controls.py`: within-nucleus coupling with 95% percentile bootstrap intervals over nuclei that refit the residualization in every resample, by cell line and for unirradiated and irradiated nuclei separately, in View 3 and, by cell line, in View 2. It also gives the cancer-minus-normal difference with a bootstrap interval and a Fisher z interval, and sensitivity analyses that also remove the masked nuclear area (the audited level, timepoint and count removed, stays the reported one). *Paper: Results, "Within-nucleus cross-marker coupling"; Figures 4 and 5; Supplemental Material S5.*
- `pipeline/step21_hole_frequency.py`: the birth and death scales of the H1 holes of every nucleus of the heavy-ion archive in 40 nm ranges (the filtration scale of the paper; Küntzelmann et al. state disc radii, half as large), the median birth scale and the shares born at or beyond 40 nm and 80 nm compared between U87 and NHDF per marker (raw and with the bar count removed within each timepoint, Holm-corrected), and the pooled share per cell line, marker and timepoint. *Paper: Table I, row 1; Results, "Baselines from the source studies".*
- `pipeline/step22_infinite_bar_diagnostic.py`: the H0 landscape integral and peak time of the nuclear-field, inter-cluster and noise clouds rebuilt from the cached diagrams with the infinite bar kept and removed, their Spearman correlation with the nucleus diagonal, and the largest correlation of any feature with the diagonal. *Paper: Supplemental Material S4, "Calibration of the cutoffs".*
- `pipeline/step23_strength_selection_diagnostic.py`: the balanced accuracy of the panels read in the paper when the smooth-lasso strength is chosen inside an inner five-fold cross-validation on each outer training fold (three outer partitions), compared with the strength chosen on the reporting folds and with the permuted values of step 6. It bounds the selection advantage of step 6 and is not a nested permutation test. *Paper: Appendix B, "Cross-validation of the two classifiers".*
- `pipeline/step24_*.py` to `step45_*.py`: the checks of the count removal, the draws of the subsample, the energy tests with their size and power on simulated nuclei, the stability, inventory and evidence steps, the coupling against a matched shuffle (raw and capped count) and the replications with the sliced Wasserstein distance, Ripley's K, the Euclidean ground norm and other reference diagrams. `pipeline/README.md` maps every step to the table, figure or Supplemental Material section that it supports. *Paper: Appendices A and C, Supplemental Material S2 to S5.*
- `docs/paper_to_code.md`: the code behind each figure, table and section of the paper and of the Supplemental Material.
- `pipeline/RUNBOOK.md`: the command of every step as the runner executes it, with the options of the runs behind the paper, the random seeds and the running time. *Paper: Supplemental Material S2.*
- `derived_tables/`: the per-nucleus feature table, the manifest without coordinates and the result file of every analysis step, with `SHA256SUMS.txt`. `pipeline/check_derived_tables.py` tests that no file holds coordinates or private paths. *Paper: Data Availability.*
- `pipeline/make_coupling_spec_table.py`: the rows of Table S10 of the Supplemental Material (the coupling difference under other treatments of the count and of the diagrams), read from the stored results. *Paper: Supplemental Material S5.*
- `figures/`: the scripts that draw the nine figures of the paper with a shared style module (the palette and the lettering sizes live in `figure_style.py`), a notes file per figure and a check of panel letters, legends and axis labels. `make_figures_3_to_9.py` draws Figures 3 to 8, `make_figure1_orientation.py` draws Figure 1 from two real nuclei (`prepare_orientation_example.py`), and `make_figure2_architecture.py` draws Figure 2, the architecture schematic. The wide figures are set 1.5 columns wide in the LaTeX source. *Paper: Figures 1 to 8.*
- `notebooks/02_pipeline_in_order.ipynb`: the pipeline in order, by view and tier, with a dry-run switch that prints every command before anything runs. *Paper: Data Availability.*

### Changed
- `pipeline/run_pipeline.py` runs the steps in the order in which their inputs exist (the draws of the subsample before the energy tests that read them), takes step names with letters (`--from-step 26b`), runs the subsample draws and the validation and real runs of steps 27g and 37 as separate entries, and has `--figures-only`. The figures are no longer numbered as steps.
- `pipeline/`: steps 27e to 45 import their helper modules under the names of this folder (`step26_count_adjustment_sensitivity`, `wasserstein_utils` and so on). Before, they imported the unprefixed names of the working directory, so those steps did not start from a fresh clone.
- `pipeline/`: steps 28b, 43 and 44 launched other steps (8, 10, 11 and 20) from the project directory, where no scripts exist in a clone, and step 33 imported its helpers from the current directory. They now find them in `pipeline/`, wherever they are run from.
- `pipeline/`: the file prefix of the internal project name is dropped from every script and log line, the docstrings cite the figure, table and section numbers of the paper, and the cloud-storage prefetch helper is removed.
- `pyproject.toml`, `environment.yml`: the minimum versions of numpy (2.0, for `np.trapezoid`), pandas, scipy and scikit-learn are those that the code runs with; before, numpy 1.24 was declared although `np.trapezoid` needs numpy 2.
- `data/README.md` and `README.md` state that the derived tables are shipped and the localization archives are not.
- `figures/`: the paper now has nine figures. New Figure 3 (`make_figure3_simulated_nuclei.py`) shows with simulated point clouds what coupling (with a bar per marker for its shift from control), return to baseline (curves that follow the heavy-ion 53BP1 stratum) and the spatial scale look like in raw data, and the measured results are Figures 4 to 9. Figure 1 (d) to (f) is zoomed to a 1.6 um window of the U87 nucleus, boxed in panel (b). The palette in `figure_style.py` is more intense (same hues; the normal and cancer colours differ more in lightness and hue, and the pair stays distinguishable in grayscale and under the three kinds of colour-vision deficiency). No analysis, result file or paper number changes.
- `pipeline/step3_primary_analysis.py` and `src/tml_smlm/view1_scalar/classification.py`: the default permutation depth is 1,000, the depth of every run behind the paper. It was 10,000, a default that no run used; the logs of the runs record `n_permutations: 1000`. The tutorial notebook now names 1,000 as the paper's depth.
- The scripts under `pipeline/` carry short docstrings (what the step does, how to run it, which part of the paper it supports), no development-history comments, and are formatted with black at line length 110. Unused imports and variables were removed and a few output notes were reworded; no number changes. The syntax trees of all 20 scripts equal those of the scripts that produced the paper's numbers, apart from these removals.
- `CITATION.cff` moves to 0.3.0 and no longer names the journal under review.
- `src/tml_smlm/figures/paper_figures.py` is removed. It drew the five figures of the earlier submission and is superseded by `figures/`, which redraws them with the two new figures.

### Checked
- Step 14 reproduces the stored output exactly. Step 8 reproduces every correlation and every per-nucleus displacement (maximum difference 0.0); its p-values are now stored to four significant figures. Step 20 reproduces the audited coefficients of steps 8 and 12 (0.1598, 0.5339, 0.1488, 0.2952; 0.3048, 0.2753, 0.1531). The other steps were not rerun end to end.

## 0.2.1

Figure 5 only. No analysis, result file or paper number changes.

### Changed
- `figures/paper_figures.py`: the Figure 5 legend lists only the molecule colours and the archive and radiation-quality shapes, in one row. The open marker, the no-signal cross and the dotted floor are labelled on the panels. The y-axis label "Discriminative spatial scale (nm)" appears on all three panels, as the 0.2.0 entry states. The figure is 13.0 by 5.5 inches. *Paper: Figure 5.*

## 0.2.0

Released alongside the revised manuscript.

### Added
- `view1_scalar/descriptor_selection.py`: the rule that picks each stratum's leading descriptor (largest signal-to-noise ratio of the between-group gap, computed on count-residualized trajectories) as a callable function, with a leave-one-timepoint-out check. The winner is unchanged in 6/6, 6/6, 7/7 and 7/7 drops for the four panels of Figure 4. `--basis raw` reproduces the original raw-trajectory basis for comparison. *Paper: Results, "Leading discriminative descriptor"; Supplementary Methods S1.*
- `view2_functional/penalty_comparison.py`: refits the headline panels with a true L1 + L1 fused lasso (ADMM, checked against an independent solver) and sweeps its regularization strength. No strength gives a sparsity level near the smooth-lasso fit. It also holds the shape diagnostic for the fitted coefficient profile. *Paper: Supplementary Methods S1, "Selection-stability checks".*

### Changed
- View 2 is named **smooth-lasso** throughout the prose and logs. The penalty (L1 plus an L2-squared penalty on adjacent differences, fitted by an augmented Lasso) is the Smooth-Lasso of Hebiri and van de Geer (2011). Localizing a discriminative region along an ordered predictor follows Tibshirani et al. (2005), whose fused lasso uses an L1 difference penalty instead. Identifiers (`fl_cv`, `fl_` prefixes, the `fused_lasso` result key) are unchanged so existing code keeps working. *Paper: Methods, View 2.*
- `utils/wasserstein_geometry.py`: the Fréchet-mean credit now reads Turner et al. (2014) for the iterative update, notes that this implementation starts from the medoid (reproducible run to run) instead of a random draw, and cites Munch et al. (2015) only for the contrast with a probabilistic mean.
- Coupling p-values (`view3_metric/coupling.py`, `view2_functional/coupling.py`) are stored to four significant figures when below 1e-3, instead of six decimals, so values of order 1e-13 to 1e-7 are no longer stored as 0.0. Values of 1e-3 and above are stored as before. *Paper: Figure 3 annotations.*
- `figures/paper_figures.py`: coupling annotations recompute very small p-values from the correlation and sample size (for example 3.0e-13 for the strongest stratum), and a stored zero is reported as "p < 5e-7". The Figure 5 y-axis reads "Discriminative spatial scale (nm)".
- The tutorial notebook reports permutation p-values with the standard (B+1) floor: a permutation p-value is never exactly 0, so View 1 (100 permutations) reads 0.0099 and View 3 (1,000 permutations) reads 0.0010 where it previously printed 0.0000. The library functions are unchanged and still return the raw proportion.
- `CITATION.cff` moves to 0.2.0 and lists Michael Hausmann's Heidelberg affiliation only.
- `docs/view_tier_overview.md`, `README.md` and the tutorial notebook use the smooth-lasso name and list the two new modules. The notebook's balanced accuracy, Fréchet variances and observed statistics are unchanged.

### Not changed
- Other modules still round stored p-values to six decimals. None of their p-values is printed to more than two significant figures in the paper, so nothing quoted is affected.
- The demo dataset limits the tutorial to Scale C and Tier 1, as before.
