# Derived tables

The tables that the analysis steps of `pipeline/` computed from the SMLM localization archives of the paper, as they were
used for the numbers, tables and figures of the paper. They are deposited with each release of the package, as the Data
Availability statement of the paper says.

They contain **no localization tables, cluster centroids or point lists**: every file holds per-nucleus summaries
(counts, areas, topological features, distances after summary) or statistics of groups. The raw coordinates, which are not
public, cannot be reconstructed from them. `python pipeline/check_derived_tables.py` tests this for every file (no
coordinate-like columns or keys, no binary arrays, no private paths), and `SHA256SUMS.txt` lists the checksum of every file.

## What is here

| Folder | Content |
|---|---|
| `data/manifest.csv` | the manifest of the archives, one row per nucleus file (source, cell type, marker, condition, replicate, timepoint, dose, archive-relative file names, DBSCAN parameters read from the file names, size of the imaging window, co-staining partner). It has no coordinates. |
| `data/feature_matrix.csv` | the per-nucleus feature table: the topological features of every nucleus at the three scales (step 1) |
| `data/diagram_manifest.csv` | number of clusters, localizations and diagram points of every nucleus |
| `data/capability_manifest.json` | for each of the four archive and marker strata, the number of real timepoints and dose levels, the control structure, the number of nuclei and the co-staining check, which the gates of the tiers read |
| `data/step21_hole_frequency.csv` | birth and death scales of the H1 holes of every nucleus of the heavy-ion archive (step 21) |
| `results/` | the result file of every analysis step (`stepNN_*.json`, `.csv`, `_summary.txt`, and the logs that exist): the files that the numbers of the paper are read from. Subfolders hold the per-draw results of the subsample (`step28_draw101` to `step28_draw103`), the Euclidean-norm and reference-start variants of the coupling (steps 43 and 44), the ten-bin run of step 27e and the smooth-lasso profiles of step 17. |

## What is not here

Intermediate files that a step rewrites when it is run again are left out: the cached diagrams and landscapes (steps 1 and 6),
the distance matrices of step 26 and of the draws (`.npy`), and the resumable chunks of the permutation runs of steps 25 and 27.
`pipeline/README.md` says which step makes each of them.

## Use

The tables let a reader check every number of the paper against the stored result, without the archives. The
`pipeline/run_pipeline.py` runner rebuilds them from the archives, which M.H. provides on request (see the Data Availability
statement of the paper).
