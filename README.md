# tml-smlm

Topological machine learning for single-molecule localization microscopy (SMLM) data: a multi-scale, confound-audited pipeline for finding and characterizing punctate subcellular structures (here, DNA-damage-response foci) from raw localization point clouds.

This repository is the companion code for the manuscript *"Multiscale topological machine learning disentangles chromatin damage nano-architecture in irradiated cells"* (Bolo, Schäfer, Bagunu, Hildenbrand, and Hausmann; currently under review — see `CITATION.cff`). It restructures that paper's own analysis pipeline into an installable package organized directly around the paper's own conceptual framework, so a reader can find "the code that made Figure X" by following the paper's own vocabulary through the file tree. The scripts that ran the analyses themselves are in `pipeline/`.

## What's here

The pipeline runs one persistence diagram per nucleus through three structurally different readings ("Views"), each pushed through the same five-tier ladder of increasingly strict questions ("Tiers"). See **[`docs/paper_to_code.md`](docs/paper_to_code.md)** for the code behind each figure, table and section of the paper, and **[`docs/view_tier_overview.md`](docs/view_tier_overview.md)** for the full plain-language map — that's the right starting point if you're new to this repository.

```
src/tml_smlm/                the installable package, organized by the paper's Views and Tiers
├── io/                      data loading
│   ├── kip_archive_loader.py     the loader of the paper's archives (needs the archives; not runnable on the demo data)
│   └── demo_loader.py            loads the public demo dataset of this repository
├── features/
│   └── persistence_features.py   builds the persistence diagram that every View reads
├── view1_scalar/            View 1: scalar summaries of a diagram
│   └── descriptor_selection.py   picks the leading descriptor of a stratum and checks it without any one timepoint
├── view2_functional/        View 2: persistence landscapes and smooth-lasso localization
│   └── penalty_comparison.py     compares the smooth-lasso penalty with a true L1 + L1 fused lasso
├── view3_metric/            View 3: Wasserstein distances between diagrams, Fréchet means
├── diagnostics/             the non-topological baseline and the confound audits
│   ├── size_confound_audit.py
│   └── count_residualization_diagonal_check.py   whether removing the count also removes the size confound
└── utils/                   shared Wasserstein and Fréchet geometry

pipeline/                    the paper's analysis, steps 0 to 45, with run_pipeline.py and RUNBOOK.md
derived_tables/              per-nucleus feature table, manifest (no coordinates), result file of every step
figures/                     the scripts that draw the nine figures, with their fonts and style
data/                        the public demo dataset (see data/README.md)
notebooks/                   01_getting_started.ipynb (tutorial on the demo data), 02_pipeline_in_order.ipynb
docs/                        paper_to_code.md (code behind each figure, table and section), view_tier_overview.md
```

The package under `src/tml_smlm/` and the tutorial notebook run on the public demo dataset. The `pipeline/` folder holds the scripts that produced every number of the paper, in the order in which they run, and needs the SMLM localization archives of the paper (see **Data** below).

## Quick start

With conda:

```bash
# create the environment
conda env create -f environment.yml
conda activate tml-smlm

# install this package in editable mode
pip install -e .

# run the tutorial
jupyter lab notebooks/01_getting_started.ipynb
```

Without conda, a plain virtual environment works just as well — `pyproject.toml` declares every dependency the package itself needs, so `pip install -e .` pulls them all in:

```bash
python3 -m venv tml-smlm-env
source tml-smlm-env/bin/activate      # on Windows: tml-smlm-env\Scripts\activate

pip install -e .
pip install jupyterlab ipykernel

# make this environment selectable as a notebook kernel
python -m ipykernel install --user --name tml-smlm --display-name "Python (tml-smlm)"

jupyter lab notebooks/01_getting_started.ipynb
```
In Jupyter, select Kernel → Change Kernel → "Python (tml-smlm)" before running cells, since Jupyter does not automatically pick up a newly created environment's kernel.

The tutorial notebook loads the bundled public demo dataset, computes real persistence diagrams, and runs a worked (if intentionally limited) example of each of the three Views at Tier 1. It takes a few minutes to run end to end — almost all of that time is genuine persistent-homology computation (`ripser`) and permutation testing, not overhead. See the notebook's own opening cells for what it can and can't show on this particular dataset.

## Reproducing the paper

`pipeline/run_pipeline.py` runs steps 0 to 45 in the order in which their inputs exist and, with `--with-figures`, rebuilds the figures. See **[`pipeline/README.md`](pipeline/README.md)** for what each step computes and which table or figure it supports, **[`pipeline/RUNBOOK.md`](pipeline/RUNBOOK.md)** for the command, the seeds and the running time of every step, or open `notebooks/02_pipeline_in_order.ipynb`, which follows the same order and can print every command before anything runs.

```bash
python pipeline/run_pipeline.py --archive-root <archive data directory> --project-dir work --n-jobs 4 --with-figures
```

The slow steps (1, 3, 6, 7, 25 and 26) take hours with all cores. Without the archives, `--dry-run` prints the commands that would run.

## Data

This repository ships one small public demo dataset for the tutorial. It does **not** ship the localization archives the paper's own results are computed from: they cannot be redistributed under the data-sharing agreement with the originating lab and are available within the frame of collaboration or upon reasonable request to M. Hausmann. What it ships instead is **[`derived_tables/`](derived_tables/README.md)**: the per-nucleus feature table, the manifest without coordinates and the result file of every analysis step, from which every number of the paper can be checked. They hold no localization tables, cluster centroids or point lists, so the raw coordinates cannot be reconstructed from them (`pipeline/check_derived_tables.py` tests this). See **[`data/README.md`](data/README.md)** for exactly what's here, where it came from, and why the rest isn't.

`src/tml_smlm/io/kip_archive_loader.py` and the `pipeline/` scripts are included so that a reader with access to the archives, or to a structurally similar archive, can rerun exactly how the paper's numbers were produced. They will not run against the bundled demo data, which follows a different file convention.

## Citing this work

See **[`CITATION.cff`](CITATION.cff)**. In short: cite the manuscript above if you use this pipeline, and separately cite Weidner et al. (2023) if you use the bundled demo dataset.

## License

GPLv3 — see **[`LICENSE`](LICENSE)**. The bundled demo dataset is redistributed under the same license from its original source (Weidner et al., 2023); see `data/README.md` for details.
