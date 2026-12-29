# hef_network_analysis

Code for

> Georgi, A., Springer, M., Marwan, N., and Sauter, T.: Glacier retreat reorganizes near-surface temperature variability in an alpine valley: a network analysis of large-eddy simulations at Hintereisferner, Austria, submitted to *Weather and Climate Dynamics*.

The code reproduces all results of the article from the ICON-LES input data: the correlation networks, the network measures, the coherence footprints, the robustness tests, Tables 1 and A1, every data-derived number in the text, and Figs. 2–9, A1–A4 and B1.

| | DOI |
|---|---|
| Input data (record A) | [10.5281/zenodo.25697695](https://doi.org/10.5281/zenodo.25697695) |
| Derived products (record B) | [10.5281/zenodo.25697996](https://doi.org/10.5281/zenodo.25697996) |
| This code (record C) | [10.5281/zenodo.XXXXXXX](https://doi.org/10.5281/zenodo.XXXXXXX) |

## Overview

Five ICON-LES experiments with identical atmospheric forcing and different glacier extents (Current, Exp2040, Exp2050, Exp2075, No_Ice) provide hourly air temperature 5 m above the surface on a 100 x 100 grid (about 155 m). For each experiment, the 25-day period is split into five 120-h windows. In each window, the mean diurnal cycle and a linear trend are removed, and grid points are connected when the absolute Pearson correlation of their anomalies is among the 5 % strongest of all pairs.

```
data/input  ──01──> anomalies ──02──> networks, edge lists ──03──> products ──05──> tables
  (record A)                                       │                   │──06──> numbers of the text
                                                   └──04──> robustness ┘──07──> figures
```

## Repository structure

```
config.yaml            all settings: experiments, windows, edge density, stations, masks, robustness
src/hefnet/            Python package
  config.py              reading config.yaml, paths
  io.py                  reading model output, external parameters, stations
  preprocessing.py       windows, gap filling, removal of the diurnal cycle and trend
  network.py             correlation matrix, edges, degree / clustering / betweenness
  products.py            masks, BC*, classes, elevation bands, edge persistence, footprints
  robustness.py          bootstrap, null model (Gaussian random fields), Spearman networks
  plotting/              figure style (style.py) and map layers (maps.py)
scripts/               numbered steps 00–07 (see below)
data/input/            input data (record A; not in git)
data/processed/        anomalies, networks and edge lists (created by steps 01–02; not in git)
data/products/         derived products (record B; created by steps 03–04; not in git)
tables/                LaTeX tables and the list of all numbers in the text
figures/pdf, png/      figures for the manuscript (PDF) and previews (PNG)
```

## Installation

```bash
conda env create -f environment.yml     # creates the environment "hefnet" and installs this package
conda activate hefnet
```
Python ≥ 3.10 with numpy, scipy, pandas, xarray, netCDF4, python-igraph, networkx, pyyaml, matplotlib, cmcrameri and tqdm. The package itself is installed with `pip install -e .` (included in `environment.yml`).

## Input data

Download record A from Zenodo and place its files in `data/input/`:
```
data/input/ICON_LES_SSP370_{2030,2040,2050,2075,NO_ICE}_t5m_latlon_100x100.nc
data/input/ExtParam_ICON_SSP370_latlon_100x100.nc
data/input/HEF_station_coords.csv
```
File tags: 2030 = Current, 2040 = Exp2040, 2050 = Exp2050, 2075 = Exp2075, NO_ICE = No_Ice.

Three hourly steps are missing in Current, Exp2040 and Exp2050 (model restarts; stored as NaN). `scripts/01_preprocess.py` checks that all experiments share one hourly time axis (missing steps are inserted as NaN when reading) and fills the gaps by linear interpolation in time within each window. `scripts/00_prepare_inputs.py` documents how the input files were made from the raw model output (not published).

## Workflow

Run the steps in order from the repository root. Runtimes refer to a laptop; peak memory is about 2 GB.

| Step | Script | Output | Runtime |
|---|---|---|---|
| 0 | `scripts/00_prepare_inputs.py` | input files from the raw ICON output (documentation; raw output not published) | – |
| 1 | `scripts/01_preprocess.py` | `data/processed/anomalies_<exp>.nc`: gap-filled temperature and anomalies of the five windows | < 1 min |
| 2 | `scripts/02_build_networks.py` | `data/processed/network_<exp>.nc` (degree, clustering, betweenness per window) and `edges_<exp>.nc` (all edges) | ~35 min (betweenness) |
| 3 | `scripts/03_derive_products.py` | `data/products/`: static fields and masks, network measures, classes, footprints, indicators | < 1 min |
| 4 | `scripts/04_robustness.py` | `data/products/robustness/`: autocorrelation, Spearman networks, bootstrap, null model | ~1–1.5 h |
| 5 | `scripts/05_make_tables.py` | `tables/table1_indicators.tex`, `tables/tableA1_spearman.tex` | seconds |
| 6 | `scripts/06_manuscript_numbers.py` | `tables/manuscript_numbers.{md,csv}`: every data-derived number of the text with its definition | < 1 min |
| 7 | `scripts/07_make_figures.py` | `figures/pdf/*.pdf`, `figures/png/*.png` | ~1 min |

Steps 1 and 2 together: `./run_networks.sh`. Most scripts accept `--experiments` and `--overwrite`; step 4 accepts `--checks autocorr spearman bootstrap null`, step 7 `--figures f05 fB1` and `--outdir`.

Instead of steps 1–4, the products can be downloaded from record B (place them in `data/products/` and the edge lists in `data/processed/`); steps 5–7 then run in about a minute.

## Figures and tables of the article

Figues and tables are created by steps 5–7. The figure files are in `figures/pdf/` (for the manuscript) and `figures/png/` (previews). The LaTeX tables are in `tables/`. All numbers of the text are listed in `tables/manuscript_numbers.md` and `tables/manuscript_numbers.csv`.

| Article | File |
|---|---|
| Fig. 1 (site map) | not produced here |
| Fig. 2 | `f02_glacier_extents.pdf` |
| Fig. 3 | `f03_window_timeseries.pdf` |
| Fig. 4 | `f04_network_measures.pdf` (schematic, synthetic example) |
| Fig. 5 | `f05_degree_maps.pdf` |
| Fig. 6 | `f06_change_maps.pdf` |
| Fig. 7 | `f07_class_composition_glacier.pdf` |
| Fig. 8 | `f08_bc_change.pdf` |
| Fig. 9 | `f09_footprints.pdf` |
| Figs. A1–A4 | `fA1_clustering_maps.pdf`, `fA2_class_composition_icefree.pdf`, `fA3_bc_hotspots.pdf`, `fA4_station_persistence.pdf` |
| Fig. B1 | `fB1_robustness.pdf` |
| Table 1 | `table1_indicators.tex` |
| Table A1 | `tableA1_spearman.tex` |
| Numbers in the text | `manuscript_numbers.md` |

Figures are drawn at their printed width (16 cm; Fig. 4: 12 cm) with Arial (or Helvetica if all its styles can be embedded) and colormaps from the Scientific colour maps (Crameri et al., 2020, https://doi.org/10.1038/s41467-020-19160-7). Step 7 checks that every PDF embeds a single font family as TrueType and stays below 2 MB.

## Reproducibility notes

- All settings are in `config.yaml`; no script contains paths or parameters.
- The edge threshold selects the 5 % strongest pairs of about 5 x 10^7. Library versions that round the float32 anomalies differently (by about 10^-6 K) can swap individual edges exactly at the threshold. Rebuilding the networks of an earlier environment changed 2 of about 2.5 million edges in 6 of 25 windows; all footprints, hotspots, tables and numbers in the text were unchanged. The exact package versions used for the article are listed in `environment.lock.yml` (to be added).
- Random numbers (bootstrap, null model) use fixed seeds (`config.yaml`, `robustness: seed`).

## Citation

If you use this code, please cite the article and the code record (see `CITATION.cff`, to be added).

## License

Code: MIT. Data records A and B: CC BY 4.0.

## Contact

Alexander Georgi, Department of Geography, Kiel University, georgi@geographie.uni-kiel.de
