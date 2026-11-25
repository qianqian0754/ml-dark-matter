# Predicting SIDM0.1 mass maps from CDM

This EPFL CS-433 Machine Learning project asks whether a surrogate can predict matched self-interacting dark matter (SIDM0.1) mass maps from cold dark matter (CDM) maps. Both simulation channels include baryons. The experiment will compare identity and Gaussian smoothing with direct and residual U-Nets. Success depends on improvement over the baselines and preservation of scientifically relevant structure and statistics.

## Current status

The repository is at the dataset-inspection stage. [src/inspect_data.py](src/inspect_data.py) prints metadata and plots the first mask-selected pair. [data_loading_example.ipynb](data_loading_example.ipynb) shows the original loading and visualization example. Its hard-coded path and kernel name are specific to the author's setup. Splitting, training preprocessing, baselines, models, and physical evaluation are planned in [PROJECT_PLAN.md](PROJECT_PLAN.md).

## Dataset

The local file `data/bahamas_matched.pkl` contains a `(meta, data)` tuple. The repository ignores `data/`, `outputs/`, and `.venv/`. Use the trusted local project copy and keep it out of version control and external services. Loading the pickle materializes the array in memory, so allow extra RAM for Python and plotting beyond the array size.

| Property | Verified locally |
| --- | --- |
| Array shape and dtype | `(3594, 4, 100, 100)`, `float64` |
| Array memory | 1.071 GiB |
| Channels in order | CDM+baryons, SIDM0.1+baryons, SIDM0.3+baryons, SIDM1+baryons |
| CDM–SIDM0.1 pairs | 3,324 rows with both mask entries true. Both maps are finite in every selected row. |
| Missingness | All 672 map slots flagged absent by `meta["mask"]` are entirely NaN. |
| Projection grouping | The paired rows have 1,108 distinct `(redshift, match_id)` keys. Each key has exactly one row for each projection label 0, 1, and 2. |

The metadata includes `mask`, `match_id`, `redshift`, `projection`, `log10_M200`, and model-specific fields for identification, matching, and normalization. Exact `match_id` values in the paired rows occur within a single redshift. Halo lineage across snapshots remains unresolved, so the observed keys support grouping projections within a snapshot only. Map units, normalization, pixel scale, and the centering and alignment conventions require confirmation.

## Run the existing inspection

From the repository root, use the existing `.venv` if it has NumPy and Matplotlib. For a fresh local environment, run the following with Python 3. The script was verified with Python 3.12.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy matplotlib
```

```sh
MPLBACKEND=Agg .venv/bin/python src/inspect_data.py
```

The script writes to `outputs/first_pair.png`, replacing that generated file if it already exists. The plot uses a shared floor derived from positive pixels in the displayed pair and shows the difference between the plotted log values. This transform is for visualization only.

To run the example notebook locally, select a kernel with NumPy and Matplotlib and point its `filename` variable to the local dataset. Run it only with the trusted pickle.
