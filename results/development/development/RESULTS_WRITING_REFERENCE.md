# Results writing reference

Five-fold development out-of-fold evaluation on 834 snapshot halos (2,502 projections).

## Metric leaders

- Log MAE (dex) · U-Net, 0.0740. [Full precision](main/table1_benchmark.csv)
- LF-MAE (dex) · U-Net, 0.0586. [Full precision](main/table1_benchmark.csv)
- HF-MAE (dex) · U-Net, 0.0322. [Full precision](main/table1_benchmark.csv)
- Radial Change MAE (pp) · PADT-Net, 6.186. [Full precision](main/table1_benchmark.csv)
- Central Density Contrast MAE (pp) · Simple Function (log-ratio), 8.593. [Full precision](main/table1_benchmark.csv)

## Paired comparisons

- U-Net minus Identity, Log MAE (dex) · -0.021308, -22.36%, 95% interval [-0.021448, -0.021168]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus U-Net, Radial Change MAE (pp) · -1.3802, -18.24%, 95% interval [-1.4509, -1.3082]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus U-Net, Log MAE (dex) · +0.002834, +3.83%, 95% interval [+0.002736, +0.0029264]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus U-Net, HF-MAE (dex) · +0.0020461, +6.36%, 95% interval [+0.0020262, +0.0020655]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus Random Forest, Radial Change MAE (pp) · -0.14614, -2.31%, 95% interval [-0.18869, -0.10419]. [Paired data](appendix/paired_comparisons.csv)
- Simple Function (log-ratio) minus Identity, Radial Change MAE (pp) · -0.36571, -5.29%, 95% interval [-0.38838, -0.34352]. [Paired data](appendix/paired_comparisons.csv)
- Simple Function (log-ratio) minus Random Forest, Central Density Contrast MAE (pp) · -0.060068, -0.69%, 95% interval [-0.12277, +0.0013495]. [Paired data](appendix/paired_comparisons.csv)

## Physical interpretation

Population-average central response and individual-halo central contrast quantify different properties. Positive and negative halo-level errors can cancel in the population mean. Read the radial and reconstruction errors together when comparing PADT-Net with U-Net. [Profiles](appendix/radial_profiles.csv) · [Central response](appendix/central_responses.csv) · [Per-halo central errors](appendix/central_halo_errors.csv)

## Limitations

Model and objective choices used development data. Bootstrap intervals condition on the existing fits and snapshot halo groups, with one training seed and unknown cross-redshift lineage. Classical models fit four folds and neural models fit three with one monitor fold. OOF predictions contain one member per row. Internal held-out predictions average five decoded members per fitted method. Earlier exploratory work exposed targets in the internal held-out cohort. Gaussian residual scales describe 2D reconstruction. One CDM projection supplies limited information about 3D structure. Annular factors can introduce boundaries.

## Analytical comparison

The official analytical method is Simple Function (log-ratio). The separate six-model analysis reports the central-contrast and radial gains of the shared log-ratio fit alongside its HF trade-off.
[Analytical investigation](../analytical_investigation/RESULTS_ANALYSIS.md)

## Component and loss investigations

The paired radial expert, adaptive detail, and radial supervision contrasts are in the component table. Use the PADT-Adaptive to PADT-Radial comparison to isolate the change in training objective with the architecture held fixed. The matched log-only comparison is U-Net versus PADT-Adaptive. The PADT-Radial versus U-Net contrast changes architecture and objective together.
[Component comparison](main/table2_component_ablation.csv) · [Complete loss results](appendix/ablation_comparison_tables.csv)

The original balanced selection found zero qualifying PADT variants. This is a property of the original development selection.
[Original selection description](../../docs/PAPER_TECHNICAL_REFERENCE.md#spatial-reconstruction-and-radial-fidelity)

## Training behavior

Compare each fit curve with its own held-in-development monitor metric. The fit objective scales differ.
[Training behavior and missing histories](appendix/TRAINING_BEHAVIOR.md)
