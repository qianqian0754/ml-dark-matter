# Results writing reference

Frozen internal held-out evaluation on 208 snapshot halos and 624 projections. Fitted methods use five-member linear-density ensembles.

## Metric leaders

- Log MAE (dex) · U-Net, 0.0749. [Full precision](main/table1_benchmark.csv)
- LF-MAE (dex) · U-Net, 0.0595. [Full precision](main/table1_benchmark.csv)
- HF-MAE (dex) · U-Net, 0.0322. [Full precision](main/table1_benchmark.csv)
- Radial Change MAE (pp) · PADT-Net, 6.083. [Full precision](main/table1_benchmark.csv)
- Central Density Contrast MAE (pp) · Simple Function (log-ratio), 8.570. [Full precision](main/table1_benchmark.csv)

## Paired comparisons

- U-Net minus Identity, Log MAE (dex) · -0.021755, -22.51%, 95% interval [-0.022051, -0.021475]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus U-Net, Radial Change MAE (pp) · -1.5456, -20.26%, 95% interval [-1.6859, -1.421]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus U-Net, Log MAE (dex) · +0.002624, +3.50%, 95% interval [+0.0024151, +0.0028442]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus U-Net, HF-MAE (dex) · +0.0020035, +6.21%, 95% interval [+0.0019672, +0.0020403]. [Paired data](appendix/paired_comparisons.csv)
- PADT-Net minus Random Forest, Radial Change MAE (pp) · -0.30669, -4.80%, 95% interval [-0.38143, -0.23606]. [Paired data](appendix/paired_comparisons.csv)
- Simple Function (log-ratio) minus Identity, Radial Change MAE (pp) · -0.37162, -5.28%, 95% interval [-0.42498, -0.31764]. [Paired data](appendix/paired_comparisons.csv)
- Simple Function (log-ratio) minus Random Forest, Central Density Contrast MAE (pp) · -0.053629, -0.62%, 95% interval [-0.17603, +0.069906]. [Paired data](appendix/paired_comparisons.csv)

## Physical interpretation

Population-average central response and individual-halo central contrast quantify different properties. Positive and negative halo-level errors can cancel in the population mean. Read the radial and reconstruction errors together when comparing PADT-Net with U-Net. [Profiles](appendix/radial_profiles.csv) · [Central response](appendix/central_responses.csv) · [Per-halo central errors](appendix/central_halo_errors.csv)

## Limitations

Model and objective choices used development data. Bootstrap intervals condition on the existing fits and snapshot halo groups, with one training seed and unknown cross-redshift lineage. Classical models fit four folds and neural models fit three with one monitor fold. OOF predictions contain one member per row. Internal held-out predictions average five decoded members per fitted method. Earlier exploratory work exposed targets in the internal held-out cohort. Gaussian residual scales describe 2D reconstruction. One CDM projection supplies limited information about 3D structure. Annular factors can introduce boundaries.
