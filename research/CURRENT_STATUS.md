# Current research status

The project tests whether CDM maps can predict SIDM0.1 maps accurately while preserving central and radial structure. The [research overview](RESEARCH_OVERVIEW.md) summarizes D01's consolidated benchmark, validation diagnostics and decisions pending review. E00 and E01 provide the archived training evidence.

## Frozen protocol

- Trusted z = 0 dataset SHA-256 `f86c16868f4b5e42e0c73c802b1f2961cf3bcf3d476f6d8c7fd2dde8ac0b735c`.
- Split ID `9a555b2c732a5f27e21fe78111fc907c1abfb99e9a3bdd485c590886234b8c28`. Fold 1 contains 135 validation pairs in 45 halos. Training uses 543 pairs in 181 halos. The 171 test pairs in 57 halos remain reserved.
- Training-only CDM log₁₀ statistics are shared across input and target. The primary metric is map log₁₀ MAE averaged over projections and then halos. Central and radial diagnostics use the provisional array midpoint and pixel scales.
- The learned models use Adam at 0.001, standardized L1, batch size 16, up to 100 epochs, patience 15, and no scheduler or augmentation. Validation selects checkpoints by the primary metric. The E01 seed set is 433–435 on local Apple MPS.

## Existing models and evidence

The residual CNN has five convolution layers and 28,353 parameters. The direct and residual U-Nets share a 129,553-parameter backbone with channels 16/32/64 and two downsampling stages.

Phase 4B mean validation log₁₀ MAE was 0.075155 dex for the CNN, 0.074329 dex for the default-head direct U-Net, and 0.074686 dex for the zero-head residual U-Net. The accuracy Gaussian scored 0.083568 dex overall. The structure Gaussian retained the best central log MAE and radial profile MAE in that comparison. [Phase 4B findings](../outputs/training/phase4b-fold1-20261126T125116Z/findings.md)

## Latest results and next decision

E00 indexes 15 completed training runs and four standalone smoke checks. It computes means and sample SDs for five completed configurations. See the [research log](RESEARCH_LOG.md), [experiment index](EXPERIMENT_INDEX.csv), and [configuration summary](CONFIGURATION_SUMMARY.csv).

E01 reused six archived A/D runs and trained six B/C runs. Direct prediction had lower whole-map log MAE at every matched seed under both head settings. The best mean was 0.074329 dex for direct/default (A), with the lowest individual run at 0.074169 dex. Zero changed direct error by +0.000069 dex on average with mixed seed signs. It reduced residual error by 0.000118 dex on average. Residual/default (C) had the best learned central score and residual/zero (D) had the lowest learned radial profile error. The structure Gaussian retained lower values on both structural metrics. [E01 findings](../outputs/training/e01-fold1-20261126T145649Z/findings.md)

Same-seed MPS smoke scores differed by up to 0.000102 dex. The data currently support comparisons on one validation fold. Physical units, simulation normalization, alignment, and halo identity across redshifts remain unresolved. Pending review, keep A as the whole-map reference and the structure Gaussian as the structural reference. Decide whether to confirm the initialization contrasts on another fixed development fold before optimizing the training recipe.
