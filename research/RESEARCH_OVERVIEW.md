# CDM-to-SIDM0.1 prediction

On the frozen z = 0 development fold, the direct/default U-Net lowered whole-map log MAE from 0.083568 dex for the accuracy Gaussian to 0.074329 dex, an 11.1% reduction. It improved on the accuracy Gaussian in all 45 validation halos. The structure Gaussian had the lowest central log MAE and stored-value radial profile MAE. Keep both references in the next development comparison.

## Experimental protocol

The audited local BAHAMAS dataset pairs CDM+baryons inputs with SIDM0.1+baryons targets. The fixed manifest keeps all three projections of each halo together. Fold 1 contains 135 pairs from 45 halos. The remaining development folds provided 543 training pairs from 181 halos. The 171 test pairs from 57 halos remain reserved. All diagnostics used the same 135 mask-valid, finite, strictly positive validation pairs, with zero additional exclusions. Inputs to each predictor were CDM maps only. [Split manifest](../outputs/splits/z0_manifest.json) · [D01 provenance](../outputs/diagnostics/d01-fold1-20261130/provenance.json)

The archived learned models share a transform fitted from training CDM log₁₀ pixels. They use float32 model inputs and invert to stored values in float64. The direct models predict the standardized target. The residual models predict the difference from standardized CDM. Training used Adam, standardized L1, batch size 16, up to 100 epochs and patience 15. Checkpoint selection used the lowest halo-averaged validation log MAE. [Preprocessing artifact](../outputs/preprocessing/z0_fold1.json) · [Experiment index](EXPERIMENT_INDEX.csv)

## Preliminary benchmark

All rows are archived Fold 1 scores. Classical methods ran on NumPy CPU. The learned rows report means across Apple MPS seeds 433–435, with sample SD shown for log MAE. Map metrics average projections first and halos second. RMSE takes the root within each map. Central error uses radius <2 pixels about the array midpoint. Radial profile MAE gives equal weight to annuli after averaging each annulus in stored values. The four rightmost columns use stored pixel values scaled by 10¹³.

| Classical baseline | Parameters | Log MAE (dex) | Log RMSE (dex) | Central log MAE (dex) | Raw MAE (×10¹³) | Raw RMSE (×10¹³) | Radial MAE (×10¹³) | Signed raw bias (×10¹³) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | 0 | 0.094250 | 0.143178 | 0.077678 | 2.4750 | 6.3807 | 2.2621 | +0.0037 |
| Log affine | 2 | 0.094211 | 0.141348 | 0.081831 | 2.4688 | 6.1464 | 3.2630 | −0.5871 |
| Accuracy Gaussian, log σ = 3 px | 0 fitted | 0.083568 | 0.122890 | 0.254800 | 2.0776 | 5.7149 | 4.7572 | −0.5462 |
| Structure Gaussian, stored σ = 1 px | 0 fitted | 0.092005 | 0.136948 | **0.066794** | 2.2939 | 5.4399 | **2.0936** | +0.0037 |

| Learned configuration | Parameters | Log MAE ± seed SD (dex) | Log RMSE (dex) | Central log MAE (dex) | Raw MAE (×10¹³) | Raw RMSE (×10¹³) | Radial MAE (×10¹³) | Signed raw bias (×10¹³) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual CNN, zero head | 28,353 | 0.075155 ± 0.000196 | 0.114172 | 0.081015 | 1.8883 | 4.9857 | 2.3815 | −0.5673 |
| A · Direct/default | 129,553 | **0.074329 ± 0.000140** | **0.113477** | 0.087946 | **1.8746** | 4.9948 | 2.4408 | −0.5621 |
| B · Direct/zero | 129,553 | 0.074399 ± 0.000127 | 0.113779 | 0.105989 | 1.8866 | 5.0705 | 2.6994 | −0.5732 |
| C · Residual/default | 129,553 | 0.074804 ± 0.000113 | 0.114509 | **0.071712** | 1.8756 | **4.9612** | 2.2892 | −0.6148 |
| D · Residual/zero | 129,553 | 0.074686 ± 0.000007 | 0.114220 | 0.073917 | 1.8789 | 4.9629 | **2.2536** | −0.5515 |

The CNN has five convolutional layers. The four U-Nets share a 16/32/64-channel backbone with two downsampling stages. A zero direct head starts from a constant decoded map. A zero residual head starts from the CDM input up to numerical precision. The archive tables include signed central errors, individual run scores and checkpoint references, plus seed SDs for all archived metrics. [Classical scores](../outputs/diagnostics/d01-fold1-20261130/benchmark_classical.csv) · [15 individual runs](../outputs/diagnostics/d01-fold1-20261130/benchmark_runs.csv) · [Five configuration averages](../outputs/diagnostics/d01-fold1-20261130/benchmark_configurations.csv)

## A · Predictive performance

All five learned configurations reduced halo log MAE versus the accuracy Gaussian in 45/45 halos after averaging scores across seeds. A beat the residual CNN in 41/45 halos, with a mean gain of 0.000826 dex. A and B scored lower than C and D respectively at each matched seed. A's seed 433 was the best individual run at 0.074169 dex. [Paired halo comparisons](../outputs/diagnostics/d01-fold1-20261130/paired_halo_comparisons.json) · [Matched initialization comparison](../outputs/training/e01-fold1-20261126T145649Z/findings.md)

## B · Scientific fidelity

The structure Gaussian had central log MAE of 0.066794 dex and radial profile MAE of 2.094 × 10¹³ in stored values. C led the learned models in the center and D led on radial profile MAE. A had lower mean pixel log MAE than the structure Gaussian in every annulus from 4 to 50 pixels, while the Gaussian led in the two inner annuli. A's central log bias was negative for 38/45 halos. The halo median was −0.0634 dex, versus +0.0003 dex for the structure Gaussian. [Radial and bias figure](../outputs/diagnostics/d01-fold1-20261130/radial_and_bias.png) · [Bin-level profiles and error](../outputs/diagnostics/d01-fold1-20261130/radial_diagnostics.json)

## C · Predictability and limitations

The median halo spatial correlation between predicted and true log corrections was 0.617–0.629 across learned configurations, versus 0.523 for the accuracy Gaussian. Learned corrections had about 40–43% of the true correction variance and 67–71% of the true adjacent-pixel correction difference RMS at the median halo. For A, halo error ranked strongly with original CDM–SIDM discrepancy (Spearman ρ = 0.973) and moderately with recorded matching separation (ρ = 0.595). Raw error increased with recorded CDM mass (ρ = 0.739), while log MAE showed a weak association (ρ = −0.128). All validation halos remain in the analysis. [Correction distributions](../outputs/diagnostics/d01-fold1-20261130/distributions.json) · [Halo figure](../outputs/diagnostics/d01-fold1-20261130/halo_associations.png) · [Halo associations and training mass quartiles](../outputs/diagnostics/d01-fold1-20261130/halo_associations.json)

## D · Reliability

All 15 checkpoints were available. CPU replay agreed with the archived per-map log MAE within 1.47 × 10⁻⁸ dex. All runs stopped after the 15-epoch patience window, with best epochs 31–80. In 14/15 runs, online training loss was lower at the last epoch than at the best checkpoint epoch, while validation error was higher. That divergence was largest for the residual U-Nets. The archived training loss was measured during optimizer updates and provides an approximate train–validation gap. The same-seed E01 smoke comparison differed by up to 0.000102 dex on MPS, comparable in scale to the small mean initialization effects. Seed SD and paired halo intervals describe different sources of variation within one validation fold. [Training curves](../outputs/diagnostics/d01-fold1-20261130/training_dynamics.png) · [Training dynamics](../outputs/diagnostics/d01-fold1-20261130/training_dynamics.json)

## Validation examples

The typical case uses the halo nearest the median identity log MAE. The two failure cases use distinct halos with the highest A whole-map and central log MAE, using three-seed averages. Within each halo the selection rule uses either the projection nearest its halo score (typical) or the largest-error projection (failures). Model panels show the fixed seed 433 for every learned configuration. The three figures use common display limits and the same input and target for every method. [Case selection and local figure links](../outputs/diagnostics/d01-fold1-20261130/findings.md#qualitative-comparison)

## Pending decisions

1. Verify the stored map quantity, normalization, centering, alignment, pixel scale, mass fields and matching separation with the dataset provider. Cross-snapshot lineage also remains unresolved. Keep radial claims in pixels and restrict the current conclusions to z = 0.
2. Agree on a central and radial fidelity criterion alongside whole-map log MAE. With approval, check the fixed references on another development fold before ranking small initialization differences or changing the training recipe. Use that fold's training-only preprocessing.
3. If the trade-off persists, test whether the weak correction amplitudes track alignment mismatch or persist across independently matched examples. Compare same-epoch train and validation metrics in any separately approved training run to assess the late divergence.

[Detailed decision report](../outputs/diagnostics/d01-fold1-20261130/findings.md) · [Research log](RESEARCH_LOG.md)
