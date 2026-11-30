# D01 decision report

This is a preliminary benchmark on z = 0 development Fold 1, with 135 projections from 45 halos. The benchmark CSVs consolidate archived scores. The new diagnostics replayed checkpoints and classical baselines on CPU using only the frozen validation rows. [Research overview and benchmark](../../../research/RESEARCH_OVERVIEW.md) · [Provenance and row assignments](provenance.json)

## A · Whole-map gains are broad, architecture gains are smaller

- **Verified observation.** All five learned configurations had lower seed-mean halo log MAE than the accuracy Gaussian in 45/45 halos. A led with a mean paired delta of −0.009238 dex against the Gaussian and −0.000826 dex against the residual CNN (41/45 halos). The descriptive paired halo bootstrap intervals were [−0.009881, −0.008571] and [−0.001038, −0.000615] dex respectively. A and B beat C and D respectively at each matched seed.
- **Possible explanation.** Learned spatial processing may adapt the correction to the input better than fixed smoothing. The larger U-Net may capture context beyond the CNN's receptive field.
- **Evidence.** A's median correction correlation was 0.629 vs 0.523 for the accuracy Gaussian, but the CNN already reached 0.622. A and the CNN differ in parameter count, topology and support. The U-Net representation contrast repeats under both heads, with different decoded initial conditions for direct and residual models.
- **Remaining uncertainty.** These estimates are conditional on one checkpoint-selection fold and the saved seeds. The 10,000 draws resample intact halos after seed averaging. They measure sensitivity to halo composition on this fold and do not account for checkpoint selection, between-fold variation or training replay noise.
- **Recommended next experiment.** On a separately approved development fold, confirm the whole-map gains using the same recipe, matched seeds and predeclared comparisons. Keep the accuracy Gaussian and residual CNN to measure the gain from learning and the incremental gain from the U-Net separately.

[Paired deltas and halo intervals](paired_halo_comparisons.json) · [Individual run scores](benchmark_runs.csv) · [E01 initialization controls](../../training/e01-fold1-20261126T145649Z/findings.md)

## B · Central underprediction limits structural fidelity

- **Verified observation.** C's central log MAE was 0.071712 dex, and D's radial profile MAE was 2.254 × 10¹³ stored values. The structure Gaussian led both metrics at 0.066794 dex and 2.094 × 10¹³. A's central MAE exceeded the structure Gaussian's by 0.021152 dex, with a conditional halo interval of [0.013110, 0.028595]. Only 6/45 halos favored A centrally. At radius <2 pixels the mean true correction was −0.0370 dex, compared with −0.0915 for A, −0.0600 for C, and −0.0426 for the structure Gaussian. A was better than the structure Gaussian on annular pixel log MAE from 4 to 50 pixels. C also edged it in the 2–4 pixel annulus on this fold.
- **Possible explanation.** A whole-map objective can favor reducing outer pixel errors, where the majority of pixels lie. Miscentering, displacement or stored-map scaling could also affect central errors.
- **Evidence.** The radial error crossover and the negative central bias in 38/45 halos for A are consistent with excessive central suppression relative to the matched target. The structure Gaussian had near-zero median central log bias, with halos on both sides of zero. The accuracy Gaussian performed well by whole-map baseline criteria and severely underpredicted the center. This pattern extends beyond learned models.
- **Remaining uncertainty.** Array-centered annuli are provisional. The evidence does not distinguish a change in resolved structure from misregistration, normalization, or a difference in which peak sits near the array midpoint. Central error and error of a radial mean answer different questions.
- **Recommended next experiment.** Confirm geometry and normalization with the provider, then audit center offsets on development examples and agree on a central/radial comparison criterion. Confirm A against the structure Gaussian, with C and D retained as learned structural references.

[Radial and central bias figure](radial_and_bias.png) · [Radial profiles and halo quantiles](radial_diagnostics.json) · [Central error distributions](distributions.json)

## C · Corrections are correlated with the targets and weaker in amplitude

Define the true correction as log₁₀(SIDM/CDM) and the predicted correction as log₁₀(prediction/CDM), computed by subtracting float64 logs. Signed log bias averages the predicted minus true correction. Absolute and squared error of this same difference would duplicate existing prediction error metrics. A shared CDM term can contribute to correction correlation, so even the Gaussian correlation is a meaningful reference.

| Method | Spatial correlation | Correction RMS ratio | Correction variance ratio | Adjacent-pixel RMS ratio | Whole-map log bias (dex) | Central log bias (dex) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Identity | undefined | 0.000 | 0.000 | 0.000 | −0.00002 | +0.03948 |
| Affine | 0.179 | 0.161 | 0.022 | 0.046 | +0.00051 | −0.04685 |
| Accuracy Gaussian | 0.523 | 0.579 | 0.339 | 0.719 | −0.00002 | −0.25695 |
| Structure Gaussian | 0.313 | 0.279 | 0.076 | 0.516 | +0.00654 | +0.00032 |
| Residual CNN | 0.622 | 0.644 | 0.407 | 0.700 | −0.01134 | −0.03249 |
| A · Direct/default | 0.629 | 0.649 | 0.419 | 0.701 | −0.01145 | −0.06343 |
| B · Direct/zero | 0.622 | 0.656 | 0.428 | 0.706 | −0.01255 | −0.08217 |
| C · Residual/default | 0.617 | 0.644 | 0.409 | 0.689 | −0.01460 | −0.02121 |
| D · Residual/zero | 0.621 | 0.638 | 0.400 | 0.674 | −0.01426 | −0.04133 |

The table reports medians across halos after averaging projection-level scalar metrics across seeds and then projections. The RMS ratio uses uncentered corrections. The variance ratio uses centered corrections. The adjacent-pixel ratio compares RMS horizontal and vertical first differences, without wraparound. It measures local variation of the correction rather than spectral power of the predicted map. A scale of 10⁻¹⁰ dex defines effectively zero denominators. Correlation additionally requires both spatial standard deviations to exceed that scale. Identity correlation was undefined for all 135 pairs. Other correlations and all ratios were defined throughout. Missing values affect only the relevant metric, with coverage in the distributions file.

- **Verified observation.** Learned models recovered more spatial correspondence than the fixed baselines but had lower correction variance and adjacent-pixel variation than the matched target corrections. For A, halo log MAE had Spearman ρ = 0.973 with the identity discrepancy and 0.595 with recorded separation. The lowest training-mass quartile had A log MAE of 0.07589 dex versus 0.07312–0.07415 across the other quartiles. A's raw MAE correlated with recorded mass (ρ = 0.739), while the log association was weak (−0.128).
- **Possible explanation.** The model may recover predictable structure while attenuating details that are ambiguous from CDM alone. Matching or alignment displacement and unmeasured simulation variability could inflate the apparent true correction variance.
- **Evidence.** The same five halos were hardest for identity and A by whole-map log MAE. Halo z0.000_77 had 0.10994 dex for A and 0.13204 for identity, so a large improvement can coexist with a difficult sample. The central failure halo had A's worst central MAE (0.16069 dex) despite a whole-map score of 0.06706 dex. The true correction is negative in the innermost mean annulus, close to zero in most other annuli and substantially more variable at the pixel level. All 45 halos contribute to the mass, separation and error associations.
- **Remaining uncertainty.** Spearman correlations here are unadjusted. Separations are treated as recorded values, and input–target discrepancy is an outcome-side diagnostic that shares the SIDM target with the model error. These associations give neither a causal attribution nor an estimate of irreducible error. Correction reductions alone do not establish smoothing of astrophysical structures.
- **Recommended next experiment.** Once map conventions are verified, inspect correction and error dependence on measured registration and matching properties without removing halos. If matched simulation realizations or independent controls are available, use them to distinguish reproducible corrections from between-realization variation.

[Radial correction profiles](radial_diagnostics.json) · [Correction and error distributions with coverage](distributions.json) · [Per-halo data](halo_metrics.json) · [Halo rank associations](halo_associations.json)

## D · The archives support a convergence diagnosis with limits

- **Verified observation.** All runs stopped by patience (46–95 total epochs, best epochs 31–80). All nine CNN/direct runs selected epoch 53 or later. The six residual U-Nets selected epochs 31–53. Residual U-Net validation MAE increased by 0.000609–0.001601 dex from best to final while online train loss fell by 0.000980–0.001869 dex after rescaling. Their final validation-minus-online-training gaps were 0.00313–0.00495 dex, versus 0.00068–0.00251 in the other runs. The best-epoch logs and all restored weights agree with the archive.
- **Possible explanation.** Late divergence is consistent with increasing fit to the training maps, especially for residual U-Nets. Validation oscillations or a flat objective region could trigger patience before further gains. Different initial decoded maps can contribute to early-epoch variability.
- **Evidence.** Fourteen runs had lower online training loss at the final epoch than at the selected epoch. A/B best epochs 53–80 and the CNN's best epochs 58–80 show that selection continued well past the early training phase. Validation curves are nonmonotonic. A seed 433 had a single-epoch validation increase of about 0.004 dex after epoch 10. Every run stopped below the cap, and the archives contain no evidence that prolonging this recipe would systematically improve validation. The historical E01 same-seed smoke discrepancy reached 0.000102 dex, near the +0.000069 and −0.000118 dex mean head-init contrasts.
- **Remaining uncertainty.** Online training L1 × train CDM log SD provides a dex-scale proxy for the training score. It aggregates pre-update batch predictions, while validation uses the epoch-end weights. The gaps therefore cannot identify overfitting or inadequate optimization conclusively. CPU replay verifies saved inference, and the costs, trajectories and early stopping remain observations from historical MPS training.
- **Recommended next experiment.** Confirm the rankings under the fixed training recipe on another development fold. For a separately approved run, log a consistent epoch-end training score alongside validation and replay a seed on the same backend to measure instability before considering budget or optimizer changes.

[Curves and provisional gaps](training_dynamics.png) · [Per-run history, epoch and stopping diagnostics](training_dynamics.json) · [Replay hashes and software versions](provenance.json)

## Qualitative comparison

The typical halo is nearest the Fold 1 median identity whole-map log MAE, with its closest projection to that halo score. The whole-map and central failure cases are the worst A halos by the corresponding seed-mean errors, excluding already selected halos and using their worst projection. Ties use halo key and original row index. All nine methods show the same input and target in each panel. Learned methods show seed 433. The display uses one pooled 1st–99th percentile map range and one symmetric pooled 99th percentile absolute range each for corrections and errors. Color clipping applies only to these figures. The panels are local and Git-ignored.

| Case | Halo | Source row | Panel |
| --- | --- | ---: | --- |
| Typical identity discrepancy | z0.000_171 | 767 | [Local figure](map_panels/typical_identity_discrepancy.png) |
| A whole-map failure | z0.000_77 | 659 | [Local figure](map_panels/direct_default_whole_map_failure.png) |
| A central failure | z0.000_256 | 293 | [Local figure](map_panels/direct_default_central_failure.png) |

[Machine-readable selections](case_selection.json)

## Priority for review

1. Verify geometry and normalization and agree on a minimum structural fidelity criterion. This has the highest scientific value because the leading whole-map method still underpredicts the center and the physical interpretation depends on the map conventions.
2. Confirm the predictive and structural rankings on another frozen development fold with the existing recipe and references. This has the highest immediate value for estimating robust predictive benefit, especially for the smaller U-Net and initialization effects.
3. Diagnose small-scale correction attenuation using alignment and matched variability evidence, and measure fixed-weight training–validation gaps in any approved rerun. Use the findings to decide whether changing the loss, training schedule or evaluation setup is justified.

## Reproduce

From the repository root with the trusted local dataset, the 15 archived checkpoints, and the existing Python environment, run the following. The default output is a new timestamped directory under `outputs/diagnostics/`.

```sh
.venv/bin/python -B -m src.d01
.venv/bin/python -B -m unittest discover -s tests -v
```

A missing checkpoint leaves the historical benchmark intact and is recorded in replay provenance. Configuration-level diagnostics require all three seed checkpoints. CPU replay uses the same preprocessing and shared evaluator; the maximum observed per-pair log MAE difference was 1.47 × 10⁻⁸ dex. The 44 existing tests passed.
