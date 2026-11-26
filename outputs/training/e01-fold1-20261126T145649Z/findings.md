# E01 · U-Net output-head initialization

## What changed

| Arm | Formulation | Head | Runs | Initial reconstructed map |
| --- | --- | --- | --- | --- |
| A | Direct | Default | Phase 4B archive | Learned backbone's untrained head output, decoded |
| B | Direct | Zero | New | Spatial constant 10^training log mean |
| C | Residual | Default | New | CDM modified by the untrained residual |
| D | Residual | Zero | Phase 4B archive | CDM up to transform round-off |

Equal head initialization fixes the initial head tensors within a matched seed. The global identity connection changes the initial reconstructed prediction. With zero weights, the head also initially blocks gradients to the shared backbone.

## What remained fixed

All arms used the 129,553-parameter compact U-Net, channels 16/32/64, two downsampling stages, frozen z = 0 Fold 1, train-only log standardization, and original stored targets for float64 validation. There were 543 training pairs from 181 halos and 135 validation pairs from 45 halos. The 171 test pairs remained held out. Adam used learning rate 0.001, batch size 16, standardized L1 with unit weight, no scheduler or augmentation, at most 100 epochs, and patience 15. Checkpoint selection used the lowest halo-averaged validation log MAE.

Weights were initialized on CPU and transferred to Apple MPS. The seed fixes both initialization and the CPU shuffle order. MPS warned that indexed accumulation in backward has no deterministic implementation in this PyTorch build. Standalone and embedded seed-433 smoke runs differed by up to 0.000102 dex.

## What happened

Mean ± sample SD across seeds 433, 434, and 435. Raw and signed errors are in stored pixel values. Central log MAE uses radius below two pixels. RMSE averages per-map roots inside halos and then across halos.

| Arm | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Central log MAE (dex) | Central signed error | Radial profile MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.0743295 ± 0.00014 | 0.113477 ± 0.000107 | 1.87465e+13 ± 3.25e+10 | 4.99483e+13 ± 2.82e+11 | 0.087946 ± 0.0114 | -1.90759e+14 ± 7.5e+13 | 2.44082e+13 ± 2.08e+12 |
| B | 0.0743987 ± 0.000127 | 0.113779 ± 0.000196 | 1.88658e+13 ± 6.34e+10 | 5.07046e+13 ± 7.5e+11 | 0.105989 ± 0.0259 | -2.61331e+14 ± 1.09e+14 | 2.69942e+13 ± 3.73e+12 |
| C | 0.0748039 ± 0.000113 | 0.114509 ± 0.000333 | 1.87557e+13 ± 4.33e+10 | 4.96123e+13 ± 1.19e+11 | 0.0717121 ± 0.00628 | -8.47832e+13 ± 7.03e+13 | 2.2892e+13 ± 1.03e+12 |
| D | 0.0746856 ± 6.73e-06 | 0.11422 ± 0.000111 | 1.87894e+13 ± 7.29e+10 | 4.96288e+13 ± 2.34e+11 | 0.0739174 ± 0.00306 | -1.06617e+14 ± 3.3e+13 | 2.25362e+13 ± 4.52e+11 |

Mean initialization scores for A/B/C/D were 0.31260 / 0.31199 / 0.09722 / 0.09425 dex. After one epoch they were 0.09191 / 0.10377 / 0.08954 / 0.09257 dex. The learning curves show where these early differences persisted.

| Arm | Seed | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Central log MAE | Central signed error | Radial MAE | Best / run epochs | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E01-A | 433 | 0.0741692 | 0.113453 | 1.87197e+13 | 5.00949e+13 | 0.0966026 | -2.35899e+14 | 2.55115e+13 | 76/91 | 291.7 |
| E01-A | 434 | 0.074428 | 0.113384 | 1.87371e+13 | 4.96228e+13 | 0.075091 | -1.04137e+14 | 2.20081e+13 | 60/75 | 238.7 |
| E01-A | 435 | 0.0743912 | 0.113593 | 1.87826e+13 | 5.01273e+13 | 0.0921445 | -2.32241e+14 | 2.5705e+13 | 53/68 | 213.5 |
| E01-B | 433 | 0.0745119 | 0.113898 | 1.89277e+13 | 5.03631e+13 | 0.0964713 | -2.46238e+14 | 2.53404e+13 | 58/73 | 226.8 |
| E01-B | 434 | 0.0742606 | 0.113886 | 1.88687e+13 | 5.15646e+13 | 0.135292 | -3.77205e+14 | 3.12616e+13 | 60/75 | 231.7 |
| E01-B | 435 | 0.0744236 | 0.113552 | 1.8801e+13 | 5.0186e+13 | 0.0862021 | -1.60549e+14 | 2.43806e+13 | 80/95 | 288.7 |
| E01-C | 433 | 0.0747483 | 0.114387 | 1.87062e+13 | 4.95064e+13 | 0.0789513 | -1.65711e+14 | 2.39502e+13 | 43/58 | 179.6 |
| E01-C | 434 | 0.07473 | 0.114254 | 1.87858e+13 | 4.95897e+13 | 0.0683964 | -3.82572e+13 | 2.18977e+13 | 31/46 | 139.9 |
| E01-C | 435 | 0.0749336 | 0.114886 | 1.87752e+13 | 4.97407e+13 | 0.0677888 | -5.03813e+13 | 2.28282e+13 | 43/58 | 177.0 |
| E01-D | 433 | 0.0746791 | 0.114306 | 1.88004e+13 | 4.97435e+13 | 0.0773068 | -1.4112e+14 | 2.28412e+13 | 41/56 | 177.2 |
| E01-D | 434 | 0.0746852 | 0.114094 | 1.88561e+13 | 4.97827e+13 | 0.0713661 | -7.53679e+13 | 2.20164e+13 | 31/46 | 142.9 |
| E01-D | 435 | 0.0746925 | 0.114259 | 1.87115e+13 | 4.93601e+13 | 0.0730794 | -1.03363e+14 | 2.2751e+13 | 53/68 | 217.2 |

| Matched contrast | Mean log MAE delta (dex) | Sample SD | Seeds 433 / 434 / 435 | Halos with lower seed-mean error |
| --- | ---: | ---: | --- | ---: |
| Zero − default head within direct | +0.000069 | 0.000257 | +0.000343 / -0.000167 / +0.000032 | 20/45 |
| Zero − default head within residual | -0.000118 | 0.000107 | -0.000069 / -0.000045 / -0.000241 | 27/45 |
| Residual − direct with default heads | +0.000474 | 0.000151 | +0.000579 / +0.000302 / +0.000542 | 8/45 |
| Residual − direct with zero heads | +0.000287 | 0.00013 | +0.000167 / +0.000425 / +0.000269 | 14/45 |
| Difference in zero-head effects, residual minus direct | -0.000188 | 0.000277 | -0.000412 / +0.000123 / -0.000273 | — |

Negative deltas indicate lower unsigned error for the first condition in each contrast. The interaction is a difference of differences. The paired halo file includes differences for all metrics and the original row indices.

## What can be concluded

- Zero versus default changed mean log MAE by +0.000069 dex within direct prediction and -0.000118 dex within residual prediction.
- Residual minus direct was +0.000474 dex with default initialization and +0.000287 dex with zero initialization. The seed-mean formulation ranking was the same at both head settings.
- A had the lowest mean whole-map error. C had the lowest central log MAE among the U-Nets, and D had the lowest radial profile error. The structure Gaussian's reference scores were 0.066794 dex centrally and 2.094e+13 radially.
- Every arm completed its patience-based stopping window. Learning curves show performance under this specific training budget.
- These comparisons reuse the same halos and checkpoint-selection fold. Seed SD describes training variability, and MPS replay noise is present. Neither the seed summaries nor the per-halo differences establish final generalization or statistical significance.

## Verification, reproduction, and next decision

Two standalone smoke checks and every full run passed the training-only eight-example check and finite-gradient smoke epochs. Every selected checkpoint was restored and checked against the exact validation coverage. New runs used 20.7 minutes of training and validation. Archived A/D settings matched the controlled protocol. The historical source used only Adam with a fixed learning rate and one L1 objective. The index marks fields absent from historical metadata explicitly.

For human review, carry forward A as the whole-map candidate and retain the structure Gaussian as a structural comparator. Agree on the acceptable central-error trade-off and whether to confirm the initialization contrast on another fixed development fold before changing the optimizer, capacity, or loss.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
bash scripts/run_e01.sh
.venv/bin/python -B -m src.e01 outputs/training/e01-fold1-20261126T145649Z --phase4b outputs/training/phase4b-fold1-20261126T125116Z
.venv/bin/python -B -m src.experiment_index
```

[Learning curves](learning_curves.png) · [Paired halo curves](paired_halos.png) · [Per-run metrics](per_run.json) · [Seed summaries](aggregate.json) · [Paired halo data](paired_halos.json) · [Provenance](provenance.json)

[Unit test results](unit_tests.log)
