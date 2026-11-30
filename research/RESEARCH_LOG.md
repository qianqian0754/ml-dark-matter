# Research log

## E00 · Local experiment management

1. **Question.** Can the project be audited and refreshed from saved runs without a tracking service?
2. **Motivation.** Phase 4A and 4B preserved detailed JSON and checkpoints in unique run directories. The starting repository contained no research index or Phase 4C training artifacts.
3. **Hypothesis.** A read-only metadata scan can reconstruct a stable run ledger and grouped summaries while making gaps in historical records visible.
4. **Variables.** Run metadata and completion markers vary across archives. The index schema, identifier rule, and aggregation convention are fixed.
5. **Design.** Identify runs by their path relative to the training root. Read the launched or recorded configuration, validation metrics, checkpoint metadata, and verification flags. Group completed runs by recorded configuration. Average repeats within a seed if present before taking the mean and sample SD across seeds.
6. **Results.** The index contains 19 attempts, including 15 completed training runs and four smoke checks, with five configuration summaries. Archived initialization is recoverable from model metadata. Missing historical scheduler, loss weights, training-code hashes, and smoke-only fields are marked `unavailable` where they were never recorded.
7. **Interpretation.** Status comes from artifacts on disk. An incomplete entry indicates that required completion files are absent. The separate checkpoint availability field reflects whether the local checkpoint file is present.
8. **Decision.** Use this index for local review, pending approval of any broader tracking requirements.

## E01 · U-Net head initialization

1. **Question.** Does output-head initialization change validation accuracy within direct or residual prediction, or change their ranking?
2. **Motivation.** Phase 4B's direct U-Net used the default head and won the whole-map comparison. Its residual counterpart used a zero head and had better central and radial scores among learned models.
3. **Hypothesis.** Initialization may affect training trajectories or selected validation scores differently for the two prediction formulations.
4. **Variables.** Cross direct versus residual prediction with default versus zero heads. Hold backbone, seed and shuffle order, train-fitted preprocessing, Fold 1, optimizer, L1 loss, budget, checkpoint rule, and MPS backend fixed.
5. **Design.** Reuse A (direct/default) and D (residual/zero) after matching their archived settings and checkpoint evidence. Train only B (direct/zero) and C (residual/default) at seeds 433–435. Compare matched seeds and halo-level deltas.
6. **Results.** Both smoke checks and all six new runs completed. The A/B/C/D mean log MAEs were 0.074329 / 0.074399 / 0.074804 / 0.074686 dex. Zero reduced residual error in all three seeds. The direct zero-versus-default contrast changed sign across seeds. Direct retained the whole-map lead under both head settings. C led the learned models centrally and D led radially. [E01 findings](../outputs/training/e01-fold1-20261126T145649Z/findings.md)
7. **Interpretation.** Zero direct heads start from a constant decoded map. Zero residual heads start from CDM. Equal heads across formulations leave this difference in initial predictions. The magnitude of the early replay differences on MPS was comparable to the small whole-map initialization effects. The repeated seeds use the same validation halos.
8. **Decision.** Pending human review, retain A and the structure Gaussian as references. Consider confirming the contrasts on another fixed development fold before optimizing training. Keep the held-out test partition reserved.

## D01 · Initial benchmark and model diagnostics

D01 consolidated the classical baselines and all 15 completed learned runs on the frozen development Fold 1. CPU checkpoint replay agreed with archived per-map log MAE within 1.47 × 10⁻⁸ dex. The direct/default U-Net led whole-map log MAE, and the structure Gaussian led central and radial profile errors. The replay measured weaker correction amplitude and adjacent-pixel variation across learned models. The next decision is which structural fidelity criterion to confirm alongside whole-map log MAE on another development fold. [Research overview](RESEARCH_OVERVIEW.md) · [Decision report](../outputs/diagnostics/d01-fold1-20261130/findings.md)

## Refresh and reproduce

Run from the repository root.

```sh
.venv/bin/python -B -m src.experiment_index
.venv/bin/python -B -m unittest discover -s tests -v
bash scripts/run_e01.sh
```

The launcher writes a new timestamped directory, runs only the two missing configurations, and rebuilds the report and index on completion. To rebuild an existing report without retraining, pass its directory to `.venv/bin/python -B -m src.e01`. The index includes future run directories on every scan and preserves the existing archives. Use `--training-root` and `--research-dir` for alternate locations.
