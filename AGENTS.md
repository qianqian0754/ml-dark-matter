# Project instructions

## Research scope

- Study whether matched CDM+baryons maps can predict SIDM0.1+baryons maps and improve on identity and Gaussian smoothing in both map accuracy and physically relevant statistics.
- Follow the phased roadmap in [PROJECT_PLAN.md](PROJECT_PLAN.md). The current checkpoint covers repository inspection and documentation. Present the next stage for review before starting it. Begin model implementation and training in their designated phases after the evaluation protocol and baselines are established.
- Preserve useful existing files. Prefer small, readable modules and reuse existing logic where it is correct. Keep the example notebook as a reference and put repeatable workflows in scripts.

## Dataset handling

- Treat `data/bahamas_matched.pkl` as read-only. Load only the trusted project copy and keep the source pickle and derived maps out of Git and external services.
- Read `meta["channels"]` before selecting inputs and targets. Use the metadata mask to select candidate CDM–SIDM0.1 pairs and audit finite pixels and exclusions explicitly. Record original row indices so results can be traced to the source.
- Use basic slicing, small batches, and compact index arrays. Avoid whole-array copies, full-dataset boolean indexing of maps, and loading the pickle independently in multiple workers. Document any dtype conversion and check its numerical impact on representative maps and metrics.
- Verify field semantics with the dataset provider or accompanying documentation. Track unknowns about units, pixel scale, normalization, centering, and halo identity across redshifts. Label exploratory quantities in stored pixel values or pixel units until the applicable conventions are confirmed.

## Splits and evaluation

- Group all projections of each halo into one split. Verify the within-snapshot grouping and check for duplicate or overlapping groups. Investigate halo lineage across redshifts before claiming halo-disjoint evaluation. If lineage remains unverified, obtain approval for a split protocol with an explicit scope and limitation.
- Record the split policy, seed, dataset identifier, group keys, and row assignments in a reproducible manifest. Keep validation and test groups separate from training. Fit data-dependent preprocessing on training data only. Use validation data for hyperparameter and checkpoint selection, then evaluate the frozen protocol on the held-out test set.
- Use information available at inference time. Keep target metadata and target-derived quantities out of preprocessing at inference, model inputs, and postprocessing unless the project explicitly revises the task and documents the added inputs.
- Compare methods on identical held-out pairs and evaluation definitions. Document metric units, centering, radial bins, and aggregation. Account for correlated projections when reporting uncertainty.

## Reproducibility

- Record configuration, random seeds, dataset and split identifiers, software versions, metric definitions, and results for each experiment. Write generated files under `outputs/`.
- Surface scientific decisions and unresolved assumptions before they affect splits, transforms, baselines, or conclusions. Flag temporary visualization choices as exploratory.
