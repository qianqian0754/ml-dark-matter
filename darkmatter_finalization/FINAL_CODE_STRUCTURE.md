# Proposed final project structure

Use a small sibling package `darkmatter_final/` that explicitly imports the verified `dmbench` package from the intact research project. Keep one implementation of model math, data policy, training, evaluation and archive checks. The plan format binds source-tree and config hashes. Keeping the modules in place preserves archived checkpoint and preflight verification. The sibling package should make that source dependency explicit and fail clearly when the pinned checkout, patch, or archive roots differ. This is the proposed design. The audit creates documentation only.

```text
darkmatter_final/
  README.md
  requirements.txt         # environment pins and platform setup, referencing upstream
  run.py                   # CLI and approved command dispatch
  configs/
    final_experiment.json  # five IDs, original config digests and protocol locks
  data/
    cohort.py              # metadata-only inventory, development and gated test readers
  models/
    registry.py            # four existing factories/functions and the exact PADT factory
  training/
    checkpoints.py         # verifier, source binding, epoch and transform selection
    forest.py              # orchestrate existing fit_forest and serialization per fold
  evaluation/
    archives.py            # original source checks, Simple reader, new ensemble receipts
    scores.py              # thin adapter around frozen scoring and aggregation
  visualization/
    report.py              # five-method tables and existing scientific plot primitives
  experiments/
    development.py        # frozen OOF result composition
    heldout.py            # explicit release, member inference and separate scoring
    supplementary.py      # selectors over verified published evidence
  tests/
    test_equivalence.py   # deterministic development-only cases
  docs/
    provenance.md         # checkout, paths, hashes, runtimes and exact run procedure
  results/                # external or ignored run outputs, with completion receipts
    development/
    heldout/
    supplementary/
    report/
```

Keep one registry file while each entry has only a source binding. Create thin extra modules only when a concrete responsibility requires one. `configs/final_experiment.json` pins the five IDs, upstream configuration digests, source commit and local portability patch provenance, dataset metadata hash, counts, allowed partitions and ensemble policy. Pass `--source`, `--cache`, `--archives`, `--out` and release plan path at invocation. A checked-in configuration uses portable relative references or logical archive IDs. Store large data, manifests with private system roots, checkpoints and predictions outside Git. Never re-sign original provenance to make a checkout pass.

## Public model registry

| Final ID | Source callable and binding |
|---|---|
| `identity` | `dmbench.classical.classical_predict` with `family='identity'` or exact saved Identity forecast |
| `simple_function` | `dmbench.classical.fit_simple`, `classical_predict`, `dmbench.neural.project_positive`. Current OOF uses verified archived arrays |
| `rf` | `dmbench.classical.fit_forest`, `forest_predict`, `dmbench.transforms.Transform`, `dmbench.neural.project_positive` with the pinned `random_forest` job config |
| `matched-unet` | `dmbench.stage6.padt_v2.train.model_for('matched-unet',…)`, strict load of `final` epoch 30 with matching fit stats |
| `padt-radial` | `dmbench.stage6.padt_v2.train.model_for('padt-radial',…)`, strict load of `final` epoch 30 with matching prior, feature stats and loss normalization provenance |

## Dependency direction

```text
run → experiments.{development,heldout,supplementary}
experiments → data.cohort → dmbench.data / io / stage5_cv.protocol
experiments → models.registry → dmbench.classical / geometry / transforms
                              → stage6.padt_v2.train → models.UNet
                                                    → stage6.padt.{model,physics}
                                                    → architectures.{Gaussian,Annular}
experiments → training.{checkpoints,forest} → final_cv.{workflow,protocol,archives}
                                            → stage5_cv.archives / stage5.experiment
                                            → classical.fit_forest / joblib / npz_storage
experiments → evaluation.{archives,scores} → final_benchmark.{archives,metrics,evaluate}
                                            → stage5.experiment.pixel_radial
                                            → stage6.final_cv.report.strict_halos
experiments → visualization.report → final_benchmark.report / published CSVs
```

The old audit itself also uses `benchmark`, `stage4_preflight`, `stage5.protocol`, and the original training result `latest.pt` or diagnostic receipts. Source hashing in `stage6.final_cv.protocol.inventory` transitively covers some Stage 5 and Stage 6 code even if a symbol is outside the new interface. Keep the full upstream checkout accessible in verified mode. The proposed dependencies point upstream only. Keep the five-model table facade in the sibling package. [File-level decisions](CODE_RETENTION_MANIFEST.md)

## Proposed command surface

The future commands below describe interface intent. The current code exposes read-only audit and source scorer utilities. See [verified commands and future release gates](FINAL_EXECUTION_PLAN.md).

```text
run.py audit                    # receipts, scope and five-model source binding
run.py development              # verified OOF scoring plus missing Simple row/comparisons
run.py fit-rf-member --fold N   # exact four-fold development RF fit
run.py freeze-heldout           # check artifacts and write member/aggregation lock
run.py forecast-heldout         # approved token gates held-out CDM access
run.py score-heldout            # approved token and frozen forecast receipt required
run.py report --scope development|heldout
run.py supplementary           # verified, selected result subsets and figures
```

Use a read-only, scoped archive adapter for both development and held-out forecasts, and independent output roots with atomic writes. Existing `DevelopmentMaps` continues to throw for held-out rows. A separately authorized forecast reader permits only CDM slices of the frozen held-out indexes. Scoring opens targets only after the forecast receipt and user release are verified. Reader metadata includes row, halo, projection, cross-section order, dtype and digest. The two scopes get distinct plan fingerprints and reports. Scope merge is only a paper presentation decision, with explicitly labeled tables.

## Migration and numerical equivalence

1. Establish the baseline checkout, verified input paths and separate new output root. Import original code, pass original configuration by reference, and keep original receipts valid. Implement the five-model registry and provenance facade first. Run regression tests before enabling any scoring or new fitting.
2. Use fixed real **development** images, the original NumPy cohort metadata and original verified artifacts. Assert exact row/halo/projection/fold IDs, channel order, initial architecture parameter counts, checkpoint state keys and tensors, serialized dtype/shape, and lossless archive round trips. Validate statistics and empirical priors against each fold’s preserved training receipts. Guard held-out IDs before map access in synthetic/metadata-only tests.
3. Replay RF feature grids/float32 targets, Simple Function decoding from stored coefficients, 104 PADT features, standardization, ring factors, decoder/forward computations and gradient-enabled loss terms without training. Replay logits/densities from the original models instantiated with the same verified checkpoints and devices. Use exact equality for deterministic same-runtime adapters that dispatch identical code and compare native decoded predictions before any formatting.
4. Compare five primary per-projection scores and equal-halo reductions, fitted reference loss scales, representative sample IDs, per-slice rows, paired bootstrap draws and verdicts, finite/positive checks and alignment failures. Require all four already-scored rows to match every full-precision stored value under the original runtime or produce an explicit numerical discrepancy report before publication. Preserve record keys and ordered membership even when harmless floating-point variation is allowed. Test `CC-MAE` only as a joint cross-section score.
5. For cross-platform comparisons use separately justified tolerances. Simple Function native replay was verified at `rtol=2e-13, atol=0` with original archived bytes intact. That threshold is for this float64 analytic replay. For float32 neural paths, measure backend differences on deterministic development inputs before choosing a bounded tolerance for same-meaning predictions and loss terms. Archive SHA, IDs, counters and assigned roles still require exact equality. Require benchmark numerical agreement at full precision for the pinned runtime, plus documented rounding stability across environments if portability is needed. Record platform, dtype, library versions and exact checkpoint hashes.
6. Optional extraction later requires its own review after these equivalence tests pass, with prior manifests still bound to the original module tree. For now leave upstream code and all completed experiment directories in place.
