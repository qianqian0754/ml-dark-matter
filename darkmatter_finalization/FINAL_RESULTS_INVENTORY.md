# Results and provenance inventory

Paths below are relative to `unified_darkmatter_all_redshifts/` unless a Git revision or archive origin is explicitly given. The audit rechecked 25 completed benchmark artifacts, all five 29-entry fold streams through the existing `Audit`, and strict state loading for five Matched U-Net, five PADT-Radial and five standalone radial checkpoints. It used archive metadata, saved predictions, preprocessed development rows and published historical score records. The fresh archive check took 111 seconds on the Mac CPU. All 12 focused frozen-benchmark tests passed.

## Integrity anchors

| Artifact | Protocol or SHA-256 |
|---|---|
| `results/dm_final_benchmark_v1/local_formal/completion.json` | SHA `185b3efc0f74a27e504f806820c960bcfaf43ab46f964b03caf6aa55903a905f` |
| `results/dm_final_benchmark_v1/local_formal/benchmark_spec.json` | Protocol `b06a118a7e885f93215ada0ec13d7514824cfffceb98127316e0a7ca0f238a1b` |
| `configs/dm_final_benchmark_v1.json` | SHA `0077d78e32ceaf34b92bdb0bd3099f3e6690a77a7f9efca9c181d7ee4a611da5` |
| `results/stage6_final_cv_v1/kuma/plan.json` | SHA `386cca96f9fa47a00f247fb230b58665df5e33b551d81b21de685d1de09da177` · protocol `bb57c509b924e45c2988b6cf8f985e2d1dadc283521624581a7a13d15bce5df0` |
| `results/stage6_final_cv_v1/kuma/report/complete.json` | SHA `41202386e91012070f9970d90be0fffd7a3500268d1c8a5a5c6bb76c1fbf7c2e` |
| `configs/stage6_final_cv_v1.json` | SHA `86bed88f10bb68a0093982daf156496550ad5e3c1f259cf034c3bddd75889308` |
| `configs/stage6_padt_v2_1.json` | SHA `692ef337d17e4a1072266034f4f60b3c1f2939f87d6cd3435d72276113297df2` |
| `results/stage5_cv_v1/cv/plan.json` | SHA `73bd12dcd2337a2c81f22813f461a1fe3bfa2158817402de79e5c09ddd83a469` · protocol `e4341169487028bae648fddd02cc5a14ae8c5d8f5b044c4981ba577f7486fe1b` |
| `results/stage5_cv_v1/cv/complete.json` | SHA `15942c949c4e6ac70ad4c31ef381e954f70aab5a711a6b594993d2a5717765da` |
| `local_inputs/work/cs-433/qili/dm_screening/benchmark_v1/benchmark_plan.json` | Under `results/dm_final_benchmark_v1` · SHA `30aa4edd1de2e50b602fb99572f887e90bf2f3fefa4e2d62e0b46ca33d2ab739` · protocol `df6fd550b54f69aceccd360e5f6d936ea6f51b71eb2dc82b75b854f191c69171` |
| `local_inputs/work/cs-433/qili/dm_screening/cache_all/cohort.npz` | Under `results/dm_final_benchmark_v1` · SHA `642d83caa965cfd32cc74a917c954d6341d4e1ed83deec2a1e1c56127ff8083c` |

Final CV checks the stored source inventory and config SHA against the checkout. The local formal receipt fingerprints the evaluator including the pre-existing local archive portability patch. `local_inputs` is the mirror of the original absolute origin paths, with local plan/report links for Stage 5 and Final CV. Its `maps.npy` contains only development map bytes in their native row slots. Held-out density slots are unwritten sparse regions and the original development wrapper rejects them. It cannot supply a held-out benchmark. [Source receipt hashes](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_execution/source_receipt_sha256.txt) · [Development cache transfer record](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_execution/cache_transfer.json)

## Verified development metrics

Each scored entry covers 834 halos / 2,502 projections, 498 in fold 0 and 501 each in folds 1–4. Values are from `results/dm_final_benchmark_v1/local_formal/overall_benchmark.csv`. The main table needs the remaining analytical method row.

| Final method | Log MAE (dex) | LF-MAE (dex) | HF-MAE (dex) | Radial Change MAE (pp) | CC-MAE (pp) |
|---|---:|---:|---:|---:|---:|
| Identity | .0953 | .0682 | .0474 | 6.911 | 11.702 |
| Simple Function | Pending | Pending | Pending | Pending | Pending |
| Random Forest | .0770 | .0595 | .0344 | 6.332 | 8.653 |
| U-Net | .0740 | .0586 | .0322 | 7.566 | 8.877 |
| PADT-Net | .0768 | .0594 | .0342 | 6.186 | 8.773 |

Full-precision metrics and stratifications are in `overall_benchmark.csv`, `per_cross_section.csv` (four spatial scores), `per_redshift.csv`, `per_fold.csv`, `per_projection.csv`, and `per_halo.csv`. Figure sources are `radial_profiles.csv`, `central_responses.csv` and `central_contrasts.csv`. The existing representative sample and selected plots are recorded by `completion.json` and `report/index.html`. For intact verified published assets use the entries in `completion.json`. [Overall source CSV](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/overall_benchmark.csv) · [Official archive audit](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/archive_audit.json)

Best eligible unrounded Log MAE selected `matched-unet` (0.07399448487599149 dex). The balanced rule compared PADT spatial variants to Matched U-Net at 1%, 3% and 5% Log/LF/HF ceilings, required CC-MAE no worse, required strict radial improvement with the upper paired radial confidence bound below zero, then used the frozen Pareto procedure. All tolerances returned `NO_QUALIFIED_MODEL`. PADT-Radial improved radial error by **−1.380 pp [−1.451, −1.308]**, increased Log MAE by **+0.002834 dex** and HF-MAE by **+0.002046 dex** (about **+6.36%**, above the 5% ceiling). Its CC-MAE point improvement was −0.104 pp with interval [−0.227, +0.016]. These results quantify the proposed architecture’s reconstruction–radial trade-off. [Frozen ranking](../unified_darkmatter_all_redshifts/dmbench/final_benchmark/selection.py) · [Selection receipt](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/selected_models.json) · [Paired results](../unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1/local_formal/paired_comparisons.csv)

## Forecasts, checkpoints and preprocessing

Let `M = results/dm_final_benchmark_v1/local_inputs`. `F = M/home/qili/stage6_final_cv_v1`, `L = M/home/qili/stage6_padt_v2_1/fold0`, and `B = M/work/cs-433/qili/dm_screening/benchmark_v1`. These aliases are for this inventory, and the corresponding archive origins are the paths after `M`. `F/fold{0..4}/forecast/{identity,rf,matched-unet,padt-radial}.npz` plus `historical.json` and `complete.json` contain aligned native arrays and original hashes. RF is checked against `B/jobs/{001,003,005,007,009}_random_forest_fold{0,1,2,3,4}/predictions.npz` by matching the stage plan and Stage 5 immutable reuse checks. Stage 5 H1 saved `foldN/rf/forest.joblib` trained on 1,500 or 1,503 matched expert rows. Those forests are incompatible with the fixed final `rf` baseline’s four-fold fit. `benchmark.py::fit_job` published RF forecasts and metrics. The baseline estimator objects are absent from that publication path. Read-only Kuma filename checks found the expected benchmark job tree with no `forest.joblib` and found no `dm_screening_stage5_cv/final_v1`, `stage6_final_cv_v1/refit` or `darkmatter_final` directory in the known locations.

All final neural members use the matching `F/foldN/statistics/{fit.json,loss_normalization.json,complete.json}`. Their exact source checkpoint digests and epochs follow. Fold-0 files are `L/training/<ID>/selected/epoch-30.pt` for the main models and `L/training/radial-expert/selected/epoch-06.pt` for the expert with Final CV receipts in `F/fold0/training/<ID>/result/`. Folds 1–4 are `F/foldN/training/<ID>/result/epoch-30.pt` for the two main models, and `epoch-XX.pt` as recorded below for the auxiliary expert. Store the `catalog.json`, `complete.json` and referenced training state/diagnostic receipts required by `workflow.checkpoint`. Preprocessing stats hashes are stored in each checkpoint identity. Paired model weights were loaded strictly against constructed models. Radial transfer was accepted in fold 0 (archived monitor gain 9.63%) and in folds 1–4 (recorded epoch-one radial LR `0.0001`).

| Fold | Matched U-Net epoch 30 SHA-256 | PADT-Radial epoch 30 SHA-256 | Standalone radial selected epoch |
|---:|---|---|---:|
| 0 | `37ad34f2df269a76a4e14942c14e16bf8692300ece0bd805b1a6a1d58084b597` | `59522043eb6e3817e2d6cd1781acf5c929954cc14beffd36ef4ac8f65f138ef3` | 6 |
| 1 | `387211699354ae39ff6d72aa461d993ef016a1cda159fe2d36f997b0b6435621` | `e4c20ec8e529f0110514dc2c42e8bd0a27d9f0657b3120da1937e2eb12b08b68` | 4 |
| 2 | `1e5ca16d66fc8f8297c67f5e4e9f98d8a892d75843d951ae294d50c745953443` | `875ec2e3728081ce0ff28ae364373955579af1e475a29979fcbf7c7b9214e7a4` | 4 |
| 3 | `a3955d9359dbf170d49a0134fdb629513b9d7ea573abd7b30f1467d9da2ff426` | `2a78250c59c1183b2b2c6e8ea98e6b477dc1d1aa3ec2c5cdb181cd6720ec9b39` | 7 |
| 4 | `fc8f09233daa7c23e043741245e57177b47f07cc2cb189b758bddf2ffe2e970a` | `b8b2930a0dde5c0eba9e2b912ff810de4bcf51476beae7eaf5739b235538e672` | 5 |

### Simple Function evidence

Read `simple_function` in each following NPZ and `details.simple_function.parameters` in the sibling `complete.json`. All are float64, positive and finite, with exact row ordering and the pinned source fold assignment. Archived forecasts agree with replay from their existing coefficients and local development CDM to `rtol=2e-13, atol=0`. They differ at the last bits across the two CPU environments. No positivity floor was active in these archived rows. All fifteen fitted `b` values are near the lower search bound and the fit markers record that boundary flag. Use coefficients at the recorded precision. The formal benchmark recorded the SHA of each of these same NPZ bundles while reading its Gaussian entry, giving an independent pinned file hash for Simple Function as well. The older per-job receipt predates a standalone Simple Function NPZ SHA field.

| Outer | NPZ relative to `B/jobs` | SHA-256 |
|---:|---|---|
| 0 | `000_classical_fold0/predictions.npz` | `883f7f6f1f061213cf25085d148f43f1823952c02c48599d78f90e9dca635f50` |
| 1 | `002_classical_fold1/predictions.npz` | `5d20cb7314d257385c5d450e7221393675f43bb23a4683579e633bf15c17b8d5` |
| 2 | `004_classical_fold2/predictions.npz` | `3c511fd8bbab59b78c6b12b228b2eec2d3dc7eb2f022b06d7593c5e5300ede7e` |
| 3 | `006_classical_fold3/predictions.npz` | `5e32c4a603a368e312d1df30e221854a8d0d8886ea77895e930c40e5478695e6` |
| 4 | `008_classical_fold4/predictions.npz` | `8a4f58f6c9640a277747197439433be4388e17cd8818c1de36d9cb1d64037684` |

### Supplementary evidence to retain

Use the nominated subsets of `local_formal/architecture_ablation.csv`, `loss_ablation.csv`, `paired_comparisons.csv` and the general comparison tables as the five-metric authority. `results/stage6_final_cv_v1/kuma/report/` has the exact per-fold coefficient records and physical evidence. It reports its earlier eight-metric schema, so keep those historical scores in their original context. Retain these original receipt-checked sources by reference.

| Scientific question | Retained model IDs | Supporting Stage 6 CV report artifacts |
|---|---|---|
| Does the radial expert improve the fit prior? | `p4`, `radial-expert` | `profiles.csv`, `physical_responses.csv`, `figures/profiles/B-architecture_{center,profiles}.{png,pdf}` |
| Does adaptive detail help? | `padt-fixed`, `padt-adaptive` | `profiles.csv`, `examples.csv`, the corresponding `figures/predictions/` panels and `figures/responses/B-architecture.{png,pdf}` |
| Does radial supervision change the trade-off? | `padt-adaptive`, `padt-radial` | `training_history.csv`, `profiles.csv`, `physical_response_contrasts.csv`, selected architecture panel pairs |
| What does TV weight do? | `padt-radial`, `padt-tv-001`, `padt-tv-0025`, `padt-tv-005`, `padt-tv-low`, `padt-tv-strong` | `tv_ablation.csv`, `loss_coefficients.csv`, `figures/ablation/tv.{png,pdf}` |
| What happens as Log weighting falls? | `padt-tv-low`, `padt-balance-05`, `padt-balance-02`, `padt-balance-01`, `padt-balance-00` | `balance_ablation.csv`, `loss_coefficients.csv`, `figures/ablation/balance.{png,pdf}` |
| What do additional HF, mass and combined losses change? | `padt-tv-low`, `padt-tv-low-hf`, `padt-tv-low-mass`, `padt-multi-reconstruction`, `padt-multi-balanced`, `padt-multi-physical` | `individual_loss_ablation.csv`, `multi_objective_ablation.csv`, `loss_coefficients.csv`, `figures/ablation/multi.{png,pdf}` |

Attach `complete.json`, `provenance.json`, the plan and exact SHA for every cited table/figure. When an older panel contains extra methods, use selected underlying curves for the final publication panel. Keep historical panels as source evidence. See the [paper technical reference](PAPER_TECHNICAL_REFERENCE.md) for verified values and paired differences.

## Historical test exposure

The audit joined metadata and existing metric records by source row, redshift, match ID and projection. `git show 1099575:outputs/eda/pair_metrics.csv` contains published CDM/SIDM0.1 target-comparison metrics for **all 624 current held-out projections** (138 at z=0, 180 at z=0.125, 171 at z=0.25, 135 at z=0.375). This is exploratory target exposure across all 208 snapshot halos. Exposure to other cross-sections in earlier informal work remains unquantified.

At z=0, the archive `acd8ddf:unified_darkmatter/protocol/z0_cohort.npz` matches the tracked `protocol/z0_cohort.npz` byte-for-byte. All 795 rows join to the current z=0 metadata. Results at `acd8ddf:unified_darkmatter/results/formal/test/per_map_metrics.csv` record 159 scored rows matching the old z=0 test partition. At the same commit, `results/formal/final/{random_forest,unet,cnn}_s433/complete.json` attests the exact 636 old development train rows. The path prefix for these Git artifacts is `unified_darkmatter/`.

| Older z=0 partition | Current z=0 development | Current z=0 held-out |
|---|---:|---:|
| Development, also used for historical formal refits | 181 halos / 543 views | **31 halos / 93 views** |
| Test, historically scored | 38 halos / 114 views | **15 halos / 45 views** |

The older formal plan’s stored `cohort_hash` (`d1ae5e336917769157d9314083089b81a4882877aff3251b6bbc558ea68f02da`) differs from the packaged legacy split NPZ’s SHA (`7f21270c5f67582faae2bce401b2f5bfaee391488991a1d0c9a1f02c37aacefd`). The exposure counts come from direct agreement of row identities and split labels with the scored and trained rows, plus the matching historical source-data SHA. The audit makes no claim of a byte-complete revalidation of that older plan. Preserve the present split and describe the held-out evaluation as internal to this frozen all-redshift protocol.

## Missing and limitations

- The fifth development row, its slices, unified plot panels and paired comparisons require scoring the saved Simple Function arrays. Four existing rows can be carried forward with invariant numerical values. The all-redshift held-out scores and predictions for the proposed registry are pending.
- Compatible full-development RF, Matched U-Net and PADT-Net artifacts were absent in the known local/remote roots. CV supplies all five neural members per model and all five analytical parameter sets. The historical RF benchmark supplies forecasts only. Five RF estimators are missing for the proposed uniform CV ensemble.
- RF and Simple Function use four fit folds. Matched neural models use three fit folds plus a monitor. RF’s fixed tree budget and U-Net/PADT’s fixed epoch budgets are different. The matched U-Net/PADT comparison controls the spatial backbone, data roles, augmentation and horizon. The complete designs differ in parameter count, training objectives and PADT’s radial pretraining/transfer.
- Mac formal score runtime is NumPy 2.5.5 and SciPy 1.18.1. Historical Final CV plan logged Torch 2.3.1+cu121, CUDA 12.1 and NumPy 1.26.4. Stored native predictions are authoritative across platforms. Pairing is at snapshot-halo level, analyses use one seed, pixel scale in physical units is unspecified, and error measures concern projected densities.
