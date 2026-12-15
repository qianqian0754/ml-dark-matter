# Final execution plan

## Decision to review before release

**Recommend the frozen five-member CV ensemble for the later internal held-out benchmark.** The deadline has no verified queue window here. More importantly, the intact project has no full-development neural refit path that preserves the distinct PADT monitor role. A direct refit on all 834 halos would overlap the fits with the monitor used to select radial pretraining and accept transfer. The earlier Stage 5 `final` workflow can fit standalone RF on all development data, but its epoch-80 U-Net and older score schema are different. The earlier generic `pipeline.refit` uses its own selection, seeds and training recipe. The available source has no bound all-development artifacts for the frozen registry.

A properly reviewed full-development design would have to precommit to epoch 30 for the two spatial methods, estimate log statistics, prior and loss scales from its final fit set, and specify how a disjoint development-only pilot fixes the radial best epoch and the 2% transfer decision before a full-development fit. The pilot decision, weights and stopping epoch would need a prespecified rule for use with restandardized all-development features. Adopt the ensemble now so that existing role assignments, fit statistics, radial initialization, optimizer schedules and checkpoint policies can be used exactly. Keep the late evaluation policy fixed once frozen. The operational fallback is serial CPU RF fitting with the same fold identities, settings and holdout aggregation if scheduling limits concurrency. Keep results under personal storage on Kuma and treat original archive roots as read-only.

### Member eligibility and aggregate

| Method | Member policy before the held-out release |
|---|---|
| Identity | One direct repeat of strictly positive CDM into the three channels |
| Simple Function | The five saved analytical parameter sets. Validate exact archive job IDs, original plan, fit-row complement and CDM floor. Apply each parameter set once per held-out input |
| Random Forest | Reuse a member only if the estimator and transform are attested to the exact benchmark job, roles, seed and settings and reproduce its archived development predictions. The known archive lacks the estimator objects. Recreate one per non-outer fit partition using `fit_forest` and serialize estimator plus transform, fit IDs and software versions. Exclude the H1-matched forests |
| U-Net | Five `matched-unet` `final` epoch-30 checkpoints, each with its own verified fit log scale. Strictly load the original state and decode before averaging |
| PADT-Net | Five `padt-radial` `final` epoch-30 checkpoints, each with its own verified fit log scale, radial-feature scale and prior. Strictly load the frozen state and use the original annular fusion and corner handling before averaging |

For each fitted method and each held-out `(row, cross-section, pixel)`, evaluate members in fold order 0–4 and take the elementwise arithmetic mean of the five **decoded positive linear-density** predictions in float64. This is the proposed held-out ensemble rule, distinct from the existing one-member-per-row development OOF estimates. No weights, thresholds, rotations at prediction time, log-space averaging, or test-based tuning enter this ensemble. Score the single completed ensemble map per method. Report development OOF and held-out ensemble results separately, including the history of target exposure. The release record binds exact ensemble membership, input rows, original plan/config hashes, estimator/checkpoint and stats digests, code versions, representative selection, scope and output location. Any incompatible member blocks the locked ensemble.

## Commands verified for the existing project

The first commands locate the existing files and check published bytes without opening cached density data. Run from the repository root and set `DM_PYTHON` to a configured executable with the project's scientific dependencies. On the audit Mac the existing executable plus `/tmp/dm-final-formal-deps` worked. Treat `/tmp` as temporary environment setup.

```bash
repo="$PWD"
research="$repo/unified_darkmatter_all_redshifts"
export DM_PYTHON="${DM_PYTHON:-$repo/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
cd "$research"
"$DM_PYTHON" -B - <<'PY'
from hashlib import sha256
from pathlib import Path
import json

root = Path('results/dm_final_benchmark_v1/local_formal')
receipt = json.loads((root/'completion.json').read_text())
assert not receipt['smoke'] and not receipt['heldout_scored']
for name, expected in receipt['artifacts'].items():
    digest = sha256()
    with (root/name).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    assert digest.hexdigest() == expected, name
print(len(receipt['artifacts']), 'verified completed artifacts')
PY
"$DM_PYTHON" -B -m unittest discover -s tests -p 'test_final_benchmark.py' -v
```

The original formal CLI can reverify the completed 29-model output with `--cache`, `--cv`, `--final-cv`, `--historical-benchmark`, `--archive-root` and the existing `--out`. The exact passed invocation is recorded in `results/dm_final_benchmark_v1/local_execution/evaluation_resources.json`. The completion-check transcript confirms it returned the prior result and identical receipt. Avoid the legacy submission/training wrappers for the new project. The proposed commands below are **future interfaces**, to be implemented and tested after the plan review. Implementation and verification are pending.

## Ordered work for the next implementation turn

### 1. Minimal consolidation and artifact pins

- **Sources and inputs.** [Retention manifest](CODE_RETENTION_MANIFEST.md), `dmbench/{data,classical,models,neural,geometry,transforms,npz_storage}.py`, `dmbench/final_benchmark/`, `dmbench/stage6/{padt,padt_v2,final_cv}/`, the three frozen configs, and the source plans/checksum roots in the [inventory](FINAL_RESULTS_INVENTORY.md).
- **Actions and outputs.** Add the sibling package with exactly five registry keys, `final_experiment.json`, portable archive locators, and an external output root. Make receipt verification and output separation the first invocation path. Planned command `python darkmatter_final/run.py audit --config ... --source ... --cache ... --archives ...`. Initial estimate **2–5 engineering hours**, CPU only, <1 GiB added outputs.
- **Gate.** All original artifacts and tracked source hashes remain valid. Fail on unresolved roots, mismatched source/config SHA, unbound checkpoint policies or ambiguous class/channel identity. Retain file-level hashes from the audit.

### 2. Development-only equivalence tests

- **Sources and inputs.** Existing `tests/test_final_benchmark.py`, `test_scientific.py`, `test_stage6_final_cv.py`, `test_stage6_padt_v2_1.py`, `test_padt.py`, `test_npz_storage.py`, the scoped development cache and verified receipts/checkpoints. [Acceptance matrix](FINAL_CODE_STRUCTURE.md#migration-and-numerical-equivalence)
- **Actions and outputs.** Retain the verified existing test command above. Proposed `python -B -m unittest discover -s darkmatter_final/tests -v` adds the deterministic equivalence fixtures. Persist test logs, measured tolerances and runtime versions for the checked platform. Allow **5–20 minutes** for actual checks, 4 CPU cores, plan for 4 GiB RAM. Stream fold verification directly from the original archives.
- **Gate.** IDs, statistics, prior, counts, load/decode, loss, five metrics, reductions, existing tables and round-trip provenance agree. Synthetic and metadata-only tests exercise wrong token, attempted held-out row, missing row, duplicated projection and incompatible checkpoint. Any discrepant scientific behavior blocks publication.

### 3. Complete the five-model development benchmark

- **Sources and inputs.** Historical `benchmark_v1/jobs/{000,002,004,006,008}_classical_foldN/{complete.json,predictions.npz}` and pinned shared bundle digests, `dmbench/final_benchmark/{archives,metrics,evaluate}.py`, the 29-model formal CSVs and verified Final CV prediction receipts. `local_inputs` already contains the required native bytes.
- **Actions and outputs.** Use the existing `Evaluation.compare`/`reduce_halos` to score the preserved Simple Function arrays in each exact outer fold. Reuse the existing four per-projection, per-halo, overall and slice values after same-cohort checks. Compute missing Simple paired intervals with the same ordered halo index and bootstrap draws. Emit the five-model development receipt, overall/cross-section/redshift/fold tables and plot inputs in the new development root. Proposed `run.py development`. No fitting, model forwards, or transfer are required for scores. Allow **2–5 minutes** elapsed using 4 CPU cores, <=4 GiB RAM, and <150 MiB of result space. The previous full 29-model audit/scoring run took 232 s and peaked at 1.28 GiB RSS.
- **Gate.** The original 29-entry audit remains valid. The new table has exactly five headline rows, each covering the same 834 halos and 2,502 views. Compare the four reused rows at full stored precision. Validate the Simple array, exact row order, floor and base recipe. A missing or corrupted source bundle blocks scoring until restored from the known archive. Refit would require separate review.

### 4. Prepare held-out members with development-only I/O

- **Sources and inputs.** `dmbench/benchmark.py::fit_job`, `classical.py::fit_forest/forest_predict`, `transforms.py`, `stage5_cv/workflow.py::training_job` for the artifact layout, `stage6/final_cv/workflow.py::checkpoint` and checkpoint/state catalogs. Use each RF job’s actual archived config, NumPy sampling order and training role. Capture original Python, NumPy, scikit-learn, joblib and threading where available. `scripts/stage4_env.sh` documents a later verified cluster environment. Verify the historical library build separately where possible.
- **Actions and outputs.** Proposed `run.py fit-rf-member --fold N` for all five disjoint jobs. Only exact recorded train IDs are read. Persist losslessly serialized estimator, transform, exact fit IDs, code/config/container versions, and completion SHA. Replay the complete archived outer-fold forecast for each recreated member, using a deterministic subset first to test any platform tolerance. Freeze the parity rule before held-out use, and compare before labelling a member compatible. Keep existing neural weights and Simple coefficients read-only. Proposed `run.py freeze-heldout` validates all member receipts and records the release plan for review.
- **Resources.** Five CPU jobs at **4 cores / 20 GiB requested RAM each**, about **21–22 min measured fit per member** (1,278–1,312 s) plus reserved time for development parity, hashing and serialization. Budget **30–45 min per job**. With two concurrent jobs, **1.5–2.25 h** after CPU resources are available. The serial fallback is **2.5–3.75 h**. No neural training jobs or GPU computation for RF. Kuma’s historical academic Slurm wrapper specified a GPU reservation even for a CPU-compute job. Verify current availability with the cluster and use the allowed CPU allocation if available. A reservation policy can drive queue delay. Estimate **2–5 GiB total** for serialized RF members, extrapolated from 0.28–0.29 GiB per smaller matched forest. Allow more based on the first member’s actual size and atomic publication buffers.
- **Gate.** Preserve fold memberships and all member preprocessing. Any inability to reproduce the frozen RF from source/config/runtime, substantial parity failure, missing integrity receipt, or output quota failure blocks the held-out release. There is no evidence that an original archived RF estimator can fill a member gap.

### 5. Produce and score the final held-out forecasts after release

- **Sources and inputs.** Approved release plan and its token, complete **authoritative** all-redshift cache on Kuma, same `cohort.npz`, and verified Simple/RF/neural members. `padt_v2/train.py::forecast` uses float32 neural inference. Use original forecast normalization/decoding and evaluate with `final_benchmark/metrics.py`. The local sparse development cache is unsuitable for this stage.
- **Actions and outputs.** On a compute node, proposed `run.py forecast-heldout --plan ... --heldout-token ...` reads the 624 held-out CDM maps only, streams member outputs, applies the fixed linear mean, and atomically writes the verified ensemble NPZs. Independently invoked `run.py score-heldout --plan ... --heldout-token ...` verifies the full forecast receipt, then opens only frozen assessment target rows and publishes the same five-metric tables, paired intervals and audit. No ensemble member, fit statistics or checkpoint decision changes after release. Store inputs and outputs by new independent paths under personal home.
- **Resources.** Historical RF inference took ~44 s for 498–501 maps per member. Linear scaling is ~55 s per member at 624 maps. Allow **5–10 min** RF inference sequentially plus loading. Reserve **up to 15 min** for neural inference and verification in one compute job with the existing verified device/runtime. GPU is optional for inference after development equivalence. Forecasting/scoring total allowance **15–30 min excluding queue**, 4 CPU cores and 8–20 GiB RAM, depending on serialized forest size. Five final float64 maps per projection set consume at most `5 × 624 × 3 × 100 × 100 × 8 = 748,800,000 bytes` (~0.70 GiB) before compression. Persisting the 20 separate fitted-member forecast arrays would add up to ~2.79 GiB. Stream them and retain member prediction digests or separately requested artifact copies. Reserve **12 GiB** personal space for normal serial publication, and confirm **20 GiB or measured concurrent requirements** before starting simultaneous RF serialization. No raw dataset or held-out target transfer is required. Transfer only verified reports/tables (estimate **10–100 MiB**) and ensemble archives on request (≤0.70 GiB before compression), with a SHA manifest.
- **Gate.** No target access before approval and successful archived forecasts from all five members for each fitted method. Exact 208 snapshot halos, 624 projections and complete channels. Check same model and row inventory between forecasts and score tables, valid values, archive fidelity, per-halo counts and separation from development. Failure blocks scoring until recovered under the same lock.

### 6. Publication-ready main figures

- **Sources and inputs.** `dmbench/final_benchmark/report.py` plot helpers, `evaluate.py::representative`, development or held-out forecast receipts and aggregate profile/response CSVs. [Figure specification](PAPER_TECHNICAL_REFERENCE.md#main-paper-figures)
- **Actions and outputs.** Proposed `run.py report --scope development` and separate `--scope heldout` after scores. Render a single five-method/five-metric table per partition, architecture diagram, fixed-sample matched spatial maps, radial change curves and central response/contrast panels. Use common scales, native raster pixels, and PDF/PNG. Allow **2–10 min** per scope, CPU and 2–4 GiB RAM. Figure generation for development can proceed before final evaluation.
- **Gate.** Figure paths and data are receipt-backed, plotted units and curves match CSVs, original representative sample is deterministic or the same CDM-only rule is logged, and any held-out figures are labeled as internal held-out results. Require all five methods and the same cohort within each main report.

### 7. Consolidate supplementary evidence

- **Sources and inputs.** Only nominated models and table/figure references in the [results inventory](FINAL_RESULTS_INVENTORY.md#supplementary-evidence-to-retain), plus source `loss_coefficients.csv`, verified multi-scope comparison tables and report receipts. Preserve main/secondary metric context.
- **Actions and outputs.** Proposed `run.py supplementary`. Publish curated small tables, selected publication panels and an index of original IDs and SHA checks. Include per-cross-section and per-redshift scores, paired intervals, additional native maps and absolute/relative radial profiles, and implementation details. Allow **5–20 min** CPU, <250 MiB for curated plots and tables. No refits or bulk copies of source forecasts.
- **Gate.** Every claim or panel maps to a verified source or computed table with the same frozen outputs. Selected panels may be re-rendered from existing curves to focus on the named comparisons. No other variants become headline entries.

### 8. Reproducibility sign-off

- **Sources and inputs.** New and original plans, SHA receipts, runtime/test logs, model configs and source revision, supplementary index and both final report manifests.
- **Actions and outputs.** Rerun `audit`, equivalence tests and the completed-output verification with read-only inputs. Check both reports’ asset links, draw reproducibility, scope and exact publication paths. Record all timers, checkpoint/fit counts and environment details. Allow **5–15 min** on CPU, with archive SHA I/O as the largest variable.
- **Gate.** A new reader can recreate the five-model development and approved held-out workflow from the documented steps and authorized data without undocumented historical commands. Report the existing selection result, historic exposure, exact held-out inference policy and any numeric sensitivities. A failed digest or undocumented artifact blocks sign-off.
