# Stage 6 v2 · Controlled PADT-Net screening

Stage 6 v2 is an independent development screen based on commit
`fe3fe5d5c45e6aef381d6ccdb2b8c9f24a93743e`. It imports the original PADT-Net forward
pass and physical objectives from `dmbench/stage6/padt/`. The radial, spatial and detail
architectures, Gaussian boundary behavior, and reconstruction are shared with v1.

## Implementation checklist

| Requirement | Implementation |
|---|---|
| Frozen protocol | Seed 433. The completed v1 Phase A plan supplies the exact fit, monitor, calibration and assessment rows. Formal counts are 501, 167, 83 and 83 halos, respectively. Each halo supplies all three projections. |
| Archive reuse | Verify the Stage 5 development plan, report, forecast SHA-256, native positive densities, row IDs and archived U-Net checkpoint provenance. Verify the Phase A source hashes, configuration and completion hashes before use. Read no Phase A scores into any selection. |
| Data isolation | Only fit rows supply the empirical P4 prior, log statistics, feature normalization and objective scales. The map reader rejects held-out indices. Candidate selection completes and publishes before assessment can read its targets. |
| Radial initialization | Fit one radial expert using direct ratio MSE and no augmentation. Publish the monitor decision before training any PADT spatial variant. Transfer the MLP only if accepted and keep it trainable. |
| Matched comparison | Train a fresh two-input-channel Original U-Net from the same spatial weights and with the same fit rows, rot4 views and sample order as all six PADT variants. Use the original log-ratio decoder and its CDM-relative floor. |
| Frozen loss matrix | Reuse all five physical-loss implementations and fit-only scaling. Log raw terms, weighted terms and objective-value shares in every epoch. |
| Checkpoints and resume | Commit model, optimizer, scheduler, PyTorch CPU/CUDA RNG and shuffle-generator state atomically at each epoch boundary. Store one checkpoint file per distinct selected epoch, with categories, configuration and SHA-256 in the catalog. |
| Calibration | Compare every distinct PADT checkpoint with the seven references. Publish the overall and per-cross-section tables, all rejection reasons, the frozen rule and the chosen SHA-256 or a null decision. |
| Assessment | Verify the calibration receipt and the actual selected checkpoint bytes before reading assessment targets. Score the same seven references and at most one PADT checkpoint. Preserve the selection when it fails assessment criteria. |
| Benchmark and diagnostics | Reuse the five Stage 5 CV metrics, equal-halo aggregation and 1,000 paired halo bootstrap replicates with seed 2026 versus both U-Nets. Use Stage 4 peak detection and matching, and v1 annular/rim diagnostics. |
| Reports and figures | Separate calibration and assessment HTML and CSV/JSON tables. The assessment atlas uses the 10th, 50th and 90th CDM mass-proxy ranks, projection zero, identical native pixels and shared color limits across models. |
| Execution | Login-node home quota validation, compute-node free-space and L40S BF16 validation, `afterok` dependencies, cancellation on invalid dependencies, and at most three simultaneous PADT spatial array tasks. |

The seven references are CDM identity, the archived Original U-Net, the matched Original
U-Net, Stage 5 H1, Stage 5 H2-full, empirical-prior P4, and the standalone radial expert.
The archived U-Net trained on all four development folds outside fold 0. The matched U-Net
shares the three fit folds with PADT-Net and supplies the monitor reference.

## Eight-task matrix

Weights are ordered as Log MAE, radial MSE, TV response MAE, high-frequency MAE and relative
projected density MAE. Formal tasks use 30 epochs and batch size 16. The two-epoch smoke
uses the existing smaller smoke cohort and the same batch size.

| Task | Detail pathway | Objective weights |
|---|---|---|
| `radial-expert` | Radial only | Direct ratio MSE |
| `matched-unet` | Original log-ratio decoder | `[1, 0, 0, 0, 0]` |
| `padt-fixed` | Fixed multiplier of one | `[1, 0, 0, 0, 0]` |
| `padt-adaptive` | Adaptive CNN | `[1, 0, 0, 0, 0]` |
| `padt-radial` | Adaptive CNN | `[1, 0.1, 0, 0, 0]` |
| `padt-tv-low` | Adaptive CNN | `[1, 0.1, 0.1, 0, 0]` |
| `padt-tv-strong` | Adaptive CNN | `[1, 0.1, 0.5, 0, 0]` |
| `padt-physics` | Adaptive CNN | `[1, 0.1, 0.5, 0.1, 0.1]` |

AdamW uses weight decay 0.0001 and gradient clipping at 2.0. The cosine schedule runs
from 0.001 to 0.00001 for the U-Net, detail CNN and fresh radial MLP. Accepted transferred
MLP weights use 0.0001 to 0.000001. CUDA training uses native BF16 with float32 physical
reconstruction and loss. CUDA TF32 is disabled so float32 operations keep that arithmetic.
Monitor and final scoring run in float32.

### Frozen selection rules

1. **Radial initialization.** Pick the lowest direct monitor ratio MSE, with an earlier
   epoch winning exact ties. Accept the MLP if its monitor Radial Change MAE is at least
   2% lower than P4's. A zero or undefined P4 denominator prevents transfer.
2. **Matched U-Net.** Retain the lowest monitor Log MAE checkpoint, with earlier ties
   winning, and the final epoch. Freeze all five monitor metrics from the best checkpoint.
3. **PADT checkpoints.** Retain best pixel by lowest monitor Log MAE and earlier epoch.
   Best physics requires Log MAE at most 1.01 times the matched reference, SW1 at most
   1.02 times it and delta correlation at least the reference minus 0.01. Minimize
   `0.5 * radial/reference_radial + 0.5 * TV/reference_TV` among eligible epochs. Ties go
   to lower Log MAE, then earlier epoch. Preserve the final epoch regardless. Missing
   metrics, nonpositive physical denominators and no eligible epoch yield unavailable
   physics selections with reasons.
4. **Calibration promotion.** The archived U-Net supplies the reference. Require both
   physical errors to be nonworse, at least one to improve by 5%, and the same Log MAE,
   SW1 and correlation guardrails. Rank qualifying checkpoints by the physical score
   from step 3, lower Log MAE, lower SW1, higher correlation, lexicographic model ID,
   then earlier epoch. Publish null when every candidate fails.
5. **Assessment.** Apply the same promotion criteria to the single frozen candidate
   against the archived U-Net on assessment. The paired 95% intervals are descriptive.
   Engineering thresholds do not establish statistical significance.

The reports include signed physical responses, peak metrics, annular jumps and adaptive
detail statistics. Undefined metrics and unavailable factors appear as N/A. The
assessment includes adaptive multiplier maps when the frozen checkpoint has an
adaptive branch. Calibration includes multiplier maps at the CDM median for the five
adaptive tasks at their final epoch, and for the selected adaptive epoch if it differs.
Loss shares describe objective values.

## Local verification and cost

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
export PYTHONPATH="/tmp/dm-stage5-cv-deps${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR=/tmp/dm-stage6-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
../.venv/bin/python -B -m unittest discover -s tests -v
bash -n scripts/submit_stage6_padt_v2.sh
bash -n scripts/slurm_stage6_padt_v2.sh

stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
padt_smoke=results/stage6_padt_v2/smoke_v2
../.venv/bin/python -B -m dmbench.stage6.padt_v2 --smoke --phase all \
  --cache "$stage5_smoke/cache" --cv "$stage5_smoke/run" \
  --phase-a results/stage6_padt_v1/smoke --out "$padt_smoke"
open "$padt_smoke/calibration/index.html"
open "$padt_smoke/assessment/index.html"
```

All 93 repository tests passed. The two Slurm scripts passed Bash syntax validation.
A local mock verified the job dependencies, resource requests, quota guard and
duplicate-job guard. Re-entering the completed smoke verified the same manifests
without running another training epoch.

The local real-development-data smoke uses nine fit halos, two monitor halos, one
calibration halo and one assessment halo. It completed eight tasks and 16 total epochs.
The radial expert was accepted on monitor with a 3.67% reduction from the P4
Radial Change MAE. Calibration selected `padt-fixed` epoch 2. On assessment it missed
the delta-correlation guardrail. These are smoke outcomes and carry no formal
scientific conclusion. The focused synthetic tests also check the rejected radial
initialization, null promotion, tamper detection and exact interrupted CPU replay.

The formal screen has 94 radial updates and 376 spatial updates per epoch, with 501
monitor projections each epoch. A 20–70 ms spatial update and 5–20 seconds of monitor
inference and metrics per epoch, plus IO, imply roughly **10–30 minutes per spatial
job**. Budget **2–12 minutes for radial training**, **10–45 minutes for both report jobs
combined**, and **1.5–4.5 reserved GPU-hours** across all jobs before queueing. These are
planning assumptions. The compute-node smoke is the first opportunity to measure actual
Kuma timings. PyTorch 2.3.1 CUDA uses nondeterministic backward kernels for the retained
reflect padding and bilinear upsampling. The workflow records deterministic-mode
warnings and restores the saved state and sample order. Bitwise CUDA replay is
unverified. [PyTorch 2.3.1 deterministic-operation support](https://github.com/pytorch/pytorch/blob/v2.3.1/torch/__init__.py#L768-L809)

The measured adaptive checkpoint is about 0.57 MiB and its smoke restart file is
1.72 MiB. Allow 40 MiB for all formal selected files and restart state, 20 MiB for
concurrent checkpoint publication and 400 MiB for both report bundles and logs. The
report allowance covers up to 18 distinct PADT checkpoints on calibration, 249 maps per
role, and three representative assessment halos. Reserve **2 GiB of available home
quota and filesystem space** per run as headroom. The historical benchmarks, datasets,
archives and Python environment remain read-only. Only representative density maps
are embedded in reports. The workflow does not duplicate complete prediction archives.

## Deploy from the Mac

The deployment copies the verified historical Phase A metadata and report artifacts
used by v2. The optional GPU smoke copies the already completed local development
smoke inputs so its exact Stage 5 and Phase A fingerprints travel together.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
kuma=kuma.hpc.epfl.ch
remote_root=/home/qili/dm_screening_stage6_padt_v2
remote_project=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_padt_v2
ssh "$kuma" "mkdir -p '$remote_project' '$remote_root/inputs/phase_a' '$remote_root/inputs/smoke/phase_a'"
rsync -rt --exclude __pycache__ dmbench configs scripts tests STAGE6_PADT_V2.md "$kuma:$remote_project/"
rsync -rt results/stage6_padt_v1/fold0_phase_a/plan.json results/stage6_padt_v1/fold0_phase_a/phase_a \
  "$kuma:$remote_root/inputs/phase_a/"

stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
rsync -rt --exclude '*.lock' "$stage5_smoke/cache" "$stage5_smoke/run" \
  "$kuma:$remote_root/inputs/smoke/"
rsync -rt results/stage6_padt_v1/smoke/plan.json results/stage6_padt_v1/smoke/phase_a \
  "$kuma:$remote_root/inputs/smoke/phase_a/"
ssh "$kuma"
```

If the temporary local smoke data has been cleaned up, omit those two smoke
transfers and use an already completed Stage 5 smoke with its matching Phase A input.
The formal preflight requires the existing Stage 5 CV plan
`e4341169487028bae648fddd02cc5a14ae8c5d8f5b044c4981ba577f7486fe1b` underlying the
verified formal Phase A results. A mismatch stops the job before fitting.

## Preflight and submit from a Kuma login node

Set the working environment and run the optional two-epoch GPU smoke.

```bash
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_padt_v2
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_PYTHON="$DM_WORK/venv/bin/python"
export DM_PADT_ROOT=/home/qili/dm_screening_stage6_padt_v2
export DM_PADT_SMOKE=1
export DM_CACHE="$DM_PADT_ROOT/inputs/smoke/cache"
export DM_PADT_CV="$DM_PADT_ROOT/inputs/smoke/run"
export DM_PADT_PHASE_A="$DM_PADT_ROOT/inputs/smoke/phase_a"
export DM_PADT_RUN="$DM_PADT_ROOT/smoke_v2"
cd "$DM_PROJECT"
/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size auto shome
bash scripts/submit_stage6_padt_v2.sh all
squeue --me
```

After smoke review, switch to the formal inputs and run preflight alone. Once preflight
completes, explicitly submit the formal graph.

```bash
unset DM_PADT_SMOKE
export DM_CACHE="$DM_WORK/cache_all"
export DM_PADT_CV=/home/qili/dm_screening_stage5_cv/cv_v1
export DM_PADT_PHASE_A="$DM_PADT_ROOT/inputs/phase_a"
export DM_PADT_RUN="$DM_PADT_ROOT/fold0_v2"
cd "$DM_PROJECT"
bash scripts/submit_stage6_padt_v2.sh preflight
squeue --me
tail -n 30 "$DM_PADT_RUN"/logs/preflight-*.log
```

After checking the completed preflight log:

```bash
bash scripts/submit_stage6_padt_v2.sh all
```

The script prints each job ID. Reference fits run in parallel, reference publication
waits for both, and the six spatial fits wait for publication. Calibration waits
for the complete spatial array, and assessment waits for calibration. The preflight
validates CUDA and BF16, checks filesystem free space, verifies the cache and
archived forecasts and freezes the plan and fit statistics. The login submission
script performs the GPFS quota call.

## Monitor, resume and download

On Kuma, substitute the printed job ID when asking Slurm for accounting. For example,
the Bash prompt below captures the assessment job ID for inspection.

```bash
squeue --me -o '%.16i %.24j %.10T %.10M %.30R'
read -r -p 'Job ID printed by the submit script: ' padt_job_id
sacct -j "$padt_job_id" --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
tail -n 30 "$DM_PADT_RUN"/logs/spatial-*.log
```

After an interruption, wait for jobs in the original graph to exit or cancel,
keep the same deployment, environment and output root, then repeat:

```bash
cd "$DM_PROJECT"
bash scripts/submit_stage6_padt_v2.sh all
```

Completed phases verify their receipts and return. An interrupted fit resumes after
the latest committed epoch. Any interrupted epoch repeats using the saved order
and RNG state. A checksum or plan mismatch aborts rather than regenerating results.

Download reports and provenance from the Mac. Use `smoke_v2` in place of `fold0_v2`
to download the separate Kuma smoke.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
remote_run=/home/qili/dm_screening_stage6_padt_v2/fold0_v2
local_run=results/stage6_padt_v2/kuma_fold0
mkdir -p "$local_run"
rsync -rt kuma.hpc.epfl.ch:"$remote_run/plan.json" \
  kuma.hpc.epfl.ch:"$remote_run/calibration" kuma.hpc.epfl.ch:"$remote_run/assessment" "$local_run/"
open "$local_run/calibration/index.html"
open "$local_run/assessment/index.html"
```
