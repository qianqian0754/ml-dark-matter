# Stage 6 v2.1 · Frozen Physics-First screen

Implementation reference is `a11a6b5651853ccaecbd2a8d914a056e5aad7b58`. Select
`--version v2.1` with the existing `dmbench.stage6.padt_v2` entry point and use a
separate `stage6_padt_v2_1` output root. The default remains the eight-task v2 matrix
without diagnostics. The v2.1 plan has separate configuration and source digests.

## Compliance checklist

| Scope | Implementation |
|---|---|
| Architecture and objectives | The original `padt/model.py` and `padt/physics.py` are byte-identical to the base commit. Physics-First calls the Physics constructor with identical parameters. Its only training difference is the five fixed coefficients. |
| Frozen data and training | Use the verified existing Phase A row lists that v2 used. Formal roles are 501 fit, 167 monitor, 83 calibration and 83 assessment halos, with three projections each. Seed 433, sample order, augmentation, AdamW groups and schedules, precision and the 30-epoch budget remain as in v2. |
| Shared normalization | Use the original fit-only P4 reference and `max(raw_log, 1e-6) / max(raw_term, 1e-6)`. Freeze one scale vector with the fit-partition, fit-statistics and P4-prior hashes. Each spatial fit verifies the same vector and records its receipt hash. |
| Sampling | Once in preflight, sort fit projection IDs as int64, choose up to 16 without replacement using NumPy `default_rng(433)`, then sort the selected IDs. Persist the IDs and their SHA-256 over contiguous little-endian int64 bytes with the source fit hash. Verify this record before every event. |
| Diagnostic scope | Run on `padt-radial`, `padt-tv-low`, `padt-tv-strong`, `padt-physics` and `padt-physics-first` at epochs 1, 5, 15 and 30. Smoke uses epochs 1 and 2. Use unaugmented fit projections in their original orientation after the epoch's optimizer updates. |
| Diagnostic math | The three component groups come from `expert.net`, `unet`, and `detail`. Verify disjoint, complete coverage of trainable parameters. Run one float32 eval forward with autocast disabled. Differentiate each active weighted term using `autograd.grad`. Treat disconnected and zero-weight terms as zero. Accumulate squares and dot products in float64. Compute group norms, relative norms, the combined gradient norm, and physical-loss cosines with Log MAE. Undefined ratios and cosines are blank in CSV. |
| Non-interference | Isolate forward buffers and restore Python, NumPy, Torch CPU and available CUDA RNG states, existing gradient buffers and per-module modes. Diagnostics never consume the training shuffle generator and do not receive the optimizer or scheduler. |
| Resume | Bind an atomic event record to the protocol, task, epoch, batch, normalization and exact epoch weights. Commit the epoch training state after its event. Replaying an uncommitted epoch replaces its event file. For missing or invalid committed events, use the corresponding retained weights if their hash matches, otherwise fail with the task and epoch. |
| Scientific selection | Existing monitor checkpoint criteria, calibration promotion, ranking, tie-breaking and assessment apply unchanged. Diagnostic values have no path into these decisions. The held-out density reader remains inaccessible. |
| Reporting | Validate unique CSV keys and 400 norm plus 320 alignment records for formal, or 200 plus 160 for smoke. Add four PNG/PDF figure families from those CSVs. Existing scientific figures and selection tables remain. Fit-only diagnostics can appear in both reports. |
| Cluster | Keep the v2 Slurm resource and environment settings. The v2.1 array is `0-6%3` and retains the same `afterok` graph. Run quota checks on the login node and preserve personal-home outputs. |

### Nine-task matrix

| Task | Weights in the order Log MAE, radial, TV, detail, mass |
|---|---|
| `radial-expert` | Existing direct radial ratio MSE |
| `matched-unet` | `[1, 0, 0, 0, 0]` |
| `padt-fixed` | `[1, 0, 0, 0, 0]` |
| `padt-adaptive` | `[1, 0, 0, 0, 0]` |
| `padt-radial` | `[1, 0.1, 0, 0, 0]` |
| `padt-tv-low` | `[1, 0.1, 0.1, 0, 0]` |
| `padt-tv-strong` | `[1, 0.1, 0.5, 0, 0]` |
| `padt-physics` | `[1, 0.1, 0.5, 0.1, 0.1]` |
| `padt-physics-first` | `[0.3, 0.5, 1.0, 0.5, 0.2]` |

The monitor keeps the lowest Log MAE, the minimum eligible physics score, and
the final epoch. The physics score is the mean of the radial-error and TV-error
ratios to the matched monitor reference. Eligibility requires Log MAE at most
1.01 times the reference, SW1 at most 1.02 times it, and correlation within 0.01.
Physics ties favor lower Log MAE then earlier epoch. Calibration applies the
same guardrails against the archived U-Net and requires both physical errors to
be nonworse and at least one to improve by 5%. Ties go to lower Log MAE, lower
SW1, higher correlation, lexicographic model ID, then earlier epoch. Assessment
evaluates only the frozen candidate and references.

### Files and revision

Added `configs/stage6_padt_v2_1.json`, `dmbench/stage6/padt_v2/gradient_diagnostics.py`,
`tests/test_stage6_padt_v2_1.py` and this runbook. Modified only the v2 integration
files `__main__.py`, `protocol.py`, `train.py`, `evaluate.py`, and `report.py`, and the
existing `scripts/submit_stage6_padt_v2.sh` and `scripts/slurm_stage6_padt_v2.sh`.
The v2.1 working tree is based on the implementation reference. Its exact
experiment source digests are recorded in `plan.json`.

## Local verification

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
export PYTHONPATH="/tmp/dm-stage5-cv-deps${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR=/tmp/dm-stage6-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
../.venv/bin/python -B -m unittest discover -s tests -v
bash -n scripts/submit_stage6_padt_v2.sh
bash -n scripts/slurm_stage6_padt_v2.sh

stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
padt_smoke=results/stage6_padt_v2_1/smoke
../.venv/bin/python -B -m dmbench.stage6.padt_v2 --version v2.1 --smoke --phase all \
  --cache "$stage5_smoke/cache" --cv "$stage5_smoke/run" \
  --phase-a results/stage6_padt_v1/smoke --out "$padt_smoke"
open "$padt_smoke/calibration/index.html"
open "$padt_smoke/assessment/index.html"
```

For previously frozen v2 outputs, use the original source revision rather than
changing the plan's source hashes. The pinned local v2 smoke resume was verified
against the original plan and report receipts.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2"
padt_repo=$PWD
padt_v2_src=$(mktemp -d /tmp/padt-v2-base.XXXXXX)
git archive a11a6b5651853ccaecbd2a8d914a056e5aad7b58 unified_darkmatter_all_redshifts \
  | tar -x -C "$padt_v2_src"
cd "$padt_v2_src/unified_darkmatter_all_redshifts"
padt_results="$padt_repo/unified_darkmatter_all_redshifts/results"
"$padt_repo/.venv/bin/python" -B -m dmbench.stage6.padt_v2 --smoke --phase all \
  --cache /tmp/dm-stage5-cv-real-5fpofmwt/cache --cv /tmp/dm-stage5-cv-real-5fpofmwt/run \
  --phase-a "$padt_results/stage6_padt_v1/smoke" --out "$padt_results/stage6_padt_v2/smoke_v2"
```

## Verified smoke results and resource budget

All 102 repository tests passed, including nine new focused tests. The real
development smoke completed nine tasks, two epochs per task, from the same row
partitions as v2. All eight original tasks matched the existing v2 CPU weights
and monitor metrics bit-for-bit. Re-entering the completed v2.1 run verified its
published reports and event hashes without recomputing events or repeating epochs.
Both reports contain 200 gradient-norm records and 160 alignment records with
unique keys. Blank cosines follow the zero-norm rule.

The shared smoke scale vector is
`[1.0, 12.045602798461914, 0.013888373970985413, 2.070326089859009, 5.003177642822266]`.
Its P4 raw references were computed on the 27 frozen fit projections, and the
normalization file records the exact fit-partition, statistics and prior hashes.
Formal scales will be calculated from the formal fit partition.
[Normalization record](results/stage6_padt_v2_1/smoke/calibration/loss_normalization.json)

The 16 smoke diagnostic row IDs were
`[0, 215, 220, 347, 422, 646, 721, 813, 818, 838, 918, 1004, 1216, 1305, 1520, 1606]`.
All five diagnostic variants used row SHA-256
`d8d956323fd9753c79187cdff6f3553e69be682f5bf927e1807f1e943baf602f`.
The verified v2.1 smoke protocol is
`150251e7e1989571b250cffa928fe50326fd44b9a5826ce272a0089f0ba5d528`.
[Plan](results/stage6_padt_v2_1/smoke/plan.json)

| Smoke example, Physics-First epoch 1, all parameters | Value |
|---|---:|
| Weighted Log MAE | 0.02937216 |
| Weighted Log MAE gradient L2 | 0.00374141 |
| Relative Log MAE gradient norm | 0.01025555 |
| TV gradient cosine with weighted Log MAE | +0.16568855 |
| Combined weighted gradient L2 | 0.28645770 |

On the single calibration halo, Physics-First epoch 2 met the thresholds.
Its radial and TV error reductions against the archived U-Net were 11.49% and
0.54%. The frozen ranking selected PADT-Fixed epoch 2 instead. On the separate
assessment halo, that checkpoint missed the correlation guardrail. The
assessment evaluated only the frozen candidate and references. These are
integration verification results.
[Calibration](results/stage6_padt_v2_1/smoke/calibration/index.html) ·
[Assessment](results/stage6_padt_v2_1/smoke/assessment/index.html)

Ten CPU diagnostic events took **12.27 seconds** total, with a **1.19-second**
median and **0.64–2.50 seconds** per event. Ordinary training and monitor
evaluation took **42.99 seconds** in the same run. Event times include reading
the diagnostic batch, gradient work and weight hashing. They exclude publishing
the event JSON. Report generation is separate. These are local CPU measurements.

The ten event files used **197 KiB**. The extra CSV, JSON, PDF and PNG outputs
across both reports used **1.60 MiB**. Formal has 20 events with the same batch
size, so reserve up to 10 MiB for diagnostic outputs and the additional selected
checkpoints over the v2 allowance. The existing **2 GiB** home quota and
filesystem-space check already includes that headroom.

The v2 planning range was 1.5–4.5 GPU-hours before queueing. Under the same
assumptions, the one additional 30-epoch fit adds 10–30 minutes, or about
**1.7–5.0 total GPU-hours before diagnostics**. Add 20 times the measured
compute-node smoke event latency to that aggregate estimate. Each affected
task has four events. For example, at the observed local CPU maximum of 2.50
seconds per event, the added diagnostic work would be 50 seconds across all
jobs. Actual L40S timings require the compute-node smoke. Bitwise replay on
CUDA remains subject to the original reflection-padding and bilinear-upsampling
backward kernels. The state and sample-order restoration are unchanged.

## Deploy from the Mac

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
kuma=kuma.hpc.epfl.ch
padt_root=/home/qili/stage6_padt_v2_1
padt_project=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_padt_v2_1
stage5_smoke=/tmp/dm-stage5-cv-real-5fpofmwt
ssh "$kuma" "mkdir -p '$padt_project' '$padt_root/inputs/phase_a' '$padt_root/inputs/smoke/phase_a'"
rsync -rt --exclude __pycache__ dmbench configs scripts tests STAGE6_PADT_V2_1.md "$kuma:$padt_project/"
rsync -rt results/stage6_padt_v1/fold0_phase_a/plan.json results/stage6_padt_v1/fold0_phase_a/phase_a \
  "$kuma:$padt_root/inputs/phase_a/"
rsync -rt --exclude '*.lock' "$stage5_smoke/cache" "$stage5_smoke/run" "$kuma:$padt_root/inputs/smoke/"
rsync -rt results/stage6_padt_v1/smoke/plan.json results/stage6_padt_v1/smoke/phase_a \
  "$kuma:$padt_root/inputs/smoke/phase_a/"
ssh "$kuma"
```

The smoke copy contains only the existing development smoke cache and its matching
Stage 5 and Phase A results. Formal execution reuses the complete Stage 5 CV
development archive and verified Phase A plan. It leaves `/work` read-only.

## Kuma smoke and formal preflight

Run on a Kuma login node.

```bash
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage6_padt_v2_1
export DM_WORK=/work/cs-433/qili/dm_screening
export DM_PYTHON="$DM_WORK/venv/bin/python"
export DM_PADT_ROOT=/home/qili/stage6_padt_v2_1
export DM_PADT_VERSION=v2.1
export DM_PADT_SMOKE=1
export DM_CACHE="$DM_PADT_ROOT/inputs/smoke/cache"
export DM_PADT_CV="$DM_PADT_ROOT/inputs/smoke/run"
export DM_PADT_PHASE_A="$DM_PADT_ROOT/inputs/smoke/phase_a"
export DM_PADT_RUN="$DM_PADT_ROOT/smoke"
cd "$DM_PROJECT"
/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size auto shome
bash scripts/submit_stage6_padt_v2.sh all
squeue --me
```

After reviewing the compute-node smoke, change the paths for formal preflight.

```bash
unset DM_PADT_SMOKE
export DM_CACHE="$DM_WORK/cache_all"
export DM_PADT_CV=/home/qili/dm_screening_stage5_cv/cv_v1
export DM_PADT_PHASE_A="$DM_PADT_ROOT/inputs/phase_a"
export DM_PADT_RUN="$DM_PADT_ROOT/fold0"
cd "$DM_PROJECT"
bash scripts/submit_stage6_padt_v2.sh preflight
squeue --me
tail -n 40 "$DM_PADT_RUN"/logs/preflight-*.log
```

After verifying the completed preflight, submit the formal graph explicitly.

```bash
bash scripts/submit_stage6_padt_v2.sh all
```

## Monitor, resume and download

```bash
squeue --me -o '%.16i %.28j %.10T %.10M %.30R'
read -r -p 'Job ID printed by submission: ' padt_job
sacct -j "$padt_job" --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
tail -n 40 "$DM_PADT_RUN"/logs/spatial-*.log
```

After the interrupted graph exits, keep the same version, deployment, environment
and run directory. Repeat the same submission to verify published receipts and
resume incomplete fits.

```bash
cd "$DM_PROJECT"
bash scripts/submit_stage6_padt_v2.sh all
```

From the Mac, use `smoke` instead of `fold0` to download the separate Kuma smoke.

```bash
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
padt_remote=/home/qili/stage6_padt_v2_1/fold0
padt_local=results/stage6_padt_v2_1/kuma_fold0
mkdir -p "$padt_local"
rsync -rt kuma.hpc.epfl.ch:"$padt_remote/plan.json" \
  kuma.hpc.epfl.ch:"$padt_remote/loss_normalization" \
  kuma.hpc.epfl.ch:"$padt_remote/calibration" \
  kuma.hpc.epfl.ch:"$padt_remote/assessment" "$padt_local/"
open "$padt_local/calibration/index.html"
open "$padt_local/assessment/index.html"
```
