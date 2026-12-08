# Stage 4 quota recovery

Kuma's shared `/work/cs-433` fileset reached its 1 TiB hard limit. The cluster reported about 5.4 GiB charged against a 100 GiB hard limit on `/home/qili` during the audit. The recovery run uses backed-up `/home`. It still reads the original cohort, dataset-derived maps and baseline archives at their frozen locations. SCITAS documents the [home filesystem](https://scitas-doc.epfl.ch/storage/home_fs/) and the [scratch purge policy](https://scitas-doc.epfl.ch/storage/scratch_fs/).

## What the pipelines need

| Artifact | Consumers and provenance | Storage action |
|---|---|---|
| `cache_all/cohort.npz`, `cohort.json`, `maps.npy` and split metadata | Plans and loaders bind the original split to the cohort NPZ's **file SHA-256**. Maps are memory-mapped. The source checksum identifies the dataset. | Keep all files byte-identical. |
| `improvement_v1` validation checkpoints, their `validation.json` files and training states | Benchmark fold-0 reuse checks the checkpoint and report byte hashes, configuration and exact rows. Diagnostics can replay the selected checkpoint. Screening prediction NPZs are already compressed. | Retain all checkpoints and reports. The optimizer excludes this tree and all test predictions. |
| Benchmark and Stage 3 completed job `predictions.npz`, `per_map.csv`, `complete.json` | Aggregation, oracles, TTA, ensemble and Stage 4 preflight read these archives. Stage 3 and Stage 4 verify plans, receipts and validation row order. No prediction-container byte hash is checked on these paths. Stage 3 TTA checks the **checkpoint** hash. | Repack eligible NPZ containers in place. Keep every member, including TTA forecasts and Stage 3 component arrays. Leave CSVs, receipts, reports and checkpoints in place. |
| Stage 4 published log, structure and epoch-80 predictions | Promotion reads completion metrics. The report reads the predictions and records each scored policy's **prediction-container SHA-256**. The smoke receipts and files gate formal phases. | Repack completed development archives only before a policy has a scoring receipt. The optimizer locks each job and scoring policy during replacement. Keep published smoke files and all scored archives. |
| Stage 4 `training/latest.pt`, best checkpoint, scheduled structure snapshots and history | `latest.pt` holds weights, optimizer, scheduler, all saved RNG state, progress and exact train/validation IDs. The best checkpoint and snapshots rebuild forecasts and support checkpoint re-selection at 80 epochs. | Keep byte-identical. The existing resume logic is used as written. |
| Stage 4 preflight and scoring tables, published figures and report | Aggregation uses the preflight per-map metrics and spectra. Case plots replay original archived forecasts. Provenance and decisions support review. | Retain the data and their receipts. |

The source transition leaves `plan.json` and its protocol ID intact. `configs/stage4_storage_v1.json` pins the exact old and new source digests for the known Stage 4 protocol. The explicit authorization writes a separate `storage_revision.json` receipt. Stage 4 checks the old plan fingerprint and cohort, then accepts only the two listed source changes with every other frozen hash matching. Existing checkpoint configuration identities are unchanged. The revised storage receipt is also included in new aggregate provenance.

New forecasts use standard ZIP DEFLATE NPZ. The writer reads back each array and compares exact dtype, shape and bytes before rename. The completed job directory is published after all selected forecasts and its completion receipt have been written. For old archives, the optimizer streams every NPY member without re-encoding it. It checks validation row order and verifies the original and compressed member sizes and SHA-256 hashes before atomic replacement. Dry runs compress to a counting sink, and apply runs report before/after byte counts, actual savings and archive SHA-256 hashes. Invalid, changing, or quota-blocked files keep their original contents.

## Verified recovery points and capacity

The twelve saved `latest.pt` files load with the original 80-epoch scheduler, 2,004 training projections and 498 validation projections. B0 has a completed 30-epoch result. F1a–c, F2a–c and F3a saved epoch 30, so a retry publishes the forecasts without optimizer steps. F3b and F5a–c saved epoch 14 and resume at epoch 15.

A fold-0 full prediction archive has about 114 MiB of uncompressed data per policy. Sampling real archives gave about 6% DEFLATE savings for the reference and B0 and about 22% for the sampled E4 archive. The utility can estimate the exact savings for the files selected on Kuma. Allow room for one full compressed temporary archive when optimizing in place.

| Remaining phase | Maximum new forecasts | Budget without relying on compression |
|---|---:|---:|
| Finish screening, excluding completed B0 | 11 jobs × up to 2 policies | 2.5 GiB |
| Resume fold 0 to epoch 80 | B0 plus up to 4 candidates × 3 policies | 1.8 GiB including additional checkpoints |
| Finish five-fold CV | B0 plus up to 3 finalists × 4 remaining folds × 3 policies | 5.6 GiB including checkpoints |
| Scoring, report and temporary workspace | Up to 63 scored model/fold/policy sets | About 1 GiB |
| Optional seed 434 check | 2 models × 2 folds × 3 policies | About 1.6 GiB |

Reserve **15 GiB of headroom after copying the current run**. The upper estimate includes the optional seed check. Check both filesets directly.

~~~sh
/usr/lpp/mmfs/bin/mmlsquota -u qili --block-size auto shome
/usr/lpp/mmfs/bin/mmlsquota -j cs-433 --block-size auto swork
~~~

## Deployment and verified copy

The dedicated deployment and run paths are below. These are one-time setup commands for reproducing the copy. For a prepared run, go straight to verification and resume.

On Kuma, with all Stage 4 jobs quiescent, create the separate code backing and make a checksum-verified copy of the existing run.

~~~sh
set -euo pipefail
test -z "$(squeue --me --noheader --format='%j' | awk '/^dm-stage4-/')"
stage4_original=/work/cs-433/qili/dm_screening/stage4_v1
stage4_recovery=/home/qili/dm_screening_stage4
stage4_deploy=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4_storage_v1
test ! -e "$stage4_deploy"
test ! -e "$stage4_recovery/stage4_v1"
test -z "$(find "$stage4_original" -type l -print -quit)"
cp -a /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4 "$stage4_deploy"
mkdir -p "$stage4_recovery"
(cd "$stage4_original" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) \
  > "$stage4_recovery/work-run.sha256"
rsync -rt --checksum "$stage4_original/" "$stage4_recovery/stage4_v1/"
(cd "$stage4_recovery/stage4_v1" && sha256sum --quiet -c ../work-run.sha256)
~~~

From the Mac project checkout, transfer the storage patch to the separate deployment.

~~~sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
rsync -rt --relative \
  dmbench/stage4.py dmbench/npz_storage.py configs/stage4_storage_v1.json \
  scripts/optimize_npz.py tests/test_npz_storage.py STAGE4_STORAGE.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4_storage_v1/
~~~

On Kuma, set the recovered deployment and run in every shell. Keep the original data and benchmark environment paths supplied by `stage4_env.sh`.

~~~sh
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4_storage_v1
export DM_RUN=/home/qili/dm_screening_stage4/stage4_v1
cd "$DM_PROJECT"
source scripts/stage4_env.sh
stage4_python -B scripts/optimize_npz.py authorize-stage4 --run "$DM_RUN"
cmp /work/cs-433/qili/dm_screening/stage4_v1/plan.json "$DM_RUN/plan.json"
stage4_python -B scripts/optimize_npz.py archives --work /work/cs-433/qili/dm_screening \
  --stage4-run "$DM_RUN" --scope stage4_v1 --dry-run
stage4_python -B scripts/optimize_npz.py archives --work /work/cs-433/qili/dm_screening \
  --stage4-run "$DM_RUN" --scope stage4_v1 --apply \
  | tee /home/qili/dm_screening_stage4/stage4-compression.jsonl
~~~

The original full-run manifest verifies the copy **before** recompression. After recompression, retain it with the JSONL old/new hashes. The recompression changes ZIP container bytes, which accounts for the expected hash differences in those copied NPZs.

## Original storage cleanup

One verified orphan uses about 158 MiB. It is the partial output directory under the cancelled verification job 5237795, outside the official Stage 4 run. The command below makes a verified backup before removing that exact incomplete staging directory. The cancelled run's original plan and logs stay available.

~~~sh
set -euo pipefail
orphan=/work/cs-433/qili/dm_screening/stage4_v1_verification_5237795/.stage4-n8zain06
backup=/home/qili/dm_screening_stage4/orphan-preflight-5237795
test -d "$orphan"
test ! -e "$orphan/output/complete.json"
test ! -e "$backup"
sacct -X -n -P -j 5237795 --format=State | grep -q '^CANCELLED'
mkdir -p "$backup/data"
(cd "$orphan" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$backup/files.sha256"
rsync -rt --checksum "$orphan/" "$backup/data/"
(cd "$backup/data" && sha256sum --quiet -c "$backup/files.sha256")
rm -r -- "$orphan"
~~~

For the published benchmark and Stage 3 outputs, estimate savings first. A full dry run performs a complete compression pass, so use a compute allocation for a full sweep. Run the apply command only when the fileset has enough headroom for one temporary compressed archive and the affected jobs are quiescent. The optimizer stops on the first apply error and the failed archive retains its original contents.

~~~sh
set -o pipefail
cd /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4_storage_v1
source scripts/stage4_env.sh
stage4_python -B scripts/optimize_npz.py archives --work /work/cs-433/qili/dm_screening \
  --scope benchmark_v1 --scope stage3_v1 --dry-run --limit 3
stage4_python -B scripts/optimize_npz.py archives --work /work/cs-433/qili/dm_screening \
  --scope benchmark_v1 --scope stage3_v1 --apply \
  | tee /home/qili/dm_screening_stage4/historical-compression.jsonl
~~~

The phase directories in `/home` remain the recommended way to finish Stage 4 even if other users fill the shared `/work` fileset again.

## Verify and resume

~~~sh
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage4_storage_v1
export DM_RUN=/home/qili/dm_screening_stage4/stage4_v1
cd "$DM_PROJECT"
source scripts/stage4_env.sh
stage4_python -B run.py stage4-pending --cache "$DM_CACHE" --out "$DM_RUN" --stage screen
bash scripts/submit_stage4.sh screen
~~~

The pending list for this failure is indices 0–10 of the candidate array. The completed B0 is reused. Submissions keep the existing four-task concurrency and skip completed jobs. After screening finishes, use the promotion, resume and CV sequence in [STAGE4.md](STAGE4.md) with the same two exported paths. On the Mac, sync the recovered final report with:

~~~sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage4/stage4_v1/results/ results/stage4_v1/
~~~
