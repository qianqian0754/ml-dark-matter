# Stage 5 deterministic hybrid

The current launch workflow uses all five original development folds. See [STAGE5_CV.md](STAGE5_CV.md) for formal comparison and final refitting. This document records the original Stage 5 fold-0 implementation.

Stage 5 compares a frozen E1, RF annular calibration, and three matched local refinements. It uses the original one-image, three-cross-section inference contract and the existing halo-grouped development cohort. The held-out targets are never indexed by the Stage 5 workflow.

## Audit of the existing experiments

| Source | Reuse in Stage 5 |
|---|---|
| `models.py`, `neural.py`, `transforms.py` | Unconditioned E1 input, training-only standardization, log-ratio decoding, positivity projection, paired four rotations, AdamW, cosine scheduling, BF16 checks, atomic checkpoints and halo-mean epoch scoring. The E1 fit uses the existing trainer. The refinement loop reuses the primitives because its model consumes paired frozen predictions and its loss has different targets. |
| `classical.py`, `geometry.py`, `inference.py` | RF's image-derived features, archived annular geometry and existing RF radial fusion. |
| `architectures.py`, `architecture_features.py`, `stage3.py` | E1's residual backbone, E3's saved unconditioned predictions, the spatial residual block and reflected Gaussian. E2 and E4 use metadata in their current configurations. |
| `structure_models.py`, `structure_losses.py`, `stage4.py` | Stage 4 already has high-frequency residual predictors, including a gated detail head. H2 adds a positive mixture of explicit CDM operators in linear density. It shares the existing scientific metrics, environment and verified atomic NPZ writer. |

The archived benchmark used the same RF fusion equation for the CNN and reference U-Net, using a common coefficient across all three cross sections. Both selected **zero RF weight in all five folds** under the original pixel-MAE selection rule. Their radial errors stayed at 7.507 and 7.509 pp respectively. RF alone reached 6.332 pp, with 0.077040 dex Log MAE. Archived E1 has 0.073503 dex and 7.432 pp. E3 has 0.073697 dex and 6.909 pp. These five-fold figures come from the [benchmark ensembles](results/benchmark_v1/stage_04_inference/ensembles/summary.csv), [frozen ensemble weights](results/benchmark_v1/stage_04_inference/ensembles/crossfit_weights.csv), and [Stage 3 summary](results/stage3_v1/summary.csv).

The benchmark and Stage 3 job plans, completion markers, standard predictions and cross-fit tables are the Phase A inputs. Stage 5 checks the published protocol fingerprints, cohort SHA-256, image-only configurations and exact development rows, and records the archive and marker byte hashes. Phase A reads the archives and needs no replay or base fits. Historical full-fold checkpoints exclude only their own assessment fold and cannot initialize the isolation-sensitive E1 refit. Stage 4 forecasts and checkpoints remain independent of this experiment.

## Phase A and the frozen inputs

Phase A compares the five single image-only experts, four fixed geometric blends assigning 0.75 to E1 and 0.25 to one other expert, and an equal five-way blend. The log-space ensemble has nonnegative weights that sum to one. The report includes the mean Pearson correlation of E1's signed log error with each expert's signed log error, computed per map and aggregated by halo, plus the measured blend gains. It compares H1 under the same fixed scalar grid for E1 and each blend. Selected weights and alpha from this archive analysis are exploratory because selection and assessment share development predictions. They never enter Phase B.

For H1, let `P` be the existing annular mean of linear density on the disk with 2-pixel annuli and radius strictly below 50 pixels. For cross section `k`,

```text
C_k(r) = 1 + alpha_k * (P_RF,k(r) / P_B,k(r) - 1)
B_rad,k(p) = B_k(p) * C_k(r(p))                 inside the disk
B_rad,k(p) = B_k(p)                             outside the disk
```

The factor is positive for positive experts and `alpha_k in [0,1]`. Each ring keeps its original relative pixel pattern, and its mean is a convex blend of the two experts' annular means. The all-zero vector returns the exact input bytes. For Phase B, alpha is fitted on the separate calibration group on the grid `0, .25, .5, .75, 1`. Per cross section, among candidates with improved radial MAE and no increase in Log MAE, choose the lowest Log MAE, then the lowest radial error and then the smallest alpha. Use zero if no candidate qualifies. No radial bands are fitted.

## Phase B split and fit order

| Role | Original fold or subset | Snapshot halos | Projections | Targets used for |
|---|---|---:|---:|---|
| Frozen expert fit | 2–4 | 501 | 1,503 | E1 and RF training |
| Refinement fit | 1, seeded grouped 70% | 117 | 351 | H2 fitting, normalization and standardization |
| Radial calibration | 1, seeded grouped 15% | 25 | 75 | H1 grid choice |
| Inner monitor | 1, remaining 15% | 25 | 75 | Epoch selection for all H2 variants |
| Outer assessment | 0 | 166 | 498 | Scoring after all forecasts are complete |

The fixed seed is 433 and every assignment keeps all three projections together. The base experts use no target or checkpoint selection from fold 1 or fold 0. Fit E1 for 80 epochs and take its final checkpoint. Fit RF once using its original settings. Freeze both across all three refinements. Each refinement target is paired with the forecast of those same experts, which saw none of its halo's target projections. This is a grouped split protocol with fewer effective training halos, and one outer screening fold. The full original five-fold cohort and split stay intact. Cross-snapshot halo lineage is unavailable in the original grouping.

All three variants receive the same frozen input. Run 30 epochs of the existing batch-16 AdamW settings with four paired rotations per training projection, a 30-epoch cosine schedule, and no early stopping. Report the lowest inner-monitor halo-averaged Log MAE checkpoint (earliest tie) and epoch 30. In CUDA jobs the convolutional networks use native BF16 during training. Filtering, linear mixtures, logs and loss are FP32. Inference uses FP32 network arithmetic. The network can replay an interruption from the last committed epoch, including optimizer, scheduler, RNG and the best inner-monitor weights. A forecast-write failure after epoch 30 resumes publication from the checkpoint.

## Refinement and fixed objective

Let `N` be batch size and `H = W = 100`. Outputs follow the order `(0.1, 0.3, 1.0)`. Let `x` be the native positive linear CDM tensor, shape `N×1×H×W`. Each variant receives the same six full-resolution feature channels.

- Standardized `log10(x)` and deterministic midpoint radius divided by 50.
- Local contrast `z - G₂(z)` of standardized CDM.
- Three standardized `log10(B_rad)` channels. `B_rad` can be E1 via the alpha-zero fallback. All standardization constants come from CDM in the refinement fit role.

A 3×3 stem projects the six channels to 24, followed by three existing two-convolution residual blocks with group normalization and SiLU. The result is `N×24×H×W`. For the transport variants, the operator tensor is `N×1×4×H×W` in linear density. The four entries are identity and separable Gaussian smoothing with widths 0.5, 1 and 2 pixels, unit-sum kernels truncated at four sigma, and half-sample reflection. The twelve operator logits are reshaped to `N×3×4×H×W` and softmaxed along the operator axis. Fusion and residual heads each have three output channels when present.

```text
T_k = sum_j softmax_j(operator_logits_k) * operator_j(x)
b_k = log10(B_rad,k)
t_k = log10(T_k)
g_k = sigmoid(fusion_logits_k)
d_k = 0.1 dex * tanh(residual_logits_k)
q_k = g_k * (t_k - b_k) + d_k
log10(Y_hat,k) = b_k + q_k - G_2(q_k)
```

H2-control uses only the bounded residual head. H2-transport uses only the mixture and fusion gate. H2-full uses both. All residual heads are zero initialized, initial operator weights are uniform, and fusion logits start at −12 so the positive gate starts at about 6.14 × 10⁻⁶. The small smooth initialization allows flow to both mixture heads. There is a separate exact identity path that copies the frozen linear fields byte for byte. Conversion back to linear density bounds the exponent to [−37, 37] to protect FP32 arithmetic. The adaptive filter is a destination-weighted redistribution approximation with no global mass-conservation constraint.

For each cross section, average the following raw losses across augmented views and the indicated pixels or annuli.

| Term | Definition | Raw units |
|---|---|---|
| Pixel | Mean absolute `log10(Y_hat) - log10(Y)` on the full square | dex |
| Radial | Mean over annuli of `abs(P(Y_hat - Y) / P(x))` | fractional CDM annular change |
| Structure | Mean absolute high-pass `H[log10(Y_hat) - log10(Y)]` on the full square | dex |
| Regularization | Mean absolute final log modification `log10(Y_hat) - b` | dex |

Let `s_pixel`, `s_radial`, and `s_structure` be the corresponding mean errors of the frozen input on the H2-fit data, per cross section, floored at `10⁻⁶` in their raw units. Normalize each auxiliary term by multiplying it by `s_pixel / s_aux`. Use `s_aux = s_pixel` for regularization, since the frozen input's modification is zero. The objective averages the three cross sections and uses weights `(1, 0.1, 0.1, 0.01)` on pixel, normalized radial, normalized structure and normalized regularization. The floor and residual bound are fixed engineering choices.

## Results and review

The Phase B report writes per-map and per-halo metrics, equal-halo means overall and per cross section, paired halo bootstrap intervals against E1 and H1, training and inference costs, and the existing windowed density and correction power statistics. Peak scoring uses the Stage 4 primary threshold of 0.10 dex and a 2-pixel match radius. Examples use the E1 10th, 50th and 90th Log MAE percentiles for each cross section, with scientific panels for density, signed errors, radial profiles and high-pass fields. The same examples show the four learned operator weights and fusion gate for each adaptive variant. Best and final epochs have separate score tables. Plotted gate fields replay the chosen checkpoint in FP32 on CPU.

The Slurm report phase automatically writes `results/stage5_report.pdf` after scoring. It consolidates the existing score tables and all nine matched examples, and computes CDM identity with the same evaluator on the verified outer rows. The PDF labels smoke and formal runs separately. PDF generation lives outside the frozen experiment sources and uses the existing Matplotlib environment. It can also run directly on a completed evaluation without replaying any checkpoint.

```sh
stage4_python -B -m dmbench.stage5_pdf --cache "$DM_CACHE" --run "$DM_RUN" --results "$DM_RUN/results"
```

Rerun the report phase if only PDF generation failed. The published CSVs, review record and images serve as inputs to the retry.

Phase C proposes at most one variant for manual review. The primary threshold is a 1% paired reduction in halo-averaged Log MAE relative to the frozen H2 input, with 3% shown as the ambitious target. For the secondary path, the fixed engineering guard requires at least 10% lower HF MAE, at least 0.02 higher peak F1, at least 0.03 higher structure skill, and at most 0.25% relative Log MAE degradation. These numerical secondary thresholds are screening choices without prior statistical validation. Compare the matched gain with the published Stage 3 E1 quality before promotion, since the isolated E1 fit uses fewer training halos. One outer fold gives no independent estimate for a candidate selected across variants on that same fold. If no variant qualifies, retain the strongest established image-only configuration.

Phase D requires approval. The initial implementation runs outer fold 0 only. An approved continuation would repeat the isolated role construction for the other outer folds with a fixed inner-fold rule, fit the reviewed candidate once per fold, report paired halo comparisons and five-fold variability, and disclose that fold 0 supplied promotion evidence.

The H3 interface is `diffusion_condition(image, predictor)`. It returns the original native CDM and frozen deterministic prediction. A future training target is `log10(Y) − log10(Y_hat)`. There is no diffusion training in this experiment.

## Cost and storage before launch

A formal fold-0 screen takes **one E1 fit, one RF fit and three H2 fits**. Unlike three-way inner cross-fitting, this protocol uses one base fit per expert. Archived Stage 3's L40S E1 took 337 s for 80 epochs on 2,004 projections. Stage 5 uses 1,503 projections and 30,080 optimizer steps. Allow **4–8 GPU minutes** for E1 including startup, checkpointing and forecast generation. Each H2 uses 351 projections, 1,404 views and 88 optimizer steps per epoch, totaling 2,640 steps. Allow **3–12 GPU minutes per H2** pending a measured GPU smoke. The prior RF took 1,287 s with four threads and 2,004 projections. Plan **15–30 CPU minutes** for the smaller RF fit and allow CPU time to infer 999 maps. Kuma's academic configuration reserves a GPU for these CPU tasks as well. Slurm queue time, report rendering and archive scanning are separate. [Stage 3 timing table](results/stage3_v1/costs.csv)

| Fold-0 artifact | Upper planning estimate before compression |
|---|---:|
| Frozen forecasts on 999 maps, E1 plus a distinct H1, native float64 | 457 MiB |
| Three variants, best and final on 498 maps, FP32 | 342 MiB |
| E1 and H2 training checkpoints and receipt histories | Under 15 MiB |
| RF forest | Up to about 2.6 GiB uncompressed at the tree leaf-count bound; stored with joblib DEFLATE |
| Figures, tables and transient write headroom | Reserve the rest of a **6 GiB** run budget |

The RF bound uses 1,539,072 sampled training pixels, 200 trees, at least 20 sampled pixels per leaf, and about 88 bytes per node including the three outputs. Training data and activations stay in memory. There are no full-resolution weight archives. For a later approved five-fold run under the same protocol and one promoted variant, budget four more E1, RF and H2 fits beyond this screen, roughly **28–80 GPU compute minutes and 60–120 RF CPU minutes**. Reserve about **25 GiB total headroom** for five isolated folds and trees without depending on compression. No CV script is enabled by this screening workflow.

## Kuma deployment and commands

From the Mac project root, copy only the scientific source, configuration, scripts, tests and this runbook into a separate directory.

```sh
cd "/Users/liqian/Documents/EPFL/courses/CS-433_ML/Project 2/ml-project2/unified_darkmatter_all_redshifts"
ssh kuma.hpc.epfl.ch 'mkdir -p /home/qili/ml-project2/unified_darkmatter_all_redshifts_stage5'
rsync -rt --exclude __pycache__ dmbench configs scripts tests STAGE5.md \
  kuma.hpc.epfl.ch:/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage5/
ssh kuma.hpc.epfl.ch
```

Use the verified Stage 4 environment and a new home-backed run. The original benchmark and Stage 3 paths are read-only inputs. Check the personal quota for at least 6 GiB free before creating formal outputs.

```sh
export DM_PROJECT=/home/qili/ml-project2/unified_darkmatter_all_redshifts_stage5
export DM_RUN=/home/qili/dm_screening_stage5/stage5_v1
cd "$DM_PROJECT"
source scripts/stage4_env.sh
/usr/lpp/mmfs/bin/mmlsquota -u "$USER" --block-size auto shome
/usr/lpp/mmfs/bin/mmlsquota -j cs-433 --block-size auto swork
stage4_python -B -m dmbench.stage5 plan --cache "$DM_CACHE" --out "$DM_RUN" --device cuda
bash scripts/submit_stage5.sh explore
```

For a separate real-data GPU smoke before formal screening, use a different run path with a two-epoch budget. Run each section after the preceding jobs finish successfully. The smoke command still uses only original development halos.

```sh
export DM_RUN=/home/qili/dm_screening_stage5/stage5_smoke
stage4_python -B -m dmbench.stage5 plan --cache "$DM_CACHE" --out "$DM_RUN" --device cuda --smoke
bash scripts/submit_stage5.sh e1
bash scripts/submit_stage5.sh rf

# After both experts finish.
bash scripts/submit_stage5.sh prepare

# After preparation finishes.
bash scripts/submit_stage5.sh refine

# After all three array tasks finish.
bash scripts/submit_stage5.sh report
cat "$DM_RUN/results/review.json"
```

After reviewing Phase A and the smoke, run the same phases on the formal plan, which fixes 80 E1 epochs and 30 H2 epochs.

```sh
export DM_RUN=/home/qili/dm_screening_stage5/stage5_v1
bash scripts/submit_stage5.sh e1
bash scripts/submit_stage5.sh rf

# After both experts finish.
bash scripts/submit_stage5.sh prepare

# After preparation finishes.
bash scripts/submit_stage5.sh refine

# After all three array tasks finish.
bash scripts/submit_stage5.sh report
cat "$DM_RUN/results/review.json"
```

Use `squeue --me` to check active jobs and `sacct -j JOB_ID --format=JobID,JobName,State,Elapsed,MaxRSS` for completed jobs. To resume, keep the same deployment, plan, cache and run path, then resubmit the failed phase. The refinement submission regenerates its pending index list. The run checks the frozen source hashes and cohort, and verifies each completed artifact before consumption. No Stage 4 deployment or plan needs to change.

From the Mac project root, sync the reported outputs and provenance after those phases finish.

```sh
mkdir -p results/stage5_v1/{exploratory,screening}
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5/stage5_v1/exploratory/ results/stage5_v1/exploratory/
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5/stage5_v1/results/ results/stage5_v1/screening/
rsync -rt kuma.hpc.epfl.ch:/home/qili/dm_screening_stage5/stage5_v1/plan.json results/stage5_v1/
```

To replay an image-only forecast on Kuma, pass a native `(100,100)` linear CDM `.npy` image. The output is a lossless NPZ with a three-channel `prediction` array. Change `--model e1` to `h1`, `h2-control`, `h2-transport` or `h2-full` to use the corresponding completed stage, and `--policy final` to select its last epoch.

```sh
stage4_python -B -m dmbench.stage5 predict --out "$DM_RUN" --model e1 \
  --image cdm.npy --prediction forecast.npz
```

## Files and verification

- `configs/stage5_v1.json` fixes the split, geometry-independent calibration grid, model capacity, training budget and objective.
- `dmbench/stage5/` provides the isolated CLI, cohort and provenance checks, model, checkpointed training, evaluation, figures and one-image inference.
- `scripts/slurm_stage5.sh` and `scripts/submit_stage5.sh` implement the Kuma workflow using the existing GPU environment check.
- `tests/test_stage5.py` covers single-image inference, fallback, operators, annular profiles, gradients and paired transforms, isolation, checkpoint replay, score compatibility, lossless archive publication, and simulated quota recovery.
- `STAGE5.md` records the audit, mathematics and runbook.

The local suite passed 67 tests. The separate archive smoke exercised 25 synthetic benchmark and Stage 3 completion receipts across all five folds and produced 960 exploratory trade-off records. A native-data CPU smoke used 30 development projections and ran two epochs for E1 and each H2 variant. The three refinements each committed 24 optimizer steps. The smoke produced all metric tables, 18 matched figures and a successful single-image replay for every model. The fit/forecast retry test injected a quota error, then confirmed the checkpoint stayed byte-identical during publication retry. The native smoke is a functional check with a small RF and two training epochs.

Kuma did not resolve from this session. The five-fold archived Phase A scores, the native BF16 Stage 5 smoke and the formal fold-0 screen remain pending. The historical benchmark and Stage 3 results above come from the saved reports.
