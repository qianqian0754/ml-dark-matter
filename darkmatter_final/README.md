# CDM-to-SIDM density transformation

Predict all three SIDM density maps from one CDM projection. The development benchmark covers 834 snapshot halos and 2,502 projections in five frozen outer folds. Identity, Simple Function, Random Forest, U-Net and PADT-Net form the main benchmark. The component and loss investigations use the same PADT implementation with the original configuration for each experiment.

The primary results entry point is [the development report](results/report/index.html). It includes the five-metric comparison, paired intervals, per-cross-section and per-redshift tables, representative predictions and the PADT investigations. The [paper technical reference](results/report/PAPER_TECHNICAL_REFERENCE.md) and [figure inventory](results/report/FIGURE_INVENTORY.md) link the corresponding tables and figures.

## Set up

Use Python 3.11 or later with the scientific dependencies, from the repository root. The sibling research checkout contains the pinned implementation of the core data transforms, models, training losses and metrics. The final package owns model bindings, scoped data handling, fitting and inference entry points, archive assembly, result tables, graphics and publication. [Source and archive requirements](docs/SOURCE_AND_ARTIFACTS.md)

```bash
python -m pip install -r darkmatter_final/requirements.txt
python darkmatter_final/run.py --help
```

The default input is the verified local research mirror described in the archive guide. The CLI accepts `--archive-root`, `--reference`, `--cache`, `--final-cv`, `--cv` and `--historical` for an alternate verified layout. Put these options before the command. All output locations must be separate from the inputs. Existing publications are checked and reused if their inputs and checksums match.

## Reproduce the development publication

```bash
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
python -B darkmatter_final/run.py verify-data
python -B darkmatter_final/run.py inspect
python -B darkmatter_final/run.py benchmark
python -B darkmatter_final/run.py padt-ablation
python -B darkmatter_final/run.py figures
python -B darkmatter_final/run.py report
open darkmatter_final/results/report/index.html
```

The benchmark carries forward the exact CSV values for Identity, RF, U-Net and PADT-Net and scores the existing Simple Function arrays. The code also checks all reference receipts and positive native-density predictions. CC-MAE is a joint cross-section metric and appears in overall, fold and redshift tables. Per-cross-section tables report the other four primary errors, with single-channel central response errors in a separate physical table. Published outputs are development cross-validation results. The full-width LaTeX table uses the `booktabs` package.

## Prepare data, bind fits and replay checkpoints

`prepare-data` copies only verified development density rows from the authoritative preprocessed cache. It preserves the original metadata and row positions. The held-out positions in the new cache contain sparse unwritten regions. The development reader rejects them before map access. This workflow starts from the prepared cache.

```bash
smoke_dir=$(mktemp -d)
python -B darkmatter_final/run.py prepare-data --out "$smoke_dir/cache"
python -B darkmatter_final/run.py --cache "$smoke_dir/cache" verify-data
python -B darkmatter_final/run.py fit --model identity --fold 0 --out "$smoke_dir/identity"
python -B darkmatter_final/run.py fit --model simple_function --fold 0 --out "$smoke_dir/simple"
python -B darkmatter_final/run.py infer --model rf --fold 0 --limit 3
python -B darkmatter_final/run.py infer --model matched-unet --fold 0 --limit 3 --replay
python -B darkmatter_final/run.py infer --model padt-radial --fold 0 --limit 3 --replay --out "$smoke_dir/padt"
```

The three-record limit is for checking the execution path. Omit it for the full outer fold. By default `infer` uses the verified saved forecasts. A neural replay loads the selected epoch-30 checkpoint with the corresponding fit statistics and predicts from CDM only. An archived RF forecast is available for each outer fold. A newly fitted compatible estimator can be supplied with `infer --model rf --fit-dir <dir>`.

`fit` registers parameter-free Identity or the existing Simple Function coefficient set. For `--model rf` it uses the original CPU forest fit on the four non-outer development folds and saves the fitted estimator and transform. For `--model matched-unet` and `--model padt-radial` it uses the original 30-epoch training loop, fold-specific fit/monitor roles and preserved preprocessing artifacts. Formal neural fitting requires CUDA BF16. PADT fitting uses the verified pretrained radial checkpoint and transfer receipt. The small receipt payload may need to be retrieved from the authoritative archive for a future fit. The development benchmark and checkpoint replay rely on the existing weights. [Artifact requirements for fitting](docs/SOURCE_AND_ARTIFACTS.md#optional-future-development-fitting)

## Verification

```bash
python -B -m unittest discover -s darkmatter_final/tests -v
(
  cd unified_darkmatter_all_redshifts
  python -B -m unittest discover -s tests -v
)
```

The verification exercises complete halo triplets, archived density replay, fit statistics, strict neural checkpoint loading, metric equivalence and full-precision table reuse. RF estimator objects are absent from the original benchmark. Its verification uses source forecast replay checks and a deterministic feature/decoding fixture. Original outputs and large local result artifacts remain outside Git. The internal held-out protocol is recorded separately for a future release. Historical exploratory target exposure and the earlier redshift-zero overlap are documented in the results report.
