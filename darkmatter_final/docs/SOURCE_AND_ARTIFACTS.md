# Scientific sources and artifact retrieval

The final interface was implemented from reviewed Git revision `763cfdd0e5fc3d2271350d5cec81c900b35e2c0c`. The prior reviewed scientific inventory is at `6801d100bcd081fbc484ece79a2c8556dd6fee22`. The earlier formal forecast source is pinned at `5146dd3633e385195d82244cfff178dd827f20fa`. The standalone package includes the scientific operations needed for new fits. Optional historical replay verifies original source-hash, split, archive and checkpoint bindings using the unchanged sibling research tree. [Reviewed inventory](../../darkmatter_finalization/FINAL_RESULTS_INVENTORY.md) · [Historical retention manifest](../../darkmatter_finalization/CODE_RETENTION_MANIFEST.md)

## Source mapping

The original paths below are relative to `unified_darkmatter_all_redshifts/dmbench/`. The final paths are relative to `darkmatter_final/`.

| Final implementation | Original scientific source |
|---|---|
| `data/dataset.py`, `data/splits.py` | `data.py` cohort/rotation, `io.py` channel schema and original NumPy pickle, `stage6/padt_v2/protocol.py` development guards. Preparation uses the authoritative manifest for rows outside development. |
| `data/geometry.py`, `data/preprocessing.py` | `geometry.py`, `transforms.py`, `stage5/experiment.py` native radial geometry, `stage6/padt/architectures.py` Gaussian |
| `models/{identity,simple_function,random_forest}.py`, `training/classical.py` | `classical.py` analytical fit, forest fit/features and inference, `transforms.py` log transforms, `neural.py` positive projection |
| `models/unet.py`, `models/padt.py` | `models.py` U-Net, `stage6/padt/{model,architectures}.py` radial expert, spatial/detail blocks, annular projection, feature order and transfer bindings |
| `training/{losses,neural,monitor,checkpoints,inference,workflow}.py` | `stage6/padt/{physics,protocol}.py`, `stage6/padt_v2/{train,selection}.py`, `stage6/final_cv/{protocol,workflow}.py` fit statistics, optimizer, training/reference objectives, monitor evaluation, selection, transfer and inference |
| `evaluation/{metrics,aggregation,statistics}.py` | `final_benchmark/{metrics,evaluate}.py`, `stage6/final_cv/report.py` and `stage5/experiment.py` original metrics, halo reduction, physical summaries and bootstrap |
| `experiments/{benchmark,padt_ablation}.py`, `configs/` | `final_benchmark/` benchmark definitions, `stage6/final_cv/` frozen PADT plan, settings, predictions and paired outputs; final CV orchestration over newly fitted models |
| `artifacts/historical_replay.py` | `final_benchmark/archives.py` original byte and source provenance checks, `benchmark.py` historical job reader, `stage4_preflight.py` source-plan validation |
| `io.py`, `artifacts/provenance.py` | `stage4.py` atomic directory publication, `npz_storage.py` atomic NPZ, `pipeline.py` fingerprints and `io.py` hashing |
| `analysis/`, `paper_results/` | Development-only EDA and publication over the frozen metrics, original CDM-only sample selection and verified archive tables |

Some original plans fingerprint transitive files from Stages 4, 5 and 6. Retain the complete original research checkout for archive replay. The standalone training, inference, evaluation and EDA paths use the code in `darkmatter_final/`.

## Authorized dataset and pretrained artifacts

The matched raw pickle requires lab/course access. Request `bahamas_matched.pkl` from the authorized custodian and follow [Data acquisition](DATA.md). The [artifact index](PRETRAINED_ARTIFACTS.json) records the original dataset identifier and archive checksum, the five fold-specific checkpoint paths for each of U-Net, PADT-Net and the radial expert, each selected epoch, fit statistics, and five RF and Simple Function forecast/coefficient records. File sizes and SHA-256 digests are recorded per file. These weights and the large forecast arrays are supplied through the existing authorized project artifact store. The historical RF release contains predictions and fit provenance. To obtain a fitted forest estimator, use the standalone CPU fitting command.

The archive locator expects the following layout.

| Root | Binding and content |
|---|---|
| `local_formal/` | Score bundle and `completion.json` pinned to SHA-256 `185b3efc0f74a27e504f806820c960bcfaf43ab46f964b03caf6aa55903a905f` |
| `local_inputs/` | Mirror of authorized absolute-origin paths, represented as relative paths under the mirror |
| `final_cv` | Original `stage6_final_cv_v1` plan, training, forecasts, reports and `foldN/statistics/fit.json` |
| `legacy_fold0` | Fold-0 legacy run specified by the Final CV plan; selected weights used by the original fold-0 protocol |
| `benchmark_v1` | Historical RF and Simple Function job receipts, prediction archives and coefficient records |
| `cache_all` | Development-only historical cache and the cohort metadata; take development map bytes from the development-only mirror |
| `stage5_cv` | Verified historical baseline provenance referenced by the Final CV plan |

Use the current verified local mirror if available. Otherwise request the existing `local_inputs` and `local_formal` development bundles from the project custodian. Preserve the nested path structure. If recovering individual files, resolve the role aliases above from `plan.json` and use the checked transfer ledger and receipt SHA list in `results/dm_final_benchmark_v1/local_execution/` under the research checkout. Obtain this ledger with the authorized development bundle if it is missing locally. The full original cache contains locked density values, so use the existing development-only mirror or prepare raw development data as documented. Copying the reference results and prediction files requires sufficient local disk. The checkout itself only supplies the code and the frozen verification rules. [Documented source inventory](../../darkmatter_finalization/FINAL_RESULTS_INVENTORY.md) · [Original benchmark specification](../../unified_darkmatter_all_redshifts/DM_FINAL_BENCHMARK.md)

From `darkmatter_final/`, after installing dependencies and obtaining the mirrored bundles:

```bash
export DM_ARCHIVE_ROOT=/path/to/authorized/local_inputs
export DM_REFERENCE=/path/to/authorized/local_formal
bash scripts/reproduce_development.sh
python run.py replay --archive-root "$DM_ARCHIVE_ROOT" --reference "$DM_REFERENCE" \
  --model padt-radial --fold 0 --limit 3
```

`benchmark`, `padt-ablation` and `replay` also allow explicit `--final-cv`, `--cv`, `--historical` and `--cache` roots when the mirrored layout cannot be inferred. Each reference still has to match its original scientific and provenance checks.
