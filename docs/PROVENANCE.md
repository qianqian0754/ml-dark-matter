# Scientific provenance and release audit

The original research worktree and submission start commit are both `3efbb0252f4dc86db4a1e7ba8f3eeace7132ee2b`. The annotated `scientific-freeze-v1` tag resolves to that commit. The research branch, the tag, and the local research artifact archive preserve the original source and execution history. The release uses the `final-submission` branch.

| Release evidence | Original location relative to the research checkout |
|---|---|
| [Development paper](../results/development/) | `darkmatter_final/paper_ready_approved/` |
| [Held-out paper](../results/heldout/) | `darkmatter_final/results/formal-heldout-publication/` |
| [Neural members](../pretrained/neural-members/) | `darkmatter_final/results/heldout-members-final/` |
| [Analytical coefficients](../pretrained/analytical-members/) | `darkmatter_final/results/analytical/members/fold0` through `fold4` |
| [RF score evidence](../results/provenance/rf/) | `darkmatter_final/results/rf-numerical-5352603/` |
| [Frozen split](../data/frozen_split.npz) | `darkmatter_final/data/frozen_split.npz` |

The frozen split SHA-256 is `642d83caa965cfd32cc74a917c954d6341d4e1ed83deec2a1e1c56127ff8083c`. The split is independently reconstructed from the recorded groups, masses and seed. The [relocation index](../results/provenance/relocation.json) records original bytes and source paths. Original receipts and relative references are preserved. Two small pages under [results/docs](../results/docs/) route links from the original development evidence to the release documentation.

## Source changes

The root CLI, settings, split, tests and documentation sit at the repository root. The Python modules share the `cdm_sidm` namespace, which keeps the relative imports stable and gives the scientific I/O module a name distinct from the standard library's `io`. This layout is independent of the checkout name. The release removes historical replay, additive-baseline fitting, author-selection machinery, private cluster job scripts, and the old research project and report-draft trees. The original archive retains those workflows.

The approved analytical fit was integrated from `darkmatter_final/experiments/analytical.py` and `models/simple_logratio.py`. The fit target, optimizer, coefficients and annular predictor retain the original operations. Scientific model bodies, primary metric definitions and bootstrap operations retain their original hashes. The code also migrates the original correction-only boundary metric from `dmbench/stage6/padt/physics.py` and uses the shared central response for the ablation reduction. The [source comparison](../results/provenance/source-files.json) records changed source hashes and purposes. New receipts describe the submission implementation. The receipts shipped from formal experiments retain their original identities.

Development evaluation uses one outer-fold member per row. Internal held-out evaluation has five decoded members per fitted method. Previous exploratory work exposed held-out targets, and cross-snapshot halo lineage is unknown. The frozen estimates and the paired snapshot-halo bootstrap describe these specific cohorts and fitted seeds.

## Historical equivalence test

Run this command from the archived research checkout with its recorded development bundles and prepared data. The test suite there imports the original experiment package and compares source histories, algorithms and data. The submission suite operates independently.

```bash
python -B -m unittest darkmatter_final.tests.test_equivalence -v
```

## Course code-submission requirements

The local Fall 2026 Project 2 description was reviewed in full. Its SHA-256 is `531d9a003aba30e76d08ff9d33d66dc4a173c4c873e7688d9bd1c2a65cf5e856`.

| Requirement | Submission evidence |
|---|---|
| Complete, executable Python and clear repository documentation | [Primary CLI](../run.py), [README](../README.md) and [installation and reproduction guide](REPRODUCIBILITY.md) |
| Data preparation, feature generation, model training and cross-validation | [Data guide](DATA.md), [methods and source map](METHODS.md), [development script](../scripts/reproduce_development.sh), and [frozen configuration](../configs/benchmark.json) |
| Reproducible evaluation and meaningful baselines | [Five-method benchmark](../results/development/development/main/table1_benchmark.csv), [ablations](../results/development/development/appendix/ablation_comparison_tables.csv), and [held-out evidence](../results/heldout/heldout/main/table1_benchmark.csv) |
| Pretrained models where possible, with code to produce them | [Neural and analytical members](../pretrained/README.md), [classical training](../cdm_sidm/training/classical.py) and [grouped fitting workflow](../cdm_sidm/training/workflow.py) |
| Acquisition instructions for large data and attribution of libraries, models and datasets | [Data access](DATA.md) and [references and acknowledgements](../README.md#references-and-acknowledgements) |
| GitHub link to the exact final commit | The submission worktree is ready for author review. The authors can use the `/tree/<final-commit-sha>` URL after reviewing, committing and publishing the authorized files. |

The required report, ethics section and AI-use appendix are handled by the authors in the separate report submission.

## Verification scope

The local CPU environment used Python 3.12.11, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, joblib 1.6.0, PyTorch 2.15.0 and Matplotlib 3.11.2. The existing scientific dependencies were reused read-only. `pip install --dry-run --no-index -r requirements.txt` confirmed that the local versions meet the supported ranges. A clean network installation and CUDA training were outside this verification.

| Verification | Outcome |
|---|---|
| `python run.py --help`, `inspect` and `verify-release` | Five registry entries, parameter and checkpoint checks, verified SHA-256 for 249 preserved files and recomputed RF tolerance checks on all five development fold score arrays and the pooled cohort |
| `python -B -m unittest discover -s tests -v` | Twelve passed in the isolated submission copy, including scientific invariants, receipt checks, and end-to-end synthetic workflows |
| Compile every Python file, Pyflakes, and `bash -n scripts/reproduce_development.sh` | Passed |
| Development smoke via `prepare-data`, `cross-validate`, `evaluate`, `eda`, `fit`, `infer`, `padt-ablation` and `publish-development` | Passed in arbitrary-path copies. The full ablation design ran in a one-fold synthetic fixture |
| Held-out CLI from manifest preparation through `publish-heldout --synthetic` | Passed. CDM extraction, inference, freeze, authorization, scoring and publication ran as separate commands. The raw fixture was unavailable at its original path during inference |
| Real-data `prepare-data` and `verify-data` | Passed for 2,502 development projections. The native development payload matches the frozen hash |
| Real-data `infer --pretrained --limit 3` | Exact equality on three outer projections in each of five folds. Simple Function matched the archived forecast array. U-Net and PADT-Net matched the original predictor on the same data and checkpoints |
| Historical `python -B -m unittest darkmatter_final.tests.test_equivalence -v` | Five passed on the research side, including cohort, preprocessing, neural, RF feature and evaluation equivalence |
| Git eligibility, internal Markdown links, dataset/artifact exclusions and file sizes | Passed. All ten checkpoints and the split are eligible for tracking. The largest intended file is 5,175,808 bytes and contains published development projection scores |

Local RF forecasts with the recovered estimators and formal held-out scoring were not rerun. Dataset and RF reviewer access remain dependent on the hosting lab or an authorized custodian. The published checksums attest to the original results and the small packaged artifacts.
