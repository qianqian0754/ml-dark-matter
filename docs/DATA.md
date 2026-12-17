# Data acquisition and frozen development cohort

The original matched CDM+baryons and SIDM+baryons BAHAMAS dataset was provided by the project instructor. Download `bahamas_matched.pkl` with an authorized Google account. Access requires Google authentication and is subject to the original sharing permissions. Request permission from the dataset owner if access is denied. An unauthenticated browser test redirected to Google sign-in. Anonymous automatic downloading has not been established and is not required. The original file is excluded from GitHub because of its size and access terms. No personal Kuma account or author machine is needed. [Original Google Drive file](https://drive.google.com/file/d/1QRngEqY3yrr5o9syF0pZfxqL9_oRHIEk/view)

Place the file at `data/bahamas_matched.pkl` or set `DATA` to the path you already have. Verification checks all **1,150,812,215 bytes** and SHA-256 `f86c16868f4b5e42e0c73c802b1f2961cf3bcf3d476f6d8c7fd2dde8ac0b735c` in place. Missing or invalid inputs cause a nonzero exit and the original file is left in place. [Archived dataset identity](../results/provenance/original-artifact-index.json)

```bash
DATA=${DATA:-data/bahamas_matched.pkl}
python scripts/download_data.py --verify-only --data "$DATA"
```

Use the supplied file in its original format. Preserve its metadata keys, row order, native little-endian float64 densities, positive linear units and channel order. The historical pickle contains 3,594 source rows. The authoritative filtered manifest records only halos with complete projection triplets, four present channels and finite positive values. Snapshot halo IDs combine redshift and match ID. Projection IDs within a group are 0, 1 and 2.

| Cohort | Snapshot halo groups | Projections |
|---|---:|---:|
| Frozen, filtered | 1,042 | 3,126 |
| Development | 834 | 2,502 |
| Locked internal holdout | 208 | 624 |

Order snapshot halos by CDM mass and group ID, divide the ordered population into 208 mass blocks, and use NumPy’s generator at seed 433 to sample one test group per block. Reuse the generator to permute the five development fold labels within each next block of five development halos. The outer-fold projection counts are 498, 501, 501, 501 and 501. Development counts by redshift are 219/657 at z=0, 203/609 at 0.125, 204/612 at 0.25 and 208/624 at 0.375 (halos/projections). Metadata are used for splitting, provenance and evaluation. Each model receives one supplied CDM map and features derived from that map and its coordinate grid.

The order is `CDM+baryons`, `SIDM0.1+baryons`, `SIDM0.3+baryons` and `SIDM1+baryons`. The pickle stores a metadata dictionary and a `(3594, 4, 100, 100)` little-endian float64 density array. Densities use the supplied native units. The preparation command runs the raw file verifier and separately checks the development-only payload digest below.

## Development-only preparation

```bash
python run.py prepare-data --data "$DATA" --out work/prepared
python run.py verify-data --cache work/prepared
python run.py eda --cache work/prepared --out work/eda
```

The authoritative manifest determines the original ordering and the frozen cohort. Preparation reproduces the assignments from mass and seed, checks pickle channel names and row metadata against the manifest, validates development masks and development density values, and checks the native development density digest `73ce50b484e234530d8192757888c3570650df8f54441552d4b55456ad9f6c66`. The targeted reader uses the original NumPy pickle format and maps the byte payload without materializing the full density tensor. Whole-file hashing checks raw bytes as a stream. Scientific preparation and copying access only the verified development density rows. The historical positivity check for held-out and excluded rows is represented by the frozen manifest.

| File in `work/prepared/` | Contents |
|---|---|
| `maps.npy` | Float64 array of shape `(3126, 4, 100, 100)`; development densities at original cache positions, sparse unwritten slots for locked rows |
| `cohort.npz` | Frozen source row IDs, halo and match IDs, projection, redshift, mass and fold; fold −1 identifies the locked metadata |
| `manifest.csv`, `cohort.json` | Readable row mapping, channel order, sizes and development digest |
| `completion.json` | Integrity receipt with source and content identifiers |

The development reader rejects locked positions before any density access. The new EDA uses the 2,502 development projections and saves counts, log-density histograms, relative changes, matched maps, the CDM mass proxy and population radial and central responses. Positivity and dynamic range motivate log density, multiple matched projections motivate halo grouping, and the radial and central response ranges motivate explicit radial structure. A separate high-frequency correction lets the architecture represent radial change and local detail independently. [Scientific reference](METHODS.md)
