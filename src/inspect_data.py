
import pickle
import numpy as np
from pathlib import Path

DATA_PATH = Path("data/bahamas_matched.pkl")

print("Loading dataset...", flush=True)

# Only unpickle files from trusted sources.
with DATA_PATH.open("rb") as f:
    meta, data = pickle.load(f)

print("\n=== METADATA ===")
print("Metadata type:", type(meta))

if isinstance(meta, dict):
    for key, value in meta.items():
        print(f"\nKey: {key}")
        print("Type:", type(value))

        if hasattr(value, "shape"):
            print("Shape:", value.shape)

        print("Value preview:", str(value)[:300])

print("\n=== DATA ===")
print("Data type:", type(data))

if isinstance(data, np.ndarray):
    print("Shape:", data.shape)
    print("Dtype:", data.dtype)
    print("Array size (GiB):", round(data.nbytes / 1024**3, 3))
else:
    print("Data structure:", str(type(data)))

mask = meta["mask"]

valid = mask[:, 0] & mask[:, 1]

print("Valid CDM-SIDM0.1 pairs:", valid.sum())

print("\nInspection complete.")


import matplotlib.pyplot as plt
from pathlib import Path

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# First valid CDM-SIDM0.1 pair
i = np.flatnonzero(valid)[0]

cdm = data[i, 0]
sidm = data[i, 1]

print("Sample index:", i)
print("Match ID:", meta["match_id"][i])
print("Redshift:", meta["redshift"][i])
print("Projection:", meta["projection"][i])

print("CDM range:", np.nanmin(cdm), np.nanmax(cdm))
print("SIDM range:", np.nanmin(sidm), np.nanmax(sidm))

# Log transformation for visualization only
# The floor is provisional, not a training choice.
positive = np.concatenate([
    cdm[cdm > 0],
    sidm[sidm > 0]
])

if not (np.isfinite(cdm).all() and np.isfinite(sidm).all()):
    raise ValueError("Non-finite values in selected pair")

if positive.size == 0:
    raise ValueError("No positive pixel values")

floor = max(
    np.percentile(positive, 1),
    np.finfo(float).tiny
)

log_cdm = np.log10(np.maximum(cdm, floor))
log_sidm = np.log10(np.maximum(sidm, floor))
difference = log_sidm - log_cdm

vmin = min(log_cdm.min(), log_sidm.min())
vmax = max(log_cdm.max(), log_sidm.max())
limit = np.max(np.abs(difference))

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

im0 = axes[0].imshow(
    log_cdm, cmap="viridis",
    vmin=vmin, vmax=vmax
)
axes[0].set_title("CDM")

axes[1].imshow(
    log_sidm, cmap="viridis",
    vmin=vmin, vmax=vmax
)
axes[1].set_title("SIDM0.1")

im2 = axes[2].imshow(
    difference, cmap="coolwarm",
    vmin=-limit, vmax=limit
)
axes[2].set_title("SIDM0.1 - CDM")

for ax in axes:
    ax.axis("off")

fig.colorbar(im0, ax=axes[:2], shrink=0.7)
fig.colorbar(im2, ax=axes[2], shrink=0.7)

plt.savefig(
    output_dir / "first_pair.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

print("Saved: outputs/first_pair.png")


