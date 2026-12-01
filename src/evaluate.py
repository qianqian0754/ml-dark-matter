"""Shared float64 metrics on original stored maps."""

from collections import defaultdict

import numpy as np

from src.audit_data import radial_geometry
from src.preprocessing import checked_log10, require_training_rows
from src.split_data import MASS_FIELD

PRIMARY = "log10_mae"
METRICS = (
    PRIMARY, "log10_rmse", "raw_mae", "raw_rmse", "signed_bias",
    "radial_profile_mae", "central_log10_mae", "central_signed_annular_error",
)
DEFINITIONS = {
    "log10_mae": "Mean of abs(log10(prediction) - log10(target)), in dex",
    "log10_rmse": "Root mean square of the log10 pixel differences, in dex",
    "raw_mae": "Mean absolute pixel difference in stored values",
    "raw_rmse": "Root mean square pixel difference in stored values",
    "signed_bias": "Mean signed prediction minus target in stored values",
    "radial_profile_mae": "Mean absolute difference of annular mean stored values, equal annulus weights",
    "central_log10_mae": "Log10 MAE over pixels at radius < 2 pixels, in dex",
    "central_signed_annular_error": "Mean signed prediction minus target at radius < 2 pixels, in stored values",
}


def group_key(row):
    return row["redshift"], row["match_id"]


def training_mass_boundaries(rows):
    require_training_rows(rows)
    masses = {}
    for row in rows:
        mass = row[MASS_FIELD]
        if not np.isfinite(mass) or masses.setdefault(group_key(row), mass) != mass:
            raise ValueError("Each training group must have a consistent, finite CDM mass")
    return np.quantile(list(masses.values()), (0.25, 0.50, 0.75)).tolist()


class MapEvaluator:
    def __init__(self, shape):
        self.shape = tuple(shape)
        if len(self.shape) != 2 or min(self.shape) < 4:
            raise ValueError("Radial evaluation requires a two-dimensional grid at least 4 pixels wide and tall")
        self.center, self.edges, self.radial_pixels, self.bins, self.counts = radial_geometry(shape)
        self.central = self.bins == 0

    def profile(self, image):
        return np.bincount(self.bins, weights=image[self.radial_pixels]) / self.counts

    def score(self, prediction, target):
        prediction = np.asarray(prediction, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if prediction.shape != self.shape or target.shape != self.shape:
            raise ValueError(f"Prediction and target must have shape {self.shape}")
        try:
            log_prediction = checked_log10(prediction)
        except ValueError as exc:
            raise ValueError(f"Invalid prediction: {exc}") from exc
        log_error = log_prediction - checked_log10(target)
        raw_error = prediction - target
        predicted_profile = self.profile(prediction)
        target_profile = self.profile(target)
        annular_error = self.profile(raw_error)
        scores = {
            "log10_mae": float(np.abs(log_error).mean()),
            "log10_rmse": float(np.sqrt(np.square(log_error).mean())),
            "raw_mae": float(np.abs(raw_error).mean()),
            "raw_rmse": float(np.sqrt(np.square(raw_error).mean())),
            "signed_bias": float(raw_error.mean()),
            "radial_profile_mae": float(np.abs(annular_error).mean()),
            "central_log10_mae": float(np.abs(log_error[self.radial_pixels][self.central]).mean()),
            "central_signed_annular_error": float(annular_error[0]),
        }
        if not np.isfinite(list(scores.values())).all():
            raise ValueError("Nonfinite float64 metric")
        profiles = {"prediction": predicted_profile, "target": target_profile, "signed_error": annular_error}
        return scores, profiles


def mean_scores(groups):
    return {key: float(np.mean([group[key] for group in groups])) for key in METRICS}


def summarize_groups(pairs):
    members = defaultdict(list)
    for pair in pairs:
        members[group_key(pair)].append(pair)
    return [
        {
            "redshift": z, "match_id": match, MASS_FIELD: rows[0][MASS_FIELD],
            "mass_quartile": rows[0]["mass_quartile"],
            "row_indices": [row["row_index"] for row in rows],
            "projections": [row["projection"] for row in rows],
            **mean_scores(rows),
        }
        for (z, match), rows in members.items()
    ]


def evaluate_validation(maps, channels, rows, predictor, evaluator, mass_boundaries, *,
                        validation_fold=1, batch_size=None, include_radial_mae=False):
    """Score single-image predictors or batched predictors on development validation."""
    if not rows or any(
        row["partition"] != "validation" or row["outer_partition"] != "development"
        or row["development_fold"] != validation_fold for row in rows
    ):
        raise ValueError(f"Evaluation requires only Fold {validation_fold} development validation rows")
    if len({row["row_index"] for row in rows}) != len(rows):
        raise ValueError("Duplicate validation row")
    cdm, sidm = channels
    pairs = []
    group_profiles = defaultdict(list)
    step = batch_size if batch_size is not None else 1
    if step < 1:
        raise ValueError("Evaluation batch size must be positive")
    for start in range(0, len(rows), step):
        members = rows[start:start + step]
        inputs = [maps[row["row_index"], cdm] for row in members]
        predictions = predictor(inputs) if batch_size is not None else [predictor(inputs[0])]
        for row, prediction in zip(members, predictions, strict=True):
            index = row["row_index"]
            try:
                scores, profiles = evaluator.score(prediction, maps[index, sidm])
            except ValueError as exc:
                raise ValueError(f"Evaluation failed for source row {index}: {exc}") from exc
            quartile = int(np.searchsorted(mass_boundaries, row[MASS_FIELD], side="right")) + 1
            pairs.append({**row, "mass_quartile": quartile, **scores})
            if include_radial_mae:
                profiles["absolute_error"] = np.abs(profiles["signed_error"])
            group_profiles[group_key(row)].append(profiles)
    groups = summarize_groups(pairs)
    radial = {}
    profile_keys = ("prediction", "target", "signed_error")
    if include_radial_mae:
        profile_keys += ("absolute_error",)
    for key in profile_keys:
        values = np.stack([
            np.mean([profile[key] for profile in projections], axis=0)
            for projections in group_profiles.values()
        ])
        radial[key] = {
            "mean": values.mean(axis=0).tolist(),
            "p25": np.quantile(values, 0.25, axis=0).tolist(),
            "p75": np.quantile(values, 0.75, axis=0).tolist(),
        }
    summary = {"pairs": len(pairs), "groups": len(groups), **mean_scores(groups)}
    # All maps have the same shape, so every per-image MSE has the same pixel weight.
    for key in ("log10_rmse", "raw_rmse"):
        summary[f"pooled_{key}"] = float(np.sqrt(np.mean([pair[key] ** 2 for pair in pairs])))
    strata = []
    for quartile in range(1, 5):
        members = [group for group in groups if group["mass_quartile"] == quartile]
        strata.append({
            "mass_quartile": quartile, "groups": len(members),
            "pairs": sum(len(group["row_indices"]) for group in members),
            "scores": mean_scores(members) if members else None,
        })
    return {"summary": summary, "pairs": pairs, "groups": groups, "mass": strata, "radial": radial}
