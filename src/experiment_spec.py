"""Validate the JSON batch specification without loading training dependencies."""

import json
import math
from pathlib import Path
import re

from src.experiment_index import LABELS

DEFAULTS = {
    "scope": "z0", "train_fraction": 1.0, "subset_seed": 433, "validation_fold": 1,
    "augmentation": "none", "architecture": "residual-cnn", "head_init": None,
    "seed": 433, "learning_rate": 0.001, "batch_size": 16, "max_epochs": 100,
    "patience": 15, "scheduler": "none", "device": "auto", "train_score_every": 5,
    "central_loss_weight": 0.0,
}
FIGURES = ("learning_curve", "training_dynamics", "radial_structure")


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value) is not None


def read_spec(path):
    return validate_spec(json.loads(Path(path).read_text()))


def validate_spec(spec):
    required = {"experiment_id", "question", "design", "decision", "runs"}
    optional = {"defaults", "figures", "augmentation_justification", "reference_run"}
    if not isinstance(spec, dict) or not required <= spec.keys() or spec.keys() - required - optional:
        raise ValueError("Expected experiment_id, question, design, decision, and runs, with optional defaults and figures")
    if not valid_id(spec["experiment_id"]) or any(not isinstance(spec[k], str) or not spec[k].strip()
                                                  for k in ("question", "design", "decision")):
        raise ValueError("Invalid experiment ID or missing report text")
    defaults, figures = spec.get("defaults", {}), spec.get("figures", [])
    if not isinstance(defaults, dict) or defaults.keys() - DEFAULTS.keys():
        raise ValueError("Unknown or invalid default training settings")
    if (not isinstance(figures, list) or any(f not in FIGURES for f in figures)
            or len(set(figures)) != len(figures)):
        raise ValueError(f"Figures must be selected from {FIGURES}")
    if not isinstance(spec["runs"], list) or not spec["runs"]:
        raise ValueError("A batch needs at least one run")
    for run in spec["runs"]:
        if (not isinstance(run, dict) or not valid_id(run.get("id"))
                or run.keys() - DEFAULTS.keys() - {"id"}):
            raise ValueError("Invalid run ID or unknown run settings")
        settings = DEFAULTS | defaults | run
        validate_settings(settings)
        rationale = spec.get("augmentation_justification")
        if settings["augmentation"] == "d4" and (not isinstance(rationale, str) or not rationale.strip()):
            raise ValueError("Record the physical justification before configuring D4 augmentation")
    if len({r["id"] for r in spec["runs"]}) != len(spec["runs"]):
        raise ValueError("Duplicate run IDs")
    if "reference_run" in spec and spec["reference_run"] not in [r["id"] for r in spec["runs"]]:
        raise ValueError("reference_run must name a configured run")
    return spec


def validate_settings(settings):
    choices = {
        "scope": ("z0",), "augmentation": ("none", "d4"), "architecture": tuple(LABELS),
        "head_init": (None, "default", "zero"), "device": ("auto", "cpu", "mps", "cuda"),
        "scheduler": ("none", "cosine"),
    }
    for key, values in choices.items():
        if settings[key] not in values:
            raise ValueError(f"{key} must be one of {values}")
    if settings["architecture"] == "residual-cnn" and settings["head_init"] == "default":
        raise ValueError("Residual CNN requires zero head initialization")
    for key, (low, high) in {
        "validation_fold": (1, 5), "seed": (0, 2**32 - 1), "subset_seed": (0, 2**32 - 1),
        "batch_size": (1, None), "max_epochs": (1, None), "patience": (1, None),
        "train_score_every": (0, None),
    }.items():
        value = settings[key]
        if type(value) is not int or value < low or (high is not None and value > high):
            raise ValueError(f"Invalid integer setting {key}")
    for key in ("train_fraction", "learning_rate"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if settings["train_fraction"] > 1:
        raise ValueError("train_fraction must be at most one")
    weight = settings["central_loss_weight"]
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError("central_loss_weight must be finite and nonnegative")


def run_settings(spec, run_id):
    for run in spec["runs"]:
        if run["id"] == run_id:
            return DEFAULTS | spec.get("defaults", {}) | run
    raise ValueError(f"Unknown run ID {run_id}")
