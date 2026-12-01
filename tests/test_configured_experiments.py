import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.evaluate import METRICS, MapEvaluator, evaluate_validation
from src.experiment_index import scan_runs
from src.experiment_report import consolidate, prepare
from src.experiment_spec import read_spec, run_settings, validate_spec
from src.preprocessing import checked_log10, fit_training_cdm, iter_pairs, load_frozen_manifest
from src.split_data import AUDITED_SHA256
from src.train import central_weighted_l1, fit_model
from src.training_data import augment_pair, d4, select_training

CONFIG = Path("configs/E02-z0-learning-curve.json")
FIDELITY_CONFIG = Path("configs/E02-performance-fidelity.json")
MANIFEST = Path("outputs/splits/z0_manifest.json")


class ConfiguredExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, _ = load_frozen_manifest(MANIFEST, AUDITED_SHA256)

    def test_all_folds_preserve_frozen_assignments_and_nested_halo_subsets(self):
        for fold in range(1, 6):
            previous = set()
            full = select_training(self.manifest["rows"], fold, 1, 433)
            for part in ("train", "validation", "test"):
                self.assertEqual(len(full[part]) % 3, 0)
            for fraction in (0.25, 0.5, 0.75, 1.0):
                partitions = select_training(self.manifest["rows"], fold, fraction, 433)
                self.assertEqual(partitions, select_training(self.manifest["rows"], fold, fraction, 433))
                for part in ("validation", "test"):
                    self.assertEqual(partitions[part], full[part])
                groups = {}
                for row in partitions["train"]:
                    self.assertNotIn(row["development_fold"], (None, fold))
                    groups.setdefault(row["match_id"], []).append(row["projection"])
                self.assertTrue(all(sorted(projections) == [0, 1, 2] for projections in groups.values()))
                self.assertTrue(previous < groups.keys())
                previous = set(groups)
        with self.assertRaisesRegex(ValueError, "verified lineage"):
            select_training(self.manifest["rows"], 1, 1, 433, scope="all-redshifts")

    def test_actual_train_selection_controls_fit_and_targets(self):
        parts = select_training(self.manifest["rows"], 1, 0.25, 433)
        permitted = {row["row_index"] for row in parts["train"]}

        class TrainOnly:
            def __getitem__(self, location):
                index, channel = location
                if index not in permitted:
                    raise AssertionError("Attempted to read pixels outside the training selection")
                return np.array([[1.0, 2.0], [3.0, 5.0]]) + index + channel

        maps = TrainOnly()
        fitted = fit_training_cdm(maps, 0, parts["train"])
        pixels = np.concatenate([checked_log10(maps[i, 0]).ravel() for i in sorted(permitted)])
        self.assertEqual(fitted.pixel_count, pixels.size)
        self.assertAlmostEqual(fitted.mean, pixels.mean())
        self.assertAlmostEqual(fitted.std, pixels.std())
        with self.assertRaises(ValueError):
            fit_training_cdm(maps, 0, parts["validation"])
        with self.assertRaises(ValueError):
            list(iter_pairs(maps, (0, 1), parts, "test", fitted))

    def test_paired_d4_exact_and_compatible_with_residuals(self):
        image = torch.arange(9).reshape(1, 3, 3).float()
        other = image.square() + 1
        transformations = set()
        for code in range(8):
            x, y = augment_pair(image[None], other[None], [code])
            self.assertTrue(torch.equal(y, x.square() + 1))
            self.assertTrue(torch.equal(y - x, d4(other - image, code)[None]))
            self.assertEqual(sorted(x.flatten().tolist()), image.flatten().tolist())
            transformations.add(tuple(x.flatten().tolist()))
        self.assertEqual(len(transformations), 8)
        self.assertEqual(d4(image, 1)[0].tolist(), [[2, 5, 8], [1, 4, 7], [0, 3, 6]])
        self.assertEqual(d4(image, 4)[0].tolist(), [[2, 1, 0], [5, 4, 3], [8, 7, 6]])

    def test_config_rejects_unsafe_scope_and_invalid_values(self):
        spec = read_spec(CONFIG)
        self.assertEqual(run_settings(spec, "z0-100")["device"], "cuda")
        for key, invalid in (("scope", "all-redshifts"), ("validation_fold", 0), ("batch_size", True),
                             ("patience", -1), ("learning_rate", float("nan")), ("train_fraction", 1.2),
                             ("augmentation", "d4"), ("id", "../escape")):
            changed = spec | {"runs": [spec["runs"][0] | {key: invalid}]}
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_spec(changed)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_spec(spec | {"runs": spec["runs"] * 2})

    def test_fidelity_batch_changes_only_the_prespecified_treatment(self):
        spec = read_spec(FIDELITY_CONFIG)
        control = run_settings(spec, "E02-A")
        self.assertEqual(spec["reference_run"], "E02-A")
        self.assertEqual(spec["figures"], ["training_dynamics", "radial_structure"])
        for config_id, treatment in (
            ("E02-A", {}), ("E02-B", {"scheduler": "cosine"}),
            ("E02-C", {"central_loss_weight": 0.01}), ("E02-D", {"central_loss_weight": 0.05}),
        ):
            self.assertEqual(run_settings(spec, config_id), control | treatment | {"id": config_id})
        for key, value in {
            "scope": "z0", "train_fraction": 1.0, "validation_fold": 1, "augmentation": "none",
            "architecture": "direct-unet", "head_init": "default", "seed": 433, "learning_rate": 0.001,
            "batch_size": 16, "max_epochs": 100, "patience": 15, "device": "cuda",
            "scheduler": "none", "central_loss_weight": 0.0,
        }.items():
            self.assertEqual(control[key], value)
        for invalid in (-0.01, float("inf"), float("nan"), True, "0.05"):
            with self.subTest(weight=invalid), self.assertRaisesRegex(ValueError, "central_loss_weight"):
                validate_spec(spec | {"runs": [{"id": "E02-A", "central_loss_weight": invalid}]})
        with self.assertRaisesRegex(ValueError, "reference_run"):
            validate_spec(spec | {"reference_run": "unconfigured"})

    def test_central_loss_value_and_gradients_match_evaluator_aperture(self):
        evaluator = MapEvaluator((100, 100))
        image = torch.full((1, 1, 100, 100), 2.0, dtype=torch.float64)
        coords = torch.arange(100, dtype=torch.float64) - 49.5
        aperture = coords[:, None] ** 2 + coords[None, :] ** 2 < 4
        self.assertEqual(int(aperture.sum()), 12)
        image[..., aperture] = 8
        image.requires_grad_()
        target = torch.zeros_like(image)
        self.assertIs(central_weighted_l1(evaluator, 0, image.device), torch.nn.functional.l1_loss)
        for weight in (0.01, 0.05):
            objective = central_weighted_l1(evaluator, weight, image.device)(image, target)
            scores, _ = evaluator.score(10 ** image.detach().numpy()[0, 0], np.ones((100, 100)))
            expected = (scores["log10_mae"] + weight * scores["central_log10_mae"]) / (1 + weight)
            self.assertAlmostEqual(objective.item(), expected)
            gradient, = torch.autograd.grad(objective, image)
            self.assertTrue(torch.isfinite(gradient).all().item())
            base = 1 / (10000 * (1 + weight))
            torch.testing.assert_close(gradient[..., ~aperture], torch.full_like(gradient[..., ~aperture], base))
            torch.testing.assert_close(gradient[..., aperture],
                                       torch.full_like(gradient[..., aperture], base + weight / (12 * (1 + weight))))

    def test_radial_error_is_absolute_before_halo_aggregation(self):
        rows = [{"partition": "validation", "outer_partition": "development", "development_fold": 1,
                 "row_index": i, "redshift": 0.0, "match_id": "halo", "projection": i,
                 "log10_M200_cdm": 14.5} for i in range(3)]
        maps = np.full((3, 2, 4, 4), 2.0)
        maps[:, 0] += np.array([-1.0, 0.0, 1.0])[:, None, None]
        args = (maps, (0, 1), rows, lambda x: x, MapEvaluator((4, 4)), [13, 14, 15])
        original = evaluate_validation(*args)
        result = evaluate_validation(*args, include_radial_mae=True)
        self.assertEqual(original["summary"], result["summary"])
        self.assertNotIn("absolute_error", original["radial"])
        self.assertEqual(result["radial"]["signed_error"]["mean"], [0.0])
        self.assertEqual(result["radial"]["absolute_error"]["mean"], [2 / 3])

    def test_shared_fit_tracks_updates_and_stops_on_validation(self):
        model = torch.nn.Conv2d(1, 1, 1)
        x = torch.arange(12, dtype=torch.float32).reshape(3, 1, 2, 2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6)
        scores = iter((1.0, 0.9, 0.8, 0.8, 0.9))
        selected = []
        history, epoch, score, _ = fit_model(
            model, optimizer, x, x + 1, torch.device("cpu"), 433,
            lambda: next(scores), lambda ep, val: selected.append((ep, val)), lambda _: None,
            batch_size=2, max_epochs=6, patience=2, scheduler=scheduler,
            train_score_every=2, training_score=lambda: 0.25, record_updates=True, check_gradients=True,
        )
        self.assertEqual(selected, [(1, 0.9), (2, 0.8)])
        self.assertEqual((epoch, score, history[-1]["epoch"]), (2, 0.8, 4))
        self.assertEqual([row["optimizer_updates"] for row in history[1:]], [2, 4, 6, 8])
        self.assertEqual([row["epoch"] for row in history if "epoch_end_training_log10_mae" in row], [2, 4])
        self.assertLess(history[-1]["learning_rate"], history[1]["learning_rate"])

    def test_partial_output_index_and_report(self):
        spec = read_spec(CONFIG)
        with TemporaryDirectory() as work:
            path = Path(work) / "e02"
            self.assertEqual(prepare(path, CONFIG, None), 4)
            with self.assertRaises(FileExistsError):
                prepare(path, CONFIG, None)
            meta = json.loads((path / "metadata.json").read_text())
            run_dir = path / "runs" / "z0-25"
            run_dir.mkdir(parents=True)
            settings = run_settings(spec, "z0-25")
            config = settings | {"run_id": "z0-25", "experiment_id": spec["experiment_id"],
                                 "snapshot_sha256": None, "spec_sha256": meta["spec_sha256"],
                                 "representation": "direct"}
            del config["central_loss_weight"]  # Record created before the new setting.
            (run_dir / "run.json").write_text(json.dumps({
                "schema_version": 1, "status": "failed", "configuration": config, "error": "mock failure",
            }))
            row, = scan_runs(path)
            self.assertEqual(row["status"], "failed")
            self.assertEqual(row["training_fraction"], 0.25)
            self.assertEqual(consolidate(path), 0)
            self.assertIn("Review incomplete runs", (path / "REPORT.md").read_text())
            self.assertIn("z0-50,missing", (path / "results.csv").read_text())
            self.assertFalse((path / "figures").exists())

    def test_fidelity_report_uses_unweighted_histories_and_radial_records(self):
        spec = read_spec(FIDELITY_CONFIG)
        with TemporaryDirectory() as work:
            path = Path(work) / "fidelity"
            prepare(path, FIDELITY_CONFIG, None)
            metadata = json.loads((path / "metadata.json").read_text())
            for index, arm in enumerate(spec["runs"]):
                run_id = arm["id"]
                run_dir = path / "runs" / run_id
                run_dir.mkdir(parents=True)
                config = run_settings(spec, run_id) | {
                    "run_id": run_id, "experiment_id": spec["experiment_id"], "snapshot_sha256": None,
                    "spec_sha256": metadata["spec_sha256"], "representation": "direct", "optimizer": "Adam",
                    "dataset": {"sha256": "test-dataset"}, "split_id": "test-split", "training_halos": 181,
                    "preprocessing_sha256": "test-preprocessing", "validation_row_indices": [0, 1, 2],
                    "radial_geometry": {"bin_edges_pixels": [0, 2, 4], "provisional": True},
                }
                summary = dict.fromkeys(METRICS, 0.01 * (index + 1))
                record = {
                    "schema_version": 1, "status": "complete", "configuration": config, "summary": summary,
                    "checkpoint": {"epoch": 1, "optimizer_updates": 34, "training_wall_seconds": 9.0},
                    "radial": {"target": {"mean": [4, 2]}, "prediction": {"mean": [4.1, 2.1]},
                               "absolute_error": {"mean": [0.2, 0.1]}},
                }
                (run_dir / "run.json").write_text(json.dumps(record))
                (run_dir / "history.json").write_text(json.dumps([
                    {"epoch": 0, "validation_log10_mae": 0.5},
                    {"epoch": 1, "optimizer_updates": 34, "validation_log10_mae": summary["log10_mae"],
                     "epoch_end_training_log10_mae": 0.01},
                ]))
            self.assertEqual(consolidate(path), 4)
            with (path / "results.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["central_loss_weight"] for row in rows], ["0.0", "0.0", "0.01", "0.05"])
            self.assertTrue(set(METRICS) | {"training_seconds", "optimizer_updates"} <= rows[0].keys())
            self.assertEqual({p.name for p in (path / "figures").iterdir()},
                             {"training_dynamics.png", "radial_structure.png"})
            report = (path / "REPORT.md").read_text()
            self.assertIn("unweighted", report)
            self.assertIn("Changes relative to E02-A", report)
            self.assertIn("| E02-B | +0.01 | +0.01 | +0.01 |", report)


class SyncTests(unittest.TestCase):
    def test_existing_snapshot_stops_before_rsync(self):
        with TemporaryDirectory() as work:
            ssh = Path(work) / "ssh"
            ssh.write_text("#!/bin/sh\nprintf '%s\\n' \"$2\"\nexit 42\n")
            ssh.chmod(0o755)
            rsync = Path(work) / "rsync"
            rsync.write_text("#!/bin/sh\nexit 99\n")
            rsync.chmod(0o755)
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}")
            result = subprocess.run(
                ["bash", "scripts/sync_to_cluster.sh", "login-alias", "existing"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 42, result.stderr)
            self.assertIn("mkdir '/home/qili/ml-project2/.snapshots/existing'", result.stdout)

    def test_sync_dry_run_does_not_contact_remote_and_rejects_bad_names(self):
        with TemporaryDirectory() as work:
            shim = Path(work) / "ssh"
            shim.write_text("#!/bin/sh\nexit 87\n")
            shim.chmod(0o755)
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}")
            command = ["bash", "scripts/sync_to_cluster.sh", "--dry-run", "login-alias"]
            result = subprocess.run(command + ["safe-id"], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("z0_manifest.json", result.stdout)
            for bad in ("bahamas_matched.pkl", "best.pt", "outputs/training", ".venv"):
                self.assertNotIn(bad, result.stdout)
            result = subprocess.run(command + ["../escape"], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)

    def test_sync_results_filters_and_rejects_path_traversal(self):
        with TemporaryDirectory() as work:
            shim = Path(work) / "rsync"
            shim.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            shim.chmod(0o755)
            env = dict(os.environ, PATH=f"{work}:{os.environ['PATH']}")
            command = ["bash", "scripts/sync_results.sh", "--dry-run"]
            result = subprocess.run(command + ["login-alias", "e02"], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for flag in ("--dry-run", "--ignore-existing", "--include=/runs/*/history.json", "--exclude=*"):
                self.assertIn(flag, result.stdout)
            for flag in ("--delete", "best.pt", "bahamas_matched.pkl"):
                self.assertNotIn(flag, result.stdout)
            explicit = subprocess.run(command + ["--checkpoints", "login-alias", "e02"], env=env,
                                      capture_output=True, text=True)
            self.assertIn("--include=/runs/*/best.pt", explicit.stdout)
            bad = subprocess.run(command + ["login-alias", "e02", "../outside"], env=env, capture_output=True)
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
