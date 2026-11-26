import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.experiment_index import UNAVAILABLE, scan_runs, summarize_configurations


class ExperimentIndexTests(unittest.TestCase):
    def test_indexes_runs_without_inventing_historical_metadata(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for seed, score in ((433, 0.08), (434, 0.09)):
                path = root / "phase4b-test" / f"direct-unet-s{seed}"
                path.mkdir(parents=True)
                for name, data in (
                    ("configuration", {"phase": "4B", "architecture": "direct-unet", "representation": "direct",
                                       "seed": seed, "model": {"output_initialization": "PyTorch Conv2d default",
                                                               "encoder_sizes": [100, 50]}}),
                    ("checkpoint", {"file": "best.pt", "epoch": 9, "epochs_completed": 24}),
                    ("comparison", {"Direct U-Net": {"log10_mae": score}}),
                ):
                    (path / f"{name}.json").write_text(json.dumps(data))
            smoke = root / "e01-test" / "B-smoke"
            smoke.mkdir(parents=True)
            (smoke / "run.json").write_text(json.dumps({"mode": "smoke", "experiment_id": "E01-B"}))
            (smoke / "verification.json").write_text("{}")
            rows = scan_runs(root)
            self.assertEqual(len({r["run_id"] for r in rows}), 3)
            self.assertEqual(rows[0]["status"], "smoke-passed")
            self.assertEqual(rows[1]["status"], "complete")
            self.assertEqual(rows[1]["e01_arm"], "E01-A")
            self.assertEqual(rows[1]["scheduler"], UNAVAILABLE)
            self.assertEqual(rows[1]["checkpoint_available"], "false")
            [summary] = summarize_configurations(rows)
            self.assertAlmostEqual(summary["log10_mae_mean"], 0.085)
            self.assertAlmostEqual(summary["log10_mae_sample_sd"], 0.01 / 2**0.5)
            self.assertEqual(summary["radial_profile_mae_sample_sd"], UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
