from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from src.evaluate import MapEvaluator, evaluate_validation
from src.models import ResidualCNN
from src.preprocessing import LogStandardization, partition_rows, restore_target
from src.train import load_checkpoint, predictor, save_checkpoint, training_tensors, verify_agreement


class DevelopmentMaps:
    def __init__(self):
        cdm = np.geomspace(1, 100, 16).reshape(4, 4)
        self.maps = np.array([(cdm, cdm * 2), (cdm * 2, cdm * 3), (cdm, cdm)])
        self.shape = self.maps.shape
        self.reads = []

    def __getitem__(self, key):
        if key[0] == 2:
            raise AssertionError("Test pixels were accessed")
        self.reads.append(key)
        return self.maps[key]


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.maps = DevelopmentMaps()
        rows = [{
            "row_index": i, "redshift": 0.0, "match_id": str(i), "projection": 0,
            "log10_M200_cdm": 14.5, "development_fold": fold,
            "outer_partition": "test" if fold is None else "development",
        } for i, fold in enumerate((2, 1, None))]
        self.parts = partition_rows(rows, 1)
        self.transform = LogStandardization(1.0, 0.55, 16)
        self.device = torch.device("cpu")
        torch.manual_seed(433)
        self.model = ResidualCNN()

    def test_shapes_parameters_and_identity_initialization(self):
        x = torch.randn(2, 1, 100, 100)
        residual = self.model(x)
        self.assertEqual(residual.shape, x.shape)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 28353)
        self.assertEqual(self.model.receptive_field, 11)
        self.assertTrue(torch.equal(residual, torch.zeros_like(x)))
        restored = predictor(self.model, self.transform, self.device)([self.maps.maps[0, 0]])
        np.testing.assert_allclose(restored[0], self.maps.maps[0, 0], rtol=2e-7, atol=0)

    def test_residual_construction_and_reconstruction(self):
        x, y = training_tensors(self.maps, (0, 1), self.parts, self.transform)
        self.assertEqual(x.shape, (1, 1, 4, 4))
        self.assertEqual(y.dtype, torch.float32)
        cdm, target = self.maps.maps[0]
        expected = self.transform.forward(target) - self.transform.forward(cdm)
        np.testing.assert_array_equal(y.numpy()[0, 0], expected)
        decoded = restore_target(x.numpy()[0, 0], y.numpy()[0, 0], self.transform, "residual")
        np.testing.assert_allclose(decoded, target, rtol=2e-7, atol=0)
        self.assertEqual(self.maps.reads, [(0, 0), (0, 1)])

    def test_finite_loss_and_gradients(self):
        x, y = training_tensors(self.maps, (0, 1), self.parts, self.transform)
        loss = nn.functional.l1_loss(self.model(x), y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))
        self.assertTrue(self.model[-1].bias.grad.abs().sum().item() > 0)

    def test_standardized_l1_agrees_with_shared_log_mae(self):
        x, r = training_tensors(self.maps, (0, 1), self.parts, self.transform)
        check = verify_agreement(self.model, x, r, [self.maps.maps[0, 0]],
                                 [self.maps.maps[0, 1]], self.transform, self.device)
        self.assertLess(check["absolute_difference"], 2e-7)

    def test_batched_validation_coverage_and_test_isolation(self):
        x, r = training_tensors(self.maps, (0, 1), self.parts, self.transform)
        self.assertEqual(len(x), 1)
        predict = predictor(self.model, self.transform, self.device)
        evaluator = MapEvaluator((4, 4))
        rows = self.parts["validation"]
        result = evaluate_validation(self.maps, (0, 1), rows, predict, evaluator, [14, 15, 16], batch_size=4)
        self.assertEqual([row["row_index"] for row in result["pairs"]], [1])
        self.assertEqual(self.maps.reads, [(0, 0), (0, 1), (1, 0), (1, 1)])
        with self.assertRaisesRegex(ValueError, "Fold 1 development"):
            evaluate_validation(self.maps, (0, 1), rows + self.parts["test"], predict, evaluator,
                                [14, 15, 16], batch_size=4)
        with self.assertRaises(ValueError):
            evaluate_validation(self.maps, (0, 1), rows, lambda _: [], evaluator, [14, 15, 16], batch_size=4)

    def test_checkpoint_roundtrip_for_nonzero_residual(self):
        x, y = training_tensors(self.maps, (0, 1), self.parts, self.transform)
        opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
        nn.functional.l1_loss(self.model(x), y).backward()
        opt.step()
        previous = self.model(x).detach()
        self.assertGreater(previous.abs().max().item(), 0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            save_checkpoint(path, self.model, 3, 0.01, "frozen")
            reloaded = ResidualCNN()
            metadata = load_checkpoint(path, reloaded)
            self.assertEqual((metadata["epoch"], metadata["split_id"]), (3, "frozen"))
            torch.testing.assert_close(reloaded(x), previous, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
