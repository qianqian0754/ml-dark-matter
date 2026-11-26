from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from src.evaluate import MapEvaluator, evaluate_validation
from src.models import CompactUNet
from src.preprocessing import LogStandardization, partition_rows, restore_target
from src.train import load_checkpoint, make_model, predictor, representation_for, save_checkpoint, training_tensors, verify_agreement


class TrackedMaps:
    def __init__(self):
        cdm = np.geomspace(10, 1000, 10000).reshape(100, 100)
        self.maps = np.array([(cdm, cdm * 2), (cdm * 2, cdm * 3), (cdm, cdm)])
        self.shape = self.maps.shape
        self.reads = []

    def __getitem__(self, key):
        if key[0] == 2:
            raise AssertionError("Read from the test partition")
        self.reads.append(key)
        return self.maps[key]


class UNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.maps = TrackedMaps()
        self.transform = LogStandardization(2., 0.6, 10000)
        self.device = torch.device("cpu")
        self.parts = partition_rows([{
            "row_index": i, "redshift": 0.0, "match_id": str(i), "projection": 0,
            "log10_M200_cdm": 14.5, "development_fold": fold,
            "outer_partition": "test" if fold is None else "development",
        } for i, fold in enumerate((2, 1, None))], 1)

    def test_feature_shapes_and_skip_concatenation(self):
        model = CompactUNet(zero_head=True)
        shapes = {}

        def capture(name):
            def hook(_, args, result):
                shapes[name] = (tuple(args[0].shape[1:]), tuple(result.shape[1:]))
            return hook

        for name in ("encoder1", "encoder2", "bottleneck", "up2", "decoder2", "up1", "decoder1", "head"):
            getattr(model, name).register_forward_hook(capture(name))
        x = torch.rand(2, 1, 100, 100)
        self.assertEqual(model(x).shape, x.shape)
        self.assertEqual(shapes, {
            "encoder1": ((1, 100, 100), (16, 100, 100)),
            "encoder2": ((16, 50, 50), (32, 50, 50)),
            "bottleneck": ((32, 25, 25), (64, 25, 25)),
            "up2": ((64, 50, 50), (32, 50, 50)),
            "decoder2": ((64, 50, 50), (32, 50, 50)),
            "up1": ((32, 100, 100), (16, 100, 100)),
            "decoder1": ((32, 100, 100), (16, 100, 100)),
            "head": ((16, 100, 100), (1, 100, 100)),
        })
        self.assertEqual(sum(p.numel() for p in model.parameters()), 129553)

    def test_initializations_share_backbone_and_residual_is_identity(self):
        direct = make_model(self.device, "direct-unet")
        residual = make_model(self.device, "residual-unet")
        for name, weights in direct.state_dict().items():
            if not name.startswith("head."):
                torch.testing.assert_close(weights, residual.state_dict()[name], rtol=0, atol=0)
        image = self.maps.maps[0, 0]
        np.testing.assert_allclose(predictor(residual, self.transform, self.device)([image])[0], image, rtol=2e-7)
        self.assertGreater(torch.count_nonzero(direct.head.weight).item(), 0)

    def test_head_initialization_is_independent_of_formulation(self):
        image = self.maps.maps[0, 0]
        for init in ("default", "zero"):
            direct, residual = [make_model(self.device, arch, 434, init)
                                for arch in ("direct-unet", "residual-unet")]
            for name, weights in direct.state_dict().items():
                torch.testing.assert_close(weights, residual.state_dict()[name], rtol=0, atol=0)
            self.assertEqual(sum(p.numel() for p in direct.parameters()), 129553)
            if init == "zero":
                self.assertEqual(torch.count_nonzero(direct.head.weight).item(), 0)
                self.assertEqual(torch.count_nonzero(direct.head.bias).item(), 0)
                np.testing.assert_allclose(
                    predictor(direct, self.transform, self.device, "direct")([image]),
                    10 ** self.transform.mean, rtol=2e-7)
                np.testing.assert_allclose(
                    predictor(residual, self.transform, self.device, "residual")([image])[0],
                    image, rtol=2e-7)
            else:
                self.assertGreater(torch.count_nonzero(direct.head.weight).item(), 0)
                d = predictor(direct, self.transform, self.device, "direct")([image])[0]
                r = predictor(residual, self.transform, self.device, "residual")([image])[0]
                np.testing.assert_allclose(r / d, image / 10 ** self.transform.mean, rtol=2e-7)
        with self.assertRaisesRegex(ValueError, "zero head"):
            make_model(self.device, "residual-cnn", 434, "default")

    def test_targets_gradients_inverse_shared_metrics_and_holdout(self):
        cdm, sidm = self.maps.maps[0]
        for name in ("direct-unet", "residual-unet"):
            with self.subTest(name=name):
                rep = representation_for(name)
                model = make_model(self.device, name)
                x, target = training_tensors(self.maps, (0, 1), self.parts, self.transform, rep)
                encoded = self.transform.forward(sidm)
                if rep == "residual":
                    encoded = encoded - self.transform.forward(cdm)
                np.testing.assert_array_equal(target[0, 0], encoded)
                restored = restore_target(x[0, 0].numpy(), target[0, 0].numpy(), self.transform, rep)
                np.testing.assert_allclose(restored, sidm, rtol=3e-7, atol=0)
                output = model(x)
                loss = nn.functional.l1_loss(output, target)
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                check = verify_agreement(model, x, target, [cdm], [sidm], self.transform, self.device, rep)
                self.assertLess(check["absolute_difference"], 2e-7)
                predict = predictor(model, self.transform, self.device, rep)
                row_set = self.parts["validation"]
                evaluator = MapEvaluator((100, 100))
                result = evaluate_validation(self.maps, (0, 1), row_set, predict, evaluator, [14, 15, 16], batch_size=4)
                self.assertEqual([row["row_index"] for row in result["pairs"]], [1])
                with self.assertRaises(ValueError):
                    evaluate_validation(self.maps, (0, 1), row_set + self.parts["test"], predict,
                                        evaluator, [14, 15, 16], batch_size=4)
        self.assertEqual(self.maps.reads, [(0, 0), (0, 1), (1, 0), (1, 1)] * 2)

    def test_checkpoint_roundtrip_both_representations(self):
        x = torch.rand(1, 1, 100, 100)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            for name in ("direct-unet", "residual-unet"):
                model = make_model(self.device, name, 434)
                with torch.no_grad():
                    model.head.bias.add_(0.3)
                save_checkpoint(path, model, 4, 0.08, "frozen", seed=434, architecture=name)
                reloaded = make_model(self.device, name)
                ckpt = load_checkpoint(path, reloaded)
                self.assertEqual((ckpt["architecture"], ckpt["seed"]), (name, 434))
                torch.testing.assert_close(reloaded(x), model(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
