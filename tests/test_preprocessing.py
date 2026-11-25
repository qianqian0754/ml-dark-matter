import unittest

import numpy as np

from src.preprocessing import (
    fit_training_cdm,
    iter_pairs,
    partition_rows,
    resolve_channels,
    restore_target,
    verify_precision,
)


class TrackingMaps:
    def __init__(self, maps):
        self.maps = maps
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return self.maps[key]


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.meta = {"channels": ["SIDM0.1+baryons", "SIDM1+baryons", "CDM+baryons"]}
        self.cdm = np.power(10.0, np.arange(16).reshape(4, 2, 2) / 4)
        self.sidm = self.cdm * 100
        self.maps = np.stack((self.sidm, np.ones_like(self.cdm), self.cdm), axis=1)
        self.rows = [
            {"row_index": i, "redshift": 0.0, "match_id": f"halo-{i}",
             "development_fold": fold, "outer_partition": "development" if fold else "test"}
            for i, fold in enumerate((2, 3, 1, None))
        ]
        self.partitions = partition_rows(self.rows, 1)
        self.channels = resolve_channels(self.meta)
        self.transform = fit_training_cdm(self.maps, self.channels[0], self.partitions["train"])

    def pairs(self, partition="train", representation="direct", dtype=np.float64):
        return iter_pairs(self.maps, self.channels, self.partitions, partition,
                          self.transform, representation, dtype)

    def test_metadata_channel_mapping_and_shared_scale(self):
        self.assertEqual(self.channels, (2, 0))
        row, x, y = next(self.pairs())
        self.assertEqual(row["row_index"], 0)
        self.assertEqual(row["match_id"], "halo-0")
        self.assertEqual(row["partition"], "train")
        for raw, encoded in ((self.cdm[0], x), (self.sidm[0], y)):
            expected = (np.log10(raw) - self.transform.mean) / self.transform.std
            np.testing.assert_array_equal(encoded, expected)
        np.testing.assert_allclose(y - x, 2 / self.transform.std)

    def test_partition_isolation_and_fold_rotation(self):
        indices = {key: [row["row_index"] for row in rows] for key, rows in self.partitions.items()}
        self.assertEqual(indices, {"train": [0, 1], "validation": [2], "test": [3]})
        self.assertEqual([row["row_index"] for row, _, _ in self.pairs("validation")], [2])
        rotated = partition_rows(self.rows, 2)
        self.assertEqual([r["row_index"] for r in rotated["train"]], [1, 2])
        self.assertEqual([r["row_index"] for r in rotated["validation"]], [0])
        self.assertEqual(rotated["test"], self.partitions["test"])
        tracked = TrackingMaps(self.maps)
        with self.assertRaisesRegex(ValueError, "train and validation only"):
            next(iter_pairs(tracked, self.channels, self.partitions, "test", self.transform))
        with self.assertRaisesRegex(ValueError, "training rows only"):
            fit_training_cdm(tracked, self.channels[0], self.partitions["validation"])
        with self.assertRaisesRegex(ValueError, "training rows only"):
            verify_precision(tracked, self.channels[0], self.partitions["test"], self.transform)
        self.assertEqual(tracked.reads, [])

    def test_duplicate_rows_and_conflicting_group_assignments(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            partition_rows([self.rows[0], self.rows[0]], 1)
        conflict = dict(self.rows[-1], match_id=self.rows[0]["match_id"])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            partition_rows([self.rows[0], conflict], 1)

    def test_fit_and_precision_only_read_training_cdm(self):
        altered = self.maps.copy()
        altered[2:, :, :, :] = np.nan
        altered[:2, 0] *= 10**5
        tracked = TrackingMaps(altered)
        transform = fit_training_cdm(tracked, self.channels[0], self.partitions["train"])
        self.assertEqual(transform, self.transform)
        logs = np.log10(self.cdm[:2])
        self.assertAlmostEqual(transform.mean, logs.mean(), places=14)
        self.assertAlmostEqual(transform.std, logs.std(), places=14)
        self.assertEqual(transform.pixel_count, logs.size)
        self.assertEqual(verify_precision(tracked, 2, self.partitions["train"], transform)["pixels"], 8)
        self.assertEqual(tracked.reads, [(0, 2), (1, 2), (0, 2), (1, 2)])

    def test_forward_inverse_accuracy(self):
        image = np.geomspace(1e-20, 1e20, 100)
        encoded = self.transform.forward(image, np.float64)
        np.testing.assert_allclose(self.transform.inverse(encoded), image, rtol=2e-14, atol=0)

    def test_identity_preservation(self):
        self.maps[:, 0] = self.maps[:, 2]
        _, x, y = next(self.pairs(dtype=np.float32))
        np.testing.assert_array_equal(x, y)
        _, _, residual = next(self.pairs(representation="residual", dtype=np.float32))
        np.testing.assert_array_equal(residual, np.zeros_like(x))
        np.testing.assert_allclose(restore_target(x, y, self.transform), self.cdm[0], rtol=1e-6)

    def test_residual_reconstruction(self):
        _, x, direct = next(self.pairs())
        _, x_residual, residual = next(self.pairs(representation="residual"))
        np.testing.assert_array_equal(x_residual, x)
        np.testing.assert_array_equal(residual, direct - x)
        np.testing.assert_allclose(
            restore_target(x, residual, self.transform, "residual"), self.sidm[0], rtol=1e-14,
        )

    def test_invalid_pixels_raise(self):
        for pixel in (0, -1, np.inf, -np.inf, np.nan):
            with self.subTest(pixel=pixel):
                with self.assertRaisesRegex(ValueError, "finite, strictly positive"):
                    self.transform.forward(np.array([pixel]))
                self.maps[0, 2, 0, 0] = pixel
                with self.assertRaisesRegex(ValueError, "finite, strictly positive"):
                    fit_training_cdm(self.maps, 2, self.partitions["train"])

    def test_float32_accuracy(self):
        _, x64, y64 = next(self.pairs())
        _, x32, y32 = next(self.pairs(dtype=np.float32))
        self.assertEqual(x32.dtype, np.float32)
        self.assertEqual(y32.dtype, np.float32)
        for reduced, reference in ((x32, x64), (y32, y64)):
            np.testing.assert_allclose(reduced, reference, rtol=1e-7, atol=1e-7)
        _, x_residual, residual = next(self.pairs(representation="residual", dtype=np.float32))
        decoded = restore_target(x_residual, residual, self.transform, "residual")
        np.testing.assert_allclose(decoded, self.sidm[0], rtol=1e-6, atol=0)

    def test_deterministic_preprocessing_for_fixed_fold(self):
        repeated = partition_rows(self.rows, 1)
        refit = fit_training_cdm(self.maps, 2, repeated["train"])
        self.assertEqual(refit, self.transform)
        initial = list(self.pairs())
        rerun = list(iter_pairs(self.maps, self.channels, repeated, "train", refit, dtype=np.float64))
        for (row, x, y), (repeated_row, repeated_x, repeated_y) in zip(initial, rerun, strict=True):
            self.assertEqual(row, repeated_row)
            np.testing.assert_array_equal(x, repeated_x)
            np.testing.assert_array_equal(y, repeated_y)


if __name__ == "__main__":
    unittest.main()
