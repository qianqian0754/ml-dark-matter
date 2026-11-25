import unittest

import numpy as np

from src.baselines import DOMAINS, SIGMAS, compare, fit_affine, gaussian_predictor, identity
from src.evaluate import METRICS, MapEvaluator, evaluate_validation, training_mass_boundaries
from src.preprocessing import fit_training_cdm, partition_rows, verify_training_targets
from src.split_data import MASS_FIELD


class TrackedMaps:
    def __init__(self, maps):
        self.maps = maps
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(key)
        return self.maps[key]


def row(index, match, fold, mass=14.5, projection=0):
    return {
        "row_index": index, "redshift": 0.0, "match_id": match, "projection": projection,
        MASS_FIELD: mass, "development_fold": fold,
        "outer_partition": "test" if fold is None else "development",
    }


class EvaluationTests(unittest.TestCase):
    def test_known_raw_mae_rmse_and_bias(self):
        target = np.ones((4, 4))
        prediction = target.copy()
        prediction[:2] = 3
        scores, _ = MapEvaluator(target.shape).score(prediction, target)
        self.assertEqual(scores["raw_mae"], 1)
        self.assertEqual(scores["raw_rmse"], np.sqrt(2))
        self.assertEqual(scores["signed_bias"], 1)

    def test_exact_prediction(self):
        image = np.arange(1, 17).reshape(4, 4)
        scores, _ = MapEvaluator(image.shape).score(image, image)
        self.assertEqual(scores, dict.fromkeys(METRICS, 0.0))

    def test_multiplicative_error(self):
        image = np.arange(1, 17).reshape(4, 4)
        scores, _ = MapEvaluator(image.shape).score(100 * image, image)
        for key in ("log10_mae", "log10_rmse", "central_log10_mae"):
            self.assertAlmostEqual(scores[key], 2)

    def test_eda_geometry_and_constant_profiles(self):
        evaluator = MapEvaluator((100, 100))
        self.assertEqual(evaluator.center, (49.5, 49.5))
        np.testing.assert_array_equal(evaluator.edges, np.arange(0, 51, 2))
        self.assertEqual(evaluator.counts[0], 12)
        self.assertEqual(evaluator.counts.sum(), evaluator.radial_pixels.sum())
        image = np.full((100, 100), 3.0)
        scores, profiles = evaluator.score(2 * image, image)
        np.testing.assert_array_equal(profiles["prediction"], np.full(25, 6.0))
        np.testing.assert_array_equal(profiles["target"], np.full(25, 3.0))
        self.assertEqual(scores["central_signed_annular_error"], 3)
        self.assertEqual(scores["radial_profile_mae"], 3)

    def test_invalid_prediction_rejected(self):
        target = np.ones((4, 4))
        evaluator = MapEvaluator(target.shape)
        for invalid in (0.0, -1.0, np.nan, np.inf, -np.inf):
            with self.subTest(invalid=invalid):
                prediction = target.copy()
                prediction[0, 0] = invalid
                with self.assertRaisesRegex(ValueError, "Invalid prediction"):
                    evaluator.score(prediction, target)

    def test_group_weighting_and_pooled_rmse(self):
        rows = partition_rows(
            [row(0, "a", 1), row(1, "a", 1, projection=1), row(2, "b", 1)], 1
        )["validation"]
        maps = np.ones((3, 2, 4, 4))
        maps[:, 0] += np.array([1.0, 3.0, 5.0])[:, None, None]
        result = evaluate_validation(maps, (0, 1), rows, identity, MapEvaluator((4, 4)), [14, 15, 16])
        self.assertEqual(result["summary"]["raw_mae"], 3.5)
        self.assertEqual(result["summary"]["raw_rmse"], 3.5)
        self.assertAlmostEqual(result["summary"]["pooled_raw_rmse"], np.sqrt(35 / 3))
        self.assertEqual(result["groups"][0]["row_indices"], [0, 1])

    def test_training_mass_quartiles_weight_groups_once(self):
        rows = [row(0, "a", 2, 10), row(1, "a", 2, 10), row(2, "b", 3, 14),
                row(3, "validation", 1, 1e6), row(4, "test", None, 1e9)]
        parts = partition_rows(rows, 1)
        self.assertEqual(training_mass_boundaries(parts["train"]), [11, 12, 13])
        with self.assertRaisesRegex(ValueError, "training rows only"):
            training_mass_boundaries(parts["train"] + parts["validation"])


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(0, "a", 2, 13), row(1, "b", 3, 14), row(2, "c", 1, 15),
                     row(3, "d", None, 20)]
        self.partitions = partition_rows(self.rows, 1)
        cdm = np.geomspace(1, 100, 64).reshape(4, 4, 4)
        self.maps = np.stack((cdm, 10**0.3 * cdm**0.8), axis=1)

    def test_gaussian_zero_identity(self):
        image = self.maps[0, 0]
        for domain in DOMAINS:
            self.assertIs(gaussian_predictor(0, domain)(image), image)

    def test_gaussian_preserves_constant_maps(self):
        image = np.full((4, 4), 35.0)
        for domain in DOMAINS:
            for sigma in SIGMAS:
                np.testing.assert_allclose(gaussian_predictor(sigma, domain)(image), image, rtol=1e-14)

    def test_gaussian_reflection_repeats_the_edge_pixel(self):
        image = np.ones((4, 4))
        image[:, 0] = 2
        weights = np.exp(-0.5 * np.square(np.arange(-2, 3) / 0.5))
        expected = 1 + (weights[1] + weights[2]) / weights.sum()
        result = gaussian_predictor(0.5, "raw")(image)
        np.testing.assert_allclose(result[:, 0], expected)

    def test_affine_recovery_and_training_only_reads(self):
        maps = TrackedMaps(self.maps.copy())
        maps.maps[2:] = np.nan
        fitted = fit_affine(maps, (0, 1), self.partitions["train"])
        self.assertAlmostEqual(fitted["a"], 0.8, places=13)
        self.assertAlmostEqual(fitted["b"], 0.3, places=13)
        self.assertEqual(fitted["training_pixels"], 32)
        self.assertEqual(maps.reads, [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_all_methods_use_same_validation_rows_and_never_index_test(self):
        maps = TrackedMaps(self.maps.copy())
        maps.maps[3] = np.nan
        methods, candidates, _, _, _, _ = compare(maps, (0, 1), self.partitions, (4, 4))
        self.assertEqual(len(candidates), 12)
        for result in methods.values():
            self.assertEqual([entry["row_index"] for entry in result["pairs"]], [2])
        self.assertEqual(maps.reads.count((2, 1)), 14)
        self.assertTrue(all(index != 3 for index, _ in maps.reads))

    def test_gaussian_tie_favors_sigma_zero_and_raw_space(self):
        maps = self.maps.copy()
        maps[2] = 17
        _, _, selected, _, _, _ = compare(maps, (0, 1), self.partitions, (4, 4))
        self.assertEqual((selected["sigma_pixels"], selected["domain"]), (0, "raw"))

    def test_mixed_partitions_rejected_before_any_map_read(self):
        maps = TrackedMaps(self.maps)
        with self.assertRaisesRegex(ValueError, "Fold 1 development"):
            evaluate_validation(maps, (0, 1), self.partitions["validation"] + self.partitions["test"],
                                identity, MapEvaluator((4, 4)), [13, 14, 15])
        with self.assertRaisesRegex(ValueError, "training rows only"):
            fit_affine(maps, (0, 1), self.partitions["train"] + self.partitions["test"])
        self.assertEqual(maps.reads, [])

    def test_training_target_precision_checks(self):
        transform = fit_training_cdm(self.maps, 0, self.partitions["train"])
        maps = TrackedMaps(self.maps)
        results = verify_training_targets(maps, (0, 1), self.partitions["train"], transform)
        self.assertEqual(results["pixels"], 32)
        for dtype, tolerance in (("float32", 1e-6), ("float64", 1e-14)):
            for representation in ("direct", "residual"):
                self.assertLess(results[f"{dtype}_{representation}_max_relative_error"], tolerance)
        self.assertEqual(set(maps.reads), {(0, 0), (0, 1), (1, 0), (1, 1)})


if __name__ == "__main__":
    unittest.main()
