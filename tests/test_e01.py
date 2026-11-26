import unittest

from src.e01 import ARMS, SEEDS, calculate
from src.experiment_index import METRICS


class InitializationContrastTests(unittest.TestCase):
    def test_paired_contrasts_and_interaction(self):
        matrix = {}
        for arm, score in zip(ARMS, (4, 5, 3, 1), strict=True):
            for seed in SEEDS:
                values = dict.fromkeys(METRICS, score + (seed - 433) / 10)
                row = {"redshift": 0.0, "match_id": "h1", "row_indices": [4, 5, 6],
                       "log10_M200_cdm": 14.2, "mass_quartile": 1, **values}
                matrix[arm, seed] = {"summary": values, "groups": [row]}
        aggregate, contrast = calculate(matrix)
        self.assertAlmostEqual(aggregate["A"]["log10_mae"]["sample_std"], .1)
        expected = {
            "direct_zero_minus_default": 1, "residual_zero_minus_default": -2,
            "residual_minus_direct_default": -1, "residual_minus_direct_zero": -4,
            "interaction": -3,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(contrast[key]["summary"]["log10_mae"]["mean"], value)
            self.assertEqual(contrast[key]["halos"][0]["row_indices"], [4, 5, 6])


if __name__ == "__main__":
    unittest.main()
