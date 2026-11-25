import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.split_data import (
    CHANNELS, MASS_FIELD, assign_groups, group_rows, load_audited_dataset,
    make_manifest, select_eligible_rows,
)


def fixture(group_count):
    halos = np.repeat(np.arange(group_count), 3)
    count = len(halos)
    meta = {
        "channels": list(CHANNELS),
        "mask": np.ones((count, 4), dtype=bool),
        "redshift": np.zeros(count),
        "match_id": np.array([f"z0.000_{halo}" for halo in halos]),
        "fof_cdm": halos,
        "projection": np.tile([0, 1, 2], group_count),
        MASS_FIELD: 14.0 + halos / 100,
    }
    return meta, np.ones((count, 4, 2, 2))


class SplitDataTests(unittest.TestCase):
    def test_eligibility_applies_redshift_mask_and_both_pixel_checks(self):
        meta, maps = fixture(3)
        meta["channels"][:2] = reversed(meta["channels"][:2])
        meta["redshift"][1] = 0.125
        meta["mask"][2, 0] = False
        meta["mask"][3, 1] = False
        maps[4, 1, 0, 0] = np.nan
        maps[5, 0, 0, 0] = np.inf
        maps[6, 1, 0, 0] = 0
        maps[7, 0, 0, 0] = -1
        maps[8, 2] = np.nan  # An unrelated channel does not affect eligibility.
        indices, selection = select_eligible_rows(meta, maps)
        self.assertEqual(indices, [0, 8])
        self.assertEqual(selection, {
            "snapshot_rows": 8, "mask_excluded": 2, "mask_selected": 6,
            "pixel_excluded": 4, "eligible_pairs": 2,
        })

    def test_group_integrity_checks(self):
        for field, value, message in (
            ("projection", 1, "exactly projections"),
            ("fof_cdm", 1, "FoF and match ID disagree"),
            (MASS_FIELD, 19.0, "one finite CDM mass"),
            (MASS_FIELD, np.nan, "one finite CDM mass"),
        ):
            with self.subTest(field=field, value=value):
                meta, _ = fixture(1)
                meta[field][0] = value
                with self.assertRaisesRegex(ValueError, message):
                    group_rows(meta, range(3))

    def test_complete_assignment_and_fold_coverage(self):
        meta, maps = fixture(283)
        manifest = make_manifest(meta, maps, {"sha256": "synthetic"})
        entries = manifest["rows"]
        self.assertEqual([row["row_index"] for row in entries], list(range(849)))
        by_halo = defaultdict(list)
        for row in entries:
            by_halo[row["match_id"]].append(row)
        self.assertEqual(len(by_halo), 283)
        assignment_counts = Counter()
        for rows in by_halo.values():
            self.assertCountEqual([row["projection"] for row in rows], [0, 1, 2])
            assignment = {(row["outer_partition"], row["development_fold"]) for row in rows}
            self.assertEqual(len(assignment), 1)
            assignment_counts.update(assignment)
        self.assertEqual(assignment_counts.pop(("test", None)), 57)
        self.assertEqual(set(assignment_counts), {("development", fold) for fold in range(1, 6)})
        self.assertEqual(sorted(assignment_counts.values()), [45, 45, 45, 45, 46])
        self.assertEqual(manifest["summary"]["development"]["image_pairs"], 678)
        self.assertEqual(manifest["summary"]["test"]["image_pairs"], 171)

    def test_reproducibility_independent_of_input_order(self):
        meta, maps = fixture(283)
        groups = group_rows(meta, range(849))
        assignments = assign_groups(groups)
        self.assertEqual(assignments, assign_groups(group_rows(meta, reversed(range(849)))))
        self.assertNotEqual(assignments, assign_groups(groups, seed=434))
        dataset = {"sha256": "synthetic"}
        self.assertEqual(json.dumps(make_manifest(meta, maps, dataset)),
                         json.dumps(make_manifest(meta, maps, dataset)))

    def test_unexpected_eligible_count_stops_manifest_creation(self):
        meta, maps = fixture(283)
        maps[-1, 1, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "849 mask-selected and 848 eligible"):
            make_manifest(meta, maps, {"sha256": "synthetic"})

    def test_changed_fingerprint_stops_before_unpickling(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "changed.pkl"
            path.write_bytes(b"not a pickle")
            with self.assertRaisesRegex(ValueError, "differs from the audited"):
                load_audited_dataset(path)


if __name__ == "__main__":
    unittest.main()
