"""Checks of signed paired fractions, retiming and stage invariants."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from uav_plane_repair import paired_parts, validate_changes


class RepairEffects(unittest.TestCase):
    def test_signed_share_of_mean_gap_and_matched_budget(self):
        gaps = dict(raw=[10, 90], I=[10, 90], S=[0, 95], F=[0, 60], X=[-1, 0],
                    F2=[0, 55], X2=[-2, 0])
        draw = np.array([[0,1],[1,0]])
        rows = {r['effect']:r for r in paired_parts({k:np.array(v) for k,v in gaps.items()}, draw)}
        # Ratio of means, not the unweighted mean of 100% and -5/90.
        self.assertEqual(rows['station']['share'], 5)
        self.assertEqual(rows['station']['pct_lo'], 5)
        self.assertEqual(rows['residual']['share'], -1)
        self.assertEqual(rows['cross']['share'], 61)
        self.assertEqual(rows['matched_cross']['share'], 56)
        self.assertEqual(rows['extra_fixed']['share'], 5)
        self.assertEqual(rows['cross_after_extra']['share'], 57)

    def test_homes_are_not_public_and_ownership_is_per_aircraft(self):
        def fleet(a, b):
            return [[a, b, list(range(9,66)) + [1]] + [[] for _ in range(7)]]
        old = fleet([6, 2, 7, 1], [8, 1])
        validate_changes(old, fleet([3, 6, 7, 5, 1], [8, 1]), 6, 'S')
        split = fleet([6, 1, 7, 1], [8, 1])
        with self.assertRaisesRegex(ValueError, 'home boundaries'):
            validate_changes(old, split, 6, 'S')
        validate_changes(old, split, 6, 'F')
        exchange = fleet([6, 8, 1], [7, 1])
        with self.assertRaisesRegex(ValueError, 'owner'):
            validate_changes(old, exchange, 6, 'F')
        validate_changes(old, exchange, 6, 'X')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            validate_changes(old, fleet([6, 8, 1], [8, 1]), 6, 'X')
