"""Nested, immediate-dispatch ME repairs from explicit planar warm starts."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from uav_planar import compile_planar, generate_plane, search, validate_planar


def skeleton(plans):
    return [[[x for x in r if x == 1 or x >= 6] for r in fleet] for fleet in plans]


def ownership(plans):
    return [[sorted(x for x in r if x >= 6) for r in fleet] for fleet in plans]


class PlanarRepair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.binary = compile_planar(folder.name)
        cls.data = generate_plane(2, seed=31)
        cls.data['locs'][:, 6:] *= .15
        cls.data['battery_max'].fill_(80)
        # Overloaded owner (13 pickups), an idle UAV, and needless public
        # detours contending for the same plug on every first departure.
        fleet = [[] for _ in range(10)]
        for x in range(6, 66):
            route = fleet[0 if x < 19 else 1 + x % 8]
            if not route:
                route.append(2)
            route.extend([x, 1])
        cls.initial = [[fleet, deepcopy(fleet)]]

    def run_repair(self, level, steps, **kwargs):
        return search(self.binary, self.data, self.initial, starts=3, steps=steps,
                      threads=1, planar='ME', repair=level, **kwargs)

    def test_identity_and_counts(self):
        for level in 'SFX':
            plans, pred, wall = self.run_repair(level, 0)
            self.assertEqual(plans, {1: self.initial[0]})
            self.assertEqual(set(pred), {1})
            self.assertEqual(pred[1].shape, (2, 8))
            np.testing.assert_array_equal(pred[1][:, 7], 0)
            self.assertGreater(wall, 0)
        _, rows = validate_planar(self.data, plans[1], pred[1])
        self.assertTrue((rows['queue_s'] > 0).all())

    def test_nested_repairs_and_replay(self):
        original = deepcopy(self.initial[0])
        _, before, _ = self.run_repair('S', 0)
        seed_me = .5 * (before[1][:, 5] / 1200 + before[1][:, 1] / 650)
        for level in 'SFX':
            with self.subTest(level=level):
                plans, pred, _ = self.run_repair(level, 1000, seed=35)
                _, rows = validate_planar(self.data, plans[1], pred[1])
                self.assertTrue((rows['me'] < seed_me).all())
                counts = pred[1][:, 7]
                # The total must include earlier starts, not only the last 1000 attempts.
                self.assertTrue(((1000 < counts) & (counts <= 3000) & (counts == np.floor(counts))).all())
                if level == 'S':
                    self.assertEqual(skeleton(plans[1]), skeleton(original))
                if level == 'F':
                    self.assertEqual(ownership(plans[1]), ownership(original))
                    self.assertNotEqual(skeleton(plans[1]), skeleton(original))
                if level == 'X':
                    self.assertNotEqual(ownership(plans[1]), ownership(original))
                repeat, again, _ = self.run_repair(level, 1000, seed=35)
                self.assertEqual(repeat, plans)
                np.testing.assert_array_equal(again[1], pred[1])
        self.assertEqual(self.initial[0], original)

    def test_cross_transfer_requires_two_new_stops(self):
        # Only UAV 0 can serve 6 directly. UAV 1 is faster and lighter but
        # requires both public stops. No stations are present in the seed.
        data = generate_plane(1, seed=91)
        data['locs'][:, 6:] *= .1
        data['locs'][0, 6] = torch.tensor([2800., 2800.])
        data['demand'].fill_(.7)
        data['reserve'].fill_(5)
        data['battery_max'].fill_(32)
        data['battery_max'][0, :2] = torch.tensor([160., 38.])
        data['speed'][0, :2] = torch.tensor([8.5, 12.])
        data['empty'][0, :2] = torch.tensor([6., 2.5])
        fleet = [[6, 1], []] + [[] for _ in range(8)]
        for x in range(7, 66):
            fleet[2 + x % 8].extend([x, 1])
        initial = [[fleet]]
        opts = dict(starts=2, steps=4000, threads=1, planar='ME')
        same, _, _ = search(self.binary, data, initial, repair='S', **opts)
        self.assertEqual(same[1], initial[0])  # keep the original incumbent
        plans, pred, _ = search(self.binary, data, initial, repair='X', **opts)
        route = plans[1][0][1]
        i = route.index(6)
        self.assertEqual(route[i-1:i+2], [5, 6, 5])
        validate_planar(data, plans[1], pred[1])

    def test_bad_options_and_invalid_seeds(self):
        def reject(initial, **changes):
            opts = dict(starts=1, steps=0, threads=1, planar='ME', repair='S')
            with self.assertRaises(ValueError):
                search(self.binary, self.data, initial, **(opts | changes))

        for opts in (dict(repair='Q'), dict(planar='M'), dict(include_base=True),
                     dict(ban_outbound=True), dict(steps=-1), dict(starts=0), dict(threads=0)):
            reject(self.initial, **opts)
        for invalid in ([], self.initial * 2, [self.initial[0][:1]], [[[], []]]):
            reject(invalid)
        for node in (0, -1, 66, 6., True, 7):  # WAIT, range, type, duplicate
            initial = deepcopy(self.initial)
            initial[0][1][0][1] = node
            reject(initial)
        route = self.initial[0][1][0]
        # Missing final home, adjacent public stops, explicit start, payload violation.
        for invalid in (route[:-1], [3] + route, [1] + route, list(range(6, 19)) + [1]):
            initial = deepcopy(self.initial)
            initial[0][1][0] = invalid
            reject(initial)
        unsafe = self.data.clone()
        unsafe['battery_max'][1, 0] = 10
        with self.assertRaisesRegex(ValueError, 'case 1, UAV 0'):
            search(self.binary, unsafe, self.initial, 1, 0, 1, planar='ME', repair='S')


if __name__ == '__main__':
    unittest.main()
