"""Planar U5 search, capacity crossings and independent replay regressions."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from audit_stations import simulate
from uav_congestion import planar_pair
from uav_planar import (base_rows, compile_planar, direct_margin, generate_plane, search,
                        station_witness, validate_planar, witness_routes)
from uav_stations import DATA, digest, generate


class PlanarTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.binary = compile_planar(folder.name)
        cls.data = generate_plane(2, seed=31)
        # One analytically infeasible for Base (all four extreme corners), one easy.
        cls.data['locs'][0, 6:10] = cls.data['locs'][0, 2:6] * 2
        cls.data['locs'][1, 6:] *= .4
        cls.direct = (direct_margin(cls.data) >= 0).all(1).numpy()

    def test_legacy_hash_and_margins(self):
        data = generate(**DATA)
        self.assertEqual(digest(data), '81f8a09efb4c8fe3dda9b6e9c53d79726aa71a44b9eafac0391f134c45be6aef')
        self.assertTrue((direct_margin(data) > 0).all())
        np.testing.assert_array_equal(self.direct, [False, True])
        self.assertTrue((direct_margin(self.data)[0, :4] < 0).all())

    def test_witness_and_all_four_public_stations(self):
        slack, witness = station_witness(self.data)
        self.assertGreater(slack.min().item(), 0)
        routes = witness_routes(witness)
        a, rows = validate_planar(self.data, routes)
        self.assertEqual(set(a[(1 < a) & (a < 6)]), {2, 3, 4, 5})
        self.assertTrue((rows['public_charges'] >= 60).all())
        item = {k: v[0].double().numpy() for k, v in self.data.items()}
        removed = [[x for x in r if x == 1 or x >= 6] for r in routes[0]]
        self.assertIsNone(simulate(item, removed))

    def test_objectives_retiming_and_base(self):
        free = self.data.clone()
        free['plugs'][:, 1:] = 10
        for objective in ('M', 'ME'):
            kw = dict(starts=2, steps=1500, threads=1, planar=objective, include_base=True)
            plans, pred, _ = search(self.binary, self.data, [], **kw)
            self.assertIsNone(plans[0][0])
            _, rows = validate_planar(self.data, plans[1], pred[1])
            _, retimed = validate_planar(free, plans[1])
            for key in ('wh', 'flight_wh', 'service_wh', 'public_charges'):
                np.testing.assert_array_equal(rows[key], retimed[key])
            self.assertFalse(retimed['queue_s'].any())
            np.testing.assert_allclose(rows['me'], .5 * (rows['delivery_s']/1200 + rows['wh']/650))
            a, base = base_rows(self.data, self.direct, plans, pred, rows)
            self.assertFalse(a[0].any())
            self.assertEqual(base['public_charges'], [None, 0])
            self.assertEqual(base['success'], [None, True])
            bad = pred[1].copy()
            bad[0, 5] += 5
            with self.assertRaisesRegex(AssertionError, 'delivery_s'):
                validate_planar(self.data, plans[1], bad)

    def test_equal_time_public_fifo_and_tail(self):
        # Two identical requests, same station and speed, smaller id goes first.
        data = generate_plane(1, n=2, m=2, seed=30)
        item = {k: v[0].double().numpy() for k, v in data.items()}
        item['speed'][:] = 13
        item['locs'][6:] = [[1410, 1410], [1410, 1390]]
        routes = [[5, 6, 1], [5, 7, 1]]
        one = simulate(item, routes)
        item['plugs'][4] = 2
        two = simulate(item, routes)
        self.assertGreater(one['queue_s'], 0.)
        self.assertEqual(two['queue_s'], 0.)
        self.assertAlmostEqual(one['wh'], two['wh'])
        self.assertAlmostEqual(one['system_s'], one['delivery_s'] + one['tail_s'])
        self.assertGreater(one['delivery_s'], two['delivery_s'])

    def test_threshold_uses_ratio_of_means_and_all_rows(self):
        keys = ('delivery_s', 'system_s', 'tail_s', 'queue_s', 'wh', 'me')
        left = dict.fromkeys(keys, [120., 300.])
        right = dict.fromkeys(keys, [100., 300.])
        draw = np.array([[0, 1], [0, 0], [1, 1]])
        result = planar_pair(left, right, draw)['delivery_s']
        self.assertEqual(result['pct'], 5.)
        self.assertTrue(result['loss_ge_5pct'])
        self.assertEqual(result['incidence_ge_5pct']['count'], 1)
        self.assertEqual(result['ties'], 1)
        self.assertLess(result['pct_ci'][0], 5.)
        self.assertGreater(result['pct_ci'][1], 5.)


if __name__ == '__main__':
    unittest.main()
