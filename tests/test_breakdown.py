"""Synthetic accounting checks, no checkpoints, held-out draws or policy calls."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import uav_breakdown as bd


def example(x, m=2):
    data = bd.generate(1, len(x), m, seed=13)
    data['locs'][0, 4:, 0] = torch.tensor(x)
    data['locs'][0, 4:, 1] = 0
    data['locs'][0, 2] = torch.tensor([0., 10.])
    for key, value in [('speed', 10), ('empty', 4), ('service', 10), ('demand', 0.5),
                       ('payload_max', 5), ('battery_max', 100), ('reserve', 10)]:
        data[key].fill_(value)
    return data


def trace(data, plans):
    """A literal zero in one plan delays that ready aircraft by one event."""
    env = bd.UAVEDCSEnv()
    td = env.reset(data)
    cursors = [iter(route) for route in plans]
    steps = []
    while not td['done'].all():
        a = [next(cursor, 0) if state == bd.READY else 0
             for cursor, state in zip(cursors, td['state'][0], strict=True)]
        steps.append(a)
        td = env.step(td.set('action', torch.tensor([a])))['next']
        if td['failure'].any():
            raise ValueError('bad test fixture')
    return np.array([steps])


class BreakdownTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_wait_before_next_flight_and_unused_plane(self):
        data = example([10, 20, 30, -20, -30, -40], 3)
        a = trace(data, [[4, 5, 6, 1], [0, 7, 8, 9, 1], []])
        r, u = bd.account(data, np.pad(a, ((0, 0), (0, 3), (0, 0))))
        np.testing.assert_allclose(u['finish_s'], [[51, 54, 0]])
        np.testing.assert_allclose(u['post_finish_s'], [[3, 0, 54]])
        np.testing.assert_allclose(u['active_wait_s'], [[0, 1, 0]])
        self.assertEqual(r['critical_active_wait_s'][0], 1)
        self.assertEqual(r['imbalance_s'][0], 19)
        self.assertEqual(r['nn1_same_sortie_pct'][0], 100)
        self.assertAlmostEqual(r['nn5_excess_uav_pp'][0], 0)
        self.assertAlmostEqual(r['km'][0], 0.14)
        self.assertAlmostEqual(u['flight_wh'][0, 0], sum(
            (80 + 28*(4+q)**1.5 + 40)*dt / 3600 for q, dt in [(0, 1), (.5, 1), (1, 1), (1.5, 3)]))
        self.assertAlmostEqual(u['service_wh'][0, 0], sum(
            (80 + 28*(4+q)**1.5)*10 / 3600 for q in [0, .5, 1]))
        a = np.pad(a, ((0, 0), (0, 1), (0, 0)))
        a[0, -1, 1] = 4
        with self.assertRaisesRegex(ValueError, 'padded'):
            bd.account(data, a)

    def test_unload_at_last_dispatch_triggers_nonpreemptible_charge(self):
        # A finishes unloading at 45s, exactly when B dispatches the final task.
        # B: 5 seconds flying + 4*10 service = 45. A slow home plug makes A critical.
        data = example([100, 12.5, 25, 37.5, 50, 160])
        plans = [[4, 1], [5, 6, 7, 8, 9, 1]]
        data['watts'][0, 0] = 90
        r, u = bd.account(data, trace(data, plans))
        self.assertEqual(u['last_unload_s'][0, 0], 45)
        np.testing.assert_array_equal(u['terminal_charge'], [[1, 0]])
        self.assertEqual(r['critical_terminal_charge'][0], 1)
        self.assertGreater(r['terminal_extension_s'][0], 0)
        self.assertLess(r['terminal_extension_s'][0], r['terminal_charge_s'][0])
        self.assertAlmostEqual(r['terminal_charge_s'][0], u['wh'][0, 0]*3600/81, places=3)
        data['locs'][0, 8, 0] = 49
        r, _ = bd.account(data, trace(data, plans))
        self.assertEqual(r['terminal_charge'][0], 0)

    def test_public_queue_detour_and_direct_shortcut(self):
        data = example([10, 20, 30, -10, -20, -30])
        plans = [[4, 2, 5, 6, 1], [7, 2, 8, 9, 1]]
        r, u = bd.account(data, trace(data, plans))
        self.assertEqual(r['sorties'][0], 2)
        self.assertEqual(r['public_legs_count'][0], 4)
        self.assertEqual(r['TT_count'][0], 2)
        self.assertAlmostEqual(r['public_detour_km'][0], 2*(np.sqrt(200)+np.sqrt(500)-10)/1000)
        self.assertEqual(u['queue_s'][0, 0], 0)
        self.assertGreater(u['queue_s'][0, 1], 0)
        self.assertAlmostEqual(u['queue_s'][0, 1], u['public_charge_s'][0, 0])
        plain, _ = bd.account(data, trace(data, [[4, 5, 6, 1], [7, 8, 9, 1]]))
        diff = bd.difference(r, plain)
        self.assertAlmostEqual(diff['length_km'][0], 0)
        self.assertAlmostEqual(diff['km'][0], diff['public_detour_km'][0])

    def test_midpoint_count_and_length_are_symmetric(self):
        data = example([10, 20, 30, 40, 50, 60], 1)
        r, _ = bd.account(data, trace(data, [[4, 5, 6, 1, 7, 8, 9, 1]]))
        s, _ = bd.account(data, trace(data, [[4, 5, 1, 6, 7, 1, 8, 9, 1]]))
        delta = bd.difference(s, r)
        self.assertAlmostEqual(delta['sortie_count_km'][0], (.0275 + .0425 - .01))
        self.assertAlmostEqual(delta['length_km'][0], 0)
        for name, value in bd.difference(r, s).items():
            np.testing.assert_allclose(delta[name], -value, atol=1e-10)

    def test_bootstrap_unit_is_case_not_case_seed(self):
        pairs = [dict(x=np.array(row)) for row in ([1., 8.], [2., -2.], [3., 0.])]
        row, = bd.paired(pairs, np.eye(2))
        self.assertEqual(row['low'], 2)
        self.assertEqual(row['high'], 2)
        self.assertEqual(row['delta_101'], 4.5)


if __name__ == '__main__':
    unittest.main()
