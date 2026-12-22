import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from audit_stations import simulate
from uav_stations import DATA, direct_margin, generate, search, validate
from uav_search import dispatch, UAVEDCSEnv


class StationTests(unittest.TestCase):
    def test_full_map_certificates(self):
        data = generate(**DATA)
        self.assertTrue((direct_margin(data) > 0).all())
        data['locs'][:, 4:, 0] *= 1.8
        unreachable = direct_margin(data) < 0
        self.assertEqual(int(unreachable.sum()), 788)
        self.assertTrue(unreachable.any(1).all())

    def test_extended_solver_against_both_clocks(self):
        data = generate(**DATA)[:2].clone()
        data['locs'][:, 4:, 0] *= 1.8
        source = Path(__file__).resolve().parents[1] / 'experiments/uav_stations.cpp'
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'solver'
            subprocess.run(['g++', '-std=c++17', '-O2', '-fopenmp', source, '-o', binary], check=True)
            plans, pred, _ = search(binary, data, [], starts=2, steps=500, threads=1)
        _, rows = validate(data, plans[1], pred[1], True)
        for i, plan in enumerate(plans[1]):
            self.assertGreater(rows['public_charges'][i], 0)
            stats = simulate({k: x[i].double().numpy() for k, x in data.items()}, plan)
            for field in ('seconds', 'queue_s', 'wh', 'public_queue_pred_s'):
                self.assertAlmostEqual(stats[field], rows[field][i], delta=.003)

    def test_independent_fifo_matches_shared_and_unlimited(self):
        data = generate(1, n=2, m=10)
        data['speed'][:, :2] = 12
        data['locs'][0, 4:] = torch.tensor([[1400., 30.], [1400., -30.]])
        plans = [[3, 4, 1], [3, 5, 1]] + [[] for _ in range(8)]
        for plugs in (1, 2):
            data['plugs'][0, 2] = plugs
            stats = simulate({k: x[0].double().numpy() for k, x in data.items()}, plans)
            env = UAVEDCSEnv()
            td = env.reset(data)
            for a in dispatch(data, [plans]).unbind(1):
                td = env.step(td.set('action', a))['next']
            self.assertTrue(td['success'].all())
            self.assertEqual(td['queue_s'][0, 0], 0.)
            self.assertEqual(bool(td['queue_s'][0, 1] > 0), plugs == 1)
            for key, field in [('clock', 'seconds'), ('queue_s', 'queue_s'), ('charges', 'charge_count')]:
                self.assertAlmostEqual(td[key].sum().item(), stats[field], delta=.001)

    def test_last_claim_tie_charges_and_unsafe_route_rejected(self):
        # UAV 0 unloads at t=35. UAV 1 completes service then claims task 6 at t=35.
        data = generate(1, n=3, m=2)
        item = {k: x[0].double().numpy() for k, x in data.items()}
        item['locs'][4:] = [[120., 0.], [240., 0.], [260., 0.]]
        item['speed'][:] = 12
        item['service'][:] = [0., 15., 15.]
        routes = [[4, 1], [5, 6, 1]]
        self.assertEqual(simulate(item, routes)['terminal'], 1)
        item['service'][1] -= .01
        self.assertEqual(simulate(item, routes)['terminal'], 0)
        item['locs'][4] = np.array([9000., 0.])
        self.assertIsNone(simulate(item, routes))
