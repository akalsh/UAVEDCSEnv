import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from uav_pilot import UAVEDCSEnv, digest, generate
from uavedcs import generate_plane
from test_breakdown import example, trace


class DeliveryTests(unittest.TestCase):
    def test_empty_homecoming_is_not_delivery(self):
        data = example([10], 2)
        data['locs'][0, 2] = torch.tensor([0., 500.])
        env = UAVEDCSEnv(objective='delivery_s')
        td = env.reset(data)
        for a in trace(data, [[4, 1], [2, 1]]).transpose(1, 0, 2):
            td = env.step(td.set('action', torch.from_numpy(a)))['next']
        self.assertTrue(td['success'].item())
        self.assertEqual(td['delivery_s'].item(), 27.)
        self.assertGreater(td['last_charge_s'].item(), 27.)
        self.assertLess(td['last_charge_s'].item(), td['system_s'].item())
        self.assertEqual(td['reward'].item(), -27.)
        self.assertEqual(td['tail_s'].item(), td['system_s'].item() - 27.)

    def test_simultaneous_last_claim_and_unload(self):
        data = example([100, 12.5, 25, 37.5, 50, 160])
        data['watts'][0, 0] = 90
        actions = trace(data, [[4, 1], [5, 6, 7, 8, 9, 1]])
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            for field in ('system_s', 'delivery_s'):
                env = UAVEDCSEnv(objective=field)
                td = env.reset(data.to(device))
                for a in actions.transpose(1, 0, 2):
                    td = env.step(td.set('action', torch.as_tensor(a, device=device)))['next']
                self.assertTrue(td['success'].item())
                self.assertGreater(td['system_s'].item(), td['delivery_s'].item())
                self.assertEqual(td['last_charge_s'].item(), td['system_s'].item())
                self.assertEqual(td['reward'].item(), -td[field].float().item())
                padded = env.step(td.set('action', torch.zeros_like(td['state'])))['next']
                for k in ('delivery_s', 'last_charge_s', 'tail_s', 'system_s'):
                    torch.testing.assert_close(td[k], padded[k])

    def test_no_charge_and_deadlock(self):
        env = UAVEDCSEnv(objective='delivery_s')
        data = example([10], 1)
        td = env.reset(data[torch.tensor([0, 0])])
        for x in [4, 0, 1, 0]:
            td = env.step(td.set('action', torch.tensor([[x], [0]])))['next']
        np.testing.assert_array_equal(td['success'].flatten(), [True, False])
        np.testing.assert_array_equal(td['last_charge_s'], 0)
        np.testing.assert_array_equal(td['delivery_s'].flatten(), [27., 0.])
        self.assertLessEqual(td['reward'][1].item(), -10000.)
        self.assertTrue(torch.equal(td['system_s'], td['delivery_s']))

    def test_plane_has_independent_geometry_and_preserves_fleet(self):
        rng = torch.get_rng_state()
        old = generate(100, 60, 10, seed=2026)
        self.assertEqual(digest(old), '81f8a09efb4c8fe3dda9b6e9c53d79726aa71a44b9eafac0391f134c45be6aef')
        data = generate_plane(100, seed=2026)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(digest(data), digest(generate_plane(100, seed=2026)))
        for key in ('speed', 'empty', 'payload_max', 'battery_max', 'reserve', 'demand', 'service'):
            torch.testing.assert_close(old[key], data[key])
        xy = data['locs'][:, 6:]
        self.assertEqual(xy.shape, (100, 60, 2))
        self.assertTrue((xy.abs() <= 2800).all())
        self.assertTrue((xy.std((0, 1)) > 1250).all())
        self.assertEqual(torch.linalg.matrix_rank(data['locs'][0, 2:6]).item(), 2)
        self.assertTrue((data['plugs'][:, 1:] == 1).all())
        self.assertEqual(UAVEDCSEnv().reset(data)['action_mask'].shape, (100, 10, 66))
