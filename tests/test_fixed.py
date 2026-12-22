"""Independent fixed-owner oracle and CPU-only regressions on synthetic data."""

from itertools import permutations, product
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import uav_fixed as fixed


def routes(data, j, tasks, ordered):
    """Brute force permutations and every cut, keeping distinct trip orders."""
    xy = data['locs'].numpy().astype(float)
    speed, empty, cap, battery, reserve = [float(data[k][j]) for k in (
        'speed', 'empty', 'payload_max', 'battery_max', 'reserve')]
    for order in [tasks] if ordered else permutations(tasks):
        for cuts in product([False, True], repeat=len(tasks)-1):
            pos, t, load, wh, total = 1, 0., 0., 0., 0.
            for x, cut in zip(order, (*cuts, True)):
                claim = t
                dt = np.linalg.norm(xy[pos] - xy[x]) / speed
                service = float(data['service'][x-4])
                hover = 80 + 28*(empty+load)**1.5
                wh += (hover*(dt+service) + .04*speed**3*dt) / 3600
                load += float(data['demand'][x-4])
                if load > cap:
                    break
                t += dt + service
                pos = x
                if cut:
                    back = np.linalg.norm(xy[x] - xy[1]) / speed
                    wh += (80 + 28*(empty+load)**1.5 + .04*speed**3) * back / 3600
                    if wh > battery - reserve:
                        break
                    total += wh
                    finish = t + back + 15
                    t = finish + wh*3600/(.9*float(data['watts'][0]))
                    pos, load, wh = 1, 0., 0.
            else:
                yield claim, finish, t, total


def cost(p):
    last = max(r[0] for r in p)
    makespan = max(r[2] if r[1] <= last else r[1] for r in p)
    return makespan/1200 + sum(r[3] for r in p)/650


class FixedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.exe = fixed.compile_solver(folder.name)

    def test_brute_force_both_modes(self):
        data = fixed.u5.generate(4, 60, 10, seed=30)
        # UAVs 2..9 have identical singleton trips per UAV. Enumerate every
        # decision on the other two, including all pre-final trip permutations.
        owners = [[[4, 5, 6, 7], [8, 9, 10]] +
                  [list(range(i, min(64, i+7))) for i in range(11, 64, 7)] for _ in data]
        data['locs'][:, 11:] = 1
        data['payload_max'][:, 2:] = 1.1
        data['demand'][:, 7:] = 1
        data['service'][:, 7:] = 2
        plans, pred, _ = fixed.solve(self.exe, data, owners, 2)
        serial, _, _ = fixed.solve(self.exe, data, owners, 1)
        self.assertEqual(plans, serial)
        self.assertTrue((pred[:, :, 3] > 1).any())  # charge-bound branching exercised
        for k in range(2):
            _, rows = fixed.validate(data, owners, plans[k], pred[k], k == 0)
            for i, assignment in enumerate(owners):
                opts = [routes(data[i], j, r, k == 0 or j >= 2) for j, r in enumerate(assignment)]
                optimum = min(map(cost, product(*opts)))
                self.assertAlmostEqual(rows['equal_score'][i], optimum, places=6)

    def test_terminal_charge_is_critical(self):
        data = fixed.u5.generate(1, 60, 10, seed=123)
        for k, v in dict(speed=12, empty=4, payload_max=1.1, service=10, demand=1).items():
            data[k].fill_(v)
        data['locs'][:, 4:] = 1
        data['locs'][0, 4:7, 0] = torch.tensor([1800., 1300., 20.])
        owners = [[[4], [5, 6]] + [list(r) for r in np.array_split(np.arange(7, 64), 8)]]
        plans, pred, _ = fixed.solve(self.exe, data, owners, 1)
        _, rows = fixed.validate(data, owners, plans[0], pred[0], True)
        self.assertGreater(rows['terminal_extra_s'][0], 30)
        self.assertEqual(rows['terminal_charges'][0], 9)

    def test_reject_assignment_change_order_change_and_infeasibility(self):
        fixed.verify([[[4, 5], [6]]], [[[5, 4, 1], [6, 1]]], False)
        for plan, ordered in [([[4, 6], [5]], False), ([[5, 4], [6]], True),
                              ([[4, 4, 5], [6]], False), ([[4, 2, 5], [6]], False)]:
            with self.assertRaises(ValueError):
                fixed.verify([[[4, 5], [6]]], [plan], ordered)
        data = fixed.u5.generate(1, 60, 10, seed=123)
        data['payload_max'][:, 0] = 0
        owners = [[list(range(i, i+6)) for i in range(4, 64, 6)]]
        with self.assertRaisesRegex(ValueError, 'no home-only plan'):
            fixed.solve(self.exe, data, owners, 1)
        with self.assertRaisesRegex(ValueError, 'threads'):
            fixed.solve(self.exe, data, owners, 9)


if __name__ == '__main__':
    unittest.main()
