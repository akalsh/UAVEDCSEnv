"""CPU-only regressions for U5; never draw the paired test batch here."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import uav_search as u5


class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = u5.generate(batch=3, n=60, m=10, seed=30)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.binary = u5.compile_solver(folder.name)
        cls.plans, cls.pred, cls.stats = u5.search(cls.binary, cls.data, 3, 30000, 2)

    def test_deterministic_parallel_search(self):
        plans, pred, stats = u5.search(self.binary, self.data, 3, 30000, 1)
        self.assertEqual(self.plans, plans)
        self.assertTrue(torch.equal(pred, self.pred))
        self.assertEqual(stats['accepted'], self.stats['accepted'])
        self.assertTrue(all(x > 0 for x in stats['accepted']))
        self.assertTrue((pred[0, :, 0] < torch.tensor(stats['best_constructive_seconds'])).all())
        self.assertTrue((pred[0, :, 0] <= pred[1, :, 0]).all())
        cost = pred[:, :, 0] / 1200 + pred[:, :, 1] / 650
        self.assertTrue((cost[1] <= cost[0]).all())

    def test_finalists_replay_and_charging(self):
        for plans, pred in zip(self.plans, self.pred):
            actions = u5.dispatch(self.data, plans)
            self.assertEqual(actions.shape[::2], (3, 10))
            rows = u5.replay(self.data, actions)
            self.assertTrue(all(rows['success']))
            self.assertEqual(rows['assigned'], [60] * 3)
            self.assertTrue(all(x > 0 for x in rows['charge_count']))
            self.assertEqual(rows['public_charges'], [0] * 3)
            self.assertEqual(rows['queue_s'], [0] * 3)
            for row, events in zip(actions, rows['events']):
                self.assertFalse(row[events:].any())
                self.assertEqual(sorted(row[row >= 4].tolist()), list(range(4, 64)))
            actual = torch.tensor([rows['seconds'], rows['wh']], dtype=torch.float64).T
            torch.testing.assert_close(actual, pred, rtol=0, atol=0.002)

    def test_reject_illegal_or_incomplete_trace(self):
        actions = torch.zeros(3, 1, 10, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, 'no pending event'):
            u5.replay(self.data, actions)
        actions[:, 0, 0] = 4
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            u5.replay(self.data, actions)
        actions[:, 0, 1] = 4
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            u5.replay(self.data, actions)
        actions[:, 0, 1] = 0
        env = u5.UAVEDCSEnv()
        td = u5.check_step(env, env.reset(self.data), actions[:, 0])
        u5.check_step(env, td, torch.zeros_like(actions[:, 0]))  # pending flight
        td['done'][:] = True
        with self.assertRaisesRegex(ValueError, 'padding'):
            u5.check_step(env, td, actions[:, 0])


if __name__ == '__main__':
    unittest.main()
