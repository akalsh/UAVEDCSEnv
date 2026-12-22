"""CPU-only tests for frozen curve controls and pairing."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import uav_curve as curve

from uavedcs.policy import assign


class CurveTests(unittest.TestCase):
    def test_checkpoint_grid(self):
        full = list(curve.checkpoints())
        self.assertEqual(len({f for _, f, _ in full}), 31)
        finals = list(curve.checkpoints(True))
        self.assertEqual([r for r in full if r[-1]], finals)
        self.assertEqual(len(finals), 7)

    def test_escape_requires_public_station(self):
        # One 1.25 km pickup adjacent to a station. Enough to reach and serve,
        # but not to carry the payload home without a top-up.
        data = curve.generate(1, 1, 1)
        data["locs"][0, 4] = torch.tensor([1250.0, 10.0])
        data["battery_max"].fill_(22.0)
        data["reserve"].fill_(2.2)
        original = curve.UAVEDCSEnv().reset(data)
        env = curve.HomeOnly(False)
        td = env.reset(data)
        safe = curve.HomeOnly(True).reset(data)
        self.assertTrue(original["action_mask"][0, 0, 3])
        self.assertTrue(td["action_mask"][0, 0, 4])
        self.assertFalse(safe["action_mask"][0, 0, 4])
        for state in (td, safe):
            self.assertFalse(state["action_mask"][..., 2:4].any())
            torch.testing.assert_close(state["locs"], data["locs"])
        self.assertTrue(torch.isfinite(td["bottleneck"]).all())
        for _ in range(3):
            a, _, _ = assign(td, torch.zeros_like(td["legs"]), "U4")
            td = env.step(td.set("action", a))["next"]
            self.assertFalse(td["action_mask"][..., 2:4].any())
        self.assertEqual(td["failure"].item(), curve.DEADLOCK)
        self.assertEqual(curve.stranded(td).item(), 1)
        self.assertEqual(td["public_charges"].item(), 0)

    def test_safe_feasible_when_station_scores_dominate(self):
        data = curve.generate(1, 1, 1)
        data["locs"][0, 4] = torch.tensor([200.0, 0.0])
        env = curve.HomeOnly(True)
        td = env.reset(data)
        for _ in range(4):
            raw = torch.zeros_like(td["legs"])
            raw[..., 2:4] = 100
            a, _, _ = assign(td, raw, "U4")
            self.assertIn(a.item(), (0, 1, 4))
            td = env.step(td.set("action", a))["next"]
        self.assertTrue(td["success"].item())
        self.assertFalse(curve.stranded(td).any())

    def test_pairing_filters_failure_before_seed_averaging(self):
        deltas = np.array([[1, 2, -100], [3, 2, 6]], dtype=float)
        valid = np.array([[True, True, False], [True, True, True]])
        row = curve.paired(deltas, valid)
        self.assertEqual(row["n"], 2)
        self.assertEqual(row["positive"], 2)
        for key in ("mean", "lo", "hi"):
            self.assertEqual(row[key], 2.0)
        self.assertIsNone(curve.paired(deltas, ~valid)["mean"])


if __name__ == "__main__":
    unittest.main()
